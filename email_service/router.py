"""
Email applications.

What this does: writes the email (subject + body), builds one-tap links that open
it ready to send in Gmail or your mail app, and records a receipt when you confirm.

What it does NOT do: send mail by itself. Sending needs a Gmail OAuth app that is not
configured yet (see get_oauth_auth_url). The user taps the link, attaches the resume
and presses send.
"""
from __future__ import annotations

import logging
import os
import re
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from context.store import get_facts
from generator import llm
from generator.humanize import clean_answer, find_jargon, rewrite_plain
from generator.prompts import build_email_prompt, email_system
from telemetry.logger import log_event

if TYPE_CHECKING:
    from intake.post import PostInfo

logger = logging.getLogger(__name__)

RECEIPTS_DIR = Path(__file__).resolve().parent.parent / "receipts"
RECEIPTS_DIR.mkdir(exist_ok=True)


def build_signature(facts: dict[str, str]) -> str:
    lines = ["Thanks,", facts.get("name") or ""]
    contact = [facts.get(k) for k in ("phone", "linkedin", "github", "portfolio") if facts.get(k)]
    if contact:
        lines.append(" | ".join(contact))
    return "\n".join(l for l in lines if l)


_MAX_LINK = 1900  # long URLs can be rejected by Telegram; drop the body from the link when needed


def build_links(to_email: str, subject: str, body: str) -> tuple[str, str]:
    q = urllib.parse.quote

    def make(with_body: bool) -> tuple[str, str]:
        tail = f"&body={q(body)}" if with_body else ""
        return (
            f"mailto:{q(to_email, safe='@')}?subject={q(subject)}{tail}",
            f"https://mail.google.com/mail/?view=cm&fs=1&to={q(to_email)}&su={q(subject)}{tail}",
        )

    mailto, gmail = make(True)
    if max(len(mailto), len(gmail)) > _MAX_LINK:
        mailto, gmail = make(False)   # body is still shown in the message to copy
    return mailto, gmail


_DETAIL_WORDS = {
    "notice_period": r"notice period|join(ing)? (date|immediately)|available to start|can start",
    "expected_ctc": r"expected (ctc|salary|compensation)|salary expectation|\bctc\b|compensation",
    "current_ctc": r"current (ctc|salary)",
}


def _drop_unstated_details(body: str, facts: dict[str, str]) -> str:
    """Remove sentences giving a detail (notice period, salary) the profile doesn't have.
    The prompt says so too, but models fill these with placeholders like "as per industry standards"."""
    for key, pat in _DETAIL_WORDS.items():
        if facts.get(key):
            continue
        rx = re.compile(pat, re.IGNORECASE)
        lines = []
        for line in body.split("\n"):
            kept = [s for s in re.split(r"(?<=[.!?])\s+", line) if not rx.search(s)]
            if kept or not line.strip():
                lines.append(" ".join(kept))
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return body


_COMMON = {"link", "links", "note", "what", "your", "with", "from", "about", "this", "that", "details",
           "detail", "please", "share", "include", "url", "information", "info"}
_PLACEHOLDER_RE = re.compile(r"\[[^\]\n]{2,80}\]|<[A-Za-z][^>\n]{1,80}>|\b(TBD|XXX)\b")


def _drop_gaps(body: str, missing: list[str]) -> str:
    """Remove lines with fill-in placeholders ("[Link to Loom video]") and "Label: ..." lines that
    answer something the model itself listed as missing (it guesses those, e.g. "First build: ...")."""
    words = {w for m in missing for w in re.findall(r"[a-z]{4,}", m.lower())} - _COMMON
    out = []
    for line in body.split("\n"):
        label = line.split(":", 1)[0].lower() if ":" in line[:40] else ""
        if _PLACEHOLDER_RE.search(line) or (label and words & set(re.findall(r"[a-z]{4,}", label))):
            continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _fix_greeting(body: str, name: str) -> str:
    """The post parser sometimes picks the candidate's own name as the person to greet."""
    first = (name.split() or [""])[0]
    if first:
        body = re.sub(rf"^(Hi|Hello|Dear|Hey)\s+{re.escape(first)}\b[^,\n]*,", "Hello,", body, flags=re.I)
    return body


class EmailApplicationService:
    def __init__(self) -> None:
        self._oauth_tokens: dict[int, dict[str, Any]] = {}

    # --- OAuth (not wired up yet) -------------------------------------------

    def oauth_configured(self) -> bool:
        return bool(os.getenv("GOOGLE_CLIENT_ID") and os.getenv("OAUTH_REDIRECT_URI"))

    def get_oauth_auth_url(self, user_id: int) -> str:
        params = {
            "client_id": os.getenv("GOOGLE_CLIENT_ID", ""),
            "redirect_uri": os.getenv("OAUTH_REDIRECT_URI", ""),
            "response_type": "code",
            "scope": "https://www.googleapis.com/auth/gmail.compose",
            "state": f"user_{user_id}_{int(datetime.utcnow().timestamp())}",
            "access_type": "offline",
            "prompt": "consent",
        }
        return "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(params)

    def is_oauth_connected(self, user_id: int) -> bool:
        return user_id in self._oauth_tokens

    # --- Drafting ------------------------------------------------------------

    async def draft_application(
        self,
        to_email: str,
        jd_text: str,
        context: Optional[dict[str, str]],
        user_template: Optional[str] = None,
        post: Optional["PostInfo"] = None,
    ) -> dict[str, Any]:
        ctx = context or {}
        facts = get_facts(ctx)
        if not facts.get("name"):
            from context.resume import regex_facts
            for k, v in regex_facts(ctx.get("resume", "")).items():
                facts.setdefault(k, v)

        first = (facts.get("name", "").split() or [""])[0].lower()
        if post and first and post.contact_name.lower().split()[:1] == [first]:
            post.contact_name = ""  # the parser took the candidate's own name ("Hi Nipun")
        messages = [
            {"role": "system", "content": email_system(user_template)},
            {"role": "user", "content": build_email_prompt(jd_text, ctx, facts, post)},
        ]
        data = None
        for attempt in range(2):
            try:
                data = await llm.chat_json(messages, temperature=0.4, max_tokens=800)
                if isinstance(data, dict) and data.get("body"):
                    break
            except ValueError:
                logger.warning("Email draft was not valid JSON (attempt %d)", attempt + 1)
        if not isinstance(data, dict) or not data.get("body"):
            raise RuntimeError("Could not generate the email draft. Try again.")

        name = facts.get("name", "")
        role = post.role if post else ""
        subject = clean_answer(str(data.get("subject") or ""), "short_text") or (
            f"Application for {role}, {name}" if role and name else "Job application"
        )
        body = clean_answer(str(data["body"]).replace("\\n", "\n"), "paragraph")
        missing = [str(m).strip() for m in (data.get("missing_info") or []) if str(m).strip()]
        body = _drop_unstated_details(body, facts)
        jargon = find_jargon(body, jd_text)
        if jargon:
            body = clean_answer(await rewrite_plain(body, jargon), "paragraph")
        body = _fix_greeting(_drop_gaps(body, missing), name)
        body = f"{body}\n\n{build_signature(facts)}"
        mailto_url, gmail_url = build_links(to_email, subject, body)

        log_event("email_application_drafted", {"to_email": to_email, "subject": subject})
        return {
            "to_email": to_email,
            "subject": subject,
            "body": body,
            "mailto_url": mailto_url,
            "gmail_url": gmail_url,
            "missing_info": missing,
            "name_missing": not name,
        }

    def rebuild_links(self, draft: dict[str, Any]) -> None:
        draft["mailto_url"], draft["gmail_url"] = build_links(draft["to_email"], draft["subject"], draft["body"])

    # --- Receipt -------------------------------------------------------------

    async def record_receipt(self, user_id: int, draft: dict[str, Any], application_id: int) -> str:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        path = RECEIPTS_DIR / f"receipt_email_{application_id}_{ts}.txt"
        path.write_text(
            "=== EMAIL APPLICATION RECEIPT ===\n"
            f"Application ID: {application_id}\n"
            f"Timestamp: {datetime.utcnow().isoformat()}\n"
            f"To: {draft['to_email']}\n"
            f"Subject: {draft['subject']}\n\n"
            f"Body:\n{draft['body']}\n\n"
            "Sent by: the user, from their own mail app (confirmed with /approve)\n",
            encoding="utf-8",
        )
        log_event("email_application_confirmed", {
            "user_id": user_id, "application_id": application_id, "to_email": draft["to_email"],
        })
        return str(path)
