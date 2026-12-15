"""
Telegram handlers.

Send flam anything that says how to apply: a link, an email address, a forwarded post,
a screenshot, or a job PDF. It works out the channel, drafts the answers, shows a
preview, and only submits after /approve.

Commands
  /start /upload /update_github /linkedin /template /fact /status /history /logs
  /approve /cancel /edit /add_mail_auth

All replies use Telegram HTML (escape with esc()). MarkdownV2 is not used because one
unescaped '.' or '-' makes Telegram reject the whole message.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import re
import shutil
from html import escape, unescape
from pathlib import Path
from typing import Optional

from telegram import Message, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from bot import job_queue, state
from bot.state import PendingApplication
from classifier.link import find_application_channel, pick_apply_email
from context.github import fetch_github_profile_data
from context.resume import extract_structured_profile_from_resume, extract_text_from_pdf
from context.store import (
    TYPE_FACTS,
    TYPE_GITHUB,
    TYPE_LINKEDIN,
    TYPE_ANSWERS,
    TYPE_RESUME,
    get_context,
    get_context_for_jd,
    get_facts,
    get_template,
    set_template,
    set_user_fact,
    upsert_context,
)
from custom_page.executor import CustomPageExecutor
from email_service.router import EmailApplicationService
from executor.form_executor import FormExecutor
from generator import llm
from generator.answer_bank import parse_bank, set_entry
from generator.answer_generator import _FACT_HINT, AnswerGenerator
from idempotency import (
    check_duplicate,
    check_rate_limit,
    create_application,
    get_or_create_user,
    mark_cancelled,
    mark_failed,
    mark_pending_approval,
    mark_submitted,
    recent_applications,
    resolve_canonical_url,
    save_application_answers,
    stable_jd_hash,
)
from intake.post import PostInfo, parse_post
from telemetry.logger import get_recent_logs, get_telemetry_summary, log_event

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("FLAM_DATA_DIR", _ROOT / "data"))  # saved resume PDFs (gitignored)
TMP_DIR = _ROOT / "temp"

_form_executor: Optional[FormExecutor] = None
_custom_page_executor: Optional[CustomPageExecutor] = None
_email_service: Optional[EmailApplicationService] = None
_generator: Optional[AnswerGenerator] = None

_MAX_MSG = 3800  # Telegram's limit is 4096; keep headroom for tags
_FILL_TIMEOUT = 120  # seconds to open, read and fill one page


def set_executor(executor: FormExecutor) -> None:
    global _form_executor
    _form_executor = executor


def set_custom_page_executor(executor: CustomPageExecutor) -> None:
    global _custom_page_executor
    _custom_page_executor = executor


def set_email_service(service: EmailApplicationService) -> None:
    global _email_service
    _email_service = service


def set_generator(generator: AnswerGenerator) -> None:
    global _generator
    _generator = generator


# ---------------------------------------------------------------------------
# Helpers: access control, formatting, sending
# ---------------------------------------------------------------------------

def esc(text: object) -> str:
    return escape(str(text), quote=False)


def _allowed(user_id: int) -> bool:
    raw = os.getenv("ALLOWED_TELEGRAM_IDS", "").strip()
    if not raw:
        return False  # closed until configured; main.py refuses to start without it
    return str(user_id) in {x.strip() for x in raw.split(",") if x.strip()}


def authorized(fn):
    """Ignore everyone who is not on ALLOWED_TELEGRAM_IDS (when it is set)."""
    @functools.wraps(fn)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if getattr(update, "edited_message", None) is not None:
            return  # editing an old "/approve" or link must not run it again
        chat = update.effective_chat
        if chat is None or chat.type != "private":
            return  # flam keeps your profile per private chat; groups would get a second, empty one
        if user is None or not _allowed(user.id):
            logger.info("Ignored a message from a user who isn't allowed")  # not to events.jsonl: strangers could grow it
            return
        await fn(update, context)
    return wrapper


def _stale(update: Update, pending) -> bool:
    """True for a command sent before this preview existed: a double-tapped /approve, or one typed
    while the next queued job was being filled. It was meant for the previous job."""
    sent = getattr(update.effective_message, "date", None)
    return sent is not None and sent < pending.shown_at.replace(microsecond=0)


_STALE_MSG = ("⚠️ You sent that before this preview appeared, so it was meant for the previous job. "
              "I ignored it. Check the preview above, then send it again.")


def _plain(html_text: str) -> str:
    return unescape(re.sub(r"<[^>]+>", "", html_text))


def _without_mailto(html_text: str) -> str:
    return re.sub(r'<a href="mailto:[^"]*">(.*?)</a>', r"\1", html_text)


async def _reply(update: Update, text: str) -> Message:
    """Send HTML; if Telegram rejects it, retry without mailto links, then as plain text."""
    last: Exception | None = None
    for attempt, mode in ((text, ParseMode.HTML), (_without_mailto(text), ParseMode.HTML), (_plain(text), None)):
        try:
            return await update.effective_message.reply_text(
                attempt, parse_mode=mode, disable_web_page_preview=True)
        except BadRequest as exc:
            last = exc
            logger.warning("Telegram rejected message (%s); retrying simpler", exc)
    assert last is not None
    raise last


async def _edit(msg: Message, text: str) -> None:
    for attempt, mode in ((text, ParseMode.HTML), (_without_mailto(text), ParseMode.HTML), (_plain(text), None)):
        try:
            await msg.edit_text(attempt, parse_mode=mode, disable_web_page_preview=True)
            return
        except BadRequest as exc:
            if "not modified" in str(exc).lower():
                return
            logger.warning("Telegram rejected edit (%s); retrying simpler", exc)


async def _send_blocks(update: Update, first: Optional[Message], blocks: list[str]) -> None:
    """Send blocks as one or more messages, never splitting inside a block."""
    chunks: list[str] = []
    cur = ""
    for b in (piece for block in blocks for piece in _split_block(block)):
        if cur and len(cur) + len(b) + 2 > _MAX_MSG:
            chunks.append(cur)
            cur = b
        else:
            cur = f"{cur}\n\n{b}" if cur else b
    if cur:
        chunks.append(cur)
    for i, chunk in enumerate(chunks):
        if i == 0 and first is not None:
            await _edit(first, chunk)
        else:
            await _reply(update, chunk)


def _split_block(block: str) -> list[str]:
    """Split an over-long block on line or word breaks, keeping a <pre> wrapper on every piece."""
    if len(block) <= _MAX_MSG:
        return [block]
    pre = block.startswith("<pre>") and block.endswith("</pre>")
    body, room = (block[5:-6], _MAX_MSG - 11) if pre else (block, _MAX_MSG)
    pieces = []
    while body:
        if len(body) <= room:
            cut = len(body)
        else:
            cut = max(body.rfind("\n", 0, room), body.rfind(" ", 0, room))
            cut = cut if cut > room // 2 else room
            amp = body.rfind("&", 0, cut)  # never split an entity like &amp;
            if amp > body.rfind(";", 0, cut):
                cut = amp
        pieces.append(f"<pre>{body[:cut]}</pre>" if pre else body[:cut])
        body = body[cut:].lstrip("\n ")
    return pieces


def _shrink_image(data: bytes, mime: str) -> tuple[bytes, str]:
    """Vision APIs reject very large images; scale anything big down to 2048px JPEG."""
    import io
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data))
        if max(img.size) <= 2048 and len(data) <= 3_500_000:
            return data, mime
        img.thumbnail((2048, 2048))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=88)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        return data, mime


def _resume_path(user_id: int) -> Path:
    return DATA_DIR / f"resume_{user_id}.pdf"


def _chat_id(update: Update) -> int:
    return update.effective_chat.id


# ---------------------------------------------------------------------------
# /start /profile (/status) /history /logs
# ---------------------------------------------------------------------------

@authorized
async def handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    log_event("command_received", {"command": "/start", "chat_id": _chat_id(update)})
    await _reply(update, (
        "👋 <b>flam applies to jobs for you.</b>\n\n"
        "<b>To apply</b>, send me any of these:\n"
        "• a form or career-page link\n"
        "• a post that says <i>mail me at …</i> (paste it, forward it, or send a screenshot)\n"
        "• a job PDF\n"
        "I write the answers in your voice, show you a preview, and submit only after you /approve.\n\n"
        "<b>Set up once</b>\n"
        "/upload - your resume (PDF or text)\n"
        "/update_github &lt;username&gt; - your projects\n"
        "/linkedin - paste your profile text\n"
        "/fact &lt;key&gt; &lt;value&gt; - things a resume doesn't say (notice period, expected CTC…)\n"
        "/answers - your own answers to common questions\n"
        "/template - how your answers should sound\n\n"
        "<b>While applying</b>\n"
        "/edit &lt;n&gt; &lt;answer&gt; - change an answer in the preview\n"
        "/approve - submit · /cancel - discard\n"
        "/jobs - work through the jobs career-ops found for you, one at a time\n"
        "/stop - stop the queue; the job on screen goes back for later\n\n"
        "/profile - see your saved resume, GitHub and LinkedIn · /history - past applications"
    ))


@authorized
async def handle_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = _chat_id(update)
    log_event("command_received", {"command": "/status", "chat_id": chat_id})
    user = await get_or_create_user(chat_id)
    ctx = await get_context(user.id)
    tmpl = await get_template(user.id)
    facts = get_facts(ctx)

    lines = ["📊 <b>What I know about you</b>\n"] + _profile_lines(ctx)
    pdf = _resume_path(user.id)
    lines.append(f"{'✅' if pdf.exists() else '⚪'} Resume PDF for file uploads")
    if facts:
        shown = ", ".join(f"{k.replace('_', ' ')}: {v[:40]}" for k, v in facts.items() if k not in ("about", "skills"))
        lines.append(f"\n🧾 <b>Facts</b>\n{esc(shown)}")
    lines.append("\n🎨 <b>Style:</b> " + (esc(tmpl[:200]) + ("…" if len(tmpl) > 200 else "") if tmpl else "default (plain and direct)"))
    await _send_blocks(update, None, ["\n".join(lines)])
    if pdf.exists():
        await _send_resume_image(update, pdf)


_KNOWN_FACTS = set(_FACT_HINT) | {"name", "email", "phone", "college", "degree", "graduation_year", "cgpa",
                                   "linkedin", "github", "portfolio", "passport", "gender_pronouns"}
_LOG_LINE = re.compile(r"^\d{4}-\d{2}-\d{2} ")           # real log lines; traceback frames don't start with a date
_PATH_RE = re.compile(r"(?:/[\w.@-]+)+/([\w.@-]+)")     # /app/temp/x.pdf -> x.pdf
_LINKEDIN_RE = re.compile(r"linkedin\.com/in/[\w%-]+", re.IGNORECASE)
_GITHUB_USER_RE = re.compile(r"github\.com/([A-Za-z0-9-]+)", re.IGNORECASE)


def _profile_lines(ctx: dict) -> list[str]:
    """One line per source, showing what is actually saved rather than just ✅."""
    resume, linkedin = ctx.get(TYPE_RESUME, ""), ctx.get(TYPE_LINKEDIN, "")
    out = []

    if resume:
        first = next((ln.strip() for ln in resume.splitlines() if ln.strip()), "")
        out.append(f"✅ <b>Resume</b> ({len(resume)} characters): {esc(first[:60])}")
    else:
        out.append("❌ <b>Resume</b> - use /upload")

    try:
        repos = json.loads(ctx.get(TYPE_GITHUB) or "[]")
    except ValueError:
        repos = []
    if repos:
        m = _GITHUB_USER_RE.search(repos[0].get("url", ""))
        who = f"github.com/{m.group(1)}" if m else "GitHub"
        names = ", ".join(r.get("name", "") for r in repos[:6]) + (f" +{len(repos) - 6} more" if len(repos) > 6 else "")
        out.append(f"✅ <b>{esc(who)}</b> ({len(repos)} repos): {esc(names)}")
    else:
        m = _GITHUB_USER_RE.search(resume)
        hint = f" (your resume mentions {esc(m.group(1))})" if m else ""
        out.append(f"❌ <b>GitHub</b> - use /update_github &lt;username&gt;{hint}")

    url = _LINKEDIN_RE.search(linkedin) or _LINKEDIN_RE.search(resume)
    url_txt = esc(url.group(0)) if url else ""
    if linkedin:
        snippet = " ".join(linkedin.split())[:80]
        out.append(f"✅ <b>LinkedIn</b>{' ' + url_txt if url_txt else ''}: {esc(snippet)}…")
    elif url_txt:
        out.append(f"⚪ <b>LinkedIn</b> {url_txt} (from your resume; paste your profile text with /linkedin for better answers)")
    else:
        out.append("⚪ <b>LinkedIn</b> (optional) - use /linkedin")
    return out


async def _send_resume_image(update: Update, pdf: Path) -> None:
    """Send page 1 of the saved resume as a picture, so you can see exactly what forms will get."""
    def render() -> tuple[bytes, int]:
        import io
        import pdfplumber
        with pdfplumber.open(str(pdf)) as doc:
            buf = io.BytesIO()
            doc.pages[0].to_image(resolution=130).save(buf, format="PNG")
            return buf.getvalue(), len(doc.pages)
    try:
        png, pages = await asyncio.to_thread(render)
        more = f" (page 1 of {pages})" if pages > 1 else ""
        await update.effective_chat.send_photo(photo=png, caption=f"📄 Your saved resume{more}")
    except Exception as exc:  # a picture is a nicety; fall back to the file itself
        logger.warning("Resume render failed: %s", exc)
        with open(pdf, "rb") as f:
            await update.effective_chat.send_document(document=f, filename="resume.pdf", caption="📄 Your saved resume")


@authorized
async def handle_history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = await get_or_create_user(_chat_id(update))
    apps = await recent_applications(user.id, 10)
    if not apps:
        await _reply(update, "No applications yet.")
        return
    icon = {"submitted": "✅", "unconfirmed": "❓", "failed": "❌", "cancelled": "🚫"}
    lines = ["🗂 <b>Recent applications</b>\n"]
    for a in apps:
        what = " at ".join(x for x in (a.role, a.company) if x) or a.form_id[:50]
        when = a.created_at.strftime("%d %b")
        lines.append(f"{icon.get(a.status, '⏳')} {esc(what)} · {esc(a.platform.replace('_', ' '))} · {when}")
    await _reply(update, "\n".join(lines))


@authorized
async def handle_logs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    summary = get_telemetry_summary()
    lines = [ln for ln in get_recent_logs(lines=200) if _LOG_LINE.match(ln) and "httpx" not in ln]
    lines = [_PATH_RE.sub(r"\1", ln.split(" | ", 1)[-1]) for ln in lines[-12:]]  # drop dates and folder paths
    tail = "\n".join(lines)[-2500:] or "nothing logged yet"
    await _reply(update, (
        f"📋 <b>Telemetry</b>\nEvents: {summary['events_count']}\n"
        f"<code>{esc(summary['breakdown'])}</code>\n\n<pre>{esc(tail)}</pre>"
    ))


# ---------------------------------------------------------------------------
# Profile: /upload /update_github /linkedin /template /fact
# ---------------------------------------------------------------------------

@authorized
async def handle_upload(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = _chat_id(update)
    if context.args:
        await _process_resume_text(update, chat_id, " ".join(context.args))
        return
    state.set_waiting(chat_id, "waiting_resume")
    await _reply(update, "📄 Send your resume as a <b>PDF</b>, or paste the text in your next message.")


async def _process_resume_text(update: Update, chat_id: int, text: str, from_pdf: bool = False) -> None:
    user = await get_or_create_user(chat_id)
    if len(text.strip()) < 200 or re.fullmatch(r"\s*https?://\S+.*", text.strip(), re.DOTALL) and "\n" not in text.strip():
        await _reply(update, "🤔 That doesn't look like a resume (it's too short, or just a link). "
                             "Send your resume as a PDF, or paste the full text. /cancel to stop.")
        return
    status = await _reply(update, "⏳ Reading your resume…")
    await upsert_context(user.id, TYPE_RESUME, text)
    facts = await extract_structured_profile_from_resume(text)
    await upsert_context(user.id, TYPE_FACTS, json.dumps(facts or {}))  # never keep the old resume's facts
    state.clear_waiting(chat_id)
    pdf_note = ""
    if not from_pdf and _resume_path(user.id).exists():  # the old PDF no longer matches this text
        _resume_path(user.id).unlink()
        pdf_note = "\n📎 I removed your old resume PDF. Send the new PDF too if forms ask for a file."

    skills = ", ".join(s.strip() for s in facts.get("skills", "").split(",")[:8] if s.strip())
    missing = [k for k in ("name", "email", "phone", "college") if not facts.get(k)]
    msg = [
        "✅ <b>Resume saved</b>",
        f"👤 {esc(facts.get('name') or 'Name not found')}",
        f"🛠 {esc(skills or 'Skills not found')}",
    ]
    if missing:
        msg.append(f"\nI couldn't find: {esc(', '.join(missing))}. Add with /fact if a form will ask.")
    msg.append("\nTip: add things a resume doesn't say, e.g. <code>/fact notice_period 30 days</code>")
    await _edit(status, "\n".join(msg) + pdf_note)


@authorized
async def handle_update_github(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = _chat_id(update)
    if not context.args:
        await _reply(update, "Usage: <code>/update_github username</code>")
        return
    raw = context.args[0].strip()
    m = _GITHUB_USER_RE.search(raw)
    username = (m.group(1) if m else raw).lstrip("@")
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})", username):
        await _reply(update, f"<code>{esc(raw)}</code> isn't a GitHub username. Try <code>/update_github NipunRaj96</code>.")
        return
    status = await _reply(update, f"⏳ Reading <code>{esc(username)}</code>'s public repositories…")
    try:
        repos = await fetch_github_profile_data(username)
    except ValueError:
        await _edit(status, f"❌ No GitHub user called <code>{esc(username)}</code>.")
        return
    except Exception as exc:
        logger.warning("GitHub fetch failed: %s", exc)
        await _edit(status, "❌ GitHub didn't answer (rate limit or network). Try again in a minute.")
        return
    if not repos:
        await _edit(status, "❌ That account has no public original repositories.")
        return

    user = await get_or_create_user(chat_id)
    await upsert_context(user.id, TYPE_GITHUB, json.dumps(repos))
    names = ", ".join(r["name"] for r in repos[:6])
    await _edit(status, f"✅ <b>GitHub synced</b>\n📦 {esc(names)}\nI'll pick the most relevant ones for each job.")


@authorized
async def handle_linkedin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = _chat_id(update)
    if context.args:
        await _process_linkedin_text(update, chat_id, " ".join(context.args))
        return
    state.set_waiting(chat_id, "waiting_linkedin")
    await _reply(update, (
        "💼 Send me your LinkedIn profile as a PDF: open your profile on LinkedIn (on a computer), "
        "tap <b>Resources</b> or <b>More</b>, then <b>Save to PDF</b>, and send that file here.\n"
        "Or paste your About and experience text in your next message."))


async def _process_linkedin_text(update: Update, chat_id: int, text: str) -> None:
    user = await get_or_create_user(chat_id)
    await upsert_context(user.id, TYPE_LINKEDIN, text)
    state.clear_waiting(chat_id)
    await _reply(update, f"✅ LinkedIn saved ({len(text)} characters).")


@authorized
async def handle_template(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = _chat_id(update)
    user = await get_or_create_user(chat_id)

    if context.args and context.args[0].lower() == "edit":
        if len(context.args) > 1:
            await set_template(user.id, " ".join(context.args[1:]))
            await _reply(update, "✅ Style updated.")
        else:
            state.set_waiting(chat_id, "waiting_template")
            await _reply(update, (
                "📝 Tell me how your answers should sound, in your next message.\n"
                "Example: <i>Short sentences. Mention that I like small teams. Never use the word 'passionate'.</i>"
            ))
        return

    current = await get_template(user.id)
    if current:
        await _reply(update, f"🎨 <b>Your style notes</b>\n<pre>{esc(current)}</pre>\nChange: <code>/template edit …</code>")
    else:
        await _reply(update, "🎨 Using the default voice: plain, direct, specific.\nTo add your own notes: <code>/template edit …</code>")

@authorized
async def handle_answers(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/answers -> your answer bank as a file; send it back edited to replace it.
    /answers <key> <text> -> change one answer (or add a new kind of question)."""
    chat_id = _chat_id(update)
    user = await get_or_create_user(chat_id)
    bank = (await get_context(user.id)).get(TYPE_ANSWERS, "")
    raw = re.sub(r"^\s*[/\\]answers(@\w+)?\b", "", update.effective_message.text or "", flags=re.I).strip()
    if raw:
        key, _, text = raw.partition(" ")
        if not text.strip():
            await _reply(update, "Send the new answer after the key, e.g. <code>/answers why_leave I want more ownership…</code>")
            return
        await upsert_context(user.id, TYPE_ANSWERS, set_entry(bank, key, text))
        await _reply(update, f"✅ Saved your answer for <code>{esc(key.lower())}</code>.")
        return

    state.set_waiting(chat_id, "waiting_answers")
    if bank:
        import io
        keys = ", ".join(e.key for e in parse_bank(bank))
        await update.effective_chat.send_document(
            document=io.BytesIO(bank.encode("utf-8")), filename="answer_bank.md",
            caption=f"📚 Your answer bank: {keys[:900]}")
        await _reply(update, "Edit the file and send it back to replace it. "
                             "To change one answer: <code>/answers why_leave …</code>")
    else:
        await _reply(update, (
            "📚 <b>Answer bank</b>: your own answers to common questions (why leave, agentic work, "
            "hardest problem…). I build form answers from them, in your words.\n\n"
            "Send the .md file now. Each answer starts with <code>## key</code>, then a line "
            "<code>ask: phrases, from, the question</code>, then your answer."))


async def _save_answers(update: Update, chat_id: int, text: str) -> None:
    entries = parse_bank(text)
    if not entries:
        await _reply(update, "🤔 I found no answers in that. Each one starts with a line like "
                             "<code>## why_leave</code>, then <code>ask: …</code>, then the answer.")
        return
    user = await get_or_create_user(chat_id)
    await upsert_context(user.id, TYPE_ANSWERS, text)
    state.clear_waiting(chat_id)
    todo = len(re.findall(r"(?m)^##\s", text)) - len(entries)
    await _reply(update, f"✅ Saved {len(entries)} answers: {esc(', '.join(e.key for e in entries))}"
                         + (f"\n{todo} still marked TODO or empty; I skip those." if todo > 0 else ""))


@authorized
async def handle_fact(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/fact -> list.  /fact key value -> set.  /fact key - -> remove."""
    chat_id = _chat_id(update)
    user = await get_or_create_user(chat_id)

    if not context.args:
        facts = get_facts(await get_context(user.id))
        shown = "\n".join(f"<code>{esc(k)}</code>: {esc(v[:80])}" for k, v in facts.items() if k not in ("about", "skills"))
        await _reply(update, (
            "🧾 <b>Your facts</b> (used for plain questions)\n" + (shown or "none yet") +
            "\n\nSet: <code>/fact notice_period 30 days</code>\n"
            "Several at once: <code>/fact notice_period 30 days, expected_ctc 15 LPA, location Noida, India</code>\n"
            "Remove: <code>/fact notice_period -</code>\n"
            "Useful keys: notice_period, current_ctc, expected_ctc, years_experience, location, relocate, work_authorization"
        ))
        return

    raw = re.sub(r"^\s*[/\\]fact(@\w+)?\b", "", update.effective_message.text or "", flags=re.I).strip()
    existing = get_facts(await get_context(user.id))
    out = []
    for key, value in _parse_facts(raw or " ".join(context.args)):
        if key in ("about", "skills"):
            out.append("ℹ️ Skills and the About summary come from your resume. Send a new resume with /upload to change them.")
        elif not value:
            out.append(f"⚠️ <code>{esc(key)}</code> needs a value, e.g. <code>/fact notice_period 30 days</code>")
        elif value == "-":
            if key in existing:
                await set_user_fact(user.id, key, "")
                out.append(f"🗑 Removed <code>{esc(key)}</code>.")
            else:
                out.append(f"There's no fact called <code>{esc(key)}</code>. Send /fact to see yours.")
        else:
            await set_user_fact(user.id, key, value)
            out.append(f"✅ <code>{esc(key)}</code> = {esc(value[:300])}" + ("…" if len(value) > 300 else ""))
    await _send_blocks(update, None, ["\n".join(out)])


def _fact_key(words: list[str]) -> tuple[str, int]:
    """Key at the start of a segment: a known multi-word key ("notice period") or the first word."""
    low = [w.lower().rstrip(":=") for w in words]  # "notice_period:" is the key notice_period
    for n in (3, 2, 1):
        if len(low) >= n and "_".join(low[:n]).replace("-", "_") in _KNOWN_FACTS:
            return "_".join(low[:n]).replace("-", "_"), n
    return re.sub(r"[\s-]+", "_", low[0]) if low else "", 1


def _parse_facts(text: str) -> list[tuple[str, str]]:
    """"notice_period 30 days, expected ctc 15 LPA, location Noida, India" -> three facts.
    A comma starts a new fact only when a known key follows it, so "Noida, India" stays one value.
    "key - value", "key = value", "key: value" and a second "/fact" in the same message all work."""
    pairs: list[list[str]] = []
    for seg in re.split(r"[,;\n]|\s/fact(?:@\w+)?\b", text, flags=re.I):
        words = seg.split()
        if not words:
            continue
        key, n = _fact_key(words)
        if pairs and _fact_key(words)[0] not in _KNOWN_FACTS:
            pairs[-1][1] = f"{pairs[-1][1]}, {seg.strip()}" if pairs[-1][1] else seg.strip()
            continue
        pairs.append([key, " ".join(words[n:])])
    # "- 0" means 0; a lone "-" still means "remove"
    return [(k, re.sub(r"^[-=:–—]+\s+(?=\S)", "", v.strip())) for k, v in pairs]


@authorized
async def handle_add_mail_auth(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    svc = _email_service or EmailApplicationService()
    if not svc.oauth_configured():
        await _reply(update, (
            "📧 Automatic Gmail sending isn't set up yet.\n"
            "Email applications still work: I write the email, you tap <b>Open in Gmail</b>, "
            "attach your resume and send."
        ))
        return
    user = await get_or_create_user(_chat_id(update))
    url = escape(svc.get_oauth_auth_url(user.id), quote=True)
    await _reply(update, f'📧 <a href="{url}">Authorize Gmail</a>')


# ---------------------------------------------------------------------------
# Intake: text, screenshots, documents
# ---------------------------------------------------------------------------

_COMMANDS: dict = {}  # filled at the bottom; used for backslash-style commands


@authorized
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (update.effective_message.text or "").strip()
    chat_id = _chat_id(update)
    if not text:
        return

    if text.startswith("\\") and len(text) > 1:
        parts = text[1:].split()
        if parts and parts[0].lower() in _COMMANDS:
            context.args = parts[1:]
            await _COMMANDS[parts[0].lower()](update, context)
            return

    waiting = state.get_waiting(chat_id)
    if waiting == "waiting_resume":
        await _process_resume_text(update, chat_id, text)
        return
    if waiting == "waiting_linkedin":
        await _process_linkedin_text(update, chat_id, text)
        return
    if waiting == "waiting_answers":
        await _save_answers(update, chat_id, text)
        return
    if waiting == "waiting_template":
        user = await get_or_create_user(chat_id)
        await set_template(user.id, text)
        state.clear_waiting(chat_id)
        await _reply(update, "✅ Style updated.")
        return

    await _handle_post(update, text)


@authorized
async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    await _handle_image(update, await msg.photo[-1].get_file(), "image/jpeg", msg.caption or "")


async def _handle_image(update: Update, tg_file, mime: str, caption: str) -> None:
    if state.has_pending(_chat_id(update)):
        await _reply(update, "⚠️ You have an application waiting. /approve or /cancel it first.")
        return
    if not llm.has_llm():
        await _reply(update, "❌ I need GROQ_API_KEY to read screenshots.")
        return
    status = await _reply(update, "👀 Reading the screenshot…")
    try:
        data, mime = _shrink_image(bytes(await tg_file.download_as_bytearray()), mime)
        text = await llm.read_image_text(data, mime)
    except Exception as exc:
        logger.warning("Screenshot read failed: %s", exc)
        await _edit(status, "❌ I couldn't read that image. Try a sharper screenshot, or paste the text.")
        return
    if len(text.strip()) < 40 or re.search(r"\bno (readable |visible )?text\b|doesn'?t contain (any )?text", text, re.I):
        await _edit(status, "🤔 That doesn't look like a job post: I couldn't find any job text in the picture. "
                            "Send a screenshot of the post, or paste the text.")
        return
    log_event("screenshot_read", {"chars": len(text)})
    await _handle_post(update, f"{caption}\n\n{text}".strip(), status)


@authorized
async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    doc = msg.document
    chat_id = _chat_id(update)
    if not doc:
        return
    name = (doc.file_name or "").lower()
    mime = doc.mime_type or ""
    log_event("document_received", {"chat_id": chat_id, "mime_type": mime})

    if mime.startswith("image/"):
        await _handle_image(update, await doc.get_file(), mime, msg.caption or "")
        return
    is_text = name.endswith((".md", ".txt")) or mime.startswith("text/")
    if is_text and (state.get_waiting(chat_id) == "waiting_answers" or "answers" in (msg.caption or "").lower()):
        if (getattr(doc, "file_size", 0) or 0) > 200_000:
            await _reply(update, "⚠️ That file is too big for an answer bank (200 KB max).")
            return
        text = bytes(await (await doc.get_file()).download_as_bytearray()).decode("utf-8", "replace")
        await _save_answers(update, chat_id, text)
        return
    if is_text:
        await _reply(update, "📚 To replace your answer bank, send /answers first, then the file.")
        return
    if (getattr(doc, "file_size", 0) or 0) > 10_000_000:
        await _reply(update, "⚠️ That PDF is over 10 MB. Send a smaller file, or paste the text.")
        return
    if not (name.endswith(".pdf") or mime == "application/pdf"):
        await _reply(update, "⚠️ I can read PDFs and images. Send a PDF resume, a job PDF, or a screenshot.")
        return

    user = await get_or_create_user(chat_id)
    DATA_DIR.mkdir(exist_ok=True)
    TMP_DIR.mkdir(exist_ok=True)
    tmp = TMP_DIR / f"incoming_{chat_id}.pdf"
    await (await doc.get_file()).download_to_drive(str(tmp))
    try:
        text = await asyncio.to_thread(extract_text_from_pdf, str(tmp))  # big PDFs would freeze the bot
    except Exception as exc:
        logger.warning("PDF read failed: %s", exc)
        text = ""

    caption = (msg.caption or "").lower()
    if (state.get_waiting(chat_id) == "waiting_linkedin" or "linkedin" in caption) and len(text.strip()) >= 50:
        tmp.unlink(missing_ok=True)
        await _process_linkedin_text(update, chat_id, text)  # LinkedIn's "Save to PDF" of your profile
        return
    ctx_now = await get_context(user.id)
    has_resume = TYPE_RESUME in ctx_now
    mine = [v.lower() for k, v in get_facts(ctx_now).items() if k in ("email", "name") and len(v) > 4]
    looks_like_mine = not caption and any(v in text.lower() for v in mine)  # a new version of your own resume
    # a short caption like "my resume" means yours; a forwarded job PDF captioned "send your resume to hr@…" doesn't
    short_resume_caption = len(caption.split()) <= 3 and re.search(r"\b(resume|cv)\b", caption)
    is_resume = (state.get_waiting(chat_id) == "waiting_resume" or short_resume_caption or not has_resume)
    if looks_like_mine and not is_resume:  # your name or email is in it, but it may be a stranger's file
        tmp.unlink(missing_ok=True)
        await _reply(update, "📄 This PDF mentions you. If it's a new version of your resume, send /upload, "
                             "then the file again. If it's a job post, paste the text instead.")
        return

    if len(text.strip()) < 50:
        tmp.unlink(missing_ok=True)
        await _reply(update, "⚠️ I couldn't read any text from that PDF. It may be a scan or a damaged file. "
                             "Send another PDF, or paste the text instead.")
        return

    if is_resume:
        if len(text.strip()) < 200:
            tmp.unlink(missing_ok=True)
            await _reply(update, "🤔 That PDF has very little text for a resume. Is it the right file?")
            return
        shutil.move(str(tmp), str(_resume_path(user.id)))  # not rename: on the Space, /data is a different disk
        await _process_resume_text(update, chat_id, text, from_pdf=True)
    else:
        tmp.unlink(missing_ok=True)
        await _handle_post(update, f"{msg.caption or ''}\n\n{text}".strip())


# ---------------------------------------------------------------------------
# The main flow: post -> channel -> draft -> preview
# ---------------------------------------------------------------------------

async def _handle_post(update: Update, text: str, status: Optional[Message] = None) -> str:
    """Returns why it stopped: started, busy, no_channel, no_profile, duplicate, limited."""
    chat_id = _chat_id(update)
    if state.has_pending(chat_id):
        await _reply(update, "⚠️ You already have an application waiting.\n/approve or /cancel it before sending another.")
        return "busy"

    async def say(t: str) -> None:
        nonlocal status
        if status is None:
            status = await _reply(update, t)
        else:
            await _edit(status, t)

    await say("🔍 Reading the post…")
    user = await get_or_create_user(chat_id)
    post = await parse_post(text)

    channel, target = find_application_channel(text)
    if not channel and post.emails:
        channel, target = "email_application", pick_apply_email(text, post.emails)
    if not channel or not target:
        seen = f" (<b>{esc(post.headline())}</b>)" if post.role or post.company else ""
        await say(f"ℹ️ I read the post{seen} but found no email address or apply link in it.\n"
                  "Send the link or email too and I'll take it from there.")
        return "no_channel"
    log_event("application_channel_detected", {"channel": channel, "chat_id": chat_id})

    ctx = await get_context_for_jd(user.id, jd_text=text)
    if not (ctx.get(TYPE_RESUME) or ctx.get(TYPE_LINKEDIN) or ctx.get(TYPE_GITHUB)):
        await say("📄 I need your resume first. Send it with /upload, then send this post again.")
        return "no_profile"

    is_email = channel == "email_application"
    form_id = target.lower() if is_email else await resolve_canonical_url(target)
    jd_hash = stable_jd_hash(post.company, post.role, text)

    dup = await check_duplicate(user.id, jd_hash, form_id, by_form_only=not is_email)
    if dup:
        log_event("duplicate_blocked", {"user_id": user.id})
        when = (dup.submitted_at or dup.created_at).strftime("%d %b")
        await say(f"⚠️ <b>Already applied</b> on {when} ({esc(dup.status)}).\n<code>{esc(form_id)}</code>")
        return "duplicate"

    limited, count, limit = await check_rate_limit(user.id)
    if limited:
        await say(f"⛔ Daily limit reached ({count}/{limit}). It resets at 5:30 AM IST (midnight UTC).")
        return "limited"

    app = await create_application(user.id, jd_hash, form_id, channel, post.role, post.company)
    if app is None:
        await say("⚠️ That application was already submitted.")
        return "duplicate"

    tmpl = await get_template(user.id)
    if is_email:
        await _run_email(update, say, status, user.id, app.id, target, text, ctx, tmpl, post, jd_hash, form_id)
    else:
        await _run_form(update, say, status, user.id, app.id, channel, form_id, text, ctx, tmpl, post, jd_hash)
    return "started"


async def _run_email(update, say, status, user_id, app_id, to_email, text, ctx, tmpl, post: PostInfo, jd_hash, form_id):
    await say(f"✍️ Writing your email to <code>{esc(to_email)}</code>…")
    svc = _email_service or EmailApplicationService()
    try:
        draft = await svc.draft_application(to_email, text, ctx, tmpl, post)
    except Exception as exc:
        logger.error("Email draft failed: %s", exc, exc_info=True)
        await mark_failed(app_id, str(exc))
        why = ("the AI key isn't set up" if "GROQ_API_KEY" in str(exc)
               else str(exc) if isinstance(exc, llm.DailyLimitError) else "the AI call failed")
        await say(f"❌ Couldn't write the email ({why}). Send the post again to retry.")
        return

    await mark_pending_approval(app_id)
    state.store(_chat_id(update), PendingApplication(
        application_id=app_id, form_url=to_email, platform="email_application", filled_fields=[],
        jd_hash=jd_hash, form_id=form_id, email_draft=draft, post=post,
    ))
    await _send_blocks(update, status, _email_blocks(draft, post))


def _email_blocks(draft: dict, post: PostInfo) -> list[str]:
    head = (
        f"📧 <b>Email draft</b> - {esc(post.headline())}\n"
        f"<b>To:</b> <code>{esc(draft['to_email'])}</code>\n"
        f"<b>Subject:</b> {esc(draft['subject'])}"
    )
    blocks = [head, f"<pre>{esc(draft['body'])}</pre>"]
    warn = []
    if draft.get("name_missing"):
        warn.append("I don't know your name. Send your resume with /upload.")
    for m in draft.get("missing_info", []):
        warn.append(f"The post asks for <b>{esc(m)}</b> and I don't have it. Add it with /fact or /edit body.")
    warn.append("Attach your resume before sending.")
    blocks.append("⚠️ " + "\n⚠️ ".join(warn))
    gmail = escape(draft["gmail_url"], quote=True)
    mailto = escape(draft["mailto_url"], quote=True)
    no_body = "&body=" not in draft["gmail_url"]
    blocks.append(
        f'<a href="{gmail}">📨 Open in Gmail</a>  ·  <a href="{mailto}">Open in mail app</a>\n'
        + ("(The email is long, so the link fills in the address and subject only. Tap the text above to copy the body.)\n" if no_body else "")
        + "\n"
        "Send it, then /approve to log it as applied.\n"
        "/edit subject … · /edit body … · /cancel"
    )
    return blocks


async def _run_form(update, say, status, user_id, app_id, channel, form_id, text, ctx, tmpl, post: PostInfo, jd_hash):
    is_custom = channel == "custom_career_page"
    await say(("🌐 Opening the career page" if is_custom else f"🔍 Opening the {esc(channel.replace('_', ' ').title())}")
              + " and drafting your answers… (this can take up to a minute)")
    generator = _generator or AnswerGenerator()
    try:
        if is_custom:
            ex = _custom_page_executor or CustomPageExecutor()
            if not ex._browser:
                await ex.start()
            resume = _resume_path(user_id)
            page, fields, notes = await asyncio.wait_for(
                ex.fill(form_id, generator, text, ctx, tmpl, post, str(resume) if resume.exists() else None),
                timeout=_FILL_TIMEOUT)
        else:
            ex = _form_executor or FormExecutor()
            if not ex._browser:
                await ex.start()
            page, fields, notes = await asyncio.wait_for(
                ex.fill(channel, form_id, generator, text, ctx, tmpl, post), timeout=_FILL_TIMEOUT)
    except asyncio.TimeoutError:
        await mark_failed(app_id, "timed out")
        await say("❌ <b>That page took too long</b> (over 2 minutes), so I gave up on it. "
                  "It may be broken or blocking bots; try applying on the site yourself.")
        return
    except Exception as exc:
        logger.error("Form fill failed (%s): %s", channel, exc, exc_info=True)
        await mark_failed(app_id, str(exc))
        await say(f"❌ <b>Couldn't prepare that application</b>\n{esc(exc)}\n\nSend it again to retry.")
        return

    await mark_pending_approval(app_id)
    state.store(_chat_id(update), PendingApplication(
        application_id=app_id, form_url=form_id, platform=channel, filled_fields=fields,
        page=page, jd_hash=jd_hash, form_id=form_id, post=post, notes=notes,
    ))
    name = "Career page" if is_custom else channel.replace("_", " ").title()
    from urllib.parse import urlparse
    real = urlparse(page.url).hostname or ""
    if real and real != (urlparse(form_id).hostname or ""):  # a redirect or the page's Apply link moved us
        notes = [f"The form is on {real}, not the site in the link. /approve submits it there."] + list(notes)
    await _send_blocks(update, status, _preview_blocks(post, name, form_id, fields, notes))


def _preview_blocks(post: PostInfo, platform: str, target: str, fields: list[dict], notes: list[str]) -> list[str]:
    answered = sum(1 for f in fields if f["value"] is not None)
    needs = len(fields) - answered
    blocks = [
        f"📋 <b>Preview</b> - {esc(post.headline())}\n"
        f"<b>Where:</b> {esc(platform)}\n<code>{esc(target)}</code>\n"
        f"✅ {answered} answered" + (f"  ·  ⚠️ {needs} need you" if needs else "")
    ]
    for n, f in enumerate(fields, 1):
        value = "<i>(empty)</i>" if f["value"] is None else esc(f["value"])
        lines = [f"<b>{n}. {esc(f['question'])}</b>", value]
        if f.get("note"):
            lines.append(f"⚠️ <i>{esc(f['note'])}</i>")
        elif f.get("flagged"):
            lines.append("⚠️ <i>Please check this one.</i>")
        elif f.get("source") == "llm" and f.get("context_keys_used"):
            used = ", ".join(k.split(":", 1)[-1] for k in f["context_keys_used"])
            lines.append(f"<i>↳ from {esc(used)}</i>")
        blocks.append("\n".join(lines))
    if notes:
        blocks.append("\n".join(f"ℹ️ {esc(n)}" for n in notes))
    blocks.append("/approve to submit  ·  /edit &lt;n&gt; &lt;new answer&gt; to change one  ·  /cancel to discard")
    return blocks


# ---------------------------------------------------------------------------
# /edit /approve /cancel
# ---------------------------------------------------------------------------

_EDIT_RE = re.compile(r"^[/\\]edit(?:@\w+)?\s+(\S+)\s+(.+)$", re.IGNORECASE | re.DOTALL)


@authorized
async def handle_edit(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = _chat_id(update)
    pending = state.get(chat_id)
    if not pending:
        await _reply(update, "Nothing to edit. Send me a post first.")
        return
    if _stale(update, pending):
        await _reply(update, _STALE_MSG)
        return

    m = _EDIT_RE.match((update.effective_message.text or "").strip())
    if not m:
        usage = ("<code>/edit subject …</code> or <code>/edit body …</code>" if pending.email_draft
                 else "<code>/edit 3 your new answer</code> (the number is from the preview)")
        await _reply(update, f"Usage: {usage}")
        return
    target, value = m.group(1).lower(), m.group(2).strip()

    if pending.email_draft:
        if target not in ("subject", "body"):
            await _reply(update, "Use <code>/edit subject …</code> or <code>/edit body …</code>.")
            return
        draft = pending.email_draft
        draft[target] = value
        (_email_service or EmailApplicationService()).rebuild_links(draft)
        await _send_blocks(update, None, _email_blocks(draft, pending.post or PostInfo()))
        return

    if not target.isdigit() or not 1 <= int(target) <= len(pending.filled_fields):
        await _reply(update, f"Pick a number from 1 to {len(pending.filled_fields)}.")
        return
    f = pending.filled_fields[int(target) - 1]
    if f.get("maxlength") and len(value) > f["maxlength"]:
        await _reply(update, f"⚠️ That's {len(value)} characters; this field takes at most {f['maxlength']}. "
                             "Shorten it and send /edit again.")
        return
    if pending.platform == "yc_note":  # no live page, just the text you paste
        f["value"] = value
        await _send_blocks(update, None, _yc_blocks(pending.post, pending.form_url, value))
        return
    try:
        ex = (_custom_page_executor or CustomPageExecutor()) if pending.platform == "custom_career_page" \
            else (_form_executor or FormExecutor())
        await ex.refill(pending.page, f, value)
    except Exception as exc:
        await _reply(update, f"⚠️ I couldn't change that one in the live form: {esc(exc)}")
        return
    f.update(value=value, skipped=False, flagged=False, note="", source="user", edited=True)
    pending.warned = False
    shown = value if len(value) <= 500 else value[:500] + f"… ({len(value)} characters)"
    await _reply(update, f"✏️ <b>{esc(target)}.</b> updated to:\n{esc(shown)}")


@authorized
async def handle_approve(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = _chat_id(update)
    pending = state.get(chat_id)
    if not pending:
        await _reply(update, "No pending application to approve. If I restarted since the preview, "
                             "send the post again.")
        return
    if _stale(update, pending):
        await _reply(update, _STALE_MSG)
        return
    if pending.page and pending.page.is_closed():
        state.remove(chat_id)
        await mark_failed(pending.application_id, "page closed")
        await _reply(update, "⚠️ The form page closed before you approved (I may have restarted). "
                             "Send the post again and I'll redo it.")
        return

    empty = [i for i, f in enumerate(pending.filled_fields, 1)
             if f["value"] is None and f["field_type"] != "unsupported"]
    if empty and not pending.warned:
        pending.warned = True
        nums = ", ".join(map(str, empty[:15]))
        await _reply(update, (
            f"⚠️ {len(empty)} answer(s) are still empty (#{nums}).\n"
            "Fill them with <code>/edit &lt;n&gt; &lt;answer&gt;</code>, or send /approve again to submit anyway."
        ))
        return

    state.remove(chat_id)
    log_event("command_received", {"command": "/approve", "chat_id": chat_id})
    status = await _reply(update, "⏳ Submitting…")
    app_id = pending.application_id

    try:
        if pending.platform == "email_application":
            svc = _email_service or EmailApplicationService()
            receipt = await svc.record_receipt(chat_id, pending.email_draft, app_id)
            await mark_submitted(app_id, receipt, confirmed=True)
            await _edit(status, f"✅ Logged as applied: <code>{esc(pending.email_draft['to_email'])}</code>")
            await _after_done(update, pending, "sent", "email")
            return

        if pending.platform == "yc_note":
            await mark_submitted(app_id, "", confirmed=True)
            await _edit(status, "✅ Logged as applied on Work at a Startup.")
            await _after_done(update, pending, "sent", "YC note")
            return

        if pending.platform == "custom_career_page":
            receipt, confirmed = await (_custom_page_executor or CustomPageExecutor()).submit(
                pending.page, app_id, pending.filled_fields)
        else:
            receipt, confirmed = await (_form_executor or FormExecutor()).submit(pending.page, pending.platform, app_id)

        await mark_submitted(app_id, receipt, confirmed)
        if pending.filled_fields:
            await save_application_answers(app_id, pending.filled_fields)

        caption = (
            f"✅ <b>Submitted.</b>\n<code>{esc(pending.form_url)}</code>" if confirmed else
            "⚠️ <b>I clicked submit but couldn't confirm it went through.</b>\n"
            "Check this screenshot. I've kept it as applied so you don't apply twice."
        )
        with open(receipt, "rb") as photo:
            await update.effective_chat.send_photo(photo=photo, caption=caption, parse_mode=ParseMode.HTML)
        await status.delete()

    except Exception as exc:
        logger.error("Submit failed: %s", exc, exc_info=True)
        if pending.page:
            try:
                await pending.page.close()
            except Exception:
                pass
        await mark_failed(app_id, str(exc))
        await _edit(status, f"❌ <b>Submission failed</b>\n{esc(exc)}\n\nSend the post again to retry.")
        await _after_done(update, pending, "failed")
        return

    await _after_done(update, pending, "sent", "form" if confirmed else "form, submit not confirmed")


@authorized
async def handle_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = _chat_id(update)
    current = state.get(chat_id)
    if current and _stale(update, current):
        await _reply(update, _STALE_MSG)
        return
    waiting = state.clear_waiting(chat_id)
    pending = state.remove(chat_id)
    if not pending:
        await _reply(update, "Okay, cancelled." if waiting else "Nothing to cancel.")
        return
    if pending.page:
        try:
            await pending.page.close()
        except Exception:
            pass
    await mark_cancelled(pending.application_id)
    await _reply(update, "🚫 Discarded. Send the post again any time to retry.")
    await _after_done(update, pending, "skipped")


_IDLE_MINUTES = int(os.getenv("FLAM_IDLE_MINUTES", "30"))


async def close_idle_pages(bot, now=None) -> int:
    """Close forms left open longer than FLAM_IDLE_MINUTES (default 30). An open page keeps running
    a stranger's scripts; nothing of yours is in it before /approve, but there's no reason to keep it.
    Queued jobs stay queued, like /stop. Returns how many were closed."""
    from datetime import datetime, timedelta, timezone
    now = now or datetime.now(timezone.utc)
    closed = 0
    for chat_id, pending in list(state._pending.items()):
        if not pending.page or now - pending.shown_at < timedelta(minutes=_IDLE_MINUTES):
            continue
        state.remove(chat_id)
        try:
            await pending.page.close()
        except Exception:
            pass
        await mark_cancelled(pending.application_id)
        closed += 1
        head = pending.post.headline() if pending.post else pending.form_url
        try:
            await bot.send_message(chat_id, f"⏱ Closed the form for {esc(head)} after {_IDLE_MINUTES} minutes "
                                            "without /approve. Nothing was sent. Send /jobs or the link again to retry.",
                                   parse_mode=ParseMode.HTML)
        except Exception as exc:
            logger.warning("Idle-close notice failed: %s", exc)
    return closed


@authorized
async def handle_stop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Stop working through the queue. Unlike /cancel, the job on screen is not skipped: its row
    stays queued, so /jobs picks up from it. A job you sent yourself is left for /approve or /cancel."""
    chat_id = _chat_id(update)
    pending = state.get(chat_id)
    left = len(job_queue.queued())
    waiting = f" {left} job(s) waiting; send /jobs when you want them." if left else ""
    if pending and not pending.queue_url:
        await _reply(update, "The application on screen is one you sent me, not from the queue, so I left it. "
                             "Use /approve or /cancel for it." + waiting)
        return
    if not pending:
        await _reply(update, "The queue isn't running." + waiting)
        return
    state.remove(chat_id)
    if pending.page:
        try:
            await pending.page.close()
        except Exception:
            pass
    await mark_cancelled(pending.application_id)  # cancelled, not applied, so it can be opened again later
    await _reply(update, "⏹ <b>Stopped.</b> The job on screen went back to the queue, so nothing was skipped."
                 + (f" {left} job(s) waiting; send /jobs to pick up where you left off." if left else ""))


@authorized
async def handle_unknown(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cmd = (update.effective_message.text or "").split()[0]
    await _reply(update, f"I don't know <code>{esc(cmd[:40])}</code>. Send /help to see what I can do.")


# ---------------------------------------------------------------------------
# /jobs: the career-ops queue
# ---------------------------------------------------------------------------

@authorized
async def handle_jobs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if state.has_pending(_chat_id(update)):
        await _reply(update, "⚠️ Finish the application on screen first: /approve or /cancel.")
        return
    rows = job_queue.load()
    later = sum(1 for r in rows if r["status"] == "next-week")
    await _reply(update, f"📥 <b>{len(job_queue.queued())} job(s) in your queue</b>"
                 + (f" · {later} YC role(s) held for next week" if later else ""))
    await _start_next(update)


async def _start_next(update: Update) -> None:
    """Open the next queued job. Jobs that can't be prepared are skipped, with flam's reason shown."""
    chat_id = _chat_id(update)
    for item in job_queue.queued():
        if state.has_pending(chat_id):
            return
        head = " at ".join(x for x in (item["role"], item["company"]) if x) or item["url"]
        await _reply(update, f"➡️ Next: <b>{esc(head)}</b> ({len(job_queue.queued())} left · /stop to stop)")
        if item["kind"] == "yc":
            await _start_yc(update, item)
            why = "started"
        else:
            why = await _handle_post(update, job_queue.as_post_text(item))
        pending = state.get(chat_id)
        if pending:
            pending.queue_url = item["url"]
            return
        if why in ("no_profile", "limited", "busy"):
            await _reply(update, "⏸ Queue paused. The rest stay queued; send /jobs when you're ready.")
            return
        job_queue.set_status(item["url"], "skipped" if why == "duplicate" else "failed")
        if why != "duplicate":
            await _reply(update, f"↪️ Taken off the queue. To apply by hand: {esc(item['url'])}")
    await _reply(update, "🎉 Queue is empty. Tonight's search will add more.")


async def _start_yc(update: Update, item: dict) -> None:
    """YC roles go through Work at a Startup, which needs your login, so flam shows the
    founder note (written by the nightly search) for you to paste, then logs it on /approve."""
    chat_id = _chat_id(update)
    user = await get_or_create_user(chat_id)
    post = PostInfo(role=item["role"], company=item["company"])
    jd_hash = stable_jd_hash(post.company, post.role, item["url"])
    if await check_duplicate(user.id, jd_hash, item["url"], by_form_only=True):
        await _reply(update, "⚠️ Already applied to this one. Skipping.")
        return
    app = await create_application(user.id, jd_hash, item["url"], "yc_note", post.role, post.company)
    if app is None:
        return
    await mark_pending_approval(app.id)
    note = item["note"]
    state.store(chat_id, PendingApplication(
        application_id=app.id, form_url=item["url"], platform="yc_note", jd_hash=jd_hash,
        form_id=item["url"], post=post, queue_url=item["url"],
        filled_fields=[{"question": "Note to the founder", "value": note, "field_type": "text"}],
    ))
    await _send_blocks(update, None, _yc_blocks(post, item["url"], note))


def _yc_blocks(post: PostInfo, url: str, note: str) -> list[str]:
    return [
        f"🟠 <b>YC application</b> - {esc(post.headline())}\n<code>{esc(url)}</code>",
        f"<pre>{esc(note)}</pre>",
        "Open the link, click Apply, paste the note and send it.\n"
        "Then /approve to log it · /edit 1 &lt;new note&gt; to change it · /cancel to skip",
    ]


async def _after_done(update: Update, pending: PendingApplication, outcome: str, how: str = "") -> None:
    """Log sent applications to career-ops, update the queue row, and open the next job."""
    post = pending.post or PostInfo()
    if outcome == "sent":
        await job_queue.log_to_tracker(post.company, post.role, pending.queue_url or pending.form_url, how)
    if pending.queue_url:
        job_queue.set_status(pending.queue_url, outcome)
        await _start_next(update)


_COMMANDS.update({
    "start": handle_start, "upload": handle_upload, "update_github": handle_update_github,
    "github": handle_update_github, "linkedin": handle_linkedin, "template": handle_template,
    "fact": handle_fact, "answers": handle_answers, "add_mail_auth": handle_add_mail_auth, "status": handle_status,
    "history": handle_history, "profile": handle_status, "help": handle_start, "logs": handle_logs, "approve": handle_approve,
    "cancel": handle_cancel, "edit": handle_edit, "jobs": handle_jobs, "stop": handle_stop,
})
