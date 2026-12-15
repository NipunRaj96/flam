"""
Link & channel classifier — finds how to apply from pasted (or screenshot-read) text.

Channels, in priority order:
1. Known form platform URL (loaded from /form_knowledge_base/*.json)
2. An email address (any email in the post: the user sent it to apply)
3. Any other apply-looking URL -> custom career page
"""
from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlparse

from executor.knowledge_base import discover_platform_patterns, get_supported_platforms

_URL_RE = re.compile(r"https?://[^\s<>\"{}|\\^`\[\]]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}(?![A-Za-z0-9-])")
# Things that look like emails but are file names or versions: logo@2x.png, python@3.11
_SENTENCE_JOIN = re.compile(r"(\.(?:com|in|io|co|org|net|ai|dev|app|tech|so))\.[A-Z][a-z]+$")
_NOT_EMAIL_TLD = re.compile(r"\.(png|jpe?g|gif|svg|webp|pdf|docx?|zip|js|css|html?|txt)$", re.IGNORECASE)
_MAILTO_RE = re.compile(r"mailto:([A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)", re.IGNORECASE)

# "name [at] company [dot] com", "name (at) company.com"
_AT_RE = re.compile(r"\s*[\[\(\{<]\s*at\s*[\]\)\}>]\s*", re.IGNORECASE)
_DOT_RE = re.compile(r"\s*[\[\(\{<]\s*dot\s*[\]\)\}>]\s*", re.IGNORECASE)
# OCR / formatting often puts spaces around the @:  "name @ company.com"
_SPACED_AT_RE = re.compile(r"([A-Za-z0-9._%+-]+)\s+@\s+([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")

_HINT_WORDS = ("mail", "email", "e-mail", "send", "apply", "share", "drop", "reach", "forward",
               "resume", "cv", "contact", "write to", "ping", "dm")
_HIRING_LOCALS = ("career", "job", "hr", "talent", "recruit", "hiring", "apply", "people")
_NOISE_LOCALS = ("noreply", "no-reply", "donotreply", "do-not-reply", "unsubscribe")

# Never an apply target: social/login-walled pages.
_SKIP_DOMAINS = (
    "linkedin.com", "twitter.com", "x.com", "facebook.com", "instagram.com", "t.me",
    "wa.me", "youtube.com", "youtu.be", "github.com", "medium.com", "discord.gg",
)


def deobfuscate(text: str) -> str:
    text = _AT_RE.sub("@", text)
    text = _DOT_RE.sub(".", text)
    return _SPACED_AT_RE.sub(r"\1@\2", text)


def extract_urls(text: str) -> list[str]:
    return [u.rstrip(".,;:!?)'\"]") for u in _URL_RE.findall(text)]


def extract_emails(text: str) -> list[str]:
    text = deobfuscate(text)
    mailtos = _MAILTO_RE.findall(text)
    text = _URL_RE.sub(" ", text)  # an address inside a link (?ref=bob@gmail.com) is not where to apply
    seen: list[str] = []
    for e in mailtos + _EMAIL_RE.findall(text):
        e = _SENTENCE_JOIN.sub(r"\1", e.strip("."))  # "hr@acme.com.Thanks" (missing space) -> hr@acme.com
        e = e.lower()
        if e not in seen and not _NOT_EMAIL_TLD.search(e):
            seen.append(e)
    return seen


def pick_apply_email(text: str, emails: list[str]) -> Optional[str]:
    """Choose the address the post tells you to apply to."""
    if not emails:
        return None
    flat = deobfuscate(text).lower()

    def score(email: str) -> int:
        s = 0
        i = flat.find(email)
        window = flat[max(0, i - 90): i] if i >= 0 else ""
        if any(w in window for w in _HINT_WORDS):
            s += 2
        local = email.split("@")[0]
        if any(k in local for k in _HIRING_LOCALS):
            s += 1
        if any(k in local for k in _NOISE_LOCALS):
            s -= 3
        return s

    return max(emails, key=score)  # max() keeps the first of equal scores


def _host_path(url: str) -> str:
    p = urlparse(url)
    return (p.hostname or "") + p.path  # no userinfo, query or fragment: those can't fake the site


def classify_url(url: str) -> Optional[str]:
    """Known platform only if the pattern matches the real host (or a subdomain of it)."""
    hp = _host_path(url)
    host_len = len(urlparse(url).hostname or "")
    for platform, pats in discover_platform_patterns().items():
        for p in pats:
            m = re.match(rf"(?:[a-z0-9-]+\.)*(?:{p})", hp, re.IGNORECASE)
            if m and m.end() >= host_len:  # must cover the whole host: notion.so.evil.example is not notion.so
                return platform
    return None


# Job-description pages whose form lives at a known sibling URL (checked against the live sites, Dec 2026).
_FORM_PAGES = (
    (re.compile(r"^(https://jobs\.ashbyhq\.com/[^/?#]+/[0-9a-f-]{36})/?(?:[?#].*)?$", re.I), r"\1/application"),
    (re.compile(r"^(https://jobs\.(?:eu\.)?lever\.co/[^/?#]+/[0-9a-f-]{36})/?(?:[?#].*)?$", re.I), r"\1/apply"),
    (re.compile(r"^(https://[a-z0-9-]+\.keka\.com/careers)/jobdetails/(\d+)\b.*$", re.I), r"\1/applyjob/\2"),
)


def form_page(url: str) -> str:
    """The application form's URL for a job-description URL on Ashby, Lever or Keka; else the URL unchanged."""
    for pat, repl in _FORM_PAGES:
        if pat.match(url):
            return pat.sub(repl, url)
    return url


_JOB_PAGES = (
    (re.compile(r"^(https://jobs\.ashbyhq\.com/[^/?#]+/[0-9a-f-]{36})/application/?(?:[?#].*)?$", re.I), r"\1"),
    (re.compile(r"^(https://jobs\.(?:eu\.)?lever\.co/[^/?#]+/[0-9a-f-]{36})/apply/?(?:[?#].*)?$", re.I), r"\1"),
    (re.compile(r"^(https://[a-z0-9-]+\.keka\.com/careers)/applyjob/(\d+)\b.*$", re.I), r"\1/jobdetails/\2"),
)


def job_page(url: str) -> str:
    """The job description page behind an Ashby, Lever or Keka form URL (the reverse of form_page)."""
    for pat, repl in _JOB_PAGES:
        if pat.match(url):
            return pat.sub(repl, url)
    return url


def _skip_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in _SKIP_DOMAINS)


def find_application_channel(text: str) -> tuple[Optional[str], Optional[str]]:
    """
    Returns (channel, target):
      ('google_forms'|'ms_forms'|'typeform'|'notion_forms', url)
      ('email_application', address)
      ('custom_career_page', url)
      (None, None) when there is nothing to apply to.
    """
    urls = extract_urls(text)

    for url in urls:
        platform = classify_url(url)
        if platform:
            return platform, url

    email = pick_apply_email(text, extract_emails(text))
    if email:
        return "email_application", email

    for url in urls:
        if not _skip_host(url):
            return "custom_career_page", form_page(url)

    return None, None


def is_supported(platform: Optional[str]) -> bool:
    if not platform:
        return False
    return platform in ("custom_career_page", "email_application") or platform in get_supported_platforms()
