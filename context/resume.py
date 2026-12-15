"""
Resume extraction: PDF -> text, and text -> structured candidate facts.

Facts feed the "boring" form fields (name, phone, college...) so those are
filled from your real data and never guessed by the model.
"""
from __future__ import annotations

import io
import logging
import re

import pdfplumber

from generator import llm

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE_RE = re.compile(r"(?:\+\d{1,3}[-.\s]?)?(?:\(?\d{3,5}\)?[-.\s]?){2,3}\d{2,4}")
_LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[\w%-]+/?", re.IGNORECASE)
_GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[\w-]+/?", re.IGNORECASE)


def _page_text(page) -> str:
    """Text in reading order. Two-column resumes come out interleaved line by line from a plain
    extract (an InfoEdge bullet followed by a Projects bullet), which makes the model attach work
    to the wrong employer. If there's a clear gutter, read the header, then the left column,
    then the right one."""
    words = page.extract_words()
    width = int(page.width)
    if len(words) < 40 or not 0 < width <= 5000:  # a forged MediaBox could make this loop huge
        return page.extract_text() or ""
    body = [w for w in words if w["top"] > page.height * 0.12]   # skip a full-width name/contact header
    cover = [0] * (width + 1)
    for w in body:
        for x in range(int(w["x0"]), min(int(w["x1"]) + 1, width)):
            cover[x] += 1
    best, start = (0, 0), None
    for x in range(int(width * 0.25), int(width * 0.75)):
        if cover[x] == 0:
            start = x if start is None else start
            if x - start > best[1] - best[0]:
                best = (start, x)
        else:
            start = None
    if best[1] - best[0] < 6:
        return page.extract_text() or ""
    gutter = (best[0] + best[1]) / 2
    right_words = [w for w in body if w["x0"] > gutter]
    if not right_words or len(right_words) < 10:
        return page.extract_text() or ""
    split_y = min(w["top"] for w in right_words) - 1
    header = page.crop((0, 0, page.width, split_y)).extract_text() or ""
    left = page.crop((0, split_y, gutter, page.height)).extract_text() or ""
    right = page.crop((gutter, split_y, page.width, page.height)).extract_text() or ""
    return "\n\n".join(p.strip() for p in (header, left, right) if p.strip())


def extract_text_from_pdf(pdf_bytes_or_path: bytes | str) -> str:
    src = io.BytesIO(pdf_bytes_or_path) if isinstance(pdf_bytes_or_path, bytes) else pdf_bytes_or_path
    parts, links = [], []
    with pdfplumber.open(src) as pdf:
        for page in pdf.pages[:20]:  # resumes and job posts are short; a 5,000-page PDF would stall the bot
            t = _page_text(page)
            if t:
                parts.append(t.strip())
            # Resumes often show "GitHub" / "LinkedIn" as clickable words; the URL is only in the link.
            for h in page.hyperlinks:
                uri = (h.get("uri") or "").strip()
                if uri.startswith("http") and uri not in links:
                    links.append(uri)
    text = "\n\n".join(parts).strip()
    if links:
        text += "\n\nLinks: " + " ".join(links)
    return text


def regex_facts(text: str) -> dict[str, str]:
    """Identifiers that regex finds reliably."""
    out: dict[str, str] = {}
    if m := _EMAIL_RE.search(text):
        out["email"] = m.group(0)
    if m := _LINKEDIN_RE.search(text):
        out["linkedin"] = m.group(0)
    if m := _GITHUB_RE.search(text):
        out["github"] = m.group(0)
    head = text[:600]  # phone is in the header; avoids matching years/ids further down
    if m := _PHONE_RE.search(head):
        digits = re.sub(r"\D", "", m.group(0))
        if 9 <= len(digits) <= 14:
            out["phone"] = m.group(0).strip()
    return out


_PROMPT = """\
Extract facts about the candidate from this resume. Return a JSON object with exactly these keys.
Use "" for anything the resume does not state. Never guess or infer.

"name": full name
"email", "phone", "linkedin", "github", "portfolio": as written
"location": current city/country if stated
"college": most recent university or college
"degree": degree and major
"graduation_year": year, digits only
"cgpa": CGPA/GPA/percentage as written
"current_company": current or most recent employer
"current_title": current or most recent job title
"years_experience": only if the resume literally states a number of years of experience (do not work it out from dates), else ""
"skills": the 12 most important skills, comma separated
"about": two plain sentences in first person saying what this person does and where, using only what the resume states. No feelings, preferences or goals ("I enjoy", "passionate about", "I love"), no buzzwords

RESUME:
\"\"\"
{text}
\"\"\"
"""


async def extract_structured_profile_from_resume(resume_text: str) -> dict[str, str]:
    facts = regex_facts(resume_text)
    if not llm.has_llm():
        return facts
    try:
        data = await llm.chat_json(
            [{"role": "user", "content": _PROMPT.format(text=resume_text[:6000])}],
            temperature=0.0, max_tokens=700,
        )
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, str) and v.strip():
                    # regex hits for identifiers stay; the model fills the rest
                    facts.setdefault(k, v.strip())
    except Exception as exc:
        logger.warning("Resume fact extraction failed: %s", exc)
    return facts
