"""
Deterministic clean-up of model output before it goes into a form or an email.

The prompt does most of the work; this catches what slips through: markdown,
quotes around the answer, em dashes, and a few stock AI words.
"""
from __future__ import annotations

import re
from typing import Optional

# word -> plain replacement (matched case-insensitively, whole word)
_SWAPS = {
    "utilize": "use", "utilise": "use", "utilizes": "uses", "utilises": "uses",
    "utilized": "used", "utilised": "used", "utilizing": "using", "utilising": "using",
    "leverage": "use", "leverages": "uses", "leveraged": "used", "leveraging": "using",
    "spearheaded": "led", "spearhead": "lead", "spearheading": "leading",
    "cutting-edge": "modern", "state-of-the-art": "modern",
    "seamlessly": "smoothly", "seamless": "smooth",
    "robust": "solid", "delve into": "look into", "delved into": "looked into",
    "endeavor": "effort", "endeavour": "effort",
    "passionate about": "interested in",
}
_SWAP_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(_SWAPS, key=len, reverse=True)) + r")\b", re.IGNORECASE)

# Words that make an application read as corporate or machine-written. The first ones go into
# the prompt; all of them are checked in code (find_jargon), and an answer that uses one gets a
# single small rewrite. A word the job post itself uses is allowed.
JARGON = [
    "leverage", "utilize", "spearhead", "synergy", "cutting-edge", "state-of-the-art", "robust",
    "seamless", "dynamic", "fast-paced", "proven track record", "results-driven", "team player",
    "hit the ground running", "deep dive", "delve", "aligns", "align with", "my background in",
    "passionate", "excited", "thrilled", "eager", "innovative", "streamline", "empower", "holistic",
    "synergize", "paradigm", "best-in-class", "world-class", "game-changer", "mission-critical",
    "impactful", "stakeholders", "deliverables", "value-add", "drive results", "thought leader",
    "tapestry", "landscape", "ecosystem", "unlock", "harness", "elevate", "foster", "scalable",
    "orchestrate", "orchestration", "orchestrating", "end-to-end solutions", "high-stakes",
    "real-world impact", "transformative", "leveraging", "utilizing", "streamlining", "elevating",
]
_JARGON_RE = re.compile(r"\b(" + "|".join(re.escape(j) for j in sorted(JARGON, key=len, reverse=True))
                        + r")(?:s|es|d|ed|ing)?\b", re.IGNORECASE)


def find_jargon(text: str, allowed: str = "") -> list[str]:
    """Jargon words in text, except ones the job post itself uses."""
    allowed = (allowed or "").lower()
    found = []
    for m in _JARGON_RE.finditer(text or ""):
        root = m.group(1).lower()
        if root not in allowed and m.group(0).lower() not in found:
            found.append(m.group(0).lower())
    return found


async def rewrite_plain(text: str, words: list[str]) -> str:
    """One small model call to replace jargon. Sends only the text (about 200 tokens), not the
    profile, and keeps the original if the rewrite looks wrong (empty or much longer)."""
    from generator import llm
    msg = [{"role": "system", "content": (
        "Rewrite this job application text in plain everyday words. Replace or drop: " + ", ".join(words)
        + ". Keep every fact, number, name, link and line break. Add nothing. Output only the text.")},
        {"role": "user", "content": text}]
    try:
        out = await llm.chat(msg, temperature=0.2, max_tokens=len(text) // 3 + 120)
    except Exception:
        return text
    out = (out or "").strip()
    return out if out and len(out) < len(text) * 1.3 else text


_PREFIX_RE = re.compile(r"^\s*(?:here(?:'s| is)[^:\n]*:|answer:|response:)\s*", re.IGNORECASE)


def _swap(m: re.Match) -> str:
    rep = _SWAPS[m.group(1).lower()]
    return rep.capitalize() if m.group(1)[0].isupper() else rep


# Sentences the model writes about its own input or about "fit" instead of about the work.
_META_RE = re.compile(
    r"\b(my|the|your) (candidate )?profile\b|\b(my|the) resume (says|lists|mentions|shows|does|doesn)|"
    r"\bnot (listed|mentioned|stated|included)\b|"
    r"\b(this|which|that|it|these) (directly )?(matches|aligns|align)\b|\b(match|matches) (the|your|what you)\b|"
    r"\b(this|these|which) (projects? |experiences? )?(shows?|proves?|demonstrates?)\b|"
    r"\bI list\b|\b(in|on) my skills\b|\bmy work (focuses|is focused)\b",
    re.IGNORECASE,
)
_SELF_NEG_RE = re.compile(r"^I (did not|didn't|have not|haven't|do not have|don't have)\b", re.IGNORECASE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z₹0-9])")


def drop_meta(text: str) -> str:
    """Remove sentences about the profile itself, self-negatives and "this matches your needs" filler.
    Runs on every answer and email body, because prompts alone don't stop the model doing it."""
    text = re.sub(r"\b(my|the) (resume|profile) (lists|mentions|shows|includes)\b", "I've worked with", text, flags=re.I)
    text = re.sub(r"\bI recently\s+", "I ", text)
    out_lines = []
    for line in text.split("\n"):
        sents = _SENT_SPLIT.split(line)
        kept = [s for s in sents if not (_META_RE.search(s) or _SELF_NEG_RE.search(s.strip()))]
        if kept or not line.strip():
            out_lines.append(" ".join(kept))
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    return cleaned or text.strip()  # never blank an answer completely


def clean_answer(text: str, field_type: str = "paragraph", max_chars: Optional[int] = None) -> str:
    t = re.sub(r"<think>.*?(?:</think>|$)", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    t = _PREFIX_RE.sub("", t)
    t = re.sub(r"^```\w*\n?|\n?```$", "", t).strip()

    # markdown -> plain text
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: m.group(2) if m.group(1) == m.group(2) else f"{m.group(1)} ({m.group(2)})", t)
    t = re.sub(r"(\*\*|__)(.+?)\1", r"\2", t)
    t = re.sub(r"(?<!\w)[*_](\S[^*_\n]*?)[*_](?!\w)", r"\1", t)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.MULTILINE)
    t = re.sub(r"^\s*[*•]\s+", "- ", t, flags=re.MULTILINE)

    t = t.replace("\u2011", "-").replace("\u2010", "-")  # non-breaking hyphens some models emit
    # dashes: em dash reads as machine-written
    t = re.sub(r"\s*—\s*", ", ", t)
    t = re.sub(r"(?<=\d)\s*–\s*(?=\d)", "-", t)
    t = re.sub(r"\s*–\s*", ", ", t)

    t = _SWAP_RE.sub(_swap, t)
    t = drop_meta(t)

    # outer quotes
    if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'“”":
        t = t[1:-1].strip()
    t = t.strip("“”").strip()

    if field_type == "short_text":
        t = re.sub(r"\s*\n+\s*", " ", t)
    else:
        t = re.sub(r"[ \t]+\n", "\n", t)
        t = re.sub(r"\n{3,}", "\n\n", t)

    if max_chars and len(t) > max_chars:
        t = _trim(t, max_chars)
    return t.strip()


def _trim(t: str, limit: int) -> str:
    cut = t[:limit]
    end = max(cut.rfind(". "), cut.rfind(".\n"), cut.rfind("? "), cut.rfind("! "))
    if cut.endswith((".", "?", "!")):
        return cut
    if end > limit * 0.5:
        return cut[: end + 1]
    cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(",;:- ") + "."


_CHAR_RE = re.compile(r"(\d[\d,]{1,5})\s*(?:characters?|chars?)\b", re.IGNORECASE)
_WORD_RE = re.compile(r"(\d[\d,]{1,4})\s*words?\b", re.IGNORECASE)


def parse_limit(question: str) -> tuple[Optional[int], Optional[int]]:
    """Return (max_chars, max_words) if the question states a length limit."""
    c = _CHAR_RE.search(question or "")
    w = _WORD_RE.search(question or "")
    return (
        int(c.group(1).replace(",", "")) if c else None,
        int(w.group(1).replace(",", "")) if w else None,
    )


def limit_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return _trim(" ".join(words[:max_words]), len(" ".join(words[:max_words])))
