"""
The candidate's own answers, matched to a form question.

Two sources:
- The answer bank: a markdown file the candidate writes (/answers). Each "## key" section has an
  "ask:" line of phrases that show up in that kind of question, then the answer in their words.
- Answers they edited and submitted before (ApplicationAnswer.user_edited): their final wording
  for a question flam asked them before.

Matching is plain phrase and word overlap. A bank holds a few dozen answers, where keywords are
more predictable than embeddings and need no model or extra API call.
# ponytail: keyword matching; switch to embeddings only if the bank grows past ~200 entries.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "you", "your", "do", "is", "are",
         "what", "why", "how", "this", "that", "with", "we", "us", "our", "me", "my", "i", "be", "have",
         "has", "it", "as", "at", "about", "please", "describe", "tell", "would", "can", "if", "any"}


@dataclass
class Entry:
    key: str
    asks: list[str]
    text: str


def _norm(s: str) -> str:
    return " ".join(_WORD.findall(s.lower()))


def _stem(w: str) -> str:
    """leaving/leave/leaves -> leav: just enough to match plain word forms."""
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def _words(s: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(s.lower()) if w not in _STOP and len(w) > 2}


def parse_bank(md: str) -> list[Entry]:
    """Sections that start with "## key". Notes (lines starting with ">") and TODO answers are left out."""
    out = []
    for block in re.split(r"(?m)^##\s+", md or "")[1:]:
        head, _, body = block.partition("\n")
        asks, lines = [], []
        for line in body.splitlines():
            if line.lower().startswith("ask:"):
                asks += [a.strip() for a in line[4:].split(",") if a.strip()]
            elif not line.lstrip().startswith(">"):
                lines.append(line)
        text = "\n".join(lines).strip()
        if text and not text.upper().startswith("TODO"):
            out.append(Entry(head.strip().lower(), asks, text))
    return out


def set_entry(md: str, key: str, text: str) -> str:
    """Replace one section's answer (its "ask:" line stays), or add a new section at the end."""
    key = re.sub(r"\W+", "_", key.strip().lower()).strip("_")
    rx = re.compile(rf"(?ms)^##\s+{re.escape(key)}\s*\n(.*?)(?=^##\s|\Z)")
    m = rx.search(md or "")
    if not m:
        return f"{(md or '').rstrip()}\n\n## {key}\nask: {key.replace('_', ' ')}\n{text.strip()}\n"
    asks = [l for l in m.group(1).splitlines() if l.lower().startswith("ask:")]
    return md[:m.start()] + f"## {key}\n" + "".join(a + "\n" for a in asks) + text.strip() + "\n\n" + md[m.end():]


def match(question: str, entries: list[Entry], k: int = 2) -> list[Entry]:
    """Entries with an ask phrase in the question, best first. A phrase is in the question when it
    appears as is, or all its meaningful words do ("why leave" fits "why do you want to leave").
    A phrase hit counts 3, each word shared with the phrases or key counts 1."""
    q, qw = f" {_norm(question)} ", _words(question)
    scored = []
    for e in entries:
        hits = sum(1 for a in e.asks if f" {_norm(a)} " in q or (_words(a) and _words(a) <= qw))
        if hits:
            overlap = len(qw & (_words(" ".join(e.asks)) | _words(e.key.replace("_", " "))))
            scored.append((hits * 3 + overlap, e))
    scored.sort(key=lambda t: -t[0])
    top = scored[0][0] if scored else 0
    return [e for sc, e in scored[:k] if sc >= 0.6 * top]  # a weak second match adds noise, not help


def match_past(question: str, past: list[tuple[str, str]], min_overlap: float = 0.6) -> list[tuple[str, str]]:
    """The candidate's past edited answer to the closest question (word overlap), if close enough."""
    qw = _words(question)
    best, best_score = None, 0.0
    for q, a in past:
        pw = _words(q)
        if not qw or not pw:
            continue
        score = len(qw & pw) / len(qw | pw)
        if score > best_score:
            best, best_score = (q, a), score
    return [best] if best and best_score >= min_overlap else []


def bank_block(question: str, bank_md: str, past: list[tuple[str, str]]) -> str:
    """Text for the prompt's CANDIDATE section, or "" when nothing matches."""
    parts = [f"[{e.key}]\n{e.text[:1500]}" for e in match(question, parse_bank(bank_md))]
    parts += [f'[earlier answer to "{q[:150]}"]\n{a[:1500]}' for q, a in match_past(question, past)]
    return "\n\n".join(parts)


if __name__ == "__main__":  # quick self-check
    md = ("# bank\n## why_leave\nask: why leave, looking for a change\nMore ownership.\n> note\n"
          "## weakness\nask: weakness\nTODO\n")
    es = parse_bank(md)
    assert [e.key for e in es] == ["why_leave"] and es[0].text == "More ownership."
    assert match("Why do you want to leave your current job?", es)[0].key == "why_leave"
    assert match("Why are you leaving InfoEdge?", es)[0].key == "why_leave"
    assert match("What is your notice period?", es) == []
    assert match("Why are you looking for a change?", es)[0].key == "why_leave"
    md2 = set_entry(md, "why_leave", "Growth.")
    assert parse_bank(md2)[0].text == "Growth." and "ask: why leave" in md2
    assert "## salary" in set_entry(md, "salary", "10 LPA")
    assert match_past("Years of experience with Python?", [("How many years of Python experience do you have?", "1")])
    assert not match_past("Why do you want to join Acme?", [("Why do you want to join Beta?", "x")])  # company-specific
    print("ok")
