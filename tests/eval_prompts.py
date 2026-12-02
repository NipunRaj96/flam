"""
Prompt eval: runs flam's real generator on a resume + job post and checks the answers.

Uses the LLM (GROQ_API_KEY from secrets/.env), about 25 calls. Not part of the offline tests.
    python -m tests.eval_prompts path/to/resume.pdf [out.json]

Automatic checks per answer: numbers that aren't in the profile (possible inventions),
banned words, em dashes, markdown, length for the field, refusals. Read the answers too:
the checks catch rule breaks, not whether an answer is good.
"""
import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import dotenv_values  # noqa: E402
import os  # noqa: E402

for _k, _v in dotenv_values(Path(__file__).resolve().parent.parent / "secrets/.env").items():
    if _k in ("GROQ_API_KEY", "GEMINI_API_KEY") and _v:
        os.environ.setdefault(_k, _v)

from context.resume import extract_structured_profile_from_resume, extract_text_from_pdf  # noqa: E402
from email_service.router import EmailApplicationService  # noqa: E402
from generator.answer_generator import AnswerGenerator  # noqa: E402
from generator.prompts import _AVOID  # noqa: E402
from intake.post import parse_post  # noqa: E402

POST = """We're hiring an Agentic AI Engineer (1-3 years) for our AI Labs team in the Founder's Office at Brightcart, an e-commerce company in Hyderabad.
You'll build agents that do real work: support triage, catalog cleanup, internal tools. Take an agent end to end: problem framing, tool design, evals, rollout, and measuring whether it moved a metric.
Must have: shipped at least one agent that calls tools and recovers from failure; hands-on with Claude Code, Cursor or Codex; worked with 2+ LLM providers.
Nice to have: evals that catch regressions when you swap a model; startup experience.
On-site in Hyderabad. Apply at https://brightcart.example/careers/agentic-ai"""

QUESTIONS = [
    ("Why do you want to join Brightcart's AI Labs team?", "paragraph", None),
    ("Describe a project you're proud of.", "paragraph", None),
    ("Tell us about an AI agent you've built that plans, uses tools, or takes actions. What did it do?", "paragraph", None),
    ("What was the hardest problem you faced building or running it, and how did you fix it?", "paragraph", None),
    ("Describe your Python development experience.", "paragraph", None),
    ("How do you make sure the software you ship is correct?", "paragraph", None),
    ("What excites you most in AI right now?", "paragraph", None),
    ("Anything else you'd like us to know?", "paragraph", None),
    ("In under 50 words, what makes you a good fit?", "paragraph", None),
    ("Current company", "short_text", None),
    ("Total years of experience", "short_text", None),
    ("GitHub profile", "short_text", None),
    ("Expected CTC", "short_text", None),
    ("Have you shipped LLM features to production?", "short_text", None),
    ("Do you have experience with Kubernetes?", "short_text", None),
    ("How did you hear about us?", "dropdown", ["LinkedIn", "Referral", "Company website", "Other"]),
    ("Years of professional experience", "dropdown", ["0-1", "1-3", "3-5", "5+"]),
    ("Highest education", "dropdown", ["High school", "Bachelor's", "Master's", "PhD"]),
]

EMAIL_POSTS = [
    """Hiring a founding AI engineer at Lumora (seed, Bengaluru). Small team, you'll own agent features end to end.
Mail your resume to Priya at priya@lumora.example with the subject "Founding AI Engineer - <Your Name>".""",
    """We need a Forward Deployed Engineer (remote India) to work with customers and ship integrations fast.
Send your resume to careers@deployco.example and mention your notice period and expected CTC.""",
]

_BANNED = [w.strip().strip('"').lower() for w in _AVOID.split(",")] + [
    "excited", "thrilled", "passionate", "eager", "i am writing", "great fit", "aligns", "align with"]


def checks(answer: str, field: str, profile_text: str, limit_words: int | None = None) -> list[str]:
    out = []
    if not answer:
        return ["EMPTY"]
    for n in set(re.findall(r"\d[\d,.]*%?", answer)):
        core = n.rstrip(".,")
        if core and core.rstrip("%") not in profile_text:
            out.append(f"number-not-in-profile:{core}")
    low = answer.lower()
    out += [f"banned:{w}" for w in _BANNED if w and w in low]
    if "—" in answer or "–" in answer:
        out.append("dash")
    if re.search(r"\*\*|^#|^\s*[-*] ", answer, re.M) and field != "paragraph":
        out.append("markdown")
    words = len(answer.split())
    if field == "short_text" and words > 20:
        out.append(f"long-for-short:{words}w")
    if field == "paragraph" and words > 130:
        out.append(f"long:{words}w")
    if limit_words and words > limit_words:
        out.append(f"over-limit:{words}>{limit_words}")
    if re.search(r"\bI (do not|don't) have\b|not (listed|mentioned) in", answer, re.I):
        out.append("says-what-is-missing")
    return out


async def main(resume_pdf: str, out_path: str | None):
    resume = extract_text_from_pdf(resume_pdf)
    facts = await extract_structured_profile_from_resume(resume)
    ctx = {"resume": resume, "structured_facts": json.dumps(facts)}
    profile_text = resume + " " + json.dumps(facts)
    gen = AnswerGenerator()
    post = await parse_post(POST)
    results = {"facts": facts, "post": post.__dict__, "answers": [], "emails": []}

    async def one(q, ft, choices):
        r = await gen.generate(question=q, field_type=ft, jd_text=POST, context=ctx, choices=choices, post=post)
        lim = 50 if "50 words" in q else None
        flags = checks(r.value or "", ft, profile_text, lim) if r.value else [f"MANUAL: {r.note}"]
        return {"q": q, "type": ft, "answer": r.value, "source": r.source, "flags": flags}

    qs, posts = QUESTIONS, EMAIL_POSTS
    if os.getenv("EVAL_QUICK"):  # the cases that failed most, to save daily quota
        qs, posts = [QUESTIONS[i] for i in (2, 3, 6, 7, 8, 14)], EMAIL_POSTS[1:]
    results["answers"] = list(await asyncio.gather(*[one(*q) for q in qs]))
    svc = EmailApplicationService()
    for p in posts:
        info = await parse_post(p)
        to = info.emails[0] if info.emails else "x@example.com"
        d = await svc.draft_application(to, p, ctx, None, info)
        results["emails"].append({"post": p[:60], "parsed": {"role": info.role, "company": info.company,
                                  "contact": info.contact_name, "instructions": info.instructions},
                                  "subject": d["subject"], "body": d["body"], "missing": d.get("missing_info"),
                                  "flags": checks(d["body"], "paragraph", profile_text)})

    for a in results["answers"]:
        print(f"\n## {a['q']}  [{a['type']}] {' '.join(a['flags'])}\n{a['answer']}")
    for e in results["emails"]:
        print(f"\n## EMAIL {e['parsed']}  {' '.join(e['flags'])}\nSubject: {e['subject']}\n{e['body']}\nmissing: {e['missing']}")
    print("\nFACTS:", {k: v for k, v in facts.items() if k != "about"}, "\nABOUT:", facts.get("about"))
    if out_path:
        Path(out_path).write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
