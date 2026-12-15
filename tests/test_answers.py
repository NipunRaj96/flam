"""
Answer bank (/answers) and learning from edited answers.
Needs Chromium; no network, no Telegram, no LLM.  Run:  python -m tests.test_answers
"""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.harness import Flam  # noqa: E402
from tests.test_user_flows import RESUME_TEXT, _server, text  # noqa: E402

BANK = """# my answers
> notes for me are ignored
## why_leave
ask: why leave, looking for a change
I want more ownership of a product end to end.

## weakness
ask: weakness
TODO: write this
"""


async def main():
    from context.store import get_context, get_context_for_jd
    from generator.prompts import build_user_prompt
    from idempotency import get_or_create_user

    srv = _server()
    base = f"http://127.0.0.1:{srv.server_port}"
    bot = await Flam.start(user_id=501, local_pages=True)
    await bot.say("/upload")
    await bot.say(RESUME_TEXT)
    uid = (await get_or_create_user(501)).id

    # no bank yet: /answers explains and waits for the file
    assert "Send the .md file" in text(await bot.say("/answers"))
    md = Path(tempfile.mkdtemp()) / "answers.md"
    md.write_text(BANK, encoding="utf-8")
    out = text(await bot.send_pdf(md, mime="text/markdown"))
    assert "Saved 1 answers: why_leave" in out and "1 still marked TODO" in out, out

    # a file with no sections is refused and nothing changes
    bad = md.with_name("bad.txt")
    bad.write_text("just some notes", encoding="utf-8")
    assert "send /answers first" in text(await bot.send_pdf(bad, mime="text/plain"))   # not waiting: ignored
    await bot.say("/answers")
    assert "found no answers" in text(await bot.send_pdf(bad, mime="text/plain"))
    await bot.say("/cancel")
    assert "why_leave" in (await get_context(uid))["answer_bank"]

    # change one answer from the phone, keeping its ask line; add a new kind of question
    out = text(await bot.say("/answers why_leave I want to work closer to users."))
    assert "Saved your answer for" in out and "why_leave" in out, out
    await bot.say("/answers salary 10 to 18 LPA.")
    bank = (await get_context(uid))["answer_bank"]
    assert "closer to users" in bank and "ownership" not in bank and "ask: why leave" in bank and "## salary" in bank

    # /answers now sends the bank back as a file; a stranger gets nothing
    sent = await bot.say("/answers")
    assert any(s.kind == "document" and s.payload == "answer_bank.md" for s in sent), sent
    assert await bot.say("/answers x y", from_user=999) == []
    await bot.say("/cancel")  # leave the waiting state

    # the matched answer reaches the prompt; an unrelated question gets none
    ctx = await get_context_for_jd(uid, "")
    assert "closer to users" in build_user_prompt("Why are you looking for a change?", "paragraph", "", ctx)
    assert "THEIR OWN ANSWERS" not in build_user_prompt("What is your GPA?", "short_text", "", ctx)

    # an answer you edit and submit is reused for the same question next time
    await bot.say(f"apply here {base}/short")
    await bot.say("/edit 1 Jane Doe")
    await bot.say("/edit 2 Ships small tools")
    out = text(await bot.say("/approve"))
    assert "Submitted" in out, out
    ctx = await get_context_for_jd(uid, "")
    assert ["Tagline", "Ships small tools"] in json.loads(ctx["past_answers"]), ctx.get("past_answers")
    assert "Ships small tools" in build_user_prompt("Tagline", "short_text", "", ctx)

    srv.shutdown()
    print("ALL ANSWER BANK TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
