"""
/stop: end the queue without skipping the job on screen.
Needs Chromium; no network, no Telegram, no LLM.  Run:  python -m tests.test_stop
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.harness import Flam  # noqa: E402
from tests.test_user_flows import RESUME_TEXT, _server, text  # noqa: E402


async def main():
    from bot import job_queue, state

    srv = _server()
    base = f"http://127.0.0.1:{srv.server_port}"
    bot = await Flam.start(user_id=401, local_pages=True)

    def statuses():
        return [r["status"] for r in job_queue.load()]

    # nothing running, no queue file: a clear answer, no crash
    assert "isn't running" in text(await bot.say("/stop"))

    await bot.say("/upload")
    await bot.say(RESUME_TEXT)
    bot.queue_path.write_text(
        "status\tadded\tkind\tcompany\trole\turl\tlocation\tpay\tnote\n"
        f"queued\t2026-12-05\tform\tAcme\tAI Engineer\t{base}/short\t\t\t\n"
        f"queued\t2026-12-05\tyc\tPeakflo\tFDE\thttps://www.ycombinator.com/companies/peakflo/jobs/x\t\t\tHi, I'm Jane.\n"
        f"queued\t2026-12-05\tform\tBeta\tProduct Engineer\t{base}/late\t\t\t\n", encoding="utf-8")

    # the "Next" line tells you /stop exists
    out = text(await bot.say("/jobs"))
    assert "/stop to stop" in out and "Preview" in out, out
    page = state.get(401).page

    # /stop on a form job: nothing skipped, the page closed, nothing pending
    out = text(await bot.say("/stop"))
    assert "Stopped" in out and "3 job(s) waiting" in out, out
    assert statuses() == ["queued", "queued", "queued"]
    assert state.get(401) is None and page.is_closed()

    # after /stop, the pending-only commands have nothing to act on
    assert "No pending application" in text(await bot.say("/approve"))
    assert "Nothing to cancel" in text(await bot.say("/cancel"))
    assert "isn't running" in text(await bot.say("/stop"))      # twice in a row
    assert await bot.say("/stop", from_user=999) == []          # strangers are still ignored

    # /jobs picks up from the same job, which is not "Already applied"
    out = text(await bot.say("/jobs"))
    assert "Next: AI Engineer at Acme" in out and "Already applied" not in out, out

    # /cancel still skips (the difference from /stop), and moves on to the YC job
    out = text(await bot.say("/cancel"))
    assert "YC application" in out, out
    assert statuses()[:2] == ["skipped", "queued"]

    # /stop on a YC note: it stays queued and comes back on /jobs, not as "Already applied"
    assert "Stopped" in text(await bot.say("/stop"))
    assert statuses() == ["skipped", "queued", "queued"]
    out = text(await bot.say("/jobs"))
    assert "YC application" in out and "Already applied" not in out, out

    # /approve still advances normally
    out = text(await bot.say("/approve"))
    assert "Logged as applied" in out and "Next: Product Engineer at Beta" in out, out
    assert statuses()[:2] == ["skipped", "sent"]
    assert "Stopped" in text(await bot.say("/stop"))
    assert statuses() == ["skipped", "sent", "queued"]

    # a job you sent yourself is left alone by /stop
    await bot.say(f"apply here {base}/short")
    out = text(await bot.say("/stop"))
    assert "one you sent me" in out and "1 job(s) waiting" in out, out
    assert state.get(401) is not None and not state.get(401).page.is_closed()
    await bot.say("/cancel")
    assert statuses() == ["skipped", "sent", "queued"]           # /cancel on a manual job doesn't touch the queue

    srv.shutdown()
    print("ALL STOP TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
