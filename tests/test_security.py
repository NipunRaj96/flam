"""
Security regressions from the Dec 2026 audit. Needs Chromium; no network, no Telegram, no LLM.
Run:  python -m tests.test_security
"""
import asyncio
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.harness import Flam  # noqa: E402
from tests.test_user_flows import RESUME_TEXT, _server, _tiny_pdf, text  # noqa: E402


async def main():
    import net_guard
    from bot import state

    # IPv4-compatible IPv6 hides 169.254.169.254
    assert not net_guard._public_ip("::a9fe:a9fe") and not net_guard._public_ip("::ffff:10.0.0.1")
    assert net_guard._public_ip("8.8.8.8")

    srv = _server()
    base = f"http://127.0.0.1:{srv.server_port}"
    real = net_guard.is_public_host

    async def only_127(host):  # localhost stands in for an internal host
        return host == "127.0.0.1" or (host != "localhost" and await real(host))
    bot = await Flam.start(user_id=601)
    net_guard.is_public_host = only_127
    net_guard._cache.clear()
    await bot.say("/upload")
    await bot.say(RESUME_TEXT)

    # an image that redirects to an internal host never reaches it
    await bot.say(f"apply here {base}/imgredir")
    await asyncio.sleep(1)
    assert "/r2" in srv.gets and "/secret-img" not in srv.gets, srv.gets
    await bot.say("/cancel")

    # a /approve sent before the preview existed (double tap, or typed during the fill) is ignored
    pdf = Path(tempfile.mkdtemp()) / "resume.pdf"
    _tiny_pdf(pdf, ["Jane Doe", "jane@example.com"] + ["Software engineer at Acme building pipelines"] * 30)
    await bot.say("/upload")
    await bot.send_pdf(pdf)
    out = text(await bot.say(f"apply here {base}/upload"))
    assert "Preview" in out, out
    page = state.get(601).page
    # the resume is not attached until /approve
    assert await page.evaluate("document.getElementById('cv').files.length") == 0
    old = datetime.now(timezone.utc) - timedelta(minutes=2)
    assert "meant for the previous job" in text(await bot.say("/approve", date=old))
    assert "meant for the previous job" in text(await bot.say("/edit 1 Mallory", date=old))
    assert "meant for the previous job" in text(await bot.say("/cancel", date=old))
    assert state.get(601) is not None and "/done" not in srv.posts
    # editing an old message doesn't run it again
    assert await bot.say("/approve", edited=True) == []
    assert state.get(601) is not None
    await bot.say("/edit 1 Jane Doe")
    out = text(await bot.say("/approve", date=datetime.now(timezone.utc) + timedelta(seconds=1)))
    assert "Submitted" in out and "/done" in srv.posts, out

    # a forwarded job PDF whose caption mentions "resume" doesn't replace your resume
    job = pdf.with_name("job.pdf")
    _tiny_pdf(job, ["AI Engineer at Beta", "Send your resume to hr@beta.example"] + ["We build agents"] * 30)
    out = text(await bot.send_pdf(job, caption="send your resume to hr@beta.example by Friday"))
    assert "Resume saved" not in out, out
    # a PDF that mentions you, with no caption, asks first
    mine = pdf.with_name("other.pdf")
    _tiny_pdf(mine, ["Jane Doe", "jane@example.com", "Referral note"] + ["Jane worked with us"] * 30)
    assert "send /upload" in text(await bot.send_pdf(mine))

    # a forged page size can't make the PDF reader allocate gigabytes
    from context.resume import extract_text_from_pdf
    big = pdf.with_name("big.pdf")
    _tiny_pdf(big, ["word"] * 60)
    big.write_bytes(big.read_bytes().replace(b"[0 0 595 842]", b"[0 0 999999999 842]"))
    assert "word" in await asyncio.wait_for(asyncio.to_thread(extract_text_from_pdf, str(big)), 20)

    srv.shutdown()
    print("ALL SECURITY TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
