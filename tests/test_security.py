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


async def _true():
    return True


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

    # DNS rebinding: the Python check was fooled (says "public"), but the proxy re-resolves and refuses
    net_guard.is_public_host = lambda host: _true()
    net_guard._cache.clear()
    srv.gets.clear()
    out = text(await bot.say(f"apply here http://localhost:{srv.server_port}/short"))
    assert "Preview" not in out and "/short" not in srv.gets, (out, srv.gets)
    net_guard.is_public_host = only_127

    # nothing of yours reaches the page before /approve: not the resume, not the answers
    srv.posts.clear(); srv.bodies.clear()
    await bot.say(f"apply here {base}/upload2")
    page = state.get(601).page
    await bot.say("/edit 1 Jane Q Doe")
    assert await page.evaluate("document.querySelector('[name=name]').value") == ""
    assert await page.evaluate("document.getElementById('cv').files.length") == 0
    out = text(await bot.say("/approve"))
    assert "Submitted" in out, out
    body = srv.bodies[-1]
    assert b"Jane Q Doe" in body and b"resume" in body.lower(), body[:300]   # typed and attached on /approve

    # an /edit to an option that doesn't exist is refused before anything is sent
    await bot.say(f"apply here {base}/radio")
    out = text(await bot.say("/edit 2 Maybe"))
    assert "None of the options match" in out, out
    assert "updated" in text(await bot.say("/edit 2 Yes")).lower()
    await bot.say("/edit 1 Jane Doe")
    srv.bodies.clear()
    assert "Submitted" in text(await bot.say("/approve"))
    assert b"rel=yes" in srv.bodies[-1], srv.bodies

    # a form left open is closed after the idle limit; a queued job would stay queued
    from bot import handlers
    sent = []

    class _Bot:
        async def send_message(self, chat_id, text, **_):
            sent.append(text)
    await bot.say(f"apply here {base}/short")
    page = state.get(601).page
    assert await handlers.close_idle_pages(_Bot()) == 0                     # not idle yet
    later = datetime.now(timezone.utc) + timedelta(minutes=handlers._IDLE_MINUTES + 1)
    assert await handlers.close_idle_pages(_Bot(), now=later) == 1
    assert state.get(601) is None and page.is_closed() and "Nothing was sent" in sent[-1]
    assert "Already applied" not in text(await bot.say(f"apply here {base}/short"))   # can retry
    await bot.say("/cancel")

    # "we'll be in touch" already on the page before the click is not a confirmation
    from executor.confirm import phrases_on, wait_for_confirmation
    ex = handlers._custom_page_executor
    pg = await ex._browser.new_page()
    await pg.set_content("<form><button type=button>Submit</button></form><footer>We'll be in touch soon</footer>")
    before = await phrases_on(pg)
    assert not await wait_for_confirmation(pg, timeout_ms=1000, before=before)
    await pg.evaluate("document.body.insertAdjacentHTML('beforeend', '<p>Application submitted</p>')")
    assert await wait_for_confirmation(pg, timeout_ms=1000, before=before)
    await pg.close()

    # the proxy blocks a private host even with no browser route at all
    import egress_proxy
    assert await egress_proxy.pin("localhost") is None and await egress_proxy.pin("127.0.0.1") == "127.0.0.1"

    srv.shutdown()
    print("ALL SECURITY TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
