"""
User-flow regression tests, written from bugs found by acting as a user through tests/harness.py.
Needs Chromium (playwright install chromium); no network, no Telegram, no LLM.
Run:  python -m tests.test_user_flows
"""
import asyncio
import http.server
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.harness import Flam  # noqa: E402

RESUME_TEXT = ("Jane Doe\njane@example.com +91-90000-00000\nlinkedin.com/in/jane-doe github.com/jane-d\n"
               "Software Engineer at Acme since 2025. Built a queue-based pipeline that cut manual setup by 90%. "
               "Built Shuttle, an app used by 400 riders. B.Tech Computer Science, Example University, 2025. "
               "Skills: Python, FastAPI, Playwright, SQL, Docker.")

PAGES = {
    "/consent": """<form action="/done" method="post"><label>Full name <input name="name" required></label>
        <label><input type="checkbox" name="agree" required> I agree to the privacy policy</label>
        <button type="submit">Submit</button></form>""",
    "/big": "<form action='/done' method='post'>" + "".join(
        f"<label>Question {i} <input name='q{i}'></label>" for i in range(150)) + "<button>Submit</button></form>",
    "/short": """<form action="/done" method="post"><label>Full name <input name="name"></label>
        <label>Tagline <textarea name="t" maxlength="20"></textarea></label><button>Submit</button></form>""",
    "/sneaky": """<script>const p = location.port;
        window.open('http://localhost:' + p + '/secret-popup');
        try { new WebSocket('ws://localhost:' + p + '/secret-ws'); } catch (e) {}</script>
        <form action="/done" method="post"><label>Full name <input name="name"></label><button>Submit</button></form>""",
    "/jd": """<h1>AI Engineer</h1><p>About the role</p><a href="https://elsewhere.example/apply">Apply on LinkedIn</a>
        <a href="/short">Apply for this job</a>""",
    "/imgredir": """<img src="/r2"><form action="/done" method="post"><label>Full name <input name="name"></label>
        <button>Submit</button></form>""",
    "/upload": """<form action="/done" method="post" enctype="multipart/form-data"><label>Full name <input name="name"></label>
        <label>Resume <input type="file" name="cv" id="cv"></label><button>Submit</button></form>""",
    "/upload2": None,  # same form as /upload, at a new address (set below)
    "/radio": """<form action="/done" method="post"><label>Full name <input name="name"></label>
        <fieldset><legend>Willing to relocate?</legend><label><input type="radio" name="rel" value="yes"> Yes</label>
        <label><input type="radio" name="rel" value="no"> No</label></fieldset><button>Submit</button></form>""",
    "/loop": "<script>setTimeout(()=>{while(true){}},200)</script><p>loading</p>",
    "/late": """<div id=x></div><script>setTimeout(()=>{x.innerHTML='<form action="/done" method="post">'
        + '<label>Full name <input name=name></label><button>Submit</button></form>'},2500)</script>""",
}

PAGES["/upload2"] = PAGES["/upload"]


class _H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.server.gets.append(self.path)
        if self.path == "/r2":  # an image that redirects to an internal host
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{self.server.server_port}/secret-img")
            self.end_headers()
            return
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{self.server.server_port}/consent")
            self.end_headers()
            return
        body = PAGES.get(self.path, "<p>Thank you for applying</p>").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.server.posts.append(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        self.server.bodies.append(self.rfile.read(n) if n else b"")
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(b"<p>Thank you for applying</p>")


def _server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    srv.posts, srv.gets, srv.bodies = [], [], []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _tiny_pdf(path: Path, lines: list[str]) -> None:
    """A real one-page PDF with text, written by hand (no PDF library needed)."""
    body = "BT /F1 10 Tf 40 800 Td 12 TL " + " ".join(f"({l}) '" for l in lines) + " ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(body)} >>\nstream\n{body}\nendstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    path.write_bytes(out.encode("latin-1"))


def text(sent) -> str:
    return Flam.show(sent)


async def main():
    import net_guard
    from bot import handlers

    srv = _server()
    base = f"http://127.0.0.1:{srv.server_port}"

    # Only 127.0.0.1 counts as "public" here, so localhost stands in for an internal host.
    real = net_guard.is_public_host

    async def only_127(host):
        return host == "127.0.0.1" or (host != "localhost" and await real(host))
    bot = await Flam.start(user_id=301)
    net_guard.is_public_host = only_127
    net_guard._cache.clear()

    # queue: no profile is "pause", not "skip everything"
    bot.queue_path.write_text(
        "﻿status\tadded\tkind\tcompany\trole\turl\tlocation\tpay\tnote\n"     # BOM, as Excel writes it
        f"queued\t2026-12-01\tform\tA\tR\t{base}/short\t\t\t\n"
        f"queued\t2026-12-01\tform\tB\tR\t{base}/short\t\t\t\n", encoding="utf-8")
    out = text(await bot.say("/jobs"))
    assert "2 job(s)" in out and "Queue paused" in out, out
    from bot import job_queue
    assert [r["status"] for r in job_queue.load()] == ["queued", "queued"]
    job_queue.set_status(f"{base}/short", "sent")  # duplicate URLs: only the first row changes
    assert [r["status"] for r in job_queue.load()] == ["sent", "queued"]

    # access: strangers and group chats get nothing
    assert await bot.say("/profile", from_user=999) == []

    # commands: unknown gets a hint, /help works
    assert "/help" in text(await bot.say("/helpme"))
    assert "applies to jobs" in text(await bot.say("/help"))

    # /upload: a link or "hi" is not a resume, and flam keeps waiting for the real one
    await bot.say("/upload")
    assert "doesn't look like a resume" in text(await bot.say("https://boards.greenhouse.io/acme/jobs/1"))
    assert "doesn't look like a resume" in text(await bot.say("hi"))
    assert "Resume saved" in text(await bot.say(RESUME_TEXT))

    # the Space keeps resumes on another disk, where renames fail (Errno 18): upload must still work
    import errno
    import os as _os
    import tempfile
    real_rename, real_replace = _os.rename, _os.replace

    def cross_device(src, dst, *a, **k):
        raise OSError(errno.EXDEV, "Invalid cross-device link")
    pdf = Path(tempfile.mkdtemp()) / "resume.pdf"
    _tiny_pdf(pdf, RESUME_TEXT.replace("(", "").replace(")", "").split("\n") + ["x" * 60] * 3)
    _os.rename = _os.replace = cross_device
    try:
        await bot.say("/upload")
        assert "Resume saved" in text(await bot.send_pdf(pdf)), "PDF upload broke across disks"
    finally:
        _os.rename, _os.replace = real_rename, real_replace
    assert (handlers.DATA_DIR / "resume_1.pdf").exists()

    # LinkedIn: the profile's own "Save to PDF" goes to LinkedIn, not over the resume
    li = pdf.with_name("Profile.pdf")
    _tiny_pdf(li, ["Jane Doe", "linkedin.com/in/jane-doe", "About", "I build tools that cut manual work."] + ["Experience at Acme " * 4] * 3)
    await bot.say("/linkedin")
    assert "LinkedIn saved" in text(await bot.send_pdf(li))
    prof = text(await bot.say("/profile"))
    assert "LinkedIn linkedin.com/in/jane-doe" in prof and "Resume (" in prof, prof

    # /fact: multi-word keys, reserved keys, honest removal
    assert "notice_period" in text(await bot.say("/fact notice period 30 days"))
    out = text(await bot.say("/fact notice period Immediate, expected_ctc 12-15 LPA, location Noida, India"))
    assert "notice_period" in out and "expected_ctc" in out and "Noida, India" in out, out
    assert "come from your resume" in text(await bot.say("/fact skills Go"))
    assert "no fact called" in text(await bot.say("/fact nokey -"))
    assert "isn't a GitHub username" in text(await bot.say("/update_github bad_user!"))

    # a required consent box blocks the browser: not "applied", and a retry is allowed
    await bot.say(f"apply here {base}/consent")
    await bot.say("/approve")                       # warns about the empty consent box
    out = text(await bot.say("/approve"))
    assert "didn't accept it" in out and "/done" not in srv.posts, out
    assert "Already applied" not in text(await bot.say(f"apply here {base}/consent"))
    await bot.say("/cancel")

    # redirects to a non-public host are blocked
    out = text(await bot.say(f"apply here {base}/redirect"))
    assert "Couldn't prepare" in out, out

    # pop-ups and WebSockets to a non-public host never connect
    await bot.say(f"apply here {base}/sneaky")
    await asyncio.sleep(2)
    assert not any("secret" in g for g in srv.gets), srv.gets
    await bot.say("/cancel")

    # 150 fields: capped, and the user is told
    out = text(await bot.say(f"apply here {base}/big"))
    assert "This form has 150 fields" in out, out
    await bot.say("/cancel")

    # maxlength: /edit over the limit is refused; a huge /edit can't crash the reply
    await bot.say(f"apply here {base}/short")
    assert "at most 20" in text(await bot.say("/edit 2 " + "x" * 30))
    assert "updated to" in text(await bot.say("/edit 1 " + "<&>" * 2000))
    await bot.say("/cancel")

    # a form that appears a few seconds after load is found
    out = text(await bot.say(f"apply here {base}/late"))
    assert "Preview" in out, out
    await bot.say("/cancel")

    # a job description page: flam follows the site's own Apply link to the form
    srv.gets.clear()
    out = text(await bot.say(f"apply here {base}/jd"))
    assert "Preview" in out and "/short" in srv.gets, out
    await bot.say("/cancel")

    # a page that freezes the browser gives up instead of hanging the bot
    handlers._FILL_TIMEOUT = 8
    out = text(await asyncio.wait_for(bot.say(f"apply here {base}/loop"), 60))
    assert "took too long" in out, out

    # long previews are split without breaking <pre> or &entities;
    parts = handlers._split_block("<pre>" + ("a &amp; b " * 1200) + "</pre>")
    assert len(parts) > 1 and all(p.startswith("<pre>") and p.endswith("</pre>") for p in parts)
    assert all(len(p) <= handlers._MAX_MSG for p in parts)
    assert not any(p.endswith("&am</pre>") or p.endswith("&</pre>") for p in parts)

    srv.shutdown()
    print("ALL USER FLOWS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
