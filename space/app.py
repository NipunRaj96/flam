"""
Hugging Face Space entry point.

Runs the flam Telegram bot in a background thread and serves a tiny Gradio status page
on port 7860, which UptimeRobot pings so the Space doesn't go to sleep.

Everything that must survive a restart lives in the storage bucket mounted at /data:
the database, the saved resume PDF and the job queue from career-ops.
"""
import asyncio
import os
import subprocess
import sys
import threading
from datetime import datetime

DATA = os.getenv("FLAM_STORAGE", "/data")
os.makedirs(DATA, exist_ok=True)
os.environ.setdefault("DATABASE_URL", f"sqlite+aiosqlite:///{DATA}/flam.db")
os.environ.setdefault("FLAM_DATA_DIR", f"{DATA}/resumes")
os.environ.setdefault("FLAM_QUEUE_PATH", f"{DATA}/flam-queue.tsv")

# Chromium isn't in the base image; download it once per container start.
subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=False)

import gradio as gr  # noqa: E402
import spaces  # noqa: E402  (preinstalled on ZeroGPU hardware)

from bot import job_queue  # noqa: E402
from bot.main import main  # noqa: E402

started = datetime.utcnow()
_error: list[str] = []


def _run_bot() -> None:
    try:
        asyncio.run(main())
    except BaseException as exc:  # keep the page up so the error is visible
        _error.append(type(exc).__name__)  # details stay in the Space logs, not on the page


threading.Thread(target=_run_bot, daemon=True).start()


def status() -> str:
    state = f"❌ bot stopped ({_error[-1]}), see the Space logs" if _error else "✅ bot running"
    return f"{state}\nup since {started:%d %b %H:%M} UTC\njobs queued: {len(job_queue.queued())}"


@spaces.GPU
def _zerogpu_stub() -> None:
    """Never called. Free Gradio Spaces run on ZeroGPU, which refuses to start an app
    without at least one @spaces.GPU function; flam itself needs no GPU."""


with gr.Blocks(title="flam") as demo:
    gr.Markdown("### flam")
    out = gr.Textbox(value=status, label="Status", lines=3, every=60)

demo.launch(server_name="0.0.0.0", server_port=7860)
