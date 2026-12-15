"""
Talk to flam the way a Telegram user would, without Telegram.

Drives the real handlers with fake Update/Message objects and records every reply, so
you can script a conversation and read back what flam said. Everything runs against a
throwaway database, data dir and queue (nothing touches your real profile or tracker).

    from tests.harness import Flam
    async def main():
        bot = await Flam.start(user_id=101)          # pick a unique id per parallel run
        print(await bot.say("/start"))
        print(await bot.send_pdf("resume.pdf", caption="my resume"))
        print(bot.queue_path)                         # write TSV rows here to test /jobs
    asyncio.run(main())

Options (keyword args to Flam.start):
  user_id      Telegram user id of the "user" (default 101). Also the chat id.
  allowed      ALLOWED_TELEGRAM_IDS value (default: str(user_id)). Use "" to test an empty allowlist.
  llm          True to load GROQ_API_KEY from secrets/.env (real model calls, free tier, go easy).
  local_pages  True to let the browser open 127.0.0.1 so you can serve your own test pages.
               Only loopback is unlocked, and only inside this process.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


@dataclass
class Sent:
    kind: str            # "text" | "photo" | "document"
    text: str            # message text or caption
    edits: list[str] = field(default_factory=list)
    deleted: bool = False
    parse_mode: Any = None
    payload: Any = None  # photo bytes / file object name

    @property
    def final(self) -> str:
        return "[deleted] " if self.deleted else (self.edits[-1] if self.edits else self.text)


class _Msg:
    def __init__(self, log: list[Sent], text: str = "", caption: str = "", photo=None, document=None):
        self._log, self.text, self.caption, self.photo, self.document = log, text, caption, photo, document
        self.date = None  # like Telegram's send time; tests set it to simulate an old message
        self._sent: Optional[Sent] = None

    async def reply_text(self, text, parse_mode=None, **_):
        _check_html(text, parse_mode)
        s = Sent("text", text, parse_mode=parse_mode)
        self._log.append(s)
        m = _Msg(self._log)
        m._sent = s
        return m

    async def edit_text(self, text, parse_mode=None, **_):
        _check_html(text, parse_mode)
        self._sent.edits.append(text)

    async def delete(self):
        self._sent.deleted = True


class _Chat:
    def __init__(self, cid: int, log: list[Sent]):
        self.id, self._log = cid, log

    async def send_photo(self, photo=None, caption="", parse_mode=None, **_):
        data = photo.read() if hasattr(photo, "read") else photo
        self._log.append(Sent("photo", caption or "", parse_mode=parse_mode, payload=len(data or b"")))

    async def send_document(self, document=None, filename="", caption="", **_):
        self._log.append(Sent("document", caption or "", payload=filename))


class _File:
    def __init__(self, path: Optional[Path] = None, data: Optional[bytes] = None):
        self._path, self._data = path, data

    async def download_to_drive(self, dest: str):
        shutil.copyfile(self._path, dest) if self._path else Path(dest).write_bytes(self._data or b"")

    async def download_as_bytearray(self):
        return bytearray(self._data if self._data is not None else self._path.read_bytes())


def _check_html(text: str, mode) -> None:
    """Telegram rejects messages over 4096 chars; flag it like the real API would."""
    if len(text) > 4096:
        from telegram.error import BadRequest
        raise BadRequest("Message is too long")


class Flam:
    def __init__(self, user_id: int, tmp: Path):
        self.user_id, self.tmp = user_id, tmp
        self.log: list[Sent] = []
        self.queue_path = tmp / "flam-queue.tsv"

    @classmethod
    async def start(cls, user_id: int = 101, allowed: Optional[str] = None, llm: bool = False,
                    local_pages: bool = False) -> "Flam":
        tmp = Path(tempfile.mkdtemp(prefix=f"flam-harness-{user_id}-"))
        os.environ.update({
            "DATABASE_URL": f"sqlite+aiosqlite:///{tmp}/flam.db",
            "FLAM_DATA_DIR": str(tmp / "data"),
            "FLAM_QUEUE_PATH": str(tmp / "flam-queue.tsv"),
            "CAREER_OPS_DIR": str(tmp / "career-ops"),   # no merge-tracker.mjs here, so tracker logging is skipped
            "ALLOWED_TELEGRAM_IDS": str(user_id) if allowed is None else allowed,
        })
        os.environ.pop("GROQ_API_KEY", None)
        if llm:
            from dotenv import dotenv_values
            key = dotenv_values(_ROOT / "secrets" / ".env").get("GROQ_API_KEY")
            if key:
                os.environ["GROQ_API_KEY"] = key
        import egress_proxy
        egress_proxy._test_allow.add("127.0.0.1")  # tests serve their pages from here
        if local_pages:
            egress_proxy._test_allow.add("localhost")
            import net_guard
            real = net_guard.is_public_host

            async def allow_loopback(host: str) -> bool:
                return host in ("127.0.0.1", "localhost") or await real(host)
            net_guard.is_public_host = allow_loopback

        from db.session import create_tables, init_db
        from bot import handlers
        from custom_page.executor import CustomPageExecutor
        from email_service.router import EmailApplicationService
        from executor.form_executor import FormExecutor
        from generator.answer_generator import AnswerGenerator

        handlers.DATA_DIR = tmp / "data"
        handlers.TMP_DIR = tmp / "temp"
        init_db(os.environ["DATABASE_URL"])
        await create_tables()
        handlers.set_executor(FormExecutor())
        handlers.set_custom_page_executor(CustomPageExecutor())
        handlers.set_email_service(EmailApplicationService())
        handlers.set_generator(AnswerGenerator())
        return cls(user_id, tmp)

    def _update(self, msg: _Msg, from_user: Optional[int]) -> Any:
        uid = self.user_id if from_user is None else from_user
        chat = _Chat(self.user_id, self.log)
        chat.type = "private"
        return SimpleNamespace(effective_message=msg, effective_chat=chat,
                               effective_user=SimpleNamespace(id=uid),
                               edited_message=msg if getattr(msg, "edited", False) else None)

    async def _dispatch(self, msg: _Msg, from_user: Optional[int]) -> list[Sent]:
        from bot import handlers
        start = len(self.log)
        update = self._update(msg, from_user)
        ctx = SimpleNamespace(args=[])
        text = msg.text or ""
        if msg.photo:
            await handlers.handle_photo(update, ctx)
        elif msg.document:
            await handlers.handle_document(update, ctx)
        elif text.startswith("/"):
            # Like python-telegram-bot: "/cmd@botname args"; unknown commands get no reply at all.
            name, *args = text[1:].split()
            name = name.split("@")[0].lower()
            fn = handlers._COMMANDS.get(name, handlers.handle_unknown)
            ctx.args = args
            await fn(update, ctx)
        else:
            await handlers.handle_message(update, ctx)
        return self.log[start:]

    async def say(self, text: str, from_user: Optional[int] = None, date=None, edited: bool = False) -> list[Sent]:
        """Send a text message or /command. Returns everything flam sent in response.
        date: when it was sent (default: now). edited: it arrives as an edit of an old message."""
        msg = _Msg(self.log, text=text)
        msg.date, msg.edited = date, edited
        return await self._dispatch(msg, from_user)

    async def send_pdf(self, path: str | Path, caption: str = "", file_name: Optional[str] = None,
                       mime: str = "application/pdf", from_user: Optional[int] = None) -> list[Sent]:
        p = Path(path)
        doc = SimpleNamespace(file_name=file_name if file_name is not None else p.name, mime_type=mime,
                              get_file=lambda: _aw(_File(path=p)))
        return await self._dispatch(_Msg(self.log, caption=caption, document=doc), from_user)

    async def send_photo(self, data: bytes, caption: str = "", from_user: Optional[int] = None) -> list[Sent]:
        photo = [SimpleNamespace(get_file=lambda: _aw(_File(data=data)))]
        return await self._dispatch(_Msg(self.log, caption=caption, photo=photo), from_user)

    @staticmethod
    def show(sent: list[Sent]) -> str:
        """Plain-text view of what the user would see."""
        from bot.handlers import _plain
        return "\n---\n".join(f"[{s.kind}] {_plain(s.final)}" for s in sent)


async def _aw(x):
    return x
