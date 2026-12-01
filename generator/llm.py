"""
Single entry point for every Groq call (text, JSON and image).

- One cached client instead of a new one per call.
- Model ids are read at call time, so values in secrets/.env always apply.
- Retries transient failures; never retries a bad request or bad key.
- Strips any <think> block a reasoning model might emit.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from typing import Any, Optional

import groq

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "qwen/qwen3.8-27b"
# Groq's free tier caps each model at ~200k tokens a day (about 8 applications). Set
# GROQ_FALLBACK_MODEL to switch models when that runs out. Off by default: in tests,
# openai/gpt-oss-120b invented tests, tools and employers that Qwen didn't, so running out
# and asking the user is safer than a confident wrong answer.
FALLBACK_MODEL = ""
_exhausted_until: dict[str, float] = {}

_client: Optional[groq.AsyncGroq] = None
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_NO_RETRY = (groq.BadRequestError, groq.AuthenticationError, groq.NotFoundError)


def has_llm() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def text_model() -> str:
    main = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    if _exhausted_until.get(main, 0) > time.time():
        return os.getenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL)
    return main


def vision_model() -> str:
    # The default model reads images too; override only if you want a different one.
    return os.getenv("GROQ_VISION_MODEL") or os.getenv("GROQ_MODEL", DEFAULT_MODEL)  # the fallback can't read images


def _get_client() -> groq.AsyncGroq:
    global _client
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    if _client is None or _client.api_key != key:
        _client = groq.AsyncGroq(api_key=key)
    return _client


def strip_reasoning(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


async def chat(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.3,
    max_tokens: int = 700,
    json_mode: bool = False,
    model: Optional[str] = None,
) -> str:
    kwargs: dict[str, Any] = dict(
        model=model or text_model(),
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    _fit_reasoning_model(kwargs)

    client = _get_client()
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            resp = await client.chat.completions.create(**kwargs)
            return strip_reasoning(resp.choices[0].message.content or "")
        except _NO_RETRY:
            raise
        except Exception as exc:  # network, rate limit, 5xx
            last_exc = exc
            if _is_daily_limit(exc) and model is None and text_model_fallback() and kwargs["model"] != text_model_fallback():
                # Out of tokens for today on this model: switch now instead of waiting hours.
                _exhausted_until[kwargs["model"]] = time.time() + _wait_seconds(exc, default=3600)
                logger.warning("Daily token limit hit on %s; using %s until it resets", kwargs["model"], text_model())
                kwargs["model"] = text_model()
                _fit_reasoning_model(kwargs)
                continue
            if _is_daily_limit(exc) and _wait_seconds(exc, 3600) > 90:
                raise DailyLimitError(_wait_seconds(exc, 3600)) from exc  # waiting won't help today
            if attempt < 4:
                await asyncio.sleep(_retry_delay(exc, attempt))
    assert last_exc is not None
    raise last_exc


class DailyLimitError(RuntimeError):
    """The free AI quota for today is used up."""
    def __init__(self, wait_seconds: float):
        self.wait_seconds = wait_seconds
        hours = max(1, round(wait_seconds / 3600))
        super().__init__(f"Out of free AI quota for today. It resets in about {hours} hour(s).")


def _fit_reasoning_model(kwargs: dict) -> None:
    """gpt-oss models think before answering and the thinking counts against max_tokens."""
    if kwargs["model"].startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"
        kwargs["max_tokens"] = kwargs["max_tokens"] + 1500


def text_model_fallback() -> str:
    return os.getenv("GROQ_FALLBACK_MODEL", FALLBACK_MODEL)


def _is_daily_limit(exc: Exception) -> bool:
    s = str(exc)
    return "per day" in s or "(TPD)" in s or "(RPD)" in s


def _wait_seconds(exc: Exception, default: float) -> float:
    """Parse Groq's "try again in 1h2m3.4s" / "20.5s"."""
    m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", str(exc))
    if not m or not any(m.groups()):
        return default
    h, mi, s = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0)


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Groq's free tier allows few tokens per minute and says how long to wait ("try again in 20.5s")."""
    if "try again in" in str(exc):
        return min(_wait_seconds(exc, 2.0) + 1, 65)
    return 2.0 * (attempt + 1)


def parse_json(text: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences and stray prose."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except ValueError:
        pass
    m = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError("No JSON found in model reply")


async def chat_json(messages: list[dict[str, Any]], **kw: Any) -> Any:
    return parse_json(await chat(messages, json_mode=True, **kw))


async def read_image_text(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    """Transcribe all visible text in an image (a screenshot of a job post)."""
    b64 = base64.b64encode(image_bytes).decode()
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": (
                "This is a screenshot of a job posting or a hiring message. "
                "Transcribe ALL the text in it exactly as written, including email addresses, "
                "links, names and any instructions to applicants. Keep line breaks. "
                "Output only the transcription."
            )},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ],
    }]
    return await chat(messages, model=vision_model(), temperature=0.0, max_tokens=2000)
