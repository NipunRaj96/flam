"""
Single entry point for every model call, routed across Groq and Gemini.

Routing is by what the call contains, not just by which model is "best":
- task="private" (default): anything with the user's resume, profile or answers.
  Groq first (it doesn't train on your data); Gemini only as backup when Groq is
  rate-limited, out of daily quota, or down.
- task="public": job posts and public GitHub READMEs. Gemini first (saves Groq's
  small daily quota for the private work), Groq as backup.
- task="vision": screenshots of job posts. Gemini first, Groq's Qwen as backup.

Each provider is tried with its own retry rules. A short "try again in 5s" waits;
a long one, a daily quota or an overloaded model puts that provider on a cooldown
and moves to the next. Model ids come from env at call time:
GROQ_MODEL, GROQ_VISION_MODEL, GEMINI_MODELS (comma-separated, tried in order).
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

import groq
import httpx

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "qwen/qwen3.8-27b"          # Groq: proven in tests/eval_prompts.py, reads images too
# Tried in order. Hydrogen is the only free Gemini 4 model but is often overloaded (503);
# the Flash models answered when it didn't. Override with GEMINI_MODELS=a,b,c.
DEFAULT_GEMINI_MODELS = "gemini-4-hydrogen,gemini-3.8-flash,gemini-3.5-flash-lite"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_THINKING_TOKENS = 2048  # Gemini 4 always thinks ("low" is the minimum) and it counts as output

_PUBLIC_FIRST = ("public", "vision")
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_cooldown: dict[str, float] = {}   # provider -> time it may be used again
_client: Optional[groq.AsyncGroq] = None
_http: Optional[httpx.AsyncClient] = None


@dataclass
class Provider:
    name: str   # "groq" | "gemini"
    model: str

    @property
    def key(self) -> str:
        return f"{self.name}:{self.model}"


class DailyLimitError(RuntimeError):
    """Every available model is out of free quota for now."""
    def __init__(self, wait_seconds: float):
        self.wait_seconds = wait_seconds
        hours = max(1, round(wait_seconds / 3600))
        super().__init__(f"Out of free AI quota for today. It resets in about {hours} hour(s).")


class _CallError(Exception):
    """A provider failure, classified so the router knows whether to wait, skip or give up."""
    def __init__(self, kind: str, wait: float, detail: str):
        super().__init__(f"{kind}: {detail[:300]}")
        self.kind, self.wait = kind, wait   # kind: limit | overloaded | bad_request | other


def has_llm() -> bool:
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY"))


def text_model() -> str:
    return os.getenv("GROQ_MODEL", DEFAULT_MODEL)


def strip_reasoning(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def route(task: str) -> list[Provider]:
    """Providers to try for a task, in order, skipping ones without a key."""
    groq_p = [Provider("groq", os.getenv("GROQ_VISION_MODEL") or text_model() if task == "vision" else text_model())]
    gem_p = [Provider("gemini", m.strip()) for m in os.getenv("GEMINI_MODELS", DEFAULT_GEMINI_MODELS).split(",") if m.strip()]
    order = gem_p + groq_p if task in _PUBLIC_FIRST else groq_p + gem_p
    keys = {"groq": os.getenv("GROQ_API_KEY"), "gemini": os.getenv("GEMINI_API_KEY")}
    forced = os.getenv("FLAM_FORCE_PROVIDER")  # eval/testing: use only this provider
    return [p for p in order if keys[p.name] and (not forced or p.name == forced)]


async def chat(
    messages: list[dict[str, Any]],
    *,
    task: str = "private",
    temperature: float = 0.3,
    max_tokens: int = 700,
    json_mode: bool = False,
    model: Optional[str] = None,  # kept for callers that pin a Groq model
) -> str:
    providers = route(task)
    if model:
        providers = [Provider("groq", model)] + [p for p in providers if p.name != "groq"]
    if not providers:
        raise RuntimeError("No AI key configured (GROQ_API_KEY or GEMINI_API_KEY).")

    last: Optional[_CallError] = None
    limit_waits: list[float] = []
    for i, p in enumerate(providers):
        if _cooldown.get(p.key, 0) > time.time():
            limit_waits.append(_cooldown[p.key] - time.time())
            continue
        more_left = i < len(providers) - 1
        for attempt in range(3):
            try:
                text = await (_call_groq if p.name == "groq" else _call_gemini)(
                    p.model, messages, temperature, max_tokens, json_mode)
                logger.info("llm task=%s via %s", task, p.key)
                return strip_reasoning(text)
            except _CallError as exc:
                last = exc
                if exc.kind == "limit":
                    # short waits are worth it; long ones (or a daily cap) mean: use the next provider
                    if exc.wait <= (15 if more_left else 65) and attempt < 2:
                        await asyncio.sleep(exc.wait + 1)
                        continue
                    _cooldown[p.key] = time.time() + exc.wait
                    limit_waits.append(exc.wait)
                    logger.warning("%s rate-limited for %.0fs; trying the next model", p.key, exc.wait)
                    break
                if exc.kind == "overloaded":
                    if attempt == 0:
                        await asyncio.sleep(3)
                        continue
                    _cooldown[p.key] = time.time() + 120
                    break
                if exc.kind == "bad_request":
                    break
                if attempt < 2:
                    await asyncio.sleep(2 * (attempt + 1))
    if limit_waits and (last is None or last.kind == "limit"):
        raise DailyLimitError(min(limit_waits))
    raise RuntimeError(f"All AI providers failed for this request ({last})")


async def _call_groq(model: str, messages, temperature, max_tokens, json_mode) -> str:
    kwargs: dict[str, Any] = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):  # always reasons; reasoning counts against max_tokens
        kwargs["reasoning_effort"] = "low"
        kwargs["max_tokens"] = max_tokens + 1500
    try:
        resp = await _groq_client().chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""
    except groq.RateLimitError as exc:
        raise _CallError("limit", _wait_seconds(str(exc), 30), str(exc)) from exc
    except (groq.BadRequestError, groq.AuthenticationError, groq.NotFoundError, groq.PermissionDeniedError) as exc:
        raise _CallError("bad_request", 0, str(exc)) from exc
    except groq.InternalServerError as exc:
        raise _CallError("overloaded", 0, str(exc)) from exc
    except Exception as exc:
        raise _CallError("other", 0, str(exc)) from exc


async def _call_gemini(model: str, messages, temperature, max_tokens, json_mode) -> str:
    global _http
    if _http is None:
        _http = httpx.AsyncClient(timeout=120)
    body: dict[str, Any] = {
        "model": model, "messages": messages, "temperature": temperature,
        "max_tokens": max_tokens + GEMINI_THINKING_TOKENS, "reasoning_effort": "low",
    }
    # json_mode: Gemini's endpoint documents schemas, not plain JSON mode, so rely on the
    # prompt ("return a JSON object") and parse_json, which tolerates fences and prose.
    try:
        r = await _http.post(GEMINI_URL, json=body,
                             headers={"Authorization": f"Bearer {os.getenv('GEMINI_API_KEY', '')}"})
    except httpx.HTTPError as exc:
        raise _CallError("other", 0, repr(exc)) from exc
    if r.status_code == 200:
        choice = (r.json().get("choices") or [{}])[0]
        return (choice.get("message") or {}).get("content") or ""
    detail = r.text
    if r.status_code == 429:
        m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', detail)
        raise _CallError("limit", float(m.group(1)) if m else 60, detail)
    if r.status_code in (500, 502, 503, 504):
        raise _CallError("overloaded", 0, detail)
    raise _CallError("bad_request", 0, f"HTTP {r.status_code} {detail}")


def _groq_client() -> groq.AsyncGroq:
    global _client
    key = os.getenv("GROQ_API_KEY")
    if _client is None or _client.api_key != key:
        _client = groq.AsyncGroq(api_key=key)
    return _client


def _wait_seconds(text: str, default: float) -> float:
    """Parse Groq's "try again in 1h2m3.4s" / "20.5s"."""
    m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", text)
    if not m or not any(m.groups()):
        return default
    h, mi, s = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0)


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
    return await chat(messages, task="vision", temperature=0.0, max_tokens=2000)
