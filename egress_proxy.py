"""
A tiny local HTTP/CONNECT proxy that Chromium sends all its traffic through.

Why: net_guard checks a host's addresses in Python, but Chromium resolves the name again on its
own. A host with a 0-second DNS TTL can pass the check, then point at 169.254.169.254 or 10.x
while the page is still open (DNS rebinding). Here each connection resolves the host once,
checks every address, and connects to that exact IP, so what was checked is what is used.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from net_guard import _public_ip

logger = logging.getLogger(__name__)

_test_allow: set[str] = set()   # tests add "127.0.0.1" to reach their local pages
_BLOCKED = b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
_BAD = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"


async def pin(host: str) -> Optional[str]:
    """The one IP to connect to, or None when any address of the host isn't public."""
    host = host.strip("[]")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    except (OSError, ValueError):
        return None
    ips = [i[4][0] for i in infos]
    if not ips:
        return None
    if host in _test_allow or all(_public_ip(ip) for ip in ips):
        return ips[0]
    return None


def _split_host_port(hp: str, default: int) -> tuple[str, int]:
    if hp.startswith("["):  # [::1]:443
        host, _, rest = hp[1:].partition("]")
        return host, int(rest[1:]) if rest.startswith(":") else default
    host, sep, port = hp.rpartition(":")
    return (host, int(port)) if sep and port.isdigit() else (hp, default)


async def _pipe(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError, OSError):
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


async def _handle(cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
    try:
        head = await asyncio.wait_for(cr.readuntil(b"\r\n\r\n"), 15)
    except Exception:
        cw.close()
        return
    try:
        line, *headers = head.decode("latin-1").split("\r\n")
        method, target, version = line.split(" ", 2)
        if method.upper() == "CONNECT":
            host, port = _split_host_port(target, 443)
            rest = b""
        else:  # absolute-form: GET http://host:port/path HTTP/1.1
            if not target.lower().startswith("http://"):
                raise ValueError("not an absolute http URL")
            hp, _, path = target[7:].partition("/")
            host, port = _split_host_port(hp, 80)
            kept = [h for h in headers if h and not h.lower().startswith(("proxy-", "connection:", "keep-alive:"))]
            # Connection: close, so the browser opens a fresh (checked) connection for its next request
            rest = (f"{method} /{path} {version}\r\n" + "\r\n".join(kept + ["Connection: close"]) + "\r\n\r\n").encode("latin-1")
    except Exception:
        cw.write(_BAD)
        cw.close()
        return

    ip = await pin(host)
    if ip is None:
        logger.info("Proxy blocked a connection to a non-public host")
        cw.write(_BLOCKED)
        cw.close()
        return
    try:
        ur, uw = await asyncio.wait_for(asyncio.open_connection(ip, port), 15)
    except Exception:
        cw.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        cw.close()
        return
    if method.upper() == "CONNECT":
        cw.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await cw.drain()
    else:
        uw.write(rest)
        await uw.drain()
    await asyncio.gather(_pipe(cr, uw), _pipe(ur, cw))


_server: Optional[asyncio.AbstractServer] = None


async def start() -> str:
    """Start the proxy once per process; returns its address for chromium.launch(proxy=...)."""
    global _server
    if _server is None:
        _server = await asyncio.start_server(_handle, "127.0.0.1", 0)
    port = _server.sockets[0].getsockname()[1]
    return f"http://127.0.0.1:{port}"


def launch_options(proxy: str) -> dict:
    # <-loopback> sends 127.0.0.1/localhost through the proxy too (Chromium skips them by default)
    return {"proxy": {"server": proxy, "bypass": "<-loopback>"}}
