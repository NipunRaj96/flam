"""
Keeps flam's browser and link checks on the public internet.

Job links come from strangers' posts and the nightly search. On a server, a link to
127.0.0.1, 10.x, 169.254.169.254 (cloud metadata) and so on would let a post make flam
reach internal services. Every browser request and every redirect hop is checked here.
"""
from __future__ import annotations

import asyncio
import ipaddress
from urllib.parse import urlparse

_cache: dict[str, bool] = {}


async def is_public_host(host: str) -> bool:
    """True only if every address the host resolves to is a public one."""
    if host in _cache:
        return _cache[host]
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None)
        ok = bool(infos) and all(ipaddress.ip_address(i[4][0].split("%")[0]).is_global for i in infos)
    except (OSError, ValueError):
        ok = False
    _cache[host] = ok  # ponytail: no TTL, fine for a single-user bot's lifetime
    return ok


async def is_public_url(url: str) -> bool:
    p = urlparse(url)
    return p.scheme in ("http", "https") and bool(p.hostname) and await is_public_host(p.hostname)


async def guard_page(page) -> None:
    """Abort any request from this page (navigation, redirects, scripts, XHR) to a non-public host."""
    async def _route(route):
        url = route.request.url
        if urlparse(url).scheme in ("http", "https") and not await is_public_url(url):
            await route.abort("blockedbyclient")
        else:
            await route.continue_()
    await page.route("**/*", _route)


async def check_redirect(request) -> None:
    """httpx request hook: refuse redirect hops to non-public hosts."""
    if not await is_public_url(str(request.url)):
        raise ValueError(f"blocked non-public host: {request.url.host}")
