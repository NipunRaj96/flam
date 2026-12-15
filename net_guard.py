"""
Keeps flam's browser and link checks on the public internet.

Job links come from strangers' posts and the nightly search. On a server, a link to
127.0.0.1, 10.x, 169.254.169.254 (cloud metadata) and so on would let a post make flam
reach internal services. Browser requests, page-load redirect hops, pop-up windows,
WebSockets and httpx redirect hops are all checked here.
"""
from __future__ import annotations

import asyncio
import ipaddress
import re
from urllib.parse import urljoin, urlparse

_cache: dict[str, bool] = {}

# Chromium settings that close side doors the request router can't see.
_BROWSER_ARGS = ["--force-webrtc-ip-handling-policy=disable_non_proxied_udp",  # no STUN/UDP probes
                 "--disable-features=NetworkPrediction", "--dns-prefetch-disable"]
_PAGE_OPTS = {"service_workers": "block", "accept_downloads": False}  # workers' fetches could skip the router


async def is_public_host(host: str) -> bool:
    """True only if every address the host resolves to is a public one."""
    if host in _cache:
        return _cache[host]
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None)
        ok = bool(infos) and all(_public_ip(i[4][0]) for i in infos)
    except (OSError, ValueError):
        ok = False
    _cache[host] = ok  # ponytail: no TTL, and Chromium resolves again on its own (DNS rebinding);
    return ok          # an egress firewall on the host is the full fix


def _public_ip(raw: str) -> bool:
    ip = ipaddress.ip_address(raw.split("%")[0])
    if ip.version == 6:
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif int(ip) < 2 ** 32:  # IPv4-compatible (::a9fe:a9fe is 169.254.169.254)
            ip = ipaddress.ip_address(int(ip))
        elif ip in ipaddress.ip_network("64:ff9b::/96"):  # NAT64 wraps an IPv4 address
            ip = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
    return ip.is_global


async def is_public_url(url: str) -> bool:
    p = urlparse(url)
    return p.scheme in ("http", "https") and bool(p.hostname) and await is_public_host(p.hostname)


async def guard_page(page) -> None:
    """Guard the page's whole browser context, so pop-ups and WebSockets are covered too."""
    ctx = page.context

    async def _route(route):
        req = route.request
        url = req.url
        if urlparse(url).scheme not in ("http", "https"):
            return await route.continue_()
        if not await is_public_url(url):
            return await route.abort("blockedbyclient")
        # Fetch without following redirects, so every hop (page loads, images, scripts, fetch())
        # comes back through here. Playwright's continue_() would follow redirects unchecked.
        try:
            resp = await route.fetch(max_redirects=0)
        except Exception:
            return await route.abort("failed")
        loc = resp.headers.get("location")
        if 300 <= resp.status < 400 and loc and not await is_public_url(urljoin(url, loc)):
            return await route.abort("blockedbyclient")
        await route.fulfill(response=resp)

    await ctx.route("**/*", _route)

    async def _ws(ws):
        if await is_public_url(re.sub(r"^ws", "http", ws.url)):
            ws.connect_to_server()
        else:
            await ws.close()

    await ctx.route_web_socket(re.compile(".*"), _ws)


async def check_redirect(request) -> None:
    """httpx request hook: refuse redirect hops to non-public hosts."""
    if not await is_public_url(str(request.url)):
        raise ValueError(f"blocked non-public host: {request.url.host}")
