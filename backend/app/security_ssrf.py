"""Shared outbound URL / SSRF validator and safe redirect-validating HTTP fetcher."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx


class SSRFBlockedError(ValueError):
    """Raised when an outbound URL violates SSRF safety rules."""


_METADATA_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
        "instance-data.ec2.internal",
    }
)

_METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("169.254.170.2"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_TEMPLATE_VAR_RE = re.compile(r"\{\{[^}]+\}\}")


def _unwrap_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _is_ip_blocked(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, *, allow_private: bool) -> bool:
    ip = _unwrap_ip(ip)
    # Cloud metadata, link-local (169.254.0.0/16, fe80::/10), multicast, unspecified (0.0.0.0, ::)
    # are ALWAYS blocked — even for admin LAN tools.
    if ip in _METADATA_IPS:
        return True
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
        return True
    if allow_private:
        # Admins may target loopback or RFC1918 LAN services, but still not reserved non-private ranges
        if ip.is_loopback or ip.is_private:
            return False
        if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
            return False
        if ip.is_reserved:
            return True
        return False

    # Non-private mode: only allow globally routable public IPs
    if ip.is_loopback or ip.is_private or ip.is_reserved:
        return True
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
        return True
    return False


def validate_outbound_url(url: str, allow_private: bool = False) -> str:
    """Validate an outbound HTTP(S) URL against SSRF targets (loopback/LAN/cloud metadata).

    Returns the normalized stripped URL if allowed, or raises SSRFBlockedError.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise SSRFBlockedError("URL 不能为空")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise SSRFBlockedError("仅允许 http:// 或 https:// 协议")

    host_raw = parsed.hostname
    if not host_raw:
        raise SSRFBlockedError("URL 缺少有效主机名")

    host = host_raw.strip().lower().rstrip(".")
    if not host:
        raise SSRFBlockedError("URL 缺少有效主机名")

    # Always block cloud metadata hostnames
    if host in _METADATA_HOSTS or host.endswith(".metadata.google.internal") or host.endswith(".metadata.goog"):
        raise SSRFBlockedError(f"禁止访问云元数据主机: {host}")

    # Block obvious local/internal hostnames when private targets are disallowed
    if not allow_private and (
        host in ("localhost", "localhost.localdomain")
        or host.endswith(".localhost")
        or host.endswith(".local")
        or host.endswith(".internal")
    ):
        raise SSRFBlockedError(f"禁止访问本机或内网域名: {host}")

    # Check explicit IP literal first
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_ip_blocked(ip_literal, allow_private=allow_private):
            raise SSRFBlockedError(f"禁止访问受限 IP 地址: {ip_literal}")
        return cleaned

    # Resolve DNS and verify EVERY returned address
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        if allow_private:
            # Admin LAN hostnames (e.g. *.local) may not resolve at config-save time
            return cleaned
        raise SSRFBlockedError(f"无法解析目标域名 {host}: {exc}") from exc

    if not infos:
        if not allow_private:
            raise SSRFBlockedError(f"目标域名无有效解析记录: {host}")
        return cleaned

    for info in infos:
        addr = info[4][0]
        # Strip IPv6 zone index if present (e.g. fe80::1%en0)
        addr_clean = addr.split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(addr_clean)
        except ValueError:
            continue
        if _is_ip_blocked(resolved_ip, allow_private=allow_private):
            raise SSRFBlockedError(f"目标域名 {host} 解析到受限地址 {resolved_ip}")

    return cleaned


async def validate_outbound_url_async(url: str, allow_private: bool = False) -> str:
    """Async wrapper around validate_outbound_url so DNS resolution never blocks the event loop."""
    return await asyncio.to_thread(validate_outbound_url, url, allow_private)


def validate_template_url(url_template: str, allow_private: bool = False) -> str:
    """Validate a URL that may contain {{placeholder}} template variables in path/query."""
    cleaned = (url_template or "").strip()
    if not cleaned:
        raise SSRFBlockedError("URL 不能为空")
    parsed_raw = urlparse(cleaned)
    if _TEMPLATE_VAR_RE.search(parsed_raw.scheme or "") or _TEMPLATE_VAR_RE.search(parsed_raw.netloc or ""):
        if not allow_private:
            raise SSRFBlockedError("普通用户不允许在协议或主机名中使用动态占位符")
    substituted = _TEMPLATE_VAR_RE.sub("placeholder", cleaned)
    validate_outbound_url(substituted, allow_private=allow_private)
    return cleaned


async def validate_template_url_async(url_template: str, allow_private: bool = False) -> str:
    return await asyncio.to_thread(validate_template_url, url_template, allow_private)


async def fetch_url_safe(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    allow_private: bool = False,
    max_redirects: int = 5,
    **kwargs: Any,
) -> httpx.Response:
    """Execute an HTTP request with follow_redirects=False and SSRF validation on every redirect hop."""
    current_url = await validate_outbound_url_async(url, allow_private=allow_private)
    current_method = method.upper()
    req_kwargs = dict(kwargs)
    req_kwargs.pop("follow_redirects", None)

    for _ in range(max_redirects + 1):
        resp = await client.request(current_method, current_url, follow_redirects=False, **req_kwargs)
        if resp.is_redirect and "location" in resp.headers:
            next_url = urljoin(current_url, resp.headers["location"])
            next_url = await validate_outbound_url_async(next_url, allow_private=allow_private)
            prev_origin = (urlparse(current_url).scheme, urlparse(current_url).netloc)
            next_origin = (urlparse(next_url).scheme, urlparse(next_url).netloc)
            if prev_origin != next_origin and "headers" in req_kwargs and isinstance(req_kwargs["headers"], dict):
                # Strip sensitive headers on cross-origin redirect
                req_kwargs["headers"] = {
                    k: v
                    for k, v in req_kwargs["headers"].items()
                    if k.lower() not in ("authorization", "cookie", "x-goog-api-key")
                }
            if resp.status_code == 303 or (resp.status_code in (301, 302) and current_method == "POST"):
                current_method = "GET"
                req_kwargs.pop("json", None)
                req_kwargs.pop("content", None)
                req_kwargs.pop("data", None)
            await resp.aclose()
            current_url = next_url
            continue
        return resp

    raise SSRFBlockedError(f"重定向次数超过上限 ({max_redirects})")
