"""Shared IP, secret, and endpoint validation helpers for local_ai_prompt_toolkit."""

from __future__ import annotations

import ipaddress
import re
import socket
import urllib.error
import urllib.request
from urllib.parse import urlparse, urlsplit

_LOCAL_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)

IPV4_TOKEN_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
IPV6_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9:])"
    r"((?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?:\.\d{1,3}){0,3}|::ffff:\d{1,3}(?:\.\d{1,3}){3})"
    r"(?![A-Za-z0-9:])"
)
_URL_RE = re.compile(r"\b((?:https?|socks4a?|socks5h?)://[^\s'\"<>]+)", re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]{0,15}://)([^/\s@?#]+@)")
_AUTH_HEADER_RE = re.compile(
    r"("
    r"\b(?:Proxy-)?Authorization[\"']?\s*:\s*[\"']?(?:(?:Bearer|Basic|Token|ApiKey|Api-Key)\s+)?"
    r"|\b(?:X-Goog-Api-Key|X-Api-Key|Api-Key)[\"']?\s*:\s*[\"']?"
    r"|\bBearer\s+"
    r"|\b(?:Basic|Token)\s+(?=(?-i:[A-Za-z0-9._~+/=-]*(?:[\d_~+/=-]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))"
    r")"
    r"(?!(?:Bearer|Basic|Token|ApiKey|Api-Key)\s+\[REDACTED\b|\[REDACTED\b)"
    r"([A-Za-z0-9._~+/=-]{4,})",
    re.IGNORECASE,
)
_CLI_SECRET_RE = re.compile(
    r"("
    r"--?(?:x[-_]goog[-_]api[-_]key|x[-_]api[-_]key|api[-_]?key|apikey|client[_-]?secret|access[_-]?token|refresh[_-]?token|auth[_-]?token|secret[_-]?key|token|password|passwd|pwd|pass|secret)\s*(?:=|\s+)\s*[\"']?"
    r"|\b(?:x[-_]goog[-_]api[-_]key|x[-_]api[-_]key|api[-_]?key|apikey|client[_-]?secret|access[_-]?token|refresh[_-]?token|auth[_-]?token|secret[_-]?key|token|password|passwd|pwd|pass|secret)[\"']?\s*[:=]\s*[\"']?"
    r")"
    r"(?!\[REDACTED\b)([^\s'\",;]+)",
    re.IGNORECASE,
)
_TOKEN_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_-])("
    r"github_pat_[A-Za-z0-9_]{12,}"
    r"|gh[pousr]_[A-Za-z0-9_]{12,}"
    r"|sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{12,}"
    r"|AIza[0-9A-Za-z_-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|SG\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}"
    r"|xox[baprs]-[A-Za-z0-9-]{12,}"
    r"|gsk_[A-Za-z0-9_-]{12,}"
    r"|pplx-[A-Za-z0-9_-]{12,}"
    r"|nvapi-[A-Za-z0-9_-]{12,}"
    r"|hf_[A-Za-z0-9_-]{12,}"
    r"|csk-[A-Za-z0-9_-]{12,}"
    r"|AQ\.[A-Za-z0-9_-]{16,}"
    r")"
)
_LINUX_HOME_PATH_RE = re.compile(
    r"(/home/)(?!(?:<USER>|linuxbrew|\[REDACTED-USER\])(?:/|$))([^/\r\n\s\"']+)"
)
_WIN_USER_PATH_RE = re.compile(
    r"([A-Za-z]:[\\/]+Users[\\/]+)(?!Public(?:[\\/]|$)|Default(?:[\\/]|$)|All Users(?:[\\/]|$)|\[REDACTED-USER\])([^\\/:*?\"<>|\r\n]+)",
    re.IGNORECASE,
)


def is_local_ip(candidate: str) -> bool:
    """Return True if candidate parses as an explicitly allowed local/loopback/unspecified IP."""
    clean = candidate.strip()
    if "%" in clean:
        clean = clean.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(clean)
    except ValueError:
        return False
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    if addr.is_unspecified:
        return True
    return any(addr in net for net in _LOCAL_NETS)


def is_public_ipv4(candidate: str) -> bool:
    """Return True if candidate is a valid IPv4 address outside local CIDRs and 0.0.0.0."""
    try:
        addr = ipaddress.IPv4Address(candidate.strip())
    except ValueError:
        return False
    if addr.is_unspecified:
        return False
    return not any(addr in net for net in _LOCAL_NETS[:5])


def is_public_ip(candidate: str) -> bool:
    """Return True if candidate is a valid public IPv4 or IPv6 address."""
    clean = candidate.strip()
    if "%" in clean:
        clean = clean.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(clean)
    except ValueError:
        return False
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    if addr.is_unspecified:
        return False
    return not any(addr in net for net in _LOCAL_NETS)


def redact_public_ips(text: str) -> str:
    """Replace public IPv4 and IPv6 addresses with [REDACTED-IP] while keeping local CIDRs."""
    if not text:
        return text

    def _sub_v6(m: re.Match[str]) -> str:
        val = m.group(1)
        if val.count(":") < 2:
            return val
        return "[REDACTED-IP]" if is_public_ip(val) else val

    out = IPV6_TOKEN_RE.sub(_sub_v6, text)
    return IPV4_TOKEN_RE.sub(
        lambda m: "[REDACTED-IP]" if is_public_ipv4(m.group(1)) else m.group(1),
        out,
    )


def _sanitize_url_match(match: re.Match[str]) -> str:
    raw_url = match.group(1)
    try:
        parts = urlsplit(raw_url)
    except ValueError:
        return _URL_USERINFO_RE.sub(r"\1[REDACTED-SECRET]@", raw_url)

    scheme = parts.scheme
    host = parts.hostname or ""
    safe_host = "[REDACTED-IP]" if host and is_public_ip(host) else host
    if safe_host and ":" in safe_host and safe_host != "[REDACTED-IP]":
        safe_host = f"[{safe_host}]"

    netloc = ""
    if safe_host:
        prefix = "[REDACTED-SECRET]@" if (parts.username or parts.password) else ""
        port_str = f":{parts.port}" if parts.port is not None else ""
        netloc = f"{prefix}{safe_host}{port_str}"
    elif parts.netloc:
        netloc = _URL_USERINFO_RE.sub("[REDACTED-SECRET]@", parts.netloc)

    out = f"{scheme}://{netloc}{parts.path}"
    if parts.query:
        out += f"?{parts.query}"
    if parts.fragment:
        out += f"#{parts.fragment}"
    return out


def sanitize_ai_text(text: str) -> str:
    """Idempotently scrub URL userinfo, Bearer/API tokens, Windows user paths, and public IPs."""
    if not text:
        return text
    out = _URL_RE.sub(_sanitize_url_match, text)
    out = _URL_USERINFO_RE.sub(r"\1[REDACTED-SECRET]@", out)
    out = _AUTH_HEADER_RE.sub(r"\1[REDACTED-SECRET]", out)
    out = _CLI_SECRET_RE.sub(r"\1[REDACTED-SECRET]", out)
    out = _TOKEN_PREFIX_RE.sub("[REDACTED-SECRET]", out)
    out = _WIN_USER_PATH_RE.sub(r"\1[REDACTED-USER]", out)
    out = _LINUX_HOME_PATH_RE.sub(r"\1[REDACTED-USER]", out)
    return redact_public_ips(out)


_IMDS_NETS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.100.100.200/32"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fd00:ec2::254/128"),
    ipaddress.ip_network("::/128"),
)


def _is_blocked_imds_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    return any(addr in net for net in _IMDS_NETS)


def validate_http_endpoint(url: str) -> str:
    """Ensure Ollama/endpoint URL uses http(s) without control chars, metadata IMDS, or DNS rebinding SSRF."""
    low = url.lower()
    if any(ch in url for ch in ("\r", "\n", "\x00")) or "%0d" in low or "%0a" in low or "%00" in low:
        raise ValueError("Endpoint URL must not contain CR/LF/NUL control characters.")
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint URL scheme '{scheme or 'empty'}'; only http/https allowed.")
    if not parsed.hostname:
        raise ValueError("Endpoint URL must contain a valid hostname.")
    host = parsed.hostname.strip().rstrip(".").lower()
    if (
        host
        in {
            "metadata.google.internal",
            "metadata.goog",
            "instance-data",
            "metadata",
            "100.100.100.200",
        }
        or host.endswith((".internal", ".onion", ".localdomain", ".home.arpa"))
    ):
        raise ValueError("Blocked cloud metadata endpoint hostname under SSRF protection.")
    try:
        ip_obj = ipaddress.ip_address(host.split("%", 1)[0])
        if _is_blocked_imds_ip(ip_obj):
            raise ValueError("Blocked link-local IMDS/unspecified IP address under SSRF protection.")
        return parsed.geturl().rstrip("/")
    except ValueError as ip_exc:
        if "Blocked" in str(ip_exc):
            raise

    if host != "localhost":
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
        except OSError:
            infos = []
        for info in infos:
            raw_addr = str(info[4][0]).split("%", 1)[0]
            try:
                resolved = ipaddress.ip_address(raw_addr)
            except ValueError:
                continue
            if _is_blocked_imds_ip(resolved):
                raise ValueError("Blocked hostname resolving to link-local IMDS IP under SSRF protection.")
    return parsed.geturl().rstrip("/")


_ORIG_URLOPEN = urllib.request.urlopen


class SafeHttpRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect hop with validate_http_endpoint before following."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        try:
            validate_http_endpoint(newurl)
        except ValueError as exc:
            raise urllib.error.URLError(f"Redirect blocked by SSRF guard: {exc}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def safe_urlopen(req: urllib.request.Request, *, timeout: float = 5.0, context=None):
    """Execute HTTP(S) request validating any 30x redirects against SSRF targets."""
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout, context=context)
    opener = urllib.request.build_opener(
        SafeHttpRedirectHandler(),
        urllib.request.HTTPSHandler(context=context),
    )
    return opener.open(req, timeout=timeout)
