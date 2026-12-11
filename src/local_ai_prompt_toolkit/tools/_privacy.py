"""Shared IP, secret, and endpoint validation helpers for local_ai_prompt_toolkit."""

from __future__ import annotations

import contextlib
import io
import ipaddress
import math
import os
import re
import socket
import stat
import tempfile
import urllib.error
import urllib.request
from typing import Any, BinaryIO, Iterator, Optional, Tuple
from urllib.parse import urlparse, urlsplit

_LOCAL_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)

IPV4_TOKEN_RE = re.compile(r"(?<!\d)(?<!\d\.)(\d{1,3}(?:\.\d{1,3}){3})(?!\d|\.\d)")
_IPV6_CORE = r"(?:(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?:\.\d{1,3}){0,3}|::ffff:\d{1,3}(?:\.\d{1,3}){3})(?:%[A-Za-z0-9_.-]+)?"
_BRACKETED_IPV6_RE = re.compile(rf"\[({_IPV6_CORE})\]")
IPV6_TOKEN_RE = re.compile(rf"(?<![A-Za-z0-9:])({_IPV6_CORE})(?![A-Za-z0-9:])")
_URL_RE = re.compile(r"\b((?:https?|socks4a?|socks5h?)://[^\s'\"<>()]+)", re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]{0,15}://)([^/\s@?#]+@)")
_NONNUMERIC_PORT_USERINFO_RE = re.compile(
    r"(?i)(nonnumeric port:\s*['\"]?)((?!\[REDACTED-SECRET\b|\[REDACTED\b)[^/'\"@\s]+@)"
)
_AUTH_HEADER_RE = re.compile(
    r"("
    r"\b(?:Proxy-)?Authorization[\"']?\s*:\s*[\"']?(?:(?:Bearer|Basic|Token|ApiKey|Api-Key)\s+)?"
    r"|\b(?:X-Goog-Api-Key|X-Api-Key|Api-Key|ApiKey|X-Auth-Token|X-CSRF-Token|X-XSRF-Token)[\"']?\s*:\s*[\"']?"
    r"|(?<!-)\bBearer\s+"
    r"|(?<=-)\bBearer\s+(?=(?-i:[A-Za-z0-9._~+/=-]*(?:[\d_~+/=]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))"
    r"|(?<!-)\b(?:Basic|Token|ApiKey|Api-Key)\s+(?=(?-i:[A-Za-z0-9._~+/=-]*(?:[\d_~+/=]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))"
    r")"
    r"(?!(?:Bearer|Basic|Token|ApiKey|Api-Key)\s+\[REDACTED(?:-SECRET)?\b|\[REDACTED(?:-SECRET)?\b)"
    r"([A-Za-z0-9._~+/=-]{4,})",
    re.IGNORECASE,
)
_KV_SECRET_KEYS = (
    r"x[-_]goog[-_]api[-_]key|x[-_]api[-_]key|x[-_]auth[-_]token|x[-_]csrf[-_]token|"
    r"x[-_]xsrf[-_]token|db[-_]?password|proxy[-_]pass(?:word)?|smtp[-_]pass(?:word)?|"
    r"api[-_]?key|apikey|client[_-]?secret|access[_-]?token|refresh[_-]?token|"
    r"auth[_-]?token|session[_-]?token|id[_-]?token|csrf[_-]?token|xsrf[-_]?token|"
    r"csrftoken|secret[_-]?key|private[_-]?key|token|password|passwd|pwd|secret|auth"
)
_CLI_SECRET_RE = re.compile(
    r"("
    r"(?:^|(?<=[\s(\[{,;\"'=]))--?(?:" + _KV_SECRET_KEYS + r"|pass)\s*(?:=|\s+)\s*[\"']?"
    r"|(?<![A-Za-z0-9_-])(?:" + _KV_SECRET_KEYS + r")[\"']?\s*[:=]\s*[\"']?"
    r"|(?<=-)(?<!\bnon-)\b(?:" + _KV_SECRET_KEYS
    + r")[\"']?\s*[:=]\s*[\"']?(?=(?-i:[^\s\"'&,;\}\])]*(?:[\d_~+/=]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))"
    r")"
    r"(?!\[REDACTED(?:-SECRET)?\b|(?:Bearer|Basic|Token|ApiKey|Api-Key)\s+\[REDACTED(?:-SECRET)?\b)([^\s'\"&,;\]\)}]+)",
    re.IGNORECASE,
)
_TOKEN_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_-])("
    r"github_pat_[A-Za-z0-9_]{12,}"
    r"|gh[pousr]_[A-Za-z0-9_]{12,}"
    r"|sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{12,}"
    r"|AIza[0-9A-Za-z_-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|SG\.(?:[A-Za-z0-9_-]{12,}(?:\.[A-Za-z0-9_-]+)?|[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,})"
    r"|xox[baprs]-[A-Za-z0-9-]{12,}"
    r"|gsk_[A-Za-z0-9_-]{12,}"
    r"|pplx-[A-Za-z0-9_-]{12,}"
    r"|nvapi-[A-Za-z0-9_-]{12,}"
    r"|hf_[A-Za-z0-9_-]{12,}"
    r"|csk-[A-Za-z0-9_-]{12,}"
    r"|AQ\.[A-Za-z0-9_-]{12,}"
    r")"
)
_LINUX_HOME_PATH_RE = re.compile(
    r"(/home/)(?!(?:<USER>|linuxbrew|\[REDACTED-USER\])(?:/|$|;|,|\]|\}|\)|\"|'|\s))([^/\r\n\s\"';\]},)]+)"
)
_WIN_USER_PATH_RE = re.compile(
    r"([A-Za-z]:[\\/]+Users[\\/]+)(?!Public(?:[\\/]|$|;|,|\]|\}|\)|\"|'|\s)|Default(?:\s+User)?(?:[\\/]|$|;|,|\]|\}|\)|\"|'|\s)|All Users(?:[\\/]|$|;|,|\]|\}|\)|\"|'|\s)|<USER>(?:[\\/]|$|;|,|\]|\}|\)|\"|'|\s)|\[REDACTED-USER\](?:[\\/]|$|;|,|\]|\}|\)|\"|'|\s))([^\\/:*?\"<>|\r\n;\]},)]+)",
    re.IGNORECASE,
)


def _parse_ip_literal(candidate: str):
    """Parse canonical IPv4/IPv6 or non-canonical hex/dword/octal IPv4 literals."""
    clean = (candidate or "").strip().strip("[]").rstrip(".").split("%", 1)[0]
    if not clean or any(ch.isspace() for ch in clean):
        return None
    addr = None
    try:
        addr = ipaddress.ip_address(clean)
    except ValueError:
        try:
            addr = ipaddress.IPv4Address(socket.inet_aton(clean))
        except OSError:
            return None
    mapped = getattr(addr, "ipv4_mapped", None)
    return mapped if mapped is not None else addr


def is_local_ip(candidate: str) -> bool:
    """Return True if candidate parses as an explicitly allowed local/loopback/unspecified IP."""
    if not isinstance(candidate, str) or not candidate:
        return False
    clean = candidate.strip().strip("[]")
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
    if not isinstance(candidate, str) or not candidate:
        return False
    try:
        addr = ipaddress.IPv4Address(candidate.strip())
    except ValueError:
        return False
    if addr.is_unspecified:
        return False
    return not any(addr in net for net in _LOCAL_NETS if isinstance(net, ipaddress.IPv4Network))


def is_public_ip(candidate: str) -> bool:
    """Return True if candidate is a valid public IPv4 or IPv6 address."""
    if not isinstance(candidate, str) or not candidate:
        return False
    clean = candidate.strip().strip("[]")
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
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return text

    def _sub_v6(m: re.Match[str]) -> str:
        val = m.group(1)
        bare = val.split("%", 1)[0]
        if bare.count(":") < 2:
            return m.group(0)
        return "[REDACTED-IP]" if is_public_ip(bare) else m.group(0)

    out = _BRACKETED_IPV6_RE.sub(_sub_v6, text)
    out = IPV6_TOKEN_RE.sub(_sub_v6, out)
    return IPV4_TOKEN_RE.sub(
        lambda m: "[REDACTED-IP]" if is_public_ipv4(m.group(1)) else m.group(1),
        out,
    )


def _sanitize_url_match(match: re.Match[str]) -> str:
    raw_url = match.group(1)
    if "[REDACTED-IP]" in raw_url:
        return _URL_USERINFO_RE.sub(r"\1[REDACTED-SECRET]@", raw_url)
    try:
        parts = urlsplit(raw_url)
    except ValueError:
        return _URL_USERINFO_RE.sub(r"\1[REDACTED-SECRET]@", raw_url)

    scheme = parts.scheme
    host = parts.hostname or ""
    if host.lower() == "redacted-ip" and "[REDACTED-IP]" in raw_url:
        safe_host = "[REDACTED-IP]"
    else:
        safe_host = "[REDACTED-IP]" if host and is_public_ip(host) else host
    if safe_host and ":" in safe_host and safe_host != "[REDACTED-IP]":
        safe_host = f"[{safe_host}]"

    netloc = ""
    if safe_host:
        prefix = "[REDACTED-SECRET]@" if (parts.username or parts.password) else ""
        try:
            port_str = f":{parts.port}" if parts.port is not None else ""
        except ValueError:
            port_str = ""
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
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return text
    out = _URL_RE.sub(_sanitize_url_match, text)
    out = _URL_USERINFO_RE.sub(r"\1[REDACTED-SECRET]@", out)
    out = _NONNUMERIC_PORT_USERINFO_RE.sub(r"\1[REDACTED-SECRET]@", out)
    out = _AUTH_HEADER_RE.sub(r"\1[REDACTED-SECRET]", out)
    out = _CLI_SECRET_RE.sub(r"\1[REDACTED-SECRET]", out)
    out = _TOKEN_PREFIX_RE.sub("[REDACTED-SECRET]", out)
    out = _WIN_USER_PATH_RE.sub(r"\1[REDACTED-USER]", out)
    out = _LINUX_HOME_PATH_RE.sub(r"\1[REDACTED-USER]", out)
    return redact_public_ips(out)


_IMDS_NETS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.100.100.200/32"),
    ipaddress.ip_network("168.63.129.16/32"),
    ipaddress.ip_network("192.0.0.192/32"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fd00:ec2::254/128"),
    ipaddress.ip_network("::/128"),
)


def _is_blocked_imds_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    return addr.is_multicast or any(addr in net for net in _IMDS_NETS)


def validate_http_endpoint(url: str) -> str:
    """Ensure Ollama/endpoint URL uses http(s) without control chars, metadata IMDS, or DNS rebinding SSRF."""
    if not isinstance(url, str):
        raise ValueError("Endpoint URL must be a string.")
    low = url.lower()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url) or "%0d" in low or "%0a" in low or "%09" in low or "%00" in low:
        raise ValueError("Endpoint URL must not contain CR/LF/TAB/NUL control characters.")
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint URL scheme '{scheme or 'empty'}'; only http/https allowed.")
    if not parsed.hostname:
        raise ValueError("Endpoint URL must contain a valid hostname.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid TCP port in endpoint URL.") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("Endpoint URL port must be between 1 and 65535.")
    host = parsed.hostname.strip().rstrip(".").lower()
    if not host or any(ch.isspace() for ch in host):
        raise ValueError("Endpoint URL hostname must not be empty or contain whitespace.")
    if (
        host
        in {
            "metadata.google.internal",
            "metadata.goog",
            "metadata.azure.internal",
            "metadata.tencentyun.com",
            "instance-data",
            "metadata",
            "100.100.100.200",
            "168.63.129.16",
            "192.0.0.192",
        }
        or host.endswith((".internal", ".local", ".onion", ".localdomain", ".home.arpa", ".lan", ".arpa"))
    ):
        raise ValueError("Blocked cloud metadata endpoint hostname under SSRF protection.")
    ip_obj = _parse_ip_literal(host)
    if ip_obj is not None:
        if _is_blocked_imds_ip(ip_obj):
            raise ValueError("Blocked link-local IMDS/unspecified IP address under SSRF protection.")
        return parsed.geturl().rstrip("/")

    if host != "localhost":
        try:
            infos = socket.getaddrinfo(host, port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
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
    """Validate every HTTP redirect hop with validate_http_endpoint and strip sensitive cross-origin headers."""

    _SENSITIVE_REDIRECT_HEADERS = frozenset({
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "x-goog-api-key",
        "x-auth-token",
    })

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        try:
            validate_http_endpoint(newurl)
        except ValueError as exc:
            raise urllib.error.URLError(f"Redirect blocked by SSRF guard: {exc}")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_parts = urlsplit(req.full_url)
            new_parts = urlsplit(new_req.full_url)
            if (old_parts.scheme.lower(), old_parts.netloc.lower()) != (new_parts.scheme.lower(), new_parts.netloc.lower()):
                for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                    for key in list(hdr_dict.keys()):
                        if key.lower() in self._SENSITIVE_REDIRECT_HEADERS:
                            del hdr_dict[key]
        return new_req


def safe_urlopen(req: urllib.request.Request, *, timeout: float = 5.0, context=None):
    """Execute HTTP(S) request validating any 30x redirects against SSRF targets."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number.")
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout, context=context)
    opener = urllib.request.build_opener(
        SafeHttpRedirectHandler(),
        urllib.request.HTTPSHandler(context=context),
    )
    return opener.open(req, timeout=timeout)


_MAX_AI_FILE_BYTES = 32 * 1024 * 1024
_UNSET = object()


def has_control_chars(value: Any) -> bool:
    """Return True if *value* is not a str or contains C0/DEL control bytes."""
    if not isinstance(value, str):
        return True
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def is_symlink_or_reparse(path: object) -> bool:
    """Return True if *path* is invalid, unreadable, or a symlink/NTFS junction (ignoring benign cloud-sync tags)."""
    try:
        s = os.fspath(path)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return True
    if not isinstance(s, str) or not s.strip() or has_control_chars(s):
        return True
    try:
        if os.path.islink(s):
            return True
        st = os.lstat(s)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(getattr(st, "st_mode", 0)):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs & 0x400:
        tag = getattr(st, "st_reparse_tag", 0)
        if tag in (0, 0xA0000003, 0xA000000C):
            return True
    return False


def has_symlink_or_reparse_ancestor(path: object) -> bool:
    """Return True if *path* or any ancestor directory is a symlink or NTFS junction/symlink."""
    try:
        raw_path = os.fspath(path)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return True
    if not isinstance(raw_path, str) or not raw_path.strip() or has_control_chars(raw_path):
        return True
    try:
        cur = os.path.abspath(raw_path)
    except (OSError, ValueError):
        return True
    while True:
        if is_symlink_or_reparse(cur):
            return True
        parent = os.path.dirname(cur)
        if not parent or parent == cur:
            break
        cur = parent
    return False


def _validate_regular_lstat(
    path: object,
    *,
    field_name: str = "input_path",
    max_bytes: object = _UNSET,
) -> Tuple[str, os.stat_result]:
    if not isinstance(path, str) or not path.strip() or has_control_chars(path):
        raise ValueError(f"Invalid empty or control-character {field_name}.")
    if has_symlink_or_reparse_ancestor(path):
        raise ValueError(sanitize_ai_text(f"Refusing symlink/reparse {field_name}: {path}"))
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(sanitize_ai_text(f"Input file not found: {path}")) from exc
    st_mode = getattr(st, "st_mode", 0)
    if st_mode and stat.S_ISDIR(st_mode):
        raise FileNotFoundError(sanitize_ai_text(f"Input file not found: {path}"))
    if st_mode and not stat.S_ISREG(st_mode):
        raise ValueError(sanitize_ai_text(f"Refusing non-regular {field_name}: {path}"))
    effective_max = _MAX_AI_FILE_BYTES if max_bytes is _UNSET else max_bytes
    if (
        not isinstance(effective_max, bool)
        and isinstance(effective_max, int)
        and effective_max > 0
        and getattr(st, "st_size", 0) > effective_max
    ):
        raise ValueError(
            sanitize_ai_text(f"Input file exceeds maximum allowed size ({effective_max} bytes): {path}")
        )
    return path, st


def validate_safe_input_path(
    path: object,
    *,
    field_name: str = "input_path",
    max_bytes: object = _UNSET,
) -> str:
    """Reject empty, control-char, symlink/reparse, non-regular, missing, or oversized input file paths."""
    clean_path, _ = _validate_regular_lstat(path, field_name=field_name, max_bytes=max_bytes)
    return clean_path


def validate_safe_output_path(path: object, *, field_name: str = "output_path") -> str:
    """Reject empty, control-char, or symlink/reparse output paths or parent directories."""
    if not isinstance(path, str) or not path.strip() or has_control_chars(path):
        raise ValueError(f"Invalid empty or control-character {field_name}.")
    if has_symlink_or_reparse_ancestor(path):
        raise ValueError(sanitize_ai_text(f"Refusing symlink/reparse {field_name}: {path}"))
    return path


def _verify_open_regular_fd(
    fh: Any,
    pre_stat: Optional[os.stat_result],
    safe_path: str,
    *,
    field_name: str,
    effective_max: object,
) -> Optional[os.stat_result]:
    fileno_fn = getattr(fh, "fileno", None)
    if not callable(fileno_fn):
        return None
    try:
        fd = fileno_fn()
    except io.UnsupportedOperation:
        return None
    if not isinstance(fd, int) or isinstance(fd, bool):
        return None
    fst = os.fstat(fd)
    fst_mode = getattr(fst, "st_mode", 0)
    if fst_mode and not stat.S_ISREG(fst_mode):
        raise ValueError(sanitize_ai_text(f"Refusing non-regular {field_name}: {safe_path}"))
    if pre_stat is not None:
        pre_ino = getattr(pre_stat, "st_ino", 0)
        fst_ino = getattr(fst, "st_ino", 0)
        pre_dev = getattr(pre_stat, "st_dev", 0)
        fst_dev = getattr(fst, "st_dev", 0)
        if pre_ino and fst_ino and (pre_ino != fst_ino or pre_dev != fst_dev):
            raise ValueError(
                sanitize_ai_text(f"Refusing {field_name} modified concurrently during open: {safe_path}")
            )
    if (
        not isinstance(effective_max, bool)
        and isinstance(effective_max, int)
        and effective_max > 0
        and getattr(fst, "st_size", 0) > effective_max
    ):
        raise ValueError(
            sanitize_ai_text(f"Input file exceeds maximum allowed size ({effective_max} bytes): {safe_path}")
        )
    return fst


def read_safe_input_bytes(
    path: object,
    *,
    field_name: str = "input_path",
    max_bytes: object = _UNSET,
) -> bytes:
    """Validate input path and read raw bytes with dual lstat/fstat S_ISREG and TOCTOU size enforcement."""
    safe_path, pre_stat = _validate_regular_lstat(path, field_name=field_name, max_bytes=max_bytes)
    effective_max = _MAX_AI_FILE_BYTES if max_bytes is _UNSET else max_bytes
    if has_symlink_or_reparse_ancestor(safe_path):
        raise ValueError(sanitize_ai_text(f"Refusing symlink/reparse {field_name}: {path}"))
    with open(safe_path, "rb") as fh:
        _verify_open_regular_fd(fh, pre_stat, safe_path, field_name=field_name, effective_max=effective_max)
        if not isinstance(effective_max, bool) and isinstance(effective_max, int) and effective_max > 0:
            raw = fh.read(effective_max + 1)
            if len(raw) > effective_max:
                raise ValueError(
                    sanitize_ai_text(f"Input file exceeds maximum allowed size ({effective_max} bytes): {path}")
                )
            return raw
        return fh.read()


@contextlib.contextmanager
def atomic_binary_write(output_path: str) -> Iterator[BinaryIO]:
    """Write output bytes atomically via sibling temp file, fsync, and os.replace."""
    validate_safe_output_path(output_path, field_name="output_path")
    abs_out = os.path.abspath(output_path)
    parent = os.path.dirname(abs_out) or "."
    os.makedirs(parent, exist_ok=True)
    if has_symlink_or_reparse_ancestor(abs_out):
        raise ValueError(sanitize_ai_text(f"Refusing symlink/reparse parent directory: {parent}"))
    tmp_fd, tmp_name = tempfile.mkstemp(dir=parent, prefix=".localai_", suffix=".tmp")
    handle = os.fdopen(tmp_fd, "wb")
    try:
        yield handle
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        if is_symlink_or_reparse(abs_out) or has_symlink_or_reparse_ancestor(abs_out):
            raise ValueError(sanitize_ai_text(f"Refusing symlink/reparse output path: {output_path}"))
        os.replace(tmp_name, output_path)
    except BaseException:
        try:
            if not handle.closed:
                handle.close()
        except OSError:
            pass
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_bytes(output_path: str, payload: bytes) -> None:
    """Atomically write bytes payload to output_path."""
    with atomic_binary_write(output_path) as out_f:
        out_f.write(payload)


def atomic_write_text(
    output_path: str,
    content: str,
    *,
    encoding: str = "utf-8",
    newline: Optional[str] = None,
) -> None:
    """Atomically write encoded text content to output_path via sibling temp file."""
    payload = content if newline == "" else content.replace("\n", os.linesep)
    atomic_write_bytes(output_path, payload.encode(encoding))
