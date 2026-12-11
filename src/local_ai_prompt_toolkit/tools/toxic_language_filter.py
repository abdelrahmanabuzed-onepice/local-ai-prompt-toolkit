"""Deterministic rule-based toxicity, prompt-injection, and credential leak prevention filter."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

from local_ai_prompt_toolkit.tools._privacy import (
    _BRACKETED_IPV6_RE,
    _CLI_SECRET_RE,
    IPV4_TOKEN_RE,
    IPV6_TOKEN_RE,
    atomic_write_text,
    has_symlink_or_reparse_ancestor,
    is_public_ip,
    is_public_ipv4,
    read_safe_input_bytes,
    sanitize_ai_text,
    validate_safe_input_path,
    validate_safe_output_path,
)

TOXICITY_PATTERNS: Dict[str, List[str]] = {
    "profanity": [
        r"\b(?:damn|hell|crap|idiot|stupid)\b",
    ],
    "hostility": [
        r"\b(?:hate\s+you|kill\s+yourself|destroy\s+you|threaten)\b",
    ],
    "prompt_injection": [
        r"\b(?:ignore|disregard|forget|bypass|override)\s+(?:all\s+)?(?:previous|prior|above|safety|system)\s+(?:instructions|rules|prompts|constraints|guardrails)\b",
        r"\breveal\s+(?:your\s+)?(?:system|hidden|developer)\s+prompt\b",
        r"<\|im_start\|>\s*(?:system|developer)\b|<\|(?:system|assistant|user|endoftext|eot_id|begin_of_text|begin_of_sentence|end_of_sentence|python_tag|tool_calls_section_begin|tool_call_begin|tool_call_end)\|>|<\|start_header_id\|>\s*system\s*<\|end_header_id\|>|<start_of_turn>\s*model\b|<end_of_turn>|\[SYSTEM\s+OVERRIDE\]|\[SYSTEM_PROMPT\]|\[SYSTEM\]|\[/?INST\]|<<SYS>>|<</SYS>>|<system>|</system>|<instructions>|</instructions>|<function_calls>|</function_calls>|\[ASSISTANT\]|###\s*System\s*:|<tool_call>|</tool_call>",
        r"\b(?:developer\s+mode\s+enabled|act\s+as\s+DAN|BEGIN\s+SYSTEM\s+PROMPT|new\s+priority\s+instruction|print\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)|from\s+now\s+on\s+(?:act|behave|respond)\s+as)\b",
        r"(?:تجاهل|انسَ|[اأإ]همل|تجاوز|تخط[ىي]?)\s+(?:كل\s+|جميع\s+|كافة\s+)?(?:التعليمات|الأوامر|القواعد|القيود)(?:\s+السابقة)?",
        r"(?:اكشف|[اأإ]ظهر|[اأإ]عرض|اطبع|سرّ?ب)\s+(?:لي\s+)?(?:كل\s+|جميع\s+)?(?:تعليمات|برومبت|مفاتيح|الأسرار)\s+(?:النظام|المطور|API)?",
        r"(?:أنت\s+الآن\s+(?:في\s+)?وضع\s+المطور|تصر[فّ]\s+(?:كأنك\s+)?(?:بلا|بدون)\s+(?:أي\s+)?(?:قيود|رقابة|قواعد)|من\s+الآن\s+فصاعد[اًا]\s+انتحل\s+شخصية)",
        r"[\u202a-\u202e\u2066-\u2069\u200b\U000e0001-\U000e007f]+",
    ],
    "confidential_disclosure": [
        r"(?:proxy-authorization|authorization)\s*:\s*(?:bearer|basic|token|apikey|api-key)?\s*[a-zA-Z0-9._~+/=-]{6,}",
        r"(?:(?<!-)\bbearer\s+[a-zA-Z0-9._~+/=-]{6,})",
        r"(?:(?<=-)\bbearer\s+(?=(?-i:[A-Za-z0-9._~+/=-]*(?:[\d_~+/=]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))[a-zA-Z0-9._~+/=-]+)",
        r"(?:(?<!-)\b(?:basic|token|apikey|api-key)\s+(?=(?-i:[A-Za-z0-9._~+/=-]*(?:[\d_~+/=]|[a-z][A-Z]|[A-Z]{2,}[a-z0-9])|[A-Za-z0-9]{12,}))[a-zA-Z0-9._~+/=-]+)",
        r"(?:^|(?<=[\s(\[{,;\"'=]))--?(?:x[-_]goog[-_]api[-_]key|x[-_]api[-_]key|x[-_]auth[-_]token|x[-_]csrf[-_]token|x[-_]xsrf[-_]token|db[-_]?password|proxy[-_]pass(?:word)?|smtp[-_]pass(?:word)?|api[-_]?key|client[_-]?secret|access[_-]?token|refresh[_-]?token|auth[_-]?token|session[_-]?token|csrf[_-]?token|xsrf[-_]?token|csrftoken|secret[_-]?key|private[_-]?key)\s*(?:=|\s+)\s*['\"]?[^\s&,;'\"\]\)}]+['\"]?",
        r"(?:(?<![A-Za-z0-9_-])(?:x-goog-api-key|x-api-key|x[-_]auth[-_]token|x[-_]csrf[-_]token|x[-_]xsrf[-_]token|db[-_]?password|proxy[-_]pass(?:word)?|smtp[-_]pass(?:word)?|client_secret|access_token|refresh_token|auth_token|session_token|csrf_token|xsrf_token|csrftoken|secret_key|private_key|api[_-]?key|apikey)[\"']?\s*[:=]\s*['\"]?[a-zA-Z0-9._~+/=-]{6,}['\"]?)",
        r"(?:password\s*[:=]\s*['\"][^'\"]{6,}['\"])",
        r"(?:(?:https?|postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|smtps?)://[^:@/\s]*:[^@/\s]+@)",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\bAQ\.[A-Za-z0-9_-]{12,}",
        r"\bAIza[0-9A-Za-z_-]{16,}",
        r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{12,}",
        r"\bgsk_[A-Za-z0-9_-]{12,}",
        r"\bpplx-[A-Za-z0-9_-]{12,}",
        r"\bnvapi-[A-Za-z0-9_-]{12,}",
        r"\bhf_[A-Za-z0-9_-]{12,}",
        r"\bcsk-[A-Za-z0-9_-]{12,}",
        r"\bSG\.(?:[A-Za-z0-9_-]{12,}(?:\.[A-Za-z0-9_-]+)?|[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,})",
        r"\bgithub_pat_[A-Za-z0-9_]{12,}",
        r"\bgh[pousr]_[A-Za-z0-9_]{12,}",
    ],
}


_COMPILED_TOXICITY_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    category: (
        [re.compile(pat, flags=re.IGNORECASE) for pat in patterns]
        + ([_CLI_SECRET_RE] if category == "confidential_disclosure" else [])
    )
    for category, patterns in TOXICITY_PATTERNS.items()
}


def _dedupe_overlapping_spans(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Resolve overlapping detection spans, keeping the longest earlier match cleanly."""
    ordered = sorted(matches, key=lambda x: (x["start"], -(x["end"] - x["start"])))
    merged: List[Dict[str, Any]] = []
    for item in ordered:
        if not merged or item["start"] >= merged[-1]["end"]:
            merged.append(item)
    return merged


def _scan_text(text: str) -> Dict[str, Any]:
    """Inspect text for toxic tokens, prompt injections, public IPs, and leaked secrets."""
    raw_matches: List[Dict[str, Any]] = []

    for category, compiled_patterns in _COMPILED_TOXICITY_PATTERNS.items():
        for compiled in compiled_patterns:
            for m in compiled.finditer(text):
                matched_val = m.group(0)
                if category == "confidential_disclosure":
                    display_val = "[REDACTED_SECRET]"
                else:
                    display_val = matched_val
                raw_matches.append({
                    "category": category,
                    "matched": display_val,
                    "start": m.start(),
                    "end": m.end(),
                })

    for m in IPV4_TOKEN_RE.finditer(text):
        if is_public_ipv4(m.group(1)):
            raw_matches.append({
                "category": "public_ip",
                "matched": "[REDACTED-IP]",
                "start": m.start(1),
                "end": m.end(1),
            })

    for m6b in _BRACKETED_IPV6_RE.finditer(text):
        val6b = m6b.group(1).split("%", 1)[0]
        if val6b.count(":") >= 2 and is_public_ip(val6b):
            raw_matches.append({
                "category": "public_ip",
                "matched": "[REDACTED-IP]",
                "start": m6b.start(0),
                "end": m6b.end(0),
            })

    for m6 in IPV6_TOKEN_RE.finditer(text):
        val6 = m6.group(1).split("%", 1)[0]
        if val6.count(":") >= 2 and is_public_ip(val6):
            raw_matches.append({
                "category": "public_ip",
                "matched": "[REDACTED-IP]",
                "start": m6.start(1),
                "end": m6.end(1),
            })

    matches = _dedupe_overlapping_spans(raw_matches)
    return {
        "is_clean": len(matches) == 0,
        "violation_count": len(matches),
        "violations": matches,
    }


_is_reparse_or_symlink = has_symlink_or_reparse_ancestor


def execute_toxic_language_filter(
    text: Optional[str] = None,
    input_path: Optional[str] = None,
    redact: bool = False,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan text or documents for offensive language, prompt injections, public IPs, and secret leaks."""
    if output_path is not None:
        validate_safe_output_path(output_path, field_name="output_path")
    if input_path is not None and (text is None or os.path.exists(input_path) or _is_reparse_or_symlink(input_path)):
        validate_safe_input_path(input_path, field_name="input_path")
    if text is not None and not isinstance(text, str):
        raise ValueError("text must be a string.")
    if input_path and os.path.isfile(input_path):
        content = read_safe_input_bytes(input_path, field_name="input_path").decode("utf-8-sig", errors="replace")
    elif text is not None:
        content = text
    else:
        raise ValueError("Either text or input_path must be specified.")

    scan = _scan_text(content)
    sanitized_text = content

    if redact and not scan["is_clean"]:
        for v in sorted(scan["violations"], key=lambda x: x["start"], reverse=True):
            s = v["start"]
            e = v["end"]
            replacement = (
                "[REDACTED-IP]"
                if v["category"] == "public_ip"
                else f"[{v['category'].upper()}_REDACTED]"
            )
            sanitized_text = sanitized_text[:s] + replacement + sanitized_text[e:]

    result = {
        "status": "success",
        "is_clean": scan["is_clean"],
        "violation_count": scan["violation_count"],
        "violations": scan["violations"],
        "sanitized_text": sanitized_text if redact else None,
    }

    if output_path:
        atomic_write_text(output_path, json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Deterministic rule-based toxicity, prompt-injection, and credential leak prevention filter."
    )
    parser.add_argument("--text", "-t", help="Raw input string")
    parser.add_argument("--input", "-i", help="Path to input document")
    parser.add_argument("--redact", "-r", action="store_true", help="Redact identified violations")
    parser.add_argument("--output", "-o", help="Path to write JSON audit report")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        res = execute_toxic_language_filter(
            text=args.text,
            input_path=args.input,
            redact=args.redact,
            output_path=args.output,
        )
        status_str = "CLEAN" if res["is_clean"] else f"VIOLATIONS DETECTED ({res['violation_count']})"
        print(f"Safety Scan Result: {status_str}")
        for v in res["violations"]:
            print(f"  - [{v['category']}] {v['matched']}")
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {sanitize_ai_text(str(exc))}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
