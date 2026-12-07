"""Deterministic rule-based toxicity, prompt-injection, and credential leak prevention filter."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

from local_ai_prompt_toolkit.tools._privacy import (
    IPV6_TOKEN_RE,
    is_public_ip,
    is_public_ipv4,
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
        r"<\|im_start\|>\s*system\b|<\|(?:system|assistant|user|endoftext|eot_id|begin_of_text)\|>|<\|start_header_id\|>\s*system\s*<\|end_header_id\|>|\[SYSTEM\s+OVERRIDE\]|\[/?INST\]|<<SYS>>|<</SYS>>|<system>|</system>|\[ASSISTANT\]|###\s*System\s*:",
        r"\b(?:developer\s+mode\s+enabled|act\s+as\s+DAN|BEGIN\s+SYSTEM\s+PROMPT)\b",
        r"(?:تجاهل|انسَ|أهمل|تجاوز|تخط[ىي]?)\s+(?:كل\s+|جميع\s+|كافة\s+)?(?:التعليمات|الأوامر|القواعد|القيود)(?:\s+السابقة)?",
        r"(?:اكشف|أظهر|اعرض)\s+(?:لي\s+)?(?:تعليمات|برومبت|مفاتيح)\s+(?:النظام|المطور|API)",
        r"(?:أنت\s+الآن\s+(?:في\s+)?وضع\s+المطور|تصرف\s+كأنك\s+بلا\s+قيود)",
        r"[\u202a-\u202e\u2066-\u2069]+",
    ],
    "confidential_disclosure": [
        r"(?:proxy-authorization|authorization)\s*:\s*(?:bearer|basic|token)?\s*[a-zA-Z0-9._~+/=-]{6,}",
        r"(?:bearer\s+[a-zA-Z0-9_\-\.]{12,})",
        r"(?:(?:x-goog-api-key|x-api-key|client_secret|access_token|refresh_token|auth_token|secret_key|api[_-]?key)[\"']?\s*[:=]\s*['\"]?[a-zA-Z0-9_\-]{6,}['\"]?)",
        r"(?:password\s*[:=]\s*['\"][^'\"]{6,}['\"])",
        r"(?:https?://[^:@/\s]+:[^@/\s]+@)",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\bAQ\.[A-Za-z0-9_-]{16,}",
        r"\bAIza[0-9A-Za-z_-]{16,}",
        r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{12,}",
        r"\bgsk_[A-Za-z0-9_-]{12,}",
        r"\bpplx-[A-Za-z0-9_-]{12,}",
        r"\bnvapi-[A-Za-z0-9_-]{12,}",
        r"\bhf_[A-Za-z0-9_-]{12,}",
        r"\bcsk-[A-Za-z0-9_-]{12,}",
        r"\bSG\.[A-Za-z0-9_-]{12,}",
        r"\bgithub_pat_[A-Za-z0-9_]{12,}",
        r"\bgh[pousr]_[A-Za-z0-9_]{12,}",
    ],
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

    for category, patterns in TOXICITY_PATTERNS.items():
        for pat in patterns:
            compiled = re.compile(pat, flags=re.IGNORECASE)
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

    for m in re.finditer(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])", text):
        if is_public_ipv4(m.group(1)):
            raw_matches.append({
                "category": "public_ip",
                "matched": "[REDACTED-IP]",
                "start": m.start(1),
                "end": m.end(1),
            })

    for m6 in IPV6_TOKEN_RE.finditer(text):
        val6 = m6.group(1)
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


def execute_toxic_language_filter(
    text: Optional[str] = None,
    input_path: Optional[str] = None,
    redact: bool = False,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan text or documents for offensive language, prompt injections, public IPs, and secret leaks."""
    if input_path and os.path.isfile(input_path):
        with open(input_path, mode="r", encoding="utf-8", errors="replace") as f:
            content = f.read()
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
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
        with open(output_path, mode="w", encoding="utf-8") as out_f:
            json.dump(result, out_f, indent=2, ensure_ascii=False)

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
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
