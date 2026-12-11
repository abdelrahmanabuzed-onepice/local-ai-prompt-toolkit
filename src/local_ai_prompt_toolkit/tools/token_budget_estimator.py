"""LLM token usage and context window budget estimator across model architectures."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional

from local_ai_prompt_toolkit.tools._privacy import (
    atomic_write_text,
    has_control_chars,
    has_symlink_or_reparse_ancestor,
    read_safe_input_bytes,
    sanitize_ai_text,
    validate_safe_input_path,
    validate_safe_output_path,
)

# Standard context windows and character-to-token ratios
MODEL_PROFILES = {
    "llama3-8b": {"context_window": 8192, "char_per_token": 3.8, "arabic_char_per_token": 2.0, "overhead_per_message": 3},
    "dolphin-llama3": {"context_window": 8192, "char_per_token": 3.8, "arabic_char_per_token": 2.0, "overhead_per_message": 3},
    "llama3.1-8b": {"context_window": 131072, "char_per_token": 3.8, "arabic_char_per_token": 2.0, "overhead_per_message": 3},
    "qwen2.5-7b": {"context_window": 32768, "char_per_token": 3.7, "arabic_char_per_token": 1.9, "overhead_per_message": 3},
    "qwen2.5-14b": {"context_window": 32768, "char_per_token": 3.7, "arabic_char_per_token": 1.9, "overhead_per_message": 3},
    "qwen2.5-32b": {"context_window": 32768, "char_per_token": 3.7, "arabic_char_per_token": 1.9, "overhead_per_message": 3},
    "llama3.2-3b": {"context_window": 131072, "char_per_token": 3.8, "arabic_char_per_token": 2.0, "overhead_per_message": 3},
    "mistral-7b": {"context_window": 32768, "char_per_token": 3.9, "arabic_char_per_token": 2.0, "overhead_per_message": 3},
    "gpt-4o": {"context_window": 128000, "char_per_token": 4.0, "arabic_char_per_token": 2.1, "overhead_per_message": 4},
    "gpt-4": {"context_window": 8192, "char_per_token": 4.0, "arabic_char_per_token": 2.1, "overhead_per_message": 4},
    "claude-3.5-sonnet": {"context_window": 200000, "char_per_token": 3.7, "arabic_char_per_token": 2.0, "overhead_per_message": 3},
    "claude-sonnet-4": {"context_window": 200000, "char_per_token": 3.7, "arabic_char_per_token": 2.0, "overhead_per_message": 3},
    "gemini-2.5-flash": {"context_window": 1048576, "char_per_token": 4.0, "arabic_char_per_token": 2.2, "overhead_per_message": 3},
}


def _is_arabic_char(ch: str) -> bool:
    """Return True if *ch* belongs to Unicode Arabic basic, supplement, or presentation-form blocks."""
    return (
        "\u0600" <= ch <= "\u06FF"
        or "\u0750" <= ch <= "\u077F"
        or "\uFB50" <= ch <= "\uFDFF"
        or "\uFE70" <= ch <= "\uFEFF"
    )


def _estimate_tokens(
    text: str,
    char_per_token: float = 3.8,
    arabic_char_per_token: float = 2.0,
) -> int:
    """Estimate token count accounting for denser Arabic BPE tokenization alongside English."""
    if not text:
        return 0
    tokens = re.findall(r"\w+|[^\w\s]", text)
    by_tokens = len(tokens)
    arabic_chars = sum(1 for ch in text if _is_arabic_char(ch))
    other_chars = len(text) - arabic_chars
    by_chars = (arabic_chars / arabic_char_per_token) + (other_chars / char_per_token)
    return max(1, int(math.ceil((by_tokens * 0.4) + (by_chars * 0.6))))


def execute_token_budget_estimator(
    text: Optional[str] = None,
    input_path: Optional[str] = None,
    target_model: str = "llama3-8b",
    reserved_output_tokens: int = 2048,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculate token count and remaining headroom within LLM context boundaries.

    Args:
        text: Raw text string to analyze.
        input_path: Optional path to text file.
        target_model: Model profile key.
        reserved_output_tokens: Allocation buffer for model response.
        output_path: Optional destination to write JSON budget report.

    Returns:
        Structured dictionary reporting token counts and headroom percentage.
    """
    if isinstance(reserved_output_tokens, bool) or not isinstance(reserved_output_tokens, int) or reserved_output_tokens < 0:
        raise ValueError("reserved_output_tokens must be a non-negative integer.")
    if not isinstance(target_model, str) or not target_model.strip() or has_control_chars(target_model):
        raise ValueError("Invalid target_model.")
    if output_path is not None:
        validate_safe_output_path(output_path, field_name="output_path")
    if input_path is not None and (text is None or os.path.exists(input_path) or has_symlink_or_reparse_ancestor(input_path)):
        validate_safe_input_path(input_path, field_name="input_path")
    if text is not None and not isinstance(text, str):
        raise ValueError("text must be a string.")
    if input_path and os.path.isfile(input_path):
        content = read_safe_input_bytes(input_path, field_name="input_path").decode("utf-8-sig", errors="replace").lstrip("\ufeff")
    elif text is not None:
        content = text
    else:
        raise ValueError("Either text or input_path must be specified.")

    model_key = target_model.lower()
    profile = MODEL_PROFILES.get(model_key, MODEL_PROFILES["llama3-8b"])

    estimated_input_tokens = _estimate_tokens(
        content,
        char_per_token=profile["char_per_token"],
        arabic_char_per_token=profile.get("arabic_char_per_token", 2.0),
    )
    arabic_char_count = sum(1 for ch in content if _is_arabic_char(ch))
    total_budget = profile["context_window"]
    available_headroom = total_budget - estimated_input_tokens - reserved_output_tokens
    fits_in_context = available_headroom >= 0
    utilization_pct = round((estimated_input_tokens / total_budget) * 100, 2)

    result = {
        "status": "success",
        "model": target_model,
        "context_window_limit": total_budget,
        "character_count": len(content),
        "arabic_character_count": arabic_char_count,
        "estimated_prompt_tokens": estimated_input_tokens,
        "reserved_completion_tokens": reserved_output_tokens,
        "remaining_headroom_tokens": max(0, available_headroom),
        "utilization_percent": utilization_pct,
        "fits_in_context": fits_in_context,
    }

    if output_path:
        atomic_write_text(output_path, json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        description="LLM token usage and context window budget estimator."
    )
    parser.add_argument("--text", "-t", help="Raw text string to estimate")
    parser.add_argument("--input", "-i", help="Path to text document")
    parser.add_argument(
        "--model",
        "-m",
        choices=list(MODEL_PROFILES.keys()),
        default="llama3-8b",
        help="Target LLM model architecture",
    )
    parser.add_argument(
        "--reserve",
        "-r",
        type=int,
        default=2048,
        help="Tokens reserved for output generation",
    )
    parser.add_argument("--output", "-o", help="Path to write JSON output")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        res = execute_token_budget_estimator(
            text=args.text,
            input_path=args.input,
            target_model=args.model,
            reserved_output_tokens=args.reserve,
            output_path=args.output,
        )
        fit_str = "FITS" if res["fits_in_context"] else "EXCEEDS BUDGET"
        print(f"Model {res['model']}: {res['estimated_prompt_tokens']} prompt tokens ({res['utilization_percent']}% utilized, {fit_str})")
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {sanitize_ai_text(str(exc))}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
