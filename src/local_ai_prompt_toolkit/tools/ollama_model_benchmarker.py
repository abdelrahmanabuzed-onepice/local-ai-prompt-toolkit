"""Ollama local LLM performance benchmarker evaluating prefill, decode throughput, and latency."""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from local_ai_prompt_toolkit.tools._privacy import (
    safe_urlopen,
    sanitize_ai_text,
    validate_http_endpoint,
)

_MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def execute_ollama_model_benchmarker(
    model: str = "llama3:latest",
    prompt: str = "Explain the difference between synchronous and asynchronous I/O in three concise sentences.",
    host: str = "http://127.0.0.1:11434",
    max_tokens: int = 100,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Benchmark local LLM inference speed, prefill TPS, model load duration, and latency."""
    base_url = validate_http_endpoint(host)
    if isinstance(max_tokens, bool) or int(max_tokens) < 1 or int(max_tokens) > 32768:
        raise ValueError("max_tokens must be between 1 and 32768.")
    safe_host = sanitize_ai_text(base_url)
    url = f"{base_url}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.2,
        },
    }

    req_data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=req_data,
        headers={"Content-Type": "application/json"},
    )
    ctx = ssl.create_default_context() if base_url.startswith("https://") else None

    start_wall = time.perf_counter()
    try:
        with safe_urlopen(req, timeout=30, context=ctx) as resp:
            data = json.loads(resp.read(_MAX_RESPONSE_BYTES).decode("utf-8"))
        elapsed_wall = time.perf_counter() - start_wall

        eval_count = int(data.get("eval_count", 0) or 0)
        eval_duration_ns = int(data.get("eval_duration", 0) or 0)
        prompt_eval_count = int(data.get("prompt_eval_count", 0) or 0)
        prompt_eval_duration_ns = int(data.get("prompt_eval_duration", 0) or 0)
        load_duration_ns = int(data.get("load_duration", 0) or 0)

        eval_duration_s = eval_duration_ns / 1e9 if eval_duration_ns > 0 else elapsed_wall
        prompt_eval_s = prompt_eval_duration_ns / 1e9 if prompt_eval_duration_ns > 0 else 0.0
        load_duration_ms = round(load_duration_ns / 1e6, 2)

        tokens_per_sec = round(eval_count / eval_duration_s, 2) if eval_duration_s > 0 else 0.0
        prompt_tps = round(prompt_eval_count / prompt_eval_s, 2) if prompt_eval_s > 0 else 0.0

        result: Dict[str, Any] = {
            "status": "success",
            "daemon_online": True,
            "model": model,
            "host": safe_host,
            "prompt_tokens": prompt_eval_count,
            "generated_tokens": eval_count,
            "tokens_per_second": tokens_per_sec,
            "prompt_tokens_per_second": prompt_tps,
            "load_duration_ms": load_duration_ms,
            "generation_time_seconds": round(eval_duration_s, 3),
            "prompt_eval_time_seconds": round(prompt_eval_s, 3),
            "wall_time_seconds": round(elapsed_wall, 3),
            "response_sample": sanitize_ai_text(str(data.get("response", ""))[:120]),
        }

    except (urllib.error.URLError, ConnectionRefusedError, OSError, ValueError) as ex:
        elapsed_wall = time.perf_counter() - start_wall
        safe_err = sanitize_ai_text(str(ex))
        result = {
            "status": "offline",
            "daemon_online": False,
            "model": model,
            "host": safe_host,
            "error": f"Ollama daemon unreachable at {safe_host}: {safe_err}",
            "wall_time_seconds": round(elapsed_wall, 3),
            "tokens_per_second": 0.0,
            "prompt_tokens_per_second": 0.0,
            "load_duration_ms": 0.0,
        }

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
        with open(output_path, mode="w", encoding="utf-8") as out_f:
            json.dump(result, out_f, indent=2, ensure_ascii=False)

    return result


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Ollama local LLM performance benchmarker evaluating prefill, decode throughput, and latency."
    )
    parser.add_argument("--model", "-m", default="llama3:latest", help="Ollama model identifier")
    parser.add_argument("--prompt", "-p", default="Explain synchronous vs asynchronous I/O.", help="Evaluation prompt")
    parser.add_argument("--prompt-file", default=None, help="UTF-8 file containing benchmark prompt (supports Arabic)")
    parser.add_argument("--host", default="http://127.0.0.1:11434", help="Ollama server host URL")
    parser.add_argument("--max-tokens", type=int, default=100, help="Maximum generated tokens")
    parser.add_argument("--output", "-o", help="Path to write JSON benchmark report")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        prompt_text = args.prompt
        if args.prompt_file:
            with open(args.prompt_file, "r", encoding="utf-8") as pf:
                prompt_text = pf.read()
        res = execute_ollama_model_benchmarker(
            model=args.model,
            prompt=prompt_text,
            host=args.host,
            max_tokens=args.max_tokens,
            output_path=args.output,
        )
        if res["daemon_online"]:
            print(
                f"Model {res['model']}: {res['tokens_per_second']} tok/s "
                f"(prefill {res['prompt_tokens_per_second']} tok/s, load {res['load_duration_ms']}ms)"
            )
        else:
            print(f"Notice: {res['error']}")
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
