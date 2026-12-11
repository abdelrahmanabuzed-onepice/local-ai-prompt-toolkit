"""Local hardware accelerator auditor diagnosing Vulkan/CUDA drivers and Ollama GPU offloading status."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from local_ai_prompt_toolkit.tools._privacy import (
    atomic_write_text,
    safe_urlopen,
    sanitize_ai_text,
    validate_http_endpoint,
    validate_safe_output_path,
)

logger = logging.getLogger(__name__)


def _detect_gpus() -> List[Dict[str, Any]]:
    """Query system hardware for installed GPU controllers."""
    gpus: List[Dict[str, Any]] = []

    if sys.platform == "win32":
        try:
            cmd = [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, AdapterRAM | ConvertTo-Json",
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.lstrip("\ufeff"))
                if isinstance(data, dict):
                    data = [data]
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    ram = item.get("AdapterRAM")
                    try:
                        ram_int = 0 if (ram is None or isinstance(ram, bool)) else int(ram)
                    except (TypeError, ValueError):
                        ram_int = 0
                    # WMI Win32_VideoController.AdapterRAM is uint32 and saturates near 4 GiB (e.g. 4095 MiB = 0xFFF00000)
                    vram_capped = ram_int < 0 or ram_int >= 0xFFF00000
                    vram_mb = 0 if ram_int <= 0 else round(ram_int / (1024 * 1024))
                    gpus.append({
                        "name": str(item.get("Name", "Generic Display Adapter")),
                        "driver_version": str(item.get("DriverVersion", "Unknown")),
                        "vram_mb": str(vram_mb),
                        "vram_reported_capped": vram_capped,
                    })
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            logger.debug("PowerShell GPU detection failed: %s", exc)

    if not gpus and shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            if proc.returncode == 0:
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        gpus.append({
                            "name": parts[0],
                            "driver_version": parts[1],
                            "vram_mb": parts[2],
                            "vram_reported_capped": False,
                        })
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("nvidia-smi GPU detection failed: %s", exc)

    return gpus


def _check_vulkan_libraries() -> Dict[str, bool]:
    """Inspect system library paths for Vulkan runtime components."""
    vulkan_found = False
    search_paths = [
        os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "System32", "vulkan-1.dll"),
        os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "SysWOW64", "vulkan-1.dll"),
    ]
    for p in search_paths:
        if os.path.isfile(p):
            vulkan_found = True
            break

    return {
        "vulkan_runtime_present": vulkan_found,
        "ollama_igpu_enable_env": os.environ.get("OLLAMA_IGPU_ENABLE") == "1",
        "ollama_flash_attention_env": os.environ.get("OLLAMA_FLASH_ATTENTION") in ("1", "true", "True"),
        "ollama_kv_cache_type": os.environ.get("OLLAMA_KV_CACHE_TYPE", "f16"),
    }


def _summarize_ps_models(ps_data: Dict[str, Any]) -> Dict[str, Any]:
    """Extract loaded model names and GPU VRAM vs total size offload ratio."""
    if not isinstance(ps_data, dict):
        return {"names": [], "details": []}
    models: List[str] = []
    details: List[Dict[str, Any]] = []
    for m in ps_data.get("models", []):
        if not isinstance(m, dict):
            continue
        name = str(m.get("name", ""))
        raw_sz = m.get("size")
        raw_vr = m.get("size_vram")
        try:
            size_bytes = 0 if (raw_sz is None or isinstance(raw_sz, bool)) else int(raw_sz)
        except (TypeError, ValueError):
            size_bytes = 0
        try:
            vram_bytes = 0 if (raw_vr is None or isinstance(raw_vr, bool)) else int(raw_vr)
        except (TypeError, ValueError):
            vram_bytes = 0
        offload_pct = round((vram_bytes / size_bytes) * 100.0, 1) if size_bytes > 0 else 0.0
        models.append(name)
        details.append({
            "name": name,
            "size_mb": round(size_bytes / (1024 * 1024), 1),
            "vram_mb": round(vram_bytes / (1024 * 1024), 1),
            "vram_offload_pct": offload_pct,
        })
    return {"names": models, "details": details}


def execute_ollama_vulkan_accelerator_check(
    host: str = "http://127.0.0.1:11434",
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Audit GPU accelerators, Vulkan runtime presence, and Ollama VRAM offloading."""
    base_url = validate_http_endpoint(host)
    if output_path is not None:
        validate_safe_output_path(output_path, field_name="output_path")
    gpus = _detect_gpus()
    vulkan_state = _check_vulkan_libraries()

    daemon_online = False
    active_models: List[str] = []
    active_model_telemetry: List[Dict[str, Any]] = []
    daemon_version = "unknown"
    ctx = ssl.create_default_context() if base_url.startswith("https://") else None

    try:
        req = urllib.request.Request(f"{base_url}/api/version")
        with safe_urlopen(req, timeout=3, context=ctx) as resp:
            ver_data = json.loads(resp.read(1024 * 1024).decode("utf-8", errors="replace"))
            daemon_version = str(ver_data.get("version", "unknown")) if isinstance(ver_data, dict) else "unknown"
            daemon_online = True

        req_ps = urllib.request.Request(f"{base_url}/api/ps")
        with safe_urlopen(req_ps, timeout=3, context=ctx) as resp_ps:
            ps_data = json.loads(resp_ps.read(1024 * 1024).decode("utf-8", errors="replace"))
            ps_summary = _summarize_ps_models(ps_data)
            active_models = ps_summary["names"]
            active_model_telemetry = ps_summary["details"]
    except (urllib.error.URLError, OSError, ValueError) as exc:
        logger.debug("Ollama check failed for %s: %s", sanitize_ai_text(base_url), sanitize_ai_text(str(exc)))
        daemon_online = False

    has_amd_igpu = any("amd" in g["name"].lower() or "radeon" in g["name"].lower() for g in gpus)

    recommendations: List[str] = []
    if has_amd_igpu and not vulkan_state["ollama_igpu_enable_env"]:
        recommendations.append("Set environment variable OLLAMA_IGPU_ENABLE=1 to offload models to AMD Radeon unified memory.")
    if not vulkan_state["vulkan_runtime_present"]:
        recommendations.append("Install latest GPU display drivers containing official Vulkan 1.3 runtime libraries.")
    if not daemon_online:
        recommendations.append("Start local Ollama server via 'ollama serve' to enable LLM API inference.")
    if active_model_telemetry and any(m["vram_offload_pct"] < 100.0 for m in active_model_telemetry):
        recommendations.append("Loaded model has partial CPU fallback (<100% VRAM offload); consider Q4_K_M quantization or OLLAMA_FLASH_ATTENTION=1.")

    result = {
        "status": "success",
        "host": sanitize_ai_text(base_url),
        "daemon_online": daemon_online,
        "daemon_version": daemon_version,
        "gpus_detected": gpus,
        "gpu_count": len(gpus),
        "vulkan_runtime_detected": vulkan_state["vulkan_runtime_present"],
        "ollama_igpu_env_set": vulkan_state["ollama_igpu_enable_env"],
        "ollama_flash_attention_set": vulkan_state["ollama_flash_attention_env"],
        "ollama_kv_cache_type": vulkan_state["ollama_kv_cache_type"],
        "active_models_in_memory": active_models,
        "active_model_telemetry": active_model_telemetry,
        "recommendations": recommendations,
    }

    if output_path:
        atomic_write_text(output_path, json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Local hardware accelerator auditor diagnosing Vulkan/CUDA and Ollama offloading."
    )
    parser.add_argument("--host", default="http://127.0.0.1:11434", help="Ollama daemon URL")
    parser.add_argument("--output", "-o", help="Path to write JSON diagnostic report")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        res = execute_ollama_vulkan_accelerator_check(
            host=args.host,
            output_path=args.output,
        )
        print(f"Accelerators Detected: {res['gpu_count']} GPUs | Vulkan Runtime: {res['vulkan_runtime_detected']} | Ollama Online: {res['daemon_online']}")
        for g in res["gpus_detected"]:
            print(f"  - {g['name']} (VRAM: {g['vram_mb']} MB, Driver: {g['driver_version']})")
        for rec in res["recommendations"]:
            print(f"  [Recommendation] {rec}")
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {sanitize_ai_text(str(exc))}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
