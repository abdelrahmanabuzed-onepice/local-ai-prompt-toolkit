"""Versioned prompt template repository and parameter interpolation manager."""

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional


from local_ai_prompt_toolkit.tools._privacy import (
    atomic_write_text,
    has_control_chars,
    has_symlink_or_reparse_ancestor,
    is_symlink_or_reparse,
    read_safe_input_bytes,
    sanitize_ai_text,
    validate_safe_output_path,
)

_is_reparse_or_symlink = has_symlink_or_reparse_ancestor


def _semver_sort_key(version: str) -> tuple:
    """Parse SemVer version strings cleanly so 1.10.0 sorts numerically above 1.9.0."""
    m = re.match(r"^\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?(.*)$", str(version or ""))
    if not m:
        return (0, 0, 0, str(version or ""))
    return (
        int(m.group(1)),
        int(m.group(2) or 0),
        int(m.group(3) or 0),
        0 if not m.group(4) else 1,
        m.group(4),
    )


class PromptTemplateVault:
    """In-memory and file-backed prompt template registry."""

    def __init__(self, storage_path: Optional[str] = None):
        if storage_path is not None:
            validate_safe_output_path(storage_path, field_name="storage_path")
        self.storage_path = storage_path
        self.templates: Dict[str, Dict[str, Any]] = {}
        if storage_path and os.path.lexists(storage_path):
            try:
                raw_vault = read_safe_input_bytes(storage_path, field_name="storage_path").decode("utf-8-sig")
                loaded = json.loads(raw_vault)
                if not isinstance(loaded, dict) or not all(
                    isinstance(v, dict) and isinstance(v.get("name"), str) and isinstance(v.get("template"), str)
                    for v in loaded.values()
                ):
                    raise ValueError(
                        "Prompt vault storage must map keys to template objects containing 'name' and 'template'."
                    )
                self.templates = loaded
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupted prompt vault JSON: {exc}") from exc

    def register(
        self,
        name: str,
        template: str,
        version: str = "1.0.0",
        description: str = "",
        required_params: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Register a new template or revision."""
        if not isinstance(name, str) or not name.strip() or has_control_chars(name):
            raise ValueError("Template name must be a non-empty string.")
        if not isinstance(template, str):
            raise ValueError("Template body must be a string.")
        if not isinstance(version, str) or not version.strip() or has_control_chars(version):
            raise ValueError("Template version must be a non-empty string.")
        name = name.strip()
        version = version.strip()
        # Find parameters defined as {{param_name}}
        inferred = re.findall(r"\{\{([a-zA-Z0-9_]+)\}\}", template)
        req_params = required_params or sorted(list(set(inferred)))

        entry = {
            "name": name,
            "version": version,
            "description": description,
            "template": template,
            "required_params": req_params,
        }
        key = f"{name}@{version}"
        self.templates[key] = entry

        if self.storage_path:
            atomic_write_text(self.storage_path, json.dumps(self.templates, indent=2, ensure_ascii=False), encoding="utf-8")

        return entry

    def render(self, name: str, version: Optional[str] = None, params: Optional[Dict[str, Any]] = None) -> str:
        """Single-pass interpolate parameters into prompt template, preventing nested placeholder expansion."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Template name must be a non-empty string.")
        if params is not None and not isinstance(params, dict):
            raise ValueError("Template render parameters must be a dict mapping.")
        params = params or {}
        # Find template
        matching = [v for k, v in self.templates.items() if v["name"] == name]
        if not matching:
            raise KeyError(f"Template '{name}' not found in vault.")

        if version:
            selected = next((m for m in matching if m.get("version") == version), None)
            if not selected:
                raise KeyError(f"Version '{version}' for template '{name}' not found.")
        else:
            # Pick highest semantic version rather than dict insertion order
            selected = max(matching, key=lambda m: _semver_sort_key(str(m.get("version", "0.0.0"))))

        # Validate required parameters
        req_params = selected.get("required_params") or []
        missing = [p for p in req_params if p not in params]
        if missing:
            raise ValueError(f"Missing required template parameter(s): {missing}")

        return re.sub(
            r"\{\{([a-zA-Z0-9_]+)\}\}",
            lambda m: str(params[m.group(1)]) if m.group(1) in params else m.group(0),
            selected["template"],
        )


def execute_prompt_template_vault(
    action: str,
    vault_path: str,
    name: str,
    version: str = "1.0.0",
    template_text: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Manage and render versioned prompt templates.

    Args:
        action: Vault operation ('register', 'render', 'list').
        vault_path: Path to JSON storage vault file.
        name: Template name identifier.
        version: Semantic version string.
        template_text: Template string with {{params}} for registration.
        params: Key-value parameters for rendering.
        output_path: Optional destination to write JSON result.

    Returns:
        Structured dictionary reporting operation result.
    """
    if output_path is not None:
        validate_safe_output_path(output_path, field_name="output_path")
    vault = PromptTemplateVault(storage_path=vault_path)

    if action == "register":
        if not template_text:
            raise ValueError("Template text is required for registration.")
        reg = vault.register(name=name, template=template_text, version=version)
        result = {
            "status": "success",
            "action": "register",
            "template": reg,
        }

    elif action == "render":
        if params is not None and not isinstance(params, dict):
            raise ValueError("Template render parameters must be a JSON object.")
        rendered = vault.render(name=name, version=version, params=params or {})
        result = {
            "status": "success",
            "action": "render",
            "name": name,
            "version": version,
            "rendered_prompt": rendered,
        }

    elif action == "list":
        result = {
            "status": "success",
            "action": "list",
            "total_templates": len(vault.templates),
            "templates": list(vault.templates.values()),
        }
    else:
        raise ValueError(f"Unknown action: {action}. Choose 'register', 'render', or 'list'.")

    if output_path:
        atomic_write_text(output_path, json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Versioned prompt template repository and parameter interpolation manager."
    )
    parser.add_argument(
        "--action",
        "-a",
        choices=["register", "render", "list"],
        required=True,
        help="Vault action",
    )
    parser.add_argument("--vault", "-v", default="prompt_vault.json", help="Path to vault JSON file")
    parser.add_argument("--name", "-n", default="default_prompt", help="Template name")
    parser.add_argument("--version", default="1.0.0", help="Template version")
    parser.add_argument("--template", "-t", help="Template content string")
    parser.add_argument("--params-json", "-p", help="JSON dictionary of parameters for rendering")
    parser.add_argument("--output", "-o", help="Path to write JSON output")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        p_dict = json.loads(args.params_json) if args.params_json else {}
        res = execute_prompt_template_vault(
            action=args.action,
            vault_path=args.vault,
            name=args.name,
            version=args.version,
            template_text=args.template,
            params=p_dict,
            output_path=args.output,
        )
        if args.action == "render":
            print(f"Rendered Prompt:\n{res['rendered_prompt']}")
        else:
            print(f"Action '{res['action']}' completed successfully")
        return 0
    except Exception as exc:
        from local_ai_prompt_toolkit.tools._privacy import sanitize_ai_text

        sys.stderr.write(f"Error: {sanitize_ai_text(str(exc))}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
