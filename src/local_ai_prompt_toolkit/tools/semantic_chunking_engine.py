"""Semantic document chunking engine preserving heading boundaries and coherent paragraphs for RAG pipelines."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

from local_ai_prompt_toolkit.tools._privacy import (
    atomic_write_text,
    has_symlink_or_reparse_ancestor,
    read_safe_input_bytes,
    sanitize_ai_text,
    validate_safe_input_path,
    validate_safe_output_path,
)


def _split_into_paragraphs(text: str) -> List[str]:
    """Split raw markdown or text into paragraphs while preserving structure."""
    blocks = re.split(r"\n\s*\n", text)
    return [b.strip() for b in blocks if b.strip()]


def _split_oversized_paragraph(para: str, max_chunk_size: int, chunk_overlap: int) -> List[str]:
    """Slice an oversized single paragraph along whitespace boundaries within max_chunk_size."""
    if len(para) <= max_chunk_size:
        return [para]
    parts: List[str] = []
    start = 0
    n = len(para)
    while start < n:
        end = min(n, start + max_chunk_size)
        if end < n:
            cut = para.rfind(" ", start + 1, end + 1)
            if cut > start:
                end = cut
        piece = para[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= n:
            break
        next_start = end - chunk_overlap if chunk_overlap > 0 else end
        if next_start <= start:
            next_start = end
        while next_start < n and para[next_start].isspace():
            next_start += 1
        start = next_start
    return parts


def execute_semantic_chunking_engine(
    input_path: Optional[str] = None,
    text: Optional[str] = None,
    max_chunk_size: int = 800,
    chunk_overlap: int = 100,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Segment large text or markdown files into coherent chunks respecting boundaries.

    Args:
        input_path: Path to target document.
        text: Raw document text string.
        max_chunk_size: Target maximum character limit per segment.
        chunk_overlap: Overlap characters between adjacent segments.
        output_path: Optional destination to write JSON chunks.

    Returns:
        Structured dictionary listing segmented chunks and boundary statistics.
    """
    if isinstance(max_chunk_size, bool) or not isinstance(max_chunk_size, int) or max_chunk_size < 1:
        raise ValueError("max_chunk_size must be a positive integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int) or chunk_overlap < 0 or chunk_overlap >= max_chunk_size:
        raise ValueError("chunk_overlap must be an integer >= 0 and < max_chunk_size.")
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

    paragraphs = _split_into_paragraphs(content)
    chunks: List[Dict[str, Any]] = []

    current_chunk = ""
    current_headings: List[str] = []
    chunk_index = 1

    for raw_para in paragraphs:
        heading_line = raw_para.split("\n", 1)[0].strip() if raw_para.startswith("#") else None
        for idx_sub, para in enumerate(_split_oversized_paragraph(raw_para, max_chunk_size, chunk_overlap)):
            if heading_line and idx_sub == 0:
                current_headings.append(heading_line)

            # Check if adding this paragraph exceeds maximum chunk size
            if current_chunk and (len(current_chunk) + len(para) + 2 > max_chunk_size):
                chunks.append({
                    "chunk_id": chunk_index,
                    "character_count": len(current_chunk),
                    "headings": list(current_headings),
                    "content": current_chunk,
                })
                chunk_index += 1
                # Compute bounded overlap tail so overlap + para stays <= max_chunk_size
                room_for_overlap = max_chunk_size - len(para) - 2
                if chunk_overlap > 0 and room_for_overlap > 0:
                    overlap_prefix = current_chunk[-min(chunk_overlap, room_for_overlap):]
                    current_chunk = (overlap_prefix + "\n\n" + para).strip()
                else:
                    current_chunk = para
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para

    if current_chunk:
        chunks.append({
            "chunk_id": chunk_index,
            "character_count": len(current_chunk),
            "headings": list(current_headings),
            "content": current_chunk,
        })

    result = {
        "status": "success",
        "total_characters": len(content),
        "total_chunks": len(chunks),
        "max_chunk_size": max_chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunks": chunks,
    }

    if output_path:
        atomic_write_text(output_path, json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Semantic document chunking engine preserving heading boundaries for RAG."
    )
    parser.add_argument("--input", "-i", help="Path to input text or markdown document")
    parser.add_argument("--text", "-t", help="Raw input string")
    parser.add_argument("--max-size", "-m", type=int, default=800, help="Max characters per chunk")
    parser.add_argument("--overlap", "-o", type=int, default=100, help="Overlap characters between chunks")
    parser.add_argument("--output", help="Path to write JSON chunk records")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        res = execute_semantic_chunking_engine(
            input_path=args.input,
            text=args.text,
            max_chunk_size=args.max_size,
            chunk_overlap=args.overlap,
            output_path=args.output,
        )
        print(f"Segmented {res['total_characters']} characters into {res['total_chunks']} chunks")
        return 0
    except Exception as exc:
        sys.stderr.write(f"Error: {sanitize_ai_text(str(exc))}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
