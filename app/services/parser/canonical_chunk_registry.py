"""Canonical parent-child chunk boundary shared by synthetic-node V1 and V2."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from app.services.parser.isolated_chunker import build_parent_child_chunks
from app.services.parser.isolated_retriever import validate_chunk_contract


CANONICAL_REGISTRY_SCHEMA_VERSION = "canonical-parent-child-registry.v1"
CANONICAL_CHUNK_BOUNDARY_VERSION = "canonical-chunk-boundary.v1"
CHUNKER_SCHEMA_VERSION = "isolated-chunk.v2"


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _chunk_to_dict(chunk: Any) -> dict[str, Any]:
    if isinstance(chunk, dict):
        return dict(chunk)
    as_dict = getattr(chunk, "as_dict", None)
    if callable(as_dict):
        return dict(as_dict())
    raise TypeError(f"Unsupported chunk record: {type(chunk).__name__}")


def _sanitize_markdown(markdown_text: str) -> str:
    """Remove only terminal reference sections from the chunking input."""
    lines = markdown_text.splitlines()
    if not lines:
        return ""

    heading_patterns = [
        re.compile(
            r"^\s*#*\s*(references?|bibliography|daftar\s+pustaka|referensi)\s*:?\s*$",
            re.IGNORECASE,
        ),
        re.compile(
            r"^\s*#*\s*(\d+(?:\.\d+)*|[ivxlcdm]+)[\.)]?\s+"
            r"(references?|bibliography|daftar\s+pustaka|referensi)\s*:?\s*$",
            re.IGNORECASE,
        ),
    ]
    citation_patterns = [
        re.compile(r"\[[0-9]{1,3}\]"),
        re.compile(r"\([12][0-9]{3}[a-z]?\)"),
        re.compile(r"\bdoi\b", re.IGNORECASE),
    ]

    def looks_like_reference_window(window_lines: list[str]) -> bool:
        non_empty = [line.strip() for line in window_lines if line.strip()]
        if not non_empty:
            return False
        evidence = 0
        for line in non_empty:
            if any(pattern.search(line) for pattern in citation_patterns):
                evidence += 1
        return evidence >= max(2, len(non_empty) // 3)

    cut_index: int | None = None
    min_pos = max(5, int(len(lines) * 0.35))
    for index, line in enumerate(lines):
        if index < min_pos:
            continue
        if any(pattern.match(line) for pattern in heading_patterns):
            reference_window = lines[index + 1:index + 9]
            if looks_like_reference_window(reference_window) or index >= int(len(lines) * 0.5):
                cut_index = index
                break

    if cut_index is None:
        fallback = re.search(
            r"(?im)^\s*#*\s*(\d+(?:\.\d+)*|[ivxlcdm]+)?\s*[\.)-]?\s*"
            r"(references?|bibliography|daftar\s+pustaka|referensi)\s*:?\s*$",
            markdown_text,
        )
        if fallback and fallback.start() > len(markdown_text) * 0.35:
            return markdown_text[:fallback.start()].strip()

    if cut_index is not None:
        return "\n".join(lines[:cut_index]).strip()
    return markdown_text.strip()


def canonicalize_chunking_markdown(markdown: str) -> str:
    """Return the sole deterministic input accepted by the chunker."""
    if not isinstance(markdown, str):
        raise TypeError("markdown must be a string")
    normalized = markdown.replace("\r\n", "\n").replace("\r", "\n")
    canonical = _sanitize_markdown(normalized).strip()
    if not canonical:
        raise ValueError("Canonical markdown is empty")
    return canonical


def resolve_canonical_document_id(pdf_path: Path) -> str:
    match = re.match(r"^(\d{3})(?:$|[_-])", pdf_path.stem)
    return match.group(1) if match else pdf_path.stem


def _identity_payload(registry: dict[str, Any]) -> dict[str, Any]:
    return {
        "document_id": registry["document_id"],
        "canonical_boundary_version": registry["canonical_boundary_version"],
        "chunker_schema_version": registry["chunker_schema_version"],
        "canonical_markdown_sha256": registry["canonical_markdown_sha256"],
        "parents": registry["parents"],
        "children": registry["children"],
    }


def registry_sha256(registry: dict[str, Any]) -> str:
    serialized = json.dumps(
        _identity_payload(registry),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return _sha256_text(serialized)


def build_canonical_parent_child_registry(
    *,
    markdown: str,
    document_id: str,
    source_file: str = "",
) -> dict[str, Any]:
    canonical_markdown = canonicalize_chunking_markdown(markdown)
    parents, children = build_parent_child_chunks(
        canonical_markdown,
        document_id,
    )
    contract_report = validate_chunk_contract(parents, children)
    if not contract_report.valid:
        raise ValueError(
            "Canonical parent-child contract failed: "
            f"{json.dumps(contract_report.as_dict(), ensure_ascii=False)}"
        )

    parent_records = [_chunk_to_dict(parent) for parent in parents]
    child_records = [_chunk_to_dict(child) for child in children]
    registry = {
        "schema_version": CANONICAL_REGISTRY_SCHEMA_VERSION,
        "document_id": document_id,
        "source_file": source_file,
        "canonical_boundary_version": CANONICAL_CHUNK_BOUNDARY_VERSION,
        "chunker_schema_version": CHUNKER_SCHEMA_VERSION,
        "canonical_markdown_sha256": _sha256_text(canonical_markdown),
        "parents": parent_records,
        "children": child_records,
        "parent_count": len(parent_records),
        "child_count": len(child_records),
        "contract_report": contract_report.as_dict(),
    }
    registry["registry_sha256"] = registry_sha256(registry)
    return registry


def validate_registry_for_source(
    registry: dict[str, Any],
    *,
    markdown: str,
    document_id: str,
) -> None:
    if registry.get("schema_version") != CANONICAL_REGISTRY_SCHEMA_VERSION:
        raise ValueError("Unsupported canonical registry schema")
    if registry.get("document_id") != document_id:
        raise ValueError("Canonical registry document_id mismatch")
    canonical_markdown = canonicalize_chunking_markdown(markdown)
    if registry.get("canonical_markdown_sha256") != _sha256_text(canonical_markdown):
        raise ValueError("Canonical markdown hash mismatch")
    if registry.get("registry_sha256") != registry_sha256(registry):
        raise ValueError("Canonical registry hash mismatch")
    if registry.get("parent_count") != len(registry.get("parents") or []):
        raise ValueError("Canonical registry parent count mismatch")
    if registry.get("child_count") != len(registry.get("children") or []):
        raise ValueError("Canonical registry child count mismatch")
    contract_report = validate_chunk_contract(
        registry.get("parents") or [],
        registry.get("children") or [],
    )
    if not contract_report.valid:
        raise ValueError(
            "Loaded canonical parent-child contract failed: "
            f"{json.dumps(contract_report.as_dict(), ensure_ascii=False)}"
        )


def write_registry_atomic(path: Path, registry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(registry, ensure_ascii=False, indent=2) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_or_build_canonical_registry(
    *,
    markdown: str,
    document_id: str,
    source_file: str,
    registry_path: Path,
    force: bool = False,
) -> dict[str, Any]:
    if registry_path.exists() and not force:
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
            validate_registry_for_source(
                registry,
                markdown=markdown,
                document_id=document_id,
            )
            return registry
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass

    registry = build_canonical_parent_child_registry(
        markdown=markdown,
        document_id=document_id,
        source_file=source_file,
    )
    write_registry_atomic(registry_path, registry)
    return registry
