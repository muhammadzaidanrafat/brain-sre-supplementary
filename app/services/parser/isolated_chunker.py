"""Contract-first parent chunk generation for parser retrieval Markdown.

This module is intentionally isolated from the legacy chunker and retriever.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import re
from typing import Callable, Iterable, Optional

from .section_contract import (
    ALIAS_TO_FAMILY,
    FAMILY_ALIASES,
    PRIMARY_BODY_FAMILIES,
    retrieval_fields,
)

SCHEMA_VERSION = "isolated-chunk.v2"
PARENT_TOKEN_CAP = 768
CHILD_TOKEN_CAP = 384
OVERLAP_TOKENS = 0
_HEADING_RE = re.compile(r"^(?P<marks>#{2,3})\s+(?P<label>.*?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CONTINUATION_PREFIXES = frozenset(
    {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "that", "the", "to", "using", "with"}
)
_METADATA_HEADING_LABELS = frozenset(
    {"filename", "file name", "title alternate", "title alternative", "oleh", "author", "authors", "affiliation", "affiliations", "pumi"}
)
_TABLE_CAPTION_RE = re.compile(r"^(?:table|tabel|figure|gambar)\s*\d+\b", re.IGNORECASE)

_TOKEN_COUNTER = Callable[[str], int]

# Compatibility aliases remain private so existing isolated tests keep working,
# while the registry itself is owned by section_contract.py.
_FAMILY_ALIASES = FAMILY_ALIASES
_ALIAS_TO_FAMILY = ALIAS_TO_FAMILY


def _default_token_counter(text: str) -> int:
    """Fallback counter for local tests; production callers inject target tokenizers."""
    return len(re.findall(r"\S+", text))


def normalize_heading_label(label: str) -> str:
    """Normalize only for matching; callers keep original heading labels."""
    value = re.sub(r"[`*_]", "", label or "")
    value = re.sub(r"\s+", " ", value.strip().rstrip(":").strip())
    words = value.split()

    # OCR sometimes spaces every character in a known heading.  Only collapse
    # a complete single-letter run when the joined value is a registered
    # family/metadata alias; arbitrary labels such as ``A B`` must remain
    # unchanged rather than being guessed.
    if words and all(len(word) == 1 and word.isalpha() and word.isupper() for word in words):
        joined = "".join(words).casefold()
        if joined in _ALIAS_TO_FAMILY or joined in _METADATA_HEADING_LABELS:
            return joined

    collapsed: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        if (
            len(word) == 1
            and word.isalpha()
            and word.isupper()
            and index + 1 < len(words)
            and words[index + 1]
            and len(words[index + 1]) > 1
            and words[index + 1][0].isalpha()
            and words[index + 1].isupper()
        ):
            collapsed.append(word + words[index + 1])
            index += 2
            continue
        collapsed.append(word)
        index += 1
    value = " ".join(collapsed)
    return value.casefold()


def section_family_for_heading(label: str) -> Optional[str]:
    normalized = normalize_heading_label(label)
    direct = _ALIAS_TO_FAMILY.get(normalized)
    if direct:
        return direct

    slash_families = {
        _ALIAS_TO_FAMILY[part]
        for part in re.split(r"\s*/\s*", normalized)
        if part in _ALIAS_TO_FAMILY
    }
    return slash_families.pop() if len(slash_families) == 1 else None


def _family_for_orphan_h3(label: str) -> Optional[str]:
    family = section_family_for_heading(label)
    return family if family in PRIMARY_BODY_FAMILIES else None


def _retrieval_fields(section_family: str) -> tuple[str, str]:
    return retrieval_fields(section_family)


def _heading_status(level: int, label: str) -> str:
    normalized = normalize_heading_label(label)
    if level == 3 and _looks_like_continuation_heading(label):
        return "low_confidence_h3"
    if normalized in _METADATA_HEADING_LABELS:
        return "metadata_heading"
    if _TABLE_CAPTION_RE.match(label.strip()):
        return "table_caption_heading"
    return f"valid_h{level}"


def _looks_like_continuation_heading(label: str) -> bool:
    """Detect prose fragments without rejecting lowercase technical headings."""
    value = re.sub(r"\s+", " ", label or "").strip()
    if not value:
        return True
    words = value.split()
    first = words[0].casefold()
    return bool(
        value[-1:] in ".,;?!"
        or first in _CONTINUATION_PREFIXES
        or len(words) > 14
    )


def audit_heading_structure(markdown_text: str) -> dict[str, object]:
    """Summarize structural heading confidence without changing chunk schema."""
    counts: Counter[str] = Counter()
    labels: dict[str, list[str]] = {}
    for raw_line in markdown_text.splitlines():
        match = _HEADING_RE.match(raw_line.rstrip("\r\n"))
        if not match:
            continue
        level = len(match.group("marks"))
        label = match.group("label").strip()
        status = _heading_status(level, label)
        counts[status] += 1
        labels.setdefault(status, []).append(label)
    return {
        "counts": dict(sorted(counts.items())),
        "labels": {key: sorted(set(value)) for key, value in labels.items()},
        "low_confidence_h3_count": counts.get("low_confidence_h3", 0),
        "metadata_heading_count": counts.get("metadata_heading", 0),
        "table_caption_heading_count": counts.get("table_caption_heading", 0),
    }


@dataclass(frozen=True)
class SourceBlock:
    block_id: str
    text: str
    line_start: int
    line_end: int
    char_start: int
    char_end: int
    heading_level: Optional[int] = None
    heading_label: Optional[str] = None
    section_path: tuple[str, ...] = ()
    section_family: str = "general"
    parent_scope: str = "document_root"
    section_heading_level: Optional[int] = None
    semantic_roles: tuple[str, ...] = ()
    structural_status: str = "body"


@dataclass(frozen=True)
class _Fragment:
    text: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int


@dataclass(frozen=True)
class ParentChunk:
    schema_version: str
    document_id: str
    chunk_id: str
    chunk_role: str
    parent_id: Optional[str]
    sequence: int
    section_scope: str
    source_heading_label: Optional[str]
    source_heading_level: Optional[int]
    section_path: tuple[str, ...]
    section_family: str
    retrieval_family: str
    retrieval_role: str
    content: str
    token_count: int
    source_line_start: int
    source_line_end: int
    source_block_ids: tuple[str, ...]
    source_char_start: int
    source_char_end: int
    content_hash: str
    semantic_roles: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "chunk_role": self.chunk_role,
            "parent_id": self.parent_id,
            "sequence": self.sequence,
            "section_scope": self.section_scope,
            "source_heading_label": self.source_heading_label,
            "source_heading_level": self.source_heading_level,
            "section_path": list(self.section_path),
            "section_family": self.section_family,
            "retrieval_family": self.retrieval_family,
            "retrieval_role": self.retrieval_role,
            "content": self.content,
            "token_count": self.token_count,
            "source_line_start": self.source_line_start,
            "source_line_end": self.source_line_end,
            "source_block_ids": list(self.source_block_ids),
            "source_char_start": self.source_char_start,
            "source_char_end": self.source_char_end,
            "content_hash": self.content_hash,
            "semantic_roles": list(self.semantic_roles),
        }



@dataclass(frozen=True)
class ChildChunk(ParentChunk):
    """Child retrieval unit using the same serialized contract as parent."""


def serialize_chunks(chunks: Iterable[ParentChunk]) -> list[dict[str, object]]:
    """Serialize parent or child records without transient embedding fields."""
    return [chunk.as_dict() for chunk in chunks]


def _scoped_block(block: SourceBlock, start: int, end: int) -> Optional[SourceBlock]:
    clip_start = max(block.char_start, start)
    clip_end = min(block.char_end, end)
    if clip_start >= clip_end:
        return None
    local_start = clip_start - block.char_start
    local_end = clip_end - block.char_start
    return SourceBlock(
        **{
            **block.__dict__,
            "text": block.text[local_start:local_end],
            "char_start": clip_start,
            "char_end": clip_end,
            "line_start": _line_number_at(block.text, local_start, block.line_start),
            "line_end": _line_number_at(block.text, max(local_start, local_end - 1), block.line_start),
        }
    )


def build_child_chunks(
    markdown_text: str,
    parents: Iterable[ParentChunk],
    document_id: str,
    child_token_counter: Optional[_TOKEN_COUNTER] = None,
) -> list[ChildChunk]:
    """Create H3-bounded child retrieval units inside existing parents."""
    if not document_id.strip():
        raise ValueError("document_id must be non-empty")

    token_counter = child_token_counter or _default_token_counter
    source_blocks = {
        block.block_id: block
        for block in scan_source_blocks(markdown_text)
        if block.heading_level is None and block.text.strip()
    }
    children: list[ChildChunk] = []

    for parent in parents:
        current_path: Optional[tuple[str, ...]] = None
        current_fragments: list[tuple[SourceBlock, _Fragment]] = []

        def flush() -> None:
            nonlocal current_fragments
            if not current_fragments:
                return
            content = "\n\n".join(fragment.text for _, fragment in current_fragments)
            first_block, first_fragment = current_fragments[0]
            last_block, last_fragment = current_fragments[-1]
            path = first_block.section_path or parent.section_path
            source_heading = path[-1] if path != ("Main Content",) else None
            chunk_id = (
                f"doc:{document_id}:parent:{parent.sequence:04d}:"
                f"child:{len([item for item in children if item.parent_id == parent.chunk_id]):04d}"
            )
            children.append(
                ChildChunk(
                    schema_version=SCHEMA_VERSION,
                    document_id=document_id,
                    chunk_id=chunk_id,
                    chunk_role="child",
                    parent_id=parent.chunk_id,
                    sequence=len(children),
                    section_scope="h3" if len(path) > 1 or first_block.section_heading_level == 3 else parent.section_scope,
                    source_heading_label=source_heading,
                    source_heading_level=first_block.section_heading_level,
                    section_path=path,
                    section_family=parent.section_family,
                    retrieval_family=parent.retrieval_family,
                    retrieval_role=parent.retrieval_role,
                    content=content,
                    token_count=token_counter(content),
                    source_line_start=first_fragment.line_start,
                    source_line_end=last_fragment.line_end,
                    source_block_ids=tuple(dict.fromkeys(block.block_id for block, _ in current_fragments)),
                    source_char_start=first_fragment.char_start,
                    source_char_end=last_fragment.char_end,
                    content_hash=_content_hash(content),
                    semantic_roles=parent.semantic_roles,
                )
            )
            current_fragments = []

        for block_id in parent.source_block_ids:
            block = source_blocks.get(block_id)
            if block is None:
                continue
            scoped = _scoped_block(block, parent.source_char_start, parent.source_char_end)
            if scoped is None:
                continue
            path = scoped.section_path or parent.section_path
            for fragment in _fragment_block(scoped, token_counter, CHILD_TOKEN_CAP):
                if current_path != path:
                    flush()
                    current_path = path
                candidate = current_fragments + [(scoped, fragment)]
                candidate_content = "\n\n".join(item.text for _, item in candidate)
                if current_fragments and token_counter(candidate_content) > CHILD_TOKEN_CAP:
                    flush()
                    current_path = path
                current_fragments.append((scoped, fragment))
        flush()

    return children


def build_parent_child_chunks(
    markdown_text: str,
    document_id: str,
    parent_token_counter: Optional[_TOKEN_COUNTER] = None,
    child_token_counter: Optional[_TOKEN_COUNTER] = None,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    parents = build_parent_chunks(markdown_text, document_id, parent_token_counter)
    children = build_child_chunks(markdown_text, parents, document_id, child_token_counter)
    updated_parents, updated_children, _profile = apply_document_retrieval_profile(
        parents, children, markdown_text
    )
    return updated_parents, updated_children


def build_document_retrieval_profile(
    markdown_text: str,
    parents: Iterable[ParentChunk],
    children: Iterable[ChildChunk],
) -> dict[str, object]:
    parent_list = list(parents)
    child_list = list(children)
    h2_blocks = [block for block in scan_source_blocks(markdown_text) if block.heading_level == 2]
    family_counts: dict[str, int] = {}
    for chunk in parent_list:
        family_counts[chunk.section_family] = family_counts.get(chunk.section_family, 0) + 1
    abstract_body_token_count = sum(
        chunk.token_count for chunk in parent_list if chunk.section_family == "abstract"
    )
    primary_family_present = any(
        chunk.section_family in PRIMARY_BODY_FAMILIES and chunk.content.strip()
        for chunk in parent_list
    )
    abstract_body_exists = any(
        chunk.section_family == "abstract" and chunk.content.strip() for chunk in parent_list
    )
    fallback_required = abstract_body_exists and not primary_family_present
    fallback_parent_ids = [
        chunk.chunk_id
        for chunk in parent_list
        if fallback_required and chunk.section_family == "abstract" and chunk.content.strip()
    ]
    fallback_parent_id_set = set(fallback_parent_ids)
    fallback_child_ids = [
        chunk.chunk_id
        for chunk in child_list
        if chunk.parent_id in fallback_parent_id_set
    ]
    return {
        "document_id": parent_list[0].document_id if parent_list else "",
        "known_h2_count": sum(
            section_family_for_heading(block.heading_label or "") is not None
            for block in h2_blocks
        ),
        "unknown_h2_count": sum(
            section_family_for_heading(block.heading_label or "") is None
            for block in h2_blocks
        ),
        "family_counts": family_counts,
        "primary_family_present": primary_family_present,
        "abstract_body_token_count": abstract_body_token_count,
        "abstract_overloaded": abstract_body_token_count > PARENT_TOKEN_CAP,
        "fallback_required": fallback_required,
        "fallback_parent_ids": fallback_parent_ids,
        "fallback_child_ids": fallback_child_ids,
        "fallback_duplicate_count": len(fallback_parent_ids) - len(set(fallback_parent_ids)),
    }


def apply_document_retrieval_profile(
    parents: Iterable[ParentChunk],
    children: Iterable[ChildChunk],
    markdown_text: str = "",
) -> tuple[list[ParentChunk], list[ChildChunk], dict[str, object]]:
    parent_list = list(parents)
    child_list = list(children)
    primary_present = any(
        chunk.section_family in PRIMARY_BODY_FAMILIES and chunk.content.strip()
        for chunk in parent_list
    )
    abstract_body_exists = any(
        chunk.section_family == "abstract" and chunk.content.strip() for chunk in parent_list
    )
    fallback_required = abstract_body_exists and not primary_present
    updated_parents: list[ParentChunk] = []
    for parent in parent_list:
        retrieval_family, retrieval_role = _retrieval_fields(parent.section_family)
        if fallback_required and parent.section_family == "abstract" and parent.content.strip():
            retrieval_family, retrieval_role = "fallback_body", "fallback"
        updated_parents.append(
            replace(parent, retrieval_family=retrieval_family, retrieval_role=retrieval_role)
        )
    parent_by_id = {parent.chunk_id: parent for parent in updated_parents}
    updated_children = [
        replace(
            child,
            retrieval_family=parent_by_id[child.parent_id].retrieval_family
            if child.parent_id in parent_by_id
            else child.retrieval_family,
            retrieval_role=parent_by_id[child.parent_id].retrieval_role
            if child.parent_id in parent_by_id
            else child.retrieval_role,
        )
        for child in child_list
    ]
    profile = build_document_retrieval_profile(markdown_text, updated_parents, updated_children)
    return updated_parents, updated_children, profile


def audit_section_family_integrity(
    markdown_text: str,
    parents: Iterable[ParentChunk],
    children: Iterable[ChildChunk],
) -> dict[str, object]:
    """Audit source family, path provenance, retrieval fallback, and lineage."""
    parent_list = list(parents)
    child_list = list(children)
    blocks = scan_source_blocks(markdown_text)
    heading_audit = audit_heading_structure(markdown_text)
    body_blocks = {block.block_id: block for block in blocks if block.heading_level is None}
    h2_labels = sorted(
        {
            block.heading_label or ""
            for block in blocks
            if block.heading_level == 2 and section_family_for_heading(block.heading_label or "") is None
        }
    )
    parent_by_id = {chunk.chunk_id: chunk for chunk in parent_list}
    invalid_section_path_ids: list[str] = []
    source_heading_label_loss_ids: list[str] = []
    for chunk in [*parent_list, *child_list]:
        source_block = body_blocks.get(chunk.source_block_ids[0]) if chunk.source_block_ids else None
        expected_path = source_block.section_path if source_block else ()
        expected_chunk_path = (
            expected_path[:1] if chunk.chunk_role == "parent" else expected_path
        )
        if not chunk.section_path or (expected_chunk_path and chunk.section_path != expected_chunk_path):
            invalid_section_path_ids.append(chunk.chunk_id)
        expected_label = None
        if expected_path == ("Main Content",):
            expected_label = None
        elif expected_path:
            expected_label = expected_path[-1] if chunk.chunk_role == "child" else expected_path[0]
        if chunk.source_heading_label != expected_label:
            source_heading_label_loss_ids.append(chunk.chunk_id)

    profile = build_document_retrieval_profile(markdown_text, parent_list, child_list)
    lineage = audit_lineage(markdown_text, parent_list, child_list)
    fallback_required = bool(profile["fallback_required"])
    fallback_parent_ids = list(profile["fallback_parent_ids"])
    fallback_candidate_missing = fallback_required and not fallback_parent_ids
    fallback_duplicate_parent_ids = sorted(
        chunk_id
        for chunk_id in set(fallback_parent_ids)
        if fallback_parent_ids.count(chunk_id) > 1
    )
    family_mismatch_ids = list(lineage["children"]["family_mismatch_ids"])
    path_mismatch_ids = list(lineage["children"]["path_mismatch_ids"])
    child_outside_parent_ids = list(lineage["children"]["section_mismatch_ids"])
    failures = (
        invalid_section_path_ids
        or source_heading_label_loss_ids
        or family_mismatch_ids
        or path_mismatch_ids
        or child_outside_parent_ids
        or fallback_candidate_missing
        or fallback_duplicate_parent_ids
        or lineage["status"] != "PASS"
    )
    known_h2_count = int(profile["known_h2_count"])
    total_h2_count = known_h2_count + int(profile["unknown_h2_count"])
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "FAIL" if failures else "PASS",
        "known_h2_mapping_coverage": (known_h2_count / total_h2_count) if total_h2_count else 1.0,
        "unknown_known_h2_labels": h2_labels,
        "unknown_h2_labels": h2_labels,
        "unknown_metadata_h2_labels": sorted(
            label for label in h2_labels
            if normalize_heading_label(label) in _METADATA_HEADING_LABELS
        ),
        "unknown_substantive_h2_labels": sorted(
            label for label in h2_labels
            if normalize_heading_label(label) not in _METADATA_HEADING_LABELS
        ),
        "heading_structure": heading_audit,
        "unknown_substantive_parent_count": sum(
            chunk.section_family == "unknown"
            and normalize_heading_label(chunk.section_path[0] if chunk.section_path else "") not in _METADATA_HEADING_LABELS
            for chunk in parent_list
        ),
        "unknown_substantive_child_count": sum(
            chunk.section_family == "unknown"
            and normalize_heading_label(chunk.section_path[0] if chunk.section_path else "") not in _METADATA_HEADING_LABELS
            for chunk in child_list
        ),
        "family_mismatch_ids": family_mismatch_ids,
        "invalid_section_path_ids": sorted(set(invalid_section_path_ids)),
        "child_outside_parent_ids": child_outside_parent_ids,
        "source_heading_label_loss_ids": sorted(set(source_heading_label_loss_ids)),
        "abstract_overloaded_documents": [profile["document_id"]] if profile["abstract_overloaded"] else [],
        "fallback_required_documents": [profile["document_id"]] if fallback_required else [],
        "fallback_candidate_missing_documents": [profile["document_id"]] if fallback_candidate_missing else [],
        "fallback_duplicate_parent_ids": fallback_duplicate_parent_ids,
        "content_loss_chars": lineage["children"]["content_loss_chars"],
        "source_span_loss": {
            "parent": lineage["parents"]["missing_source_spans"],
            "child": lineage["children"]["missing_source_spans"],
        },
        "lineage_status": lineage["status"],
        "profile": profile,
    }


def _merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((start, end) for start, end in intervals if start < end)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _coverage_length(expected: Iterable[tuple[int, int]], actual: Iterable[tuple[int, int]]) -> int:
    merged = _merge_intervals(actual)
    return sum(
        max(0, min(end, covered_end) - max(start, covered_start))
        for start, end in expected
        for covered_start, covered_end in merged
        if covered_end > start and covered_start < end
    )


def _fully_covered(interval: tuple[int, int], actual: Iterable[tuple[int, int]]) -> bool:
    start, end = interval
    return any(covered_start <= start and covered_end >= end for covered_start, covered_end in _merge_intervals(actual))


def _overlap_count(intervals: Iterable[tuple[int, int]]) -> int:
    ordered = sorted((start, end) for start, end in intervals if start < end)
    return sum(1 for previous, current in zip(ordered, ordered[1:]) if current[0] < previous[1])


def _continuation_group_count(chunks: Iterable[ParentChunk | ChildChunk]) -> int:
    groups: Counter[tuple[object, ...]] = Counter()
    for chunk in chunks:
        key = (
            chunk.parent_id if chunk.chunk_role == "child" else None,
            chunk.section_path,
            chunk.section_family,
            chunk.source_heading_label,
        )
        groups[key] += 1
    return sum(max(0, count - 1) for count in groups.values())


def audit_lineage(
    markdown_text: str,
    parents: Iterable[ParentChunk],
    children: Iterable[ChildChunk],
) -> dict[str, object]:
    """Audit source coverage, hierarchy, lineage, and token hard limits."""
    parent_list = list(parents)
    child_list = list(children)
    body_blocks = [
        block for block in scan_source_blocks(markdown_text)
        if block.heading_level is None and block.text.strip()
    ]
    expected = [(block.char_start, block.char_end) for block in body_blocks]
    parent_ranges = [(chunk.source_char_start, chunk.source_char_end) for chunk in parent_list]
    child_ranges = [(chunk.source_char_start, chunk.source_char_end) for chunk in child_list]
    expected_chars = sum(end - start for start, end in expected)
    covered_chars = _coverage_length(expected, parent_ranges)
    child_covered_chars = _coverage_length(expected, child_ranges)
    parent_by_id = {chunk.chunk_id: chunk for chunk in parent_list}
    duplicate_parent_ids = sorted(
        chunk_id for chunk_id in {chunk.chunk_id for chunk in parent_list}
        if sum(item.chunk_id == chunk_id for item in parent_list) > 1
    )
    orphan_children = [child.chunk_id for child in child_list if child.parent_id not in parent_by_id]
    token_violations = [
        chunk.chunk_id
        for chunk in [*parent_list, *child_list]
        if chunk.token_count > (PARENT_TOKEN_CAP if chunk.chunk_role == "parent" else CHILD_TOKEN_CAP)
    ]
    section_mismatches: list[str] = []
    family_mismatches: list[str] = []
    path_mismatches: list[str] = []
    for child in child_list:
        parent = parent_by_id.get(child.parent_id or "")
        if parent is None:
            continue
        if not (parent.source_char_start <= child.source_char_start <= child.source_char_end <= parent.source_char_end):
            section_mismatches.append(child.chunk_id)
        if child.section_family != parent.section_family:
            family_mismatches.append(child.chunk_id)
        if child.section_path[: len(parent.section_path)] != parent.section_path:
            path_mismatches.append(child.chunk_id)
    missing_source_spans = [
        {"start": start, "end": end}
        for start, end in expected
        if not _fully_covered((start, end), parent_ranges)
    ]
    child_missing_source_spans = [
        {"start": start, "end": end}
        for start, end in expected
        if not _fully_covered((start, end), child_ranges)
    ]
    content_loss = expected_chars - child_covered_chars
    failures = (
        missing_source_spans
        or child_missing_source_spans
        or _overlap_count(parent_ranges)
        or _overlap_count(child_ranges)
        or orphan_children
        or duplicate_parent_ids
        or token_violations
        or section_mismatches
        or family_mismatches
        or path_mismatches
        or content_loss
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "FAIL" if failures else "PASS",
        "source": {
            "body_block_count": len(body_blocks),
            "body_chars": expected_chars,
            "parent_covered_chars": covered_chars,
            "child_covered_chars": child_covered_chars,
            "parent_coverage_ratio": (covered_chars / expected_chars) if expected_chars else 1.0,
            "child_coverage_ratio": (child_covered_chars / expected_chars) if expected_chars else 1.0,
        },
        "parents": {
            "count": len(parent_list),
            "continuation_groups": _continuation_group_count(parent_list),
            "duplicate_ids": duplicate_parent_ids,
            "overlap_spans": _overlap_count(parent_ranges),
            "token_violations": [item for item in token_violations if item in {chunk.chunk_id for chunk in parent_list}],
            "missing_source_spans": missing_source_spans,
        },
        "children": {
            "count": len(child_list),
            "continuation_groups": _continuation_group_count(child_list),
            "orphan_ids": orphan_children,
            "overlap_spans": _overlap_count(child_ranges),
            "token_violations": [item for item in token_violations if item in {chunk.chunk_id for chunk in child_list}],
            "section_mismatch_ids": section_mismatches,
            "family_mismatch_ids": family_mismatches,
            "path_mismatch_ids": path_mismatches,
            "missing_source_spans": child_missing_source_spans,
            "content_loss_chars": content_loss,
        },
    }

def _line_number_at(text: str, offset: int, line_start: int) -> int:
    return line_start + text.count("\n", 0, offset)


def scan_source_blocks(markdown_text: str) -> list[SourceBlock]:
    """Scan headings and non-empty body blocks with exact source spans."""
    blocks: list[SourceBlock] = []
    pending: list[tuple[str, int, int, int]] = []
    line_no = 1
    char_pos = 0

    def flush_body() -> None:
        nonlocal pending
        if not pending:
            return
        text = "\n".join(item[0] for item in pending)
        first_line = pending[0][1]
        last_line = pending[-1][1]
        char_start = pending[0][2]
        char_end = pending[-1][3]
        blocks.append(
            SourceBlock(
                block_id=f"block-{len(blocks):06d}",
                text=text,
                line_start=first_line,
                line_end=last_line,
                char_start=char_start,
                char_end=char_end,
            )
        )
        pending = []

    for raw_line in markdown_text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        line_start = char_pos
        line_end = line_start + len(line)
        match = _HEADING_RE.match(line)
        if match:
            heading_level = len(match.group("marks"))
            heading_label = match.group("label").strip()
            structural_status = _heading_status(heading_level, heading_label)
            if structural_status == "low_confidence_h3":
                body_start = line_start + match.start("label")
                pending.append((heading_label, line_no, body_start, line_end))
            else:
                flush_body()
                blocks.append(
                    SourceBlock(
                        block_id=f"block-{len(blocks):06d}",
                        text=line,
                        line_start=line_no,
                        line_end=line_no,
                        char_start=line_start,
                        char_end=line_end,
                        heading_level=heading_level,
                        heading_label=heading_label,
                        structural_status=structural_status,
                    )
                )
        elif line.strip():
            pending.append((line, line_no, line_start, line_end))
        else:
            flush_body()
        char_pos += len(raw_line)
        line_no += 1

    flush_body()
    return _annotate_structure(blocks)


_COMBINED_CONCLUSION_MARKERS = ("dan saran", "/ saran", "recommendation")


def _semantic_roles_for_heading(family: str, normalized_heading: str) -> tuple[str, ...]:
    """Detect a combined conclusion+futurework heading (e.g. "Kesimpulan dan
    Saran") from its own normalized heading text, independently of the
    parser (noise_purification.py computes the same signal on its own
    SemanticBlock, but that value never reaches this chunker: parser and
    chunker are connected only by a flat markdown string, not shared
    objects). Mirrors noise_purification.py's combined_conclusion check
    exactly so both layers agree on which headings qualify."""
    if family != "conclusion":
        return ()
    if any(marker in normalized_heading for marker in _COMBINED_CONCLUSION_MARKERS):
        return ("conclusion", "futurework")
    return ()


def _annotate_structure(blocks: Iterable[SourceBlock]) -> list[SourceBlock]:
    current_h2: Optional[str] = None
    current_h3: Optional[str] = None
    current_h2_scope = "document_root"
    current_family = "general"
    current_semantic_roles: tuple[str, ...] = ()
    active_heading_level: Optional[int] = None
    annotated: list[SourceBlock] = []

    for block in blocks:
        if block.heading_level == 2:
            current_h2 = block.heading_label or ""
            current_h3 = None
            current_h2_scope = f"h2:{block.block_id}"
            current_family = section_family_for_heading(current_h2) or "unknown"
            current_semantic_roles = _semantic_roles_for_heading(
                current_family, normalize_heading_label(current_h2)
            )
            path = (current_h2,)
            scope = current_h2_scope
            active_heading_level = 2
        elif block.heading_level == 3:
            current_h3 = block.heading_label or ""
            if current_h2:
                path = (current_h2, current_h3)
                scope = current_h2_scope
                active_heading_level = 3
            else:
                path = (current_h3,)
                current_family = _family_for_orphan_h3(current_h3) or "unknown"
                current_semantic_roles = ()
                scope = "document_root"
                active_heading_level = 3
        else:
            if current_h2:
                path = (current_h2, current_h3) if current_h3 else (current_h2,)
                scope = current_h2_scope
                active_heading_level = 3 if current_h3 else 2
            elif current_h3:
                path = (current_h3,)
                scope = "document_root"
                active_heading_level = 3
            else:
                path = ("Main Content",)
                scope = "document_root"
                current_family = "general"
                current_semantic_roles = ()
                active_heading_level = None

        annotated.append(
            SourceBlock(
                **{
                    **block.__dict__,
                    "section_path": path,
                    "section_family": current_family,
                    "parent_scope": scope,
                    "section_heading_level": active_heading_level,
                    "semantic_roles": current_semantic_roles,
                }
            )
        )

    return annotated


def _split_sentence_fragments(text: str) -> list[tuple[str, int, int]]:
    fragments: list[tuple[str, int, int]] = []
    for match in re.finditer(r".+?(?:[.!?](?:\s+|$)|$)", text, flags=re.DOTALL):
        part = match.group(0)
        if part:
            fragments.append((part, match.start(), match.end()))
    return fragments or [(text, 0, len(text))]


def _hard_split(text: str, token_counter: _TOKEN_COUNTER, cap: int) -> list[tuple[str, int, int]]:
    fragments: list[tuple[str, int, int]] = []
    cursor = 0
    while cursor < len(text):
        remaining = text[cursor:]
        if token_counter(remaining) <= cap:
            fragments.append((remaining, cursor, len(text)))
            break

        low, high = 1, len(remaining)
        best = 0
        while low <= high:
            mid = (low + high) // 2
            candidate = remaining[:mid]
            if token_counter(candidate) <= cap:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        if best <= 0:
            raise ValueError("Token counter cannot fit one character within cap")
        fragments.append((remaining[:best], cursor, cursor + best))
        cursor += best
    return fragments


def split_text_to_cap(
    text: str,
    token_counter: _TOKEN_COUNTER,
    cap: int,
) -> list[tuple[str, int, int]]:
    """Split paragraph -> sentence -> token fallback without silent truncation."""
    if not text:
        return []
    if token_counter(text) <= cap:
        return [(text, 0, len(text))]

    sentence_parts = _split_sentence_fragments(text)
    grouped: list[tuple[str, int, int]] = []
    current_start: Optional[int] = None
    current_end: Optional[int] = None

    for sentence, start, end in sentence_parts:
        if token_counter(sentence) > cap:
            if current_start is not None:
                grouped.append((text[current_start:current_end], current_start, current_end))
                current_start = current_end = None
            grouped.extend(
                (part, start + local_start, start + local_end)
                for part, local_start, local_end in _hard_split(sentence, token_counter, cap)
            )
            continue

        candidate_start = start if current_start is None else current_start
        candidate_end = end
        if token_counter(text[candidate_start:candidate_end]) <= cap:
            current_start, current_end = candidate_start, candidate_end
        else:
            grouped.append((text[current_start:current_end], current_start, current_end))
            current_start, current_end = start, end

    if current_start is not None:
        grouped.append((text[current_start:current_end], current_start, current_end))
    return grouped


def _fragment_from_block(block: SourceBlock, local_text: str, local_start: int, local_end: int) -> _Fragment:
    char_start = block.char_start + local_start
    char_end = block.char_start + local_end
    line_start = _line_number_at(block.text, local_start, block.line_start)
    line_end = _line_number_at(block.text, max(local_start, local_end - 1), block.line_start)
    return _Fragment(local_text, char_start, char_end, line_start, line_end)


def _fragment_block(block: SourceBlock, token_counter: _TOKEN_COUNTER, cap: int) -> list[_Fragment]:
    return [
        _fragment_from_block(block, text, start, end)
        for text, start, end in split_text_to_cap(block.text, token_counter, cap)
    ]


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_parent_chunks(
    markdown_text: str,
    document_id: str,
    parent_token_counter: Optional[_TOKEN_COUNTER] = None,
) -> list[ParentChunk]:
    """Create deterministic H2-bounded parent context containers."""
    if not document_id.strip():
        raise ValueError("document_id must be non-empty")

    token_counter = parent_token_counter or _default_token_counter
    source_blocks = scan_source_blocks(markdown_text)
    body_blocks = [block for block in source_blocks if block.heading_level is None and block.text.strip()]
    parents: list[ParentChunk] = []
    current_scope: Optional[str] = None
    current_fragments: list[tuple[SourceBlock, _Fragment]] = []

    def flush() -> None:
        nonlocal current_fragments
        if not current_fragments:
            return
        content = "\n\n".join(fragment.text for _, fragment in current_fragments)
        first_block, first_fragment = current_fragments[0]
        last_block, last_fragment = current_fragments[-1]
        top_path = first_block.section_path[:1] if first_block.section_path != ("Main Content",) else ("Main Content",)
        source_heading = top_path[0] if top_path != ("Main Content",) else None
        source_level = (first_block.section_heading_level if source_heading else None)
        chunk_id = f"doc:{document_id}:parent:{len(parents):04d}"
        parents.append(
            ParentChunk(
                schema_version=SCHEMA_VERSION,
                document_id=document_id,
                chunk_id=chunk_id,
                chunk_role="parent",
                parent_id=None,
                sequence=len(parents),
                section_scope="h2" if source_heading else "document_root",
                source_heading_label=source_heading,
                source_heading_level=source_level,
                section_path=top_path,
                section_family=first_block.section_family,
                retrieval_family=_retrieval_fields(first_block.section_family)[0],
                retrieval_role=_retrieval_fields(first_block.section_family)[1],
                content=content,
                token_count=token_counter(content),
                source_line_start=first_fragment.line_start,
                source_line_end=last_fragment.line_end,
                source_block_ids=tuple(dict.fromkeys(block.block_id for block, _ in current_fragments)),
                source_char_start=first_fragment.char_start,
                source_char_end=last_fragment.char_end,
                content_hash=_content_hash(content),
                semantic_roles=first_block.semantic_roles,
            )
        )
        current_fragments = []

    for block in body_blocks:
        if current_scope is None:
            current_scope = block.parent_scope
        elif block.parent_scope != current_scope:
            flush()
            current_scope = block.parent_scope

        for fragment in _fragment_block(block, token_counter, PARENT_TOKEN_CAP):
            candidate = current_fragments + [(block, fragment)]
            candidate_content = "\n\n".join(item.text for _, item in candidate)
            if current_fragments and token_counter(candidate_content) > PARENT_TOKEN_CAP:
                flush()
                current_scope = block.parent_scope
            current_fragments.append((block, fragment))

    flush()
    return parents
