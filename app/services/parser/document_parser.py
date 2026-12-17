from __future__ import annotations
import hashlib
import logging
import os
import re
import tempfile
import threading
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Callable, Iterable
import fitz
from rapidocr_onnxruntime import RapidOCR
from app.services.parser.noise_purification import (
    DIRECT_FAMILY_ALIASES,
    normalize_ocr_text,
    normalize_semantic_heading,
    score_ocr_text,
    build_retrieval_markdown,
)

# ParsedPdfBundle contract

RETENTION_VIEW_NAME = "raw_markdown_full"
RETRIEVAL_VIEW_NAME = "retrieval_markdown"


@dataclass(slots=True)
class ParsedPdfBundle:
    """Container for dual markdown views and parser evidence metadata."""

    raw_markdown_full: str = ""
    retrieval_markdown: str = ""
    ocr_kept: list[dict[str, Any]] = field(default_factory=list)
    ocr_rejected: list[dict[str, Any]] = field(default_factory=list)
    source_mode: str = "unknown"
    original_filename: str = ""
    normalized_filename: str = ""
    raw_source_markdown: str = ""
    metadata_fields: dict[str, Any] = field(default_factory=dict)
    layout_evidence: list[dict[str, Any]] = field(default_factory=list)
    run_id: str = ""
    parser_version: str = ""
    input_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the bundle into a JSON-friendly dictionary."""
        return {
            "raw_markdown_full": self.raw_markdown_full,
            "retrieval_markdown": self.retrieval_markdown,
            "ocr_kept": list(self.ocr_kept),
            "ocr_rejected": list(self.ocr_rejected),
            "source_mode": self.source_mode,
            "original_filename": self.original_filename,
            "normalized_filename": self.normalized_filename,
            "raw_source_markdown": self.raw_source_markdown,
            "metadata_fields": dict(self.metadata_fields),
            "layout_evidence": list(self.layout_evidence),
            "run_id": self.run_id,
            "parser_version": self.parser_version,
            "input_sha256": self.input_sha256,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ParsedPdfBundle":
        """Rebuild a bundle from a dictionary payload."""
        return cls(
            raw_markdown_full=str(payload.get("raw_markdown_full", "") or ""),
            retrieval_markdown=str(payload.get("retrieval_markdown", "") or ""),
            ocr_kept=list(payload.get("ocr_kept", []) or []),
            ocr_rejected=list(payload.get("ocr_rejected", []) or []),
            source_mode=str(payload.get("source_mode", "unknown") or "unknown"),
            original_filename=str(payload.get("original_filename", "") or ""),
            normalized_filename=str(payload.get("normalized_filename", "") or ""),
            raw_source_markdown=str(payload.get("raw_source_markdown", "") or ""),
            metadata_fields=dict(payload.get("metadata_fields", {}) or {}),
            layout_evidence=list(payload.get("layout_evidence", []) or []),
            run_id=str(payload.get("run_id", "") or ""),
            parser_version=str(payload.get("parser_version", "") or ""),
            input_sha256=str(payload.get("input_sha256", "") or ""),
        )

# Layout evidence

OCRCallback = Callable[[bytes], Any]


@dataclass(slots=True)
class LayoutBlock:
    text: str
    page_index: int
    bbox: tuple[float, float, float, float]
    source: str
    block_type: str = "text"
    line_id: str = ""
    span_id: str = ""
    column_id: int = 0
    region_id: str = ""
    reading_order: int = 0
    font_size: float = 0.0
    font_flags: int = 0
    confidence: float | None = None
    synthetic: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PageEvidence:
    page_index: int
    page_width: float
    page_height: float
    blocks: list[LayoutBlock] = field(default_factory=list)
    page_chunk: dict[str, Any] = field(default_factory=dict)
    quality_mode: str = "NATIVE_GOOD"
    native_char_count: int = 0
    ocr_char_count: int = 0
    ocr_elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": self.page_index,
            "page_width": self.page_width,
            "page_height": self.page_height,
            "blocks": [block.to_dict() for block in self.blocks],
            "page_chunk": self.page_chunk,
            "quality_mode": self.quality_mode,
            "native_char_count": self.native_char_count,
            "ocr_char_count": self.ocr_char_count,
            "ocr_elapsed_seconds": self.ocr_elapsed_seconds,
        }


@dataclass(slots=True)
class TitleResolution:
    """Deterministic title decision applied only to retrieval metadata."""

    title: str = ""
    alternate_title: str = ""
    source: str = "missing"
    confidence: float = 0.0
    rejected_candidates: list[dict[str, Any]] = field(default_factory=list)


def _text_key(text: str) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).casefold().strip()
    return re.sub(r"[^\w\s]", "", value)


def _compact_text_key(text: str) -> str:
    return re.sub(r"[^\w]", "", str(text or "").casefold())


def _bbox_iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if intersection <= 0:
        return 0.0
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def _region_for(page_index: int, bbox: tuple[float, float, float, float], height: float, text: str) -> str:
    normalized = _text_key(text)
    if page_index == 0 and bbox[3] <= height * 0.60:
        return "front_matter"
    if bbox[1] <= height * 0.08 or bbox[3] >= height * 0.92:
        return "page_edge"
    if any(marker in normalized for marker in ("abstract", "abstrak", "keyword", "kata kunci", "index terms")):
        return "metadata"
    return "body"


def _native_line_blocks(page: fitz.Page, page_index: int) -> list[LayoutBlock]:
    payload = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
    blocks: list[LayoutBlock] = []
    for block_index, block in enumerate(payload.get("blocks", [])):
        if block.get("type") != 0:
            continue
        for line_index, line in enumerate(block.get("lines", [])):
            spans = [span for span in line.get("spans", []) if str(span.get("text", "")).strip()]
            text = " ".join(str(span.get("text", "")).strip() for span in spans).strip()
            if not text:
                continue
            bbox = tuple(float(value) for value in line.get("bbox", block.get("bbox", (0, 0, 0, 0))))
            font_sizes = [float(span.get("size", 0.0) or 0.0) for span in spans]
            font_flags = [int(span.get("flags", 0) or 0) for span in spans]
            span_id = f"native:{page_index}:{block_index}:{line_index}"
            blocks.append(
                LayoutBlock(
                    text=text,
                    page_index=page_index,
                    bbox=bbox,
                    source="NATIVE",
                    block_type="text",
                    line_id=span_id,
                    span_id=span_id,
                    font_size=max(font_sizes or [0.0]),
                    font_flags=font_flags[0] if font_flags else 0,
                )
            )
    return blocks


def _merge_native_line_blocks(
    blocks: list[LayoutBlock],
    page_width: float,
) -> list[LayoutBlock]:
    """Merge word fragments emitted as separate native blocks on one line.

    Some PDFs expose justified words as independent blocks with identical Y
    coordinates. Keeping those fragments separate breaks column detection and
    makes downstream semantic parsing mistake ordinary words for headings.
    Split the page at its midpoint first, then merge fragments within each
    visual line and half-page.
    """
    groups: dict[tuple[int, int], list[LayoutBlock]] = {}
    for block in blocks:
        y_key = round(block.bbox[1], 1)
        side = 1 if (block.bbox[0] + block.bbox[2]) / 2 >= page_width / 2 else 0
        groups.setdefault((y_key, side), []).append(block)

    merged: list[LayoutBlock] = []
    for group in groups.values():
        ordered = sorted(group, key=lambda item: (item.bbox[0], item.bbox[2]))
        current: LayoutBlock | None = None
        for block in ordered:
            if current is None:
                current = block
                continue
            same_line = abs(block.bbox[1] - current.bbox[1]) <= 1.5
            horizontal_gap = block.bbox[0] - current.bbox[2]
            if not same_line or horizontal_gap > max(12.0, current.font_size * 2.5):
                merged.append(current)
                current = block
                continue
            current.text = f"{current.text.rstrip()} {block.text.lstrip()}".strip()
            current.bbox = (
                min(current.bbox[0], block.bbox[0]),
                min(current.bbox[1], block.bbox[1]),
                max(current.bbox[2], block.bbox[2]),
                max(current.bbox[3], block.bbox[3]),
            )
            current.font_size = max(current.font_size, block.font_size)
            current.font_flags |= block.font_flags
        if current is not None:
            merged.append(current)
    return merged


def _ocr_box_to_pdf(
    box: Any,
    *,
    page_width: float,
    page_height: float,
    pixel_width: int,
    pixel_height: int,
) -> tuple[float, float, float, float] | None:
    try:
        points = [(float(point[0]), float(point[1])) for point in box]
        if len(points) < 4:
            return None
        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]
        return (
            min(x_values) * page_width / max(pixel_width, 1),
            min(y_values) * page_height / max(pixel_height, 1),
            max(x_values) * page_width / max(pixel_width, 1),
            max(y_values) * page_height / max(pixel_height, 1),
        )
    except (TypeError, IndexError, ValueError):
        return None


def _ocr_blocks(
    page: fitz.Page,
    page_index: int,
    callback: OCRCallback,
    dpi: int,
) -> tuple[list[LayoutBlock], float]:
    import time

    started = time.perf_counter()
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    result = callback(pixmap.tobytes("png"))
    blocks: list[LayoutBlock] = []
    for item_index, item in enumerate(result or []):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        bbox = _ocr_box_to_pdf(
            item[0],
            page_width=float(page.rect.width),
            page_height=float(page.rect.height),
            pixel_width=int(pixmap.width),
            pixel_height=int(pixmap.height),
        )
        text = str(item[1] or "").strip()
        if not bbox or not text:
            continue
        confidence = None
        if len(item) > 2:
            try:
                confidence = float(item[2])
            except (TypeError, ValueError):
                confidence = None
        span_id = f"ocr:{page_index}:{item_index}"
        blocks.append(
            LayoutBlock(
                text=text,
                page_index=page_index,
                bbox=bbox,
                source="OCR",
                block_type="ocr_text",
                line_id=span_id,
                span_id=span_id,
                confidence=confidence,
            )
        )
    return blocks, time.perf_counter() - started


def _deduplicate_blocks(blocks: Iterable[LayoutBlock]) -> list[LayoutBlock]:
    selected: list[LayoutBlock] = []
    for block in blocks:
        duplicate_index = None
        for index, current in enumerate(selected):
            same_text = _text_key(block.text) == _text_key(current.text)
            same_compact_text = _compact_text_key(block.text) == _compact_text_key(current.text)
            if (same_text or same_compact_text) and _bbox_iou(block.bbox, current.bbox) >= 0.45:
                duplicate_index = index
                break
        if duplicate_index is None:
            selected.append(block)
            continue
        current = selected[duplicate_index]
        if current.source == "OCR" and block.source == "NATIVE":
            selected[duplicate_index] = block
        elif current.source == block.source and len(block.text) > len(current.text):
            selected[duplicate_index] = block
    return selected


def _assign_columns(blocks: list[LayoutBlock], page_width: float, page_height: float) -> None:
    if len(blocks) < 4:
        for block in blocks:
            block.column_id = 0
        return
    column_width_limit = page_width * 0.55
    column_candidates = [
        block for block in blocks
        if (block.bbox[2] - block.bbox[0]) <= column_width_limit
    ]
    split_x = page_width / 2.0
    left = [block for block in column_candidates if (block.bbox[0] + block.bbox[2]) / 2 < split_x]
    right = [block for block in column_candidates if (block.bbox[0] + block.bbox[2]) / 2 >= split_x]

    left_centers = [
        (block.bbox[0] + block.bbox[2]) / 2
        for block in left
    ]
    right_centers = [
        (block.bbox[0] + block.bbox[2]) / 2
        for block in right
    ]
    if (
        len(left) < 2
        or len(right) < 2
        or median(right_centers) - median(left_centers) < page_width * 0.25
    ):
        for block in blocks:
            block.column_id = 0
        return
    wide_blocks = [
        block for block in blocks
        if (block.bbox[2] - block.bbox[0]) > column_width_limit
    ]
    for block in blocks:
        is_wide = (block.bbox[2] - block.bbox[0]) > column_width_limit
        is_title_continuation = False
        if not is_wide and block.page_index == 0 and block.bbox[1] < page_height * 0.45:
            for wide in wide_blocks:
                vertical_gap = block.bbox[1] - wide.bbox[3]
                aligned_left = abs(block.bbox[0] - wide.bbox[0]) <= 14.0
                if wide.page_index == block.page_index and -1.5 <= vertical_gap <= 8.0 and aligned_left:
                    is_title_continuation = True
                    break
        if is_wide or is_title_continuation:
            block.column_id = -1
        else:
            midpoint = (block.bbox[0] + block.bbox[2]) / 2
            block.column_id = 1 if midpoint >= split_x else 0


def _is_layout_anchor(block: LayoutBlock) -> bool:
    """Return whether a wide block can safely separate visual regions."""
    if block.column_id != -1:
        return False
    text = re.sub(r"\s+", " ", str(block.text or "")).strip()
    if not text:
        return False
    return len(text.split()) <= 20 or bool(block.font_flags & 16)


def _column_sort_key(block: LayoutBlock) -> tuple[int, float, float]:
    column_rank = 0 if block.column_id <= 0 else 1
    return (
        column_rank,
        round(block.bbox[1], 2),
        round(block.bbox[0], 2),
    )


def _reading_order(blocks: list[LayoutBlock]) -> None:
    """Assign reading order without moving every wide block to page front."""
    if not blocks:
        return

    anchors = sorted(
        [block for block in blocks if _is_layout_anchor(block)],
        key=lambda block: (round(block.bbox[1], 2), round(block.bbox[0], 2)),
    )
    non_anchors = [block for block in blocks if block not in anchors]
    ordered: list[LayoutBlock] = []
    cursor_y = float("-inf")

    for anchor in anchors:
        before_anchor = [
            block
            for block in non_anchors
            if cursor_y <= block.bbox[1] < anchor.bbox[1]
        ]
        ordered.extend(sorted(before_anchor, key=_column_sort_key))
        ordered.append(anchor)
        cursor_y = max(cursor_y, anchor.bbox[3])

    ordered.extend(
        sorted(
            [block for block in non_anchors if block.bbox[1] >= cursor_y],
            key=_column_sort_key,
        )
    )

    for order, block in enumerate(ordered):
        block.reading_order = order


def build_layout_evidence(
    document: fitz.Document,
    page_chunks: list[dict[str, Any]] | None = None,
    *,
    ocr_callback: OCRCallback | None = None,
    ocr_dpi: int = 150,
    ocr_page_indices: set[int] | None = None,
) -> list[PageEvidence]:
    """Build page/line geometry and optionally recover selected pages with OCR."""
    chunk_by_page = {
        int(chunk.get("page_index", index)): chunk
        for index, chunk in enumerate(page_chunks or [])
        if isinstance(chunk, dict)
    }
    selected_pages = ocr_page_indices or set()
    evidence: list[PageEvidence] = []
    for page_index, page in enumerate(document):
        native = _merge_native_line_blocks(
            _native_line_blocks(page, page_index),
            float(page.rect.width),
        )
        native_chars = sum(len(block.text) for block in native)
        quality_mode = "NATIVE_GOOD"
        if native_chars == 0:
            quality_mode = "OCR_REQUIRED"
        elif native_chars < 120:
            quality_mode = "NATIVE_PARTIAL"
        ocr_blocks: list[LayoutBlock] = []
        ocr_elapsed = 0.0
        if ocr_callback is not None and (page_index in selected_pages or quality_mode == "OCR_REQUIRED"):
            ocr_blocks, ocr_elapsed = _ocr_blocks(page, page_index, ocr_callback, ocr_dpi)
            if ocr_blocks:
                quality_mode = "NATIVE_PLUS_OCR" if native else "OCR_REQUIRED"
        # Native extraction already yields one line block per source line. The
        # quadratic overlap pass is only needed when OCR blocks are merged with
        # native blocks; skip it for digital pages to keep layout evidence fast.
        blocks = _deduplicate_blocks(native + ocr_blocks) if ocr_blocks else native
        for block in blocks:
            block.region_id = _region_for(page_index, block.bbox, float(page.rect.height), block.text)
        _assign_columns(blocks, float(page.rect.width), float(page.rect.height))
        _reading_order(blocks)
        evidence.append(
            PageEvidence(
                page_index=page_index,
                page_width=float(page.rect.width),
                page_height=float(page.rect.height),
                blocks=blocks,
                page_chunk=chunk_by_page.get(page_index, {}),
                quality_mode=quality_mode,
                native_char_count=native_chars,
                ocr_char_count=sum(len(block.text) for block in ocr_blocks),
                ocr_elapsed_seconds=round(ocr_elapsed, 6),
            )
        )
    return evidence

# Metadata extraction

ABSTRACT_ALIASES = {
    "abstract",
    "abstrak",
    "abstraksi",
    "abstrack",
    "abstraction",
    "a b s t r a c t",
}
KEYWORD_ALIASES = {
    "keyword",
    "keywords",
    "key word",
    "key words",
    "kata kunci",
    "kata kata kunci",
    "kata-kata kunci",
    "index terms",
    "k eywords",
}
TITLE_ALIASES = {"title", "judul", "alternate title", "title alternate"}
BODY_HEADING_ALIASES = {
    "introduction",
    "pendahuluan",
    "background",
    "latar belakang",
    "related work",
    "tinjauan pustaka",
    "methodology",
    "metodologi",
    "methods",
    "results",
    "hasil",
    "discussion",
    "pembahasan",
    "conclusion",
    "kesimpulan",
    "future work",
    "saran",
}
ADMIN_NOISE_RE = re.compile(
    r"\b(?:contact|issn|e-?issn|doi|article\s+history|received|accepted|"
    r"published|submission|submitted|revised|revision|copyright|open\s+access|commons|"
    r"universitas|university|fakultas|faculty|department|departemen|"
    r"stmi[k]?|stikom|"
    r"program\s+studi|alamat|address|email|orcid|start\s+of\s+picture|"
    r"jurnal|journal|vol(?:ume)?\.?|publisher|article\s+info|page\s+\d+|"
    r"google\.com|illustration|illustrasi|number\s+\d+|article\s+\d+|"
    r"arxiv|computer\s+science|college|center\s+for|research\s+center|"
    r"hlm\.?|hal\.?|page\s+\d+\s*[-–—]\s*\d+|"
    r"norway|usa|california|portland|\bvei\b|"
    r"follow\s+this|recommended\s+citation|available\s+at|this\s+article\s+is\s+brought|"
    r"(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\s+\d{1,2}[,\s]+\d{4})\b",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"@|https?://|www\.", re.IGNORECASE)
LABEL_RE = re.compile(
    r"^\s*(?P<label>"
    r"abstract(?:ion)?|abstrak(?:si|t)?|a\s*b\s*s\s*t\s*r\s*a\s*c\s*t|"
    r"keywords?|key\s*words?|k\s*eywords|kata(?:[-\s]+kata)?\s+kunci|"
    r"index\s+terms?|title|judul|alternate\s+title"
    r")\s*(?:(?P<separator>[:：\-–—])\s*)?(?P<body>.*)$",
    re.IGNORECASE,
)
INLINE_LABEL_RE = re.compile(
    r"(?i)\b(?:abstract(?:ion)?|abstrak(?:si|t)?|keywords?|key\s*words?|"
    r"k\s*eywords|kata(?:[-\s]+kata)?\s+kunci|index\s+terms?)\s*[:：\-–—]"
)
INLINE_BODY_HEADING_RE = re.compile(
    r"(?i)(?<!\w)(?:\d{1,2}(?:\.\d+)*|[ivxlcdm]{1,6}|[a-z])"
    r"\s*[.)\-–—]\s*(?:introduction|pendahuluan|background|latar\s+belakang|"
    r"related\s+work|tinjauan\s+pustaka|methodology|metodologi|methods?|metode|"
    r"results?|hasil|discussion|pembahasan|conclusions?|kesimpulan|simpulan|"
    r"future\s+work|saran)\b"
)
ID_CUES = {
    "yang", "dengan", "untuk", "penelitian", "bertujuan", "hasil", "dalam", "pada", "dan", "serta",
    "peningkatan", "aktivitas", "ekstrak", "mikroemulsi",
}
EN_CUES = {"the", "this", "study", "research", "results", "using", "with", "based"}
KEYWORD_PROSE_RE = re.compile(
    r"(?i)\b(?:this\s+study|this\s+research|penelitian\s+ini|bertujuan|"
    r"the\s+results|hasil\s+penelitian|conclusion|kesimpulan)\b"
)


@dataclass(slots=True)
class MetadataField:
    field_key: str
    family: str
    value: str | list[str]
    source_label: str | None
    rendered_label: str
    status: str
    confidence: float
    provenance: str
    page_start: int | None = None
    page_end: int | None = None
    source_span_ids: list[str] = field(default_factory=list)
    rejection_reasons: list[str] = field(default_factory=list)
    synthetic: bool = False
    inferred: bool = False
    source_order: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MetadataExtraction:
    fields: list[MetadataField] = field(default_factory=list)
    title_candidates: list[dict[str, Any]] = field(default_factory=list)
    metadata_anchors: list[dict[str, Any]] = field(default_factory=list)

    def by_key(self, field_key: str) -> list[MetadataField]:
        return [field for field in self.fields if field.field_key == field_key]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fields": [field.to_dict() for field in self.fields],
            "title_candidates": list(self.title_candidates),
            "metadata_anchors": list(self.metadata_anchors),
        }


def normalize_label(label: str) -> str:
    value = str(label or "").casefold()
    value = value.replace("–", "-").replace("—", "-").replace(":", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def clean_text(text: str) -> str:
    value = str(text or "").replace("\u00a0", " ")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\s*\n\s*", " ", value)
    return value.strip(" \t:：-–—")


_TITLE_NOISE_SIGNATURES = {
    "articleinfo",
    "articleinfoabstract",
    "abstract",
    "keywords",
    "researcharticle",
    "researchpaper",
    "contentslistsavailableatsciencedirect",
}
_TITLE_JOURNAL_RE = re.compile(
    r"\b(?:journal|jurnal|neurocomputing|engineering applications of artificial intelligence|"
    r"volume|vol\.?|issue|issn|e-issn|publisher|article\s+\d+|\d{4}\s*\))\b",
    re.IGNORECASE,
)
_TITLE_AUTHOR_RE = re.compile(
    r"@|\[[0-9*]+\]|\([0-9*]+\)|\b(?:university|universitas|institute|department|faculty|fakultas|"
    r"program studi|email|orcid|politeknik|corresponding author)\b",
    re.IGNORECASE,
)


def _title_compact_signature(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", clean_text(text).casefold())


def _repair_title_hyphenation(text: str) -> str:
    """Repair visual title separators without touching body text."""

    def replace(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        if len(left) == 1:
            return f"{left} {right}"
        if right.isupper() and len(left) > 2:
            return f"{left}-{right}"
        return f"{left} - {right}"

    return re.sub(r"([A-Za-z]+)\s+-\s+([A-Za-z]+)", replace, text)


def _title_noise_reason(text: str) -> str | None:
    value = clean_text(text)
    compact = _title_compact_signature(value)
    if compact in _TITLE_NOISE_SIGNATURES:
        return "front_matter_noise"
    if _TITLE_AUTHOR_RE.search(value):
        return "author_or_affiliation"
    words = value.split()
    if re.search(r"\d", value) and (len(words) <= 6 or value.count(",") >= 2):
        return "author_or_affiliation"
    if (
        2 <= len(words) <= 4
        and not value.isupper()
        and not re.search(r"[:.!?]", value)
        and all(word[:1].isupper() for word in words if word[:1].isalpha())
    ):
        return "author_or_affiliation"
    if re.search(r"(?:doi\s*[:]|doi\.org/|https?://|www\.)", value, re.IGNORECASE):
        return "doi_or_url"
    if _TITLE_JOURNAL_RE.search(value) and len(value.split()) < 18:
        return "journal_or_publisher"
    if re.search(r"\b(?:received|accepted|published|revised|copyright)\b", value, re.IGNORECASE):
        return "article_history"
    if re.search(r"\b(?:submitted|reviewed|accepted|published)\b.*\b(?:19|20)\d{2}\b", value, re.IGNORECASE):
        return "article_history"
    if re.search(r"(?:©|creative commons|open access|by the authors)", value, re.IGNORECASE):
        return "article_history"
    if re.search(r"\b(?:page|hlm|hal)\.?\s*\d+\b", value, re.IGNORECASE):
        return "page_marker"
    return None


def _raw_heading_title(raw_markdown: str) -> str:
    """Find a clean title-shaped heading in the existing raw view."""
    lines = str(raw_markdown or "").splitlines()[:180]
    candidates: list[str] = []
    pending_plain = False
    for line in lines:
        stripped = line.strip()
        if pending_plain and stripped and not stripped.startswith(("#", ">", "!", "|")):
            value = _repair_title_hyphenation(clean_text(stripped).strip("*_` "))
            if not _title_noise_reason(value) and 3 <= len(value.split()) <= 35:
                return value
            pending_plain = False
        if not re.match(r"^#{1,3}\s+", stripped):
            continue
        value = _repair_title_hyphenation(
            clean_text(re.sub(r"^#{1,3}\s+", "", stripped)).strip("*_` ")
        )
        if re.match(r"^(?:abstract|abstrak|keywords|kata kunci|article history)\b", value, re.IGNORECASE):
            break
        if not value or _title_compact_signature(value) in {"filename", "title", "titlealternate"}:
            continue
        reason = _title_noise_reason(value)
        if reason:
            if _title_compact_signature(value) in {"researcharticle", "researchpaper"}:
                pending_plain = True
            continue
        if re.match(r"^(?:\d+(?:\.\d+)*\s+|[IVX]+\.\s+|[A-Z]\.)", value):
            continue
        if not 3 <= len(value.split()) <= 35:
            continue
        candidates.append(value)
    return candidates[0] if candidates else ""


def _layout_title_candidate(layout_evidence: list[dict[str, Any]] | None) -> str:
    """Use already-built first-page layout evidence as a bounded fallback."""
    blocks: list[dict[str, Any]] = []
    for page in layout_evidence or []:
        if int(page.get("page_index", 0) or 0) != 0:
            continue
        blocks.extend(block for block in page.get("blocks", []) if isinstance(block, dict))
    blocks.sort(key=lambda block: (float((block.get("bbox") or [0, 0])[1]), int(block.get("reading_order", 0) or 0)))
    for block in blocks:
        value = _repair_title_hyphenation(clean_text(str(block.get("text", "") or "")))
        if not value or _title_noise_reason(value) or not 3 <= len(value.split()) <= 35:
            continue
        region = str(block.get("region_id", "") or "")
        if region not in {"front_matter", "", "metadata"}:
            continue
        block_type = str(block.get("block_type", "") or "").casefold()
        font_flags = int(block.get("font_flags", 0) or 0)
        if block_type not in {"heading", "title"} and not (font_flags & 2):
            continue
        return value
    return ""


def _resolve_retrieval_title(
    raw_markdown: str,
    layout_evidence: list[dict[str, Any]] | None,
    existing_title: str,
) -> TitleResolution:
    rejected: list[dict[str, Any]] = []
    existing_words = clean_text(existing_title).split()
    existing_signature = _title_compact_signature(existing_title)
    existing_repeated = bool(
        len(existing_words) >= 8
        and len(existing_words) % 2 == 0
        and existing_words[: len(existing_words) // 2] == existing_words[len(existing_words) // 2 :]
    )
    existing_needs_repair = (
        not existing_title
        or existing_title.casefold() == "[missing]"
        or _title_noise_reason(existing_title) is not None
        or existing_repeated
        or existing_signature in {"engineeringapplicationsofartificialintelligence"}
        or existing_signature.startswith("openscholarperformanceon")
    )
    raw_title = _raw_heading_title(raw_markdown)
    if raw_title:
        raw_heading_lines = [
            line for line in str(raw_markdown or "").splitlines()[:180]
            if re.match(r"^#{1,3}\s+", line.strip())
        ]
        if (
            existing_title
            and not existing_needs_repair
            and sum(len(re.findall(r"\s-\s", line)) for line in raw_heading_lines) >= 2
        ):
            return TitleResolution(
                title=clean_text(existing_title),
                source="existing_metadata_fallback",
                confidence=0.90,
            )
        return TitleResolution(title=raw_title, source="raw_heading", confidence=0.99)
    layout_title = _layout_title_candidate(layout_evidence) if existing_needs_repair else ""
    if layout_title:
        return TitleResolution(title=layout_title, source="layout", confidence=0.90)
    fallback = clean_text(existing_title)
    if fallback and fallback.casefold() != "[missing]":
        return TitleResolution(title=fallback, source="existing_metadata_fallback", confidence=0.50)
    rejected.append({"text": existing_title, "reason": "no_clean_title_candidate"})
    return TitleResolution(source="missing", rejected_candidates=rejected)


def _rewrite_retrieval_title(markdown: str, title: str) -> str:
    """Replace only the primary title section; preserve all later body bytes."""
    lines = str(markdown or "").splitlines()
    title_index = next(
        (index for index, line in enumerate(lines) if re.match(r"^##\s+Title\s*$", line.strip(), re.IGNORECASE)),
        None,
    )
    if title_index is None:
        return str(markdown or "")
    boundary = next(
        (
            index for index in range(title_index + 1, len(lines))
            if re.match(r"^##\s+(?:Abstract|Abstrak|Keywords|Kata Kunci)\s*$", lines[index].strip(), re.IGNORECASE)
        ),
        None,
    )
    if boundary is None:
        return str(markdown or "")
    prefix = lines[: title_index + 1]
    suffix = lines[boundary:]
    return "\n".join(prefix + [title or "[MISSING]", ""] + suffix).strip() + "\n"


def split_keyword_terms(value: str) -> list[str]:
    """Split explicit keyword lists without breaking parenthesized terms."""
    terms: list[str] = []
    current: list[str] = []
    depth = 0
    separators = {";", ",", "|", "•", "·", "\n", "–", "—"}
    for character in str(value or ""):
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth = max(0, depth - 1)
        if character in separators and depth == 0:
            term = clean_text("".join(current)).strip(" .:—–-")
            if term:
                terms.append(term)
            current = []
            continue
        current.append(character)
    term = clean_text("".join(current)).strip(" .:—–-")
    if term:
        terms.append(term)
    return terms


def label_family(label: str) -> str | None:
    normalized = normalize_label(label)
    if normalized in TITLE_ALIASES:
        return "title"
    if normalized in ABSTRACT_ALIASES:
        return "abstract"
    if normalized in KEYWORD_ALIASES:
        return "keywords"
    return None


def language_for(label: str, body: str) -> str:
    normalized = normalize_label(label)
    if normalized in {"abstrak", "abstraksi", "abstrack"}:
        return "id"
    if normalized in {"abstract", "abstraction", "a b s t r a c t"}:
        return "en"
    body_tokens = set(re.findall(r"\b[\w'-]+\b", body.casefold()))
    id_score = len(body_tokens & ID_CUES)
    en_score = len(body_tokens & EN_CUES)
    if id_score > en_score:
        return "id"
    if en_score > id_score:
        return "en"
    return "unknown"


def _flatten_blocks(pages: Iterable[PageEvidence]) -> list[LayoutBlock]:
    blocks: list[LayoutBlock] = []
    for page in pages:
        blocks.extend(
            block
            for block in page.blocks
            if not block.synthetic and block.text.strip()
        )
    return sorted(blocks, key=lambda block: (block.page_index, block.reading_order, block.bbox[1], block.bbox[0]))


def _match_label(text: str) -> tuple[str, str] | None:
    match = LABEL_RE.match(text or "")
    if not match:
        return None
    label = clean_text(match.group("label"))
    body = clean_text(match.group("body"))
    return label, body


def _is_body_heading(text: str, *, page_index: int = 1) -> bool:
    value = clean_text(text)
    # Native layout OCR frequently inserts spaces inside uppercase headings
    # (``I. I NTRODUCTION``). Compact only adjacent uppercase fragments; do
    # not normalize ordinary mixed-case prose.
    compact_value = re.sub(r"(?<=[A-Z])\s+(?=[A-Z])", "", value)
    normalized = normalize_label(compact_value)
    if normalized in BODY_HEADING_ALIASES:
        return True
    numbered = re.sub(r"^\d+(?:\.\d+)*\s*", "", normalized)
    numbered = re.sub(r"^[ivxlcdm]+\.?(?:\s+|$)", "", numbered, flags=re.IGNORECASE)
    numbered = re.sub(r"^[a-z]\.?(?:\s+|$)", "", numbered, flags=re.IGNORECASE)
    if numbered in BODY_HEADING_ALIASES:
        return True
    if page_index > 0 and len(compact_value.split()) <= 12 and compact_value.isupper() and len(value) >= 4:
        return True
    return bool(
        re.match(r"^\d+(?:\.\d+)*\s+[A-Z][^.!?]{1,100}$", value)
        and len(numbered.split()) <= 12
        and not ADMIN_NOISE_RE.search(value)
        and not EMAIL_RE.search(value)
    )


def _is_keyword_body_heading(text: str, *, page_index: int = 1) -> bool:
    """Use a stricter boundary for multiline explicit keyword lists.

    A keyword can legitimately equal a section alias (for example
    ``Metodologi``).  Treating every alias as a body heading drops the final
    keyword line.  For keyword anchors, only numbered/strong uppercase section
    markers are hard boundaries; ordinary title-case terms remain evidence.
    """
    if not _is_body_heading(text, page_index=page_index):
        return False
    value = clean_text(text)
    if re.match(r"^(?:\d+(?:\.\d+)*|[ivxlcdm]+|[a-z])\s*[.)]\s+", value, flags=re.IGNORECASE):
        return True
    return value.isupper() and len(value.split()) <= 12


def _is_page_edge(block: LayoutBlock) -> bool:
    return block.region_id == "page_edge"


def _is_author_like(text: str) -> bool:
    value = clean_text(text)
    if EMAIL_RE.search(value):
        return True
    # Author rows are often emitted with trailing affiliation indices, while
    # the title has a larger font and no such index.
    if re.search(r"(?:^|\s)\d{1,2}(?:\s*[,;]\s*\d{1,2})*\s*$", value):
        return True
    # A centered, bold, all-caps title line may contain an institution name
    # (for example ``... UNIVERSITAS JAMBI``). Do not turn that title line into
    # an author candidate merely because the administrative marker is present.
    if value.isupper() and len(value.split()) >= 4:
        return False
    if ADMIN_NOISE_RE.search(value):
        institution_only = bool(
            re.search(
                r"(?i)\b(?:universitas|university|fakultas|faculty|department|departemen|stmi[k]?|stikom)\b",
                value,
            )
            and not re.search(
                r"(?i)\b(?:email|doi|issn|received|accepted|published|address|alamat|program\s+studi)\b|@|https?://",
                value,
            )
        )
        uppercase_words = sum(
            word.isupper() and len(word) > 1
            for word in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", value)
        )
        if institution_only and uppercase_words >= 4:
            return False
        return True
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ.'-]*", value)
    if not 1 <= len(words) <= 12:
        return False
    capitalized = sum(word[:1].isupper() for word in words)
    comma_count = value.count(",")
    if (
        len(words) >= 4
        and len(words) <= 14
        and (
            "&" in value
            or (
                comma_count >= 2
                and all(word[:1].isupper() for word in words)
            )
        )
    ):
        titlecase_words = sum(word[:1].isupper() for word in words)
        if titlecase_words >= max(3, len(words) - 2):
            return True
    if len(words) >= 5:
        return (
            comma_count >= 2
            and capitalized >= max(3, len(words) - 2)
            and all(word[:1].isupper() for word in words)
        )
    return capitalized >= max(2, len(words) - 1) and comma_count >= 1


def _title_language(text: str) -> str:
    lowered = clean_text(text).casefold()
    tokens = set(re.findall(r"\b[\w'-]+\b", lowered))
    id_hits = sum(
        token in tokens
        for token in (
            "yang", "dengan", "untuk", "terhadap", "pada", "dalam", "dan",
            "di", "melalui", "desa", "kecamatan", "kabupaten", "petani",
            "pemberdayaan", "peningkatan", "aktivitas", "ekstrak",
        )
    )
    en_hits = sum(token in tokens for token in ("the", "with", "for", "and", "of", "in"))
    if id_hits > en_hits:
        return "id"
    if en_hits > id_hits:
        return "en"
    return "unknown"


def _clean_title_admin_prefix(text: str) -> str:
    value = clean_text(text)
    value = re.sub(
        r"(?i)^(?:illustrasi|illustration)\s*[:\-]\s*(?:https?://|www\.)?"
        r"[a-z0-9.-]+\.[a-z]{2,}\s+",
        "",
        value,
    ).strip()
    value = re.sub(r"(?i)^(?:hlm\.?|hal\.?|page)\s*\d+\s*[-–—]\s*\d+\s+", "", value).strip()
    letter_spacing = re.compile(r"(?<!\w)([A-Z])\s+([A-Z][A-Z]{2,})(?!\w)")
    if len(letter_spacing.findall(value)) >= 2:
        value = letter_spacing.sub(r"\1\2", value)
    def compact_trailing_fragment(match: re.Match[str]) -> str:
        prefix = match.group(1)
        if prefix.casefold() in {"of", "in", "on", "at", "to", "by", "as", "or", "an", "is"}:
            return match.group(0)
        return f"{prefix}{match.group(2)}"

    value = re.sub(
        r"\b([A-Z]{2,})\s+([A-Z])\b(?!\s*-)",
        compact_trailing_fragment,
        value,
    )
    # Normalize OCR spacing around hyphens after line-level joining.  A
    # hyphen at the end of a source line is removed by _join_title_blocks;
    # hyphens inside one source line remain meaningful compounds such as
    # ``fine-tuned`` and ``open-source``.
    value = re.sub(r"\s*-\s*", "-", value)
    # Bounded OCR repairs for a known acronym and a word split at a visual
    # line-break. This function is used only for title candidates, never body
    # text, so the repair cannot alter Raw Markdown provenance.
    value = re.sub(r"(?i)^ATTACK\s+QA\b", "ATTACKQA", value)
    value = re.sub(r"(?i)\bOPERA\s+TIONS\b", "OPERATIONS", value)
    return re.sub(r"\s+([,:;])", r"\1", value).strip()


def _join_title_blocks(blocks: list[LayoutBlock]) -> str:
    """Join title lines while distinguishing line-break hyphens from compounds."""
    joined = ""
    previous_line_break_hyphen = False
    for block in blocks:
        raw_value = re.sub(r"\s+", " ", str(block.text or "")).strip()
        line_break_hyphen = bool(re.search(r"-\s*$", raw_value))
        value = _clean_title_admin_prefix(raw_value)
        if not value:
            continue
        if previous_line_break_hyphen and joined and value[:1].isalpha():
            joined = joined.rstrip() + value
        else:
            joined = f"{joined} {value}".strip()
        previous_line_break_hyphen = line_break_hyphen
    # Each source line has already received letter-spacing cleanup.  Do not
    # re-run that heuristic over the joined title: it would mistake the valid
    # phrase ``A DATASET`` for the OCR fragment ``A TTACK``.
    return re.sub(r"\s+([,:;])", r"\1", joined).strip(" \t:：-–—")


def _looks_like_person_name_line(text: str) -> bool:
    value = clean_text(text)
    if re.search(r"(?:\b\d+\s*(?:st|nd|rd|th)\b|\b[1-9]\s*\)|\bieee\b)|\*", value, re.IGNORECASE):
        return True
    if re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]\s+[1-9]\s*$", value):
        return True
    if any(char.isdigit() for char in value) or value.isupper():
        return False
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ.'-]*", value)
    if not 2 <= len(words) <= 4:
        return False
    if not all(word[:1].isupper() for word in words):
        return False
    if any(marker in value.casefold() for marker in ("title", "study", "learning", "system", "method", "analysis", "politik", "pemrograman")):
        return False
    return True


def _title_score(block: LayoutBlock, text: str, next_text: str = "") -> tuple[int, list[str]]:
    value = clean_text(text)
    words = value.split()
    score = 0
    reasons: list[str] = []
    if block.page_index == 0:
        score += 3
        reasons.append("first_page")
    if block.region_id == "front_matter":
        score += 2
        reasons.append("front_matter_region")
    if 4 <= len(words) <= 32:
        score += 2
        reasons.append("title_length")
    elif len(words) < 3 or len(words) > 40:
        score -= 4
        reasons.append("bad_length")
    if value.isupper() or sum(word[:1].isupper() for word in words if word) >= max(2, len(words) // 2):
        score += 1
        reasons.append("title_typography_support")
    if block.font_size >= 14:
        score += 1
        reasons.append("font_size_support_only")
    if next_text and (EMAIL_RE.search(next_text) or _is_author_like(next_text)):
        score += 2
        reasons.append("followed_by_author_evidence")
    admin_match = ADMIN_NOISE_RE.search(value)
    admin_only_institution = bool(
        admin_match
        and re.fullmatch(
            r"(?is).*\b(?:universitas|university|fakultas|faculty|department|departemen|stmi[k]?|stikom)\b.*",
            value,
        )
        and not re.search(
            r"(?i)\b(?:email|doi|issn|received|accepted|published|address|alamat|program\s+studi)\b|@|https?://",
            value,
        )
    )
    uppercase_words = sum(
        word.isupper() and len(word) > 1
        for word in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", value)
    )
    title_like_institution = (
        block.font_size >= 14
        and len(words) >= 8
        and not EMAIL_RE.search(value)
    )
    if admin_match and not (
        admin_only_institution
        and (uppercase_words >= 4 or title_like_institution)
    ):
        score -= 8
        reasons.append("administrative_noise")
    if EMAIL_RE.search(value):
        score -= 8
        reasons.append("contact_or_url")
    if re.match(r"(?i)^\s*(?:jl\.?|jalan|street|road|alamat|address)\b", value):
        score -= 8
        reasons.append("address_line")
    if value.endswith((".", ";", "?", "!")):
        score -= 3
        reasons.append("sentence_punctuation")
    if _is_author_like(value):
        score -= 6
        reasons.append("author_like")
    if len(value) > 240:
        score -= 8
        reasons.append("too_long")
    return score, reasons


def _geometric_title_candidates(blocks: list[LayoutBlock]) -> list[dict[str, Any]]:
    """Recover title lines from visual rows before reading-order flattening.

    Two-column PDFs can assign reading-order ordinals that interleave author
    rows and title rows.  The title typography and y/x geometry are still
    reliable, so use that bounded evidence before the generic run heuristic.
    """
    page_zero = [
        block for block in blocks
        if block.page_index == 0 and not _is_page_edge(block)
    ]
    if not page_zero:
        return []
    boundary_y = min(
        (
            block.bbox[1]
            for block in page_zero
            if (
                (_match_label(block.text) and label_family(_match_label(block.text)[0]) in {"abstract", "keywords"})
                or _is_body_heading(block.text, page_index=0)
            )
        ),
        default=float("inf"),
    )
    front = [block for block in page_zero if block.bbox[1] < boundary_y]
    if not front:
        return []
    usable = [
        block for block in front
        if block.font_size > 0
        and not (
            ADMIN_NOISE_RE.search(clean_text(block.text))
            and block.bbox[1] < 80
        )
        and not EMAIL_RE.search(block.text)
        and not re.match(r"(?i)^\s*(?:jl\.?|jalan|street|road|alamat|address)\b", clean_text(block.text))
        and not (
            _is_author_like(block.text)
            and not (
                any(
                    other is not block
                    and other.page_index == block.page_index
                    and abs(other.bbox[1] - block.bbox[1]) <= 28
                    and abs(other.font_size - block.font_size) <= 0.5
                    and not _is_author_like(other.text)
                    and normalize_label(other.text).rstrip(":") not in {
                        "abstract", "abstrak", "abstraksi", "abstraction",
                        "keywords", "keyword", "key words", "index terms",
                        "kata kunci",
                    }
                    for other in page_zero
                )
            )
        )
        and normalize_label(block.text).rstrip(":") not in {"abstract", "abstrak", "keywords", "kata kunci"}
    ]
    if not usable:
        return []
    maximum_font = max(block.font_size for block in usable)
    title_blocks = [block for block in usable if block.font_size >= maximum_font - 1.5]
    if not title_blocks:
        return []
    title_blocks.sort(key=lambda block: (block.bbox[1], block.bbox[0]))
    rows: list[list[LayoutBlock]] = []
    for block in title_blocks:
        if not rows or block.bbox[1] - rows[-1][0].bbox[1] > 4.5:
            rows.append([block])
        else:
            rows[-1].append(block)
    line_items: list[tuple[str, list[LayoutBlock]]] = []
    for row in rows:
        row.sort(key=lambda block: block.bbox[0])
        text = _join_title_blocks(row)
        if not text:
            continue
        # Short all-caps journal masthead continuations can share the title
        # font. If their neighbouring row is clearly administrative, drop it.
        row_index = rows.index(row)
        neighbours = rows[max(0, row_index - 1):row_index + 2]
        neighbour_text = " ".join(clean_text(item.text) for group in neighbours for item in group)
        nearby_page_text = " ".join(
            clean_text(item.text)
            for item in page_zero
            if abs(item.bbox[1] - row[0].bbox[1]) <= 38
        )
        if (
            text.isupper()
            and len(text.split()) <= 4
            and ADMIN_NOISE_RE.search(f"{neighbour_text} {nearby_page_text}")
            and row[0].bbox[1] < 90
            and row[0].font_size <= 9.5
        ):
            continue
        line_items.append((text, row))
    if not line_items:
        return []

    runs: list[list[LayoutBlock]] = []
    run_texts: list[str] = []
    run_languages: list[str] = []
    for text, row in line_items:
        language = _title_language(text)
        if runs:
            previous_bottom = max(block.bbox[3] for block in runs[-1])
            if row[0].bbox[1] - previous_bottom > 9.0:
                runs.append([])
                run_texts.append("")
                run_languages.append(language)
        if runs:
            previous_text = " ".join(run_texts[-1:])
            previous_language = run_languages[-1]
            if (
                language != "unknown"
                and previous_language != "unknown"
                and language != previous_language
                and run_texts[-1]
                and run_texts[-1][-1:] not in "("
                and run_texts[-1].count("(") <= run_texts[-1].count(")")
            ):
                runs.append([])
                run_texts.append("")
                run_languages.append(language)
        if not runs:
            runs.append([])
            run_texts.append("")
            run_languages.append(language)
        runs[-1].extend(row)
        run_texts[-1] = f"{run_texts[-1]} {text}".strip()
        if run_languages[-1] == "unknown" and language != "unknown":
            run_languages[-1] = language

    candidates: list[dict[str, Any]] = []
    for run, text, language in zip(runs, run_texts, run_languages):
        text = _clean_title_admin_prefix(text)
        if not 3 <= len(text.split()) <= 40 or len(text) > 260:
            continue
        score, reasons = _title_score(run[0], text)
        score += max(0, len(run) - 1) * 2
        reasons.append("geometric_title_rows")
        if score < 4:
            continue
        candidates.append({
            "value": text,
            "score": score,
            "reasons": reasons,
            "page_index": 0,
            "bbox": [
                min(block.bbox[0] for block in run),
                min(block.bbox[1] for block in run),
                max(block.bbox[2] for block in run),
                max(block.bbox[3] for block in run),
            ],
            "source_span_ids": [block.span_id for block in run],
            "source_order": min(block.reading_order for block in run),
            "language": language if language in {"id", "en"} else _title_language(text),
        })
    return candidates


def _title_candidates(blocks: list[LayoutBlock]) -> list[dict[str, Any]]:
    geometric_candidates = _geometric_title_candidates(blocks)
    if geometric_candidates:
        return geometric_candidates
    candidates: list[dict[str, Any]] = []
    all_front_blocks = [
        block for block in blocks
        if block.page_index <= 1 and not _is_page_edge(block)
    ]
    boundary_positions = []
    for block in all_front_blocks:
        matched = _match_label(block.text)
        if (matched and label_family(matched[0]) in {"abstract", "keywords"}) or _is_body_heading(
            block.text,
            page_index=block.page_index,
        ):
            boundary_positions.append((block.page_index, block.bbox[1], block.bbox[0]))
    boundary = min(boundary_positions) if boundary_positions else None
    front_blocks = sorted(
        (
            block for block in all_front_blocks
            if boundary is None or (block.page_index, block.bbox[1], block.bbox[0]) < boundary
        ),
        key=lambda block: (block.page_index, block.bbox[1], block.bbox[0]),
    )

    run: list[LayoutBlock] = []

    def flush_run() -> None:
        if not run:
            return
        text = _join_title_blocks(run)
        next_index = front_blocks.index(run[-1]) + 1
        next_text = front_blocks[next_index].text if next_index < len(front_blocks) else ""
        if not text or len(text) > 260:
            run.clear()
            return
        score, reasons = _title_score(run[0], text, next_text)
        if len(run) > 1:
            score += 2
            reasons.append("multiline_title_region")
        if score >= 4:
            bbox = (
                min(block.bbox[0] for block in run),
                min(block.bbox[1] for block in run),
                max(block.bbox[2] for block in run),
                max(block.bbox[3] for block in run),
            )
            candidates.append(
                {
                    "value": text,
                    "score": score,
                    "reasons": reasons,
                    "page_index": run[0].page_index,
                    "bbox": list(bbox),
                    "source_span_ids": [block.span_id for block in run],
                    "source_order": run[0].reading_order,
                    "language": _title_language(text),
                }
            )
        run.clear()

    previous: LayoutBlock | None = None
    for block in front_blocks:
        matched = _match_label(block.text)
        text = _clean_title_admin_prefix(block.text)
        gap = (block.bbox[1] - previous.bbox[3]) if previous is not None else 0.0
        running_header = bool(
            re.search(r"(?:…|\.\.\.)\s*[:：]", text)
            or re.search(r"(?i)\b(?:to\s+cite|recommended\s+citation)\b", text)
        )
        if running_header:
            flush_run()
            previous = block
            continue
        title_continuation = bool(
            run
            and text
            and text.isupper()
            and not EMAIL_RE.search(text)
            and block.font_flags & 16
            and block.font_size + 1 >= min(item.font_size for item in run)
        )
        administrative = (
            bool(ADMIN_NOISE_RE.search(text))
            or EMAIL_RE.search(text)
            or normalize_label(text).rstrip(":") in {"oleh", "by", "penulis"}
        )
        if title_continuation:
            administrative = False
        if administrative and run and block.page_index == run[0].page_index:
            left_of_run = block.bbox[2] <= min(item.bbox[0] for item in run) - 4
            right_of_run = block.bbox[0] >= max(item.bbox[2] for item in run) + 4
            if left_of_run or right_of_run:
                previous = block
                continue
        preceding_marker = normalize_label(previous.text).rstrip(":") if previous is not None else ""
        likely_author = _looks_like_person_name_line(text) and (
            bool(run)
            or block.font_size < 14
            or preceding_marker in {"oleh", "by", "penulis"}
        )
        if likely_author and run and gap <= 8.0 and preceding_marker not in {"oleh", "by", "penulis"}:
            likely_author = False
        if run and text.isupper() and block.font_size + 1 < min(item.font_size for item in run) and len(text.split()) <= 6:
            likely_author = True
        if (
            run
            and block.page_index == run[0].page_index
            and block.font_size + 1 < min(item.font_size for item in run)
        ):
            flush_run()
            previous = block
            continue
        if likely_author and (not run or len(" ".join(item.text for item in run).split()) >= 6):
            flush_run()
            previous = block
            continue
        if matched or _is_body_heading(text, page_index=block.page_index) or administrative or _is_author_like(text):
            flush_run()
            previous = block
            continue
        if previous is not None and gap > 32:
            flush_run()
        if run:
            run_text = " ".join(item.text for item in run)
            run_language = _title_language(run_text)
            block_language = _title_language(text)
            has_open_parenthesis = run_text.count("(") > run_text.count(")")
            if (
                run_language != "unknown"
                and block_language != "unknown"
                and run_language != block_language
                and not has_open_parenthesis
            ):
                flush_run()
        if text and len(text) <= 120 and (len(text.split()) >= 2 or bool(run)):
            run.append(block)
        else:
            flush_run()
        previous = block
    flush_run()
    return candidates


def _select_title(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not candidates:
        return None, None
    filtered: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_tokens = set(re.findall(r"[\wÀ-ÖØ-öø-ÿ]+", candidate["value"].casefold()))
        redundant = False
        for other in candidates:
            if candidate is other:
                continue
            other_tokens = set(re.findall(r"[\wÀ-ÖØ-öø-ÿ]+", other["value"].casefold()))
            if len(candidate_tokens) > len(other_tokens) and other_tokens and other_tokens <= candidate_tokens:
                redundant = True
                break
        if not redundant:
            filtered.append(candidate)
    candidates = filtered or candidates
    ranked = sorted(candidates, key=lambda item: (item["score"], -item["source_order"]), reverse=True)
    # When two nearby candidates are a credible bilingual pair, document order
    # is the stable primary/alternate signal. A longer translated line must not
    # displace the title variant that appears first in the source layout.
    pair = None
    for left_index, left in enumerate(candidates):
        for right in candidates[left_index + 1 :]:
            if left["score"] < 7 or right["score"] < 7:
                continue
            if left["language"] == "unknown" or right["language"] == "unknown":
                continue
            if left["language"] == right["language"]:
                continue
            if abs(left["source_order"] - right["source_order"]) > 3:
                continue
            pair = sorted((left, right), key=lambda item: item["source_order"])
            break
        if pair:
            break
    primary = pair[0] if pair else ranked[0]
    second = pair[1] if pair else (ranked[1] if len(ranked) > 1 else None)
    margin = primary["score"] - (second["score"] if second else 0)
    primary = dict(primary)
    primary["margin"] = max(margin, 2) if pair else margin
    if primary["score"] < 7 or (not pair and second is not None and margin < 2):
        primary["status"] = "AMBIGUOUS"
        primary["confidence"] = round(min(0.89, 0.45 + max(primary["score"], 0) * 0.05), 4)
        return None, primary
    primary["status"] = "EXPLICIT" if primary["page_index"] == 0 else "RECOVERED"
    primary["confidence"] = round(min(0.99, 0.55 + primary["score"] * 0.045 + max(margin, 0) * 0.02), 4)
    return primary, second


def _bilingual_alternate(primary: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    for candidate in sorted(candidates, key=lambda item: item["source_order"]):
        if candidate["value"] == primary["value"]:
            continue
        if candidate["language"] == "unknown" or candidate["language"] == primary["language"]:
            continue
        if abs(candidate["source_order"] - primary["source_order"]) > 3:
            continue
        if candidate["score"] < 7:
            continue
        alternate = dict(candidate)
        alternate["status"] = "EXPLICIT"
        alternate["confidence"] = round(min(primary["confidence"], candidate["score"] / 12), 4)
        return alternate
    return None


def _split_inline_body(body: str, family: str) -> tuple[str, str | None]:
    matches = list(INLINE_LABEL_RE.finditer(body))
    for match in matches:
        label = clean_text(match.group(0)).rstrip(":：-–—").strip()
        detected_family = label_family(label)
        if detected_family and detected_family != family:
            return clean_text(body[:match.start()]), clean_text(body[match.start():])
    return clean_text(body), None


def _trim_abstract_metadata_tail(value: str) -> str:
    """Keep an abstract separate from an inline keyword/index-terms line."""
    text = clean_text(value)
    if not text:
        return ""
    return clean_text(
        re.split(
            r"(?i)\s+\b(?:index\s+terms?|keywords?|key\s+words?|"
            r"kata[-\s]+kunci)\s*[—–:-]\s*",
            text,
            maxsplit=1,
        )[0]
    )


def _is_valid_keyword_body(body: str) -> bool:
    value = clean_text(body)
    if not value or KEYWORD_PROSE_RE.search(value):
        return False
    if len(value.split()) > 80:
        return False
    if re.search(r"[.!?]\s+[A-Z]", value):
        return False
    terms = split_keyword_terms(value)
    if not terms:
        return False
    return len(terms) <= 32 and all(1 <= len(term.split()) <= 12 for term in terms)


def _clean_keyword_body(body: str) -> str:
    """Keep explicit keyword terms and cut only clear extractor spillover."""
    value = clean_text(body)
    if not value:
        return ""
    value = re.split(
        r"(?i)\b(?:actual\s+impact|more\s+precisely|this\s+study|"
        r"this\s+research|in\s+this\s+study|these\s+findings|"
        r"hasil\s+penelitian|penelitian\s+ini|bertujuan)\b",
        value,
        maxsplit=1,
    )[0]
    value = re.split(
        r"(?i)\b(?:collaboration\s+between|maintaining\s+economic|"
        r"article\s+hist\w*|article\s+info)\b",
        value,
        maxsplit=1,
    )[0]
    value = re.split(
        r"(?i)\s+\b(?:received|submitted|revised|accepted|published|"
        r"abstract|abstrak|abstrack)\b\s*:?(?=\s|\d|$)",
        value,
        maxsplit=1,
    )[0]
    value = re.split(
        r"(?i)(?:^|[;,])\s*[\(\[]?\s*(?:received|submitted|revised|"
        r"accepted|published|abstract|abstrak|abstrack)\b",
        value,
        maxsplit=1,
    )[0]
    value = re.sub(
        r"(?i)^(?:received|submitted|revised|accepted|published|"
        r"abstract|abstrak|abstrack)\b.*$",
        "",
        value,
    )
    value = re.split(
        r"(?i)\b(?:uniform\s+resource\s+locator|url)\s*:",
        value,
        maxsplit=1,
    )[0]
    value = re.split(
        r"\s+(?=(?:[A-Z]|[IVXLCDM]+)\s*[.)]\s+[A-Z])",
        value,
        maxsplit=1,
    )[0]
    value = re.split(INLINE_BODY_HEADING_RE, value, maxsplit=1)[0]
    value = re.split(
        r"\s+/\s+(?=[A-Z][a-z]+(?:\s+[A-Z][a-z]+){2,})",
        value,
        maxsplit=1,
    )[0]
    terms: list[str] = []
    for raw_term in split_keyword_terms(value):
        term = clean_text(raw_term).strip(" .:—–-")
        if not term:
            continue
        if re.fullmatch(r"\d+\s*[-–—]\s*\d+\s+(?:key\s*words?|keywords?)", term, flags=re.IGNORECASE):
            continue
        if re.fullmatch(r"\d{1,4}", term):
            break
        if re.search(r"…|\.\.\.|https?://|www\.|@", term, flags=re.IGNORECASE):
            break
        if re.search(
            r"(?i)\b(?:et\s+al\.?|journal|jurnal|author|authors|penulis|"
            r"korespondensi|corresponding|corespondent|email|fakultas|universitas|university|"
            r"article\s+hist\w*|article\s+info|"
            r"sitasi|citation|cite\s+this\s+as|how\s+to\s+cite)\b",
            term,
        ):
            break
        if len(term.split()) > 12:
            break
        terms.append(term)
    return "; ".join(terms)


def _metadata_body(
    blocks: list[LayoutBlock],
    anchor_index: int,
    initial_body: str,
    family: str,
) -> tuple[str, list[LayoutBlock], list[str]]:
    anchor = blocks[anchor_index]
    ordered = sorted(blocks, key=lambda item: (item.page_index, item.bbox[1], item.bbox[0]))
    try:
        ordered_anchor_index = next(index for index, item in enumerate(ordered) if item.span_id == anchor.span_id)
    except StopIteration:
        ordered_anchor_index = 0
    collected: list[str] = []
    spans: list[LayoutBlock] = []
    reasons: list[str] = []
    body_origin_x = anchor.bbox[0]
    if family == "abstract":
        for candidate in ordered[ordered_anchor_index + 1:]:
            if candidate.page_index != anchor.page_index:
                break
            candidate_text = clean_text(candidate.text)
            if (
                candidate.bbox[1] >= anchor.bbox[1]
                and candidate_text
                and not _match_label(candidate_text)
                and not _is_body_heading(candidate_text, page_index=candidate.page_index)
                and not re.search(
                    r"(?i)\b(?:correspondence|email|affiliation|article\s+history|"
                    r"article\s+info|riwayat\s+artikel|informasi\s+artikel|"
                    r"submission|revision|accepted|published)\b",
                    candidate_text,
                )
                and not ADMIN_NOISE_RE.search(candidate_text)
                and not EMAIL_RE.search(candidate_text)
            ):
                body_origin_x = candidate.bbox[0]
                break
    if initial_body:
        collected.append(initial_body)
        spans.append(blocks[anchor_index])
    for block in ordered[ordered_anchor_index + 1:]:
        if block.page_index == anchor.page_index and block.bbox[1] < anchor.bbox[1]:
            continue
        matched = _match_label(block.text)
        if matched:
            # Once this anchor has collected its body, the next explicit
            # metadata label is normally a hard boundary.  A label in a
            # different visual column is an exception: two-column article
            # front matter commonly places keywords/history in the left
            # column while the abstract continues in the right column.
            if collected:
                if (
                    family == "abstract"
                    and block.page_index == anchor.page_index
                    and abs(block.bbox[0] - body_origin_x) > 36.0
                ):
                    continue
                break
            if (
                family == "abstract"
                and block.page_index == anchor.page_index
                and abs(block.bbox[0] - body_origin_x) > 36.0
            ):
                continue
            if (
                block.page_index == anchor.page_index
                and anchor.column_id in {0, 1}
                and block.column_id in {0, 1}
                and block.column_id != anchor.column_id
            ):
                continue
            break
        if (
            _is_keyword_body_heading(block.text, page_index=block.page_index)
            if family == "keywords"
            else _is_body_heading(block.text, page_index=block.page_index)
        ):
            break
        if block.page_index > anchor.page_index + 2:
            break
        text = clean_text(block.text)
        if not text:
            continue
        if re.match(
            r"(?i)^[^A-Za-z0-9]*(?:article\s+history|article\s+info|informasi\s+artikel|"
            r"riwayat\s+artikel|"
            r"submitted|final\s+revised|revised|accepted|published|"
            r"corresponding|correspondence|corespondent|author\s+correspondence|affiliation|"
            r"email|contact|"
            r"how\s+to\s+cite|"
            r"cite\s+this\s+as|sitasi)\b",
            text,
        ):
            side_column_noise = (
                block.page_index == anchor.page_index
                and family == "abstract"
                and abs(block.bbox[0] - anchor.bbox[0]) > 36.0
            )
            if side_column_noise:
                continue
            break
        if (
            family == "abstract"
            and block.page_index == anchor.page_index
            and abs(block.bbox[0] - body_origin_x) > 36.0
        ):
            continue
        if (
            family == "keywords"
            and block.page_index == anchor.page_index
            and abs(block.bbox[0] - anchor.bbox[0]) > 100.0
        ):
            continue
        if family in {"abstract", "keywords"} and _is_page_edge(block):
            continue
        if block.page_index == anchor.page_index and anchor.column_id in {0, 1}:
            horizontal_match = abs(block.bbox[0] - anchor.bbox[0]) <= 36.0
            if (
                block.column_id in {0, 1}
                and block.column_id != anchor.column_id
                and not horizontal_match
            ):
                continue
        collected.append(text)
        spans.append(block)
    body = clean_text(" ".join(collected))
    first, residual = _split_inline_body(body, family)
    if residual:
        reasons.append("inline_metadata_boundary")
        body = first
    if family == "keywords":
        cleaned_keyword_body = _clean_keyword_body(body)
        if cleaned_keyword_body != body:
            reasons.append("keyword_spillover_removed")
        body = cleaned_keyword_body
    elif family == "abstract":
        trimmed = _trim_abstract_metadata_tail(body)
        if trimmed != body:
            reasons.append("inline_metadata_boundary")
        body = trimmed
        first, residual = _split_inline_body(body, family)
        if residual:
            reasons.append("inline_structural_boundary")
            body = first
    return body, spans, reasons


def _abstract_field(
    label: str,
    body: str,
    spans: list[LayoutBlock],
    source_order: int,
    reasons: list[str],
) -> MetadataField:
    language = language_for(label, body)
    field_key = "abstract_id" if language == "id" else "abstract_en" if language == "en" else "abstract_unknown"
    valid = len(body.split()) >= 20
    status = "EXPLICIT" if valid else "AMBIGUOUS"
    return MetadataField(
        field_key=field_key,
        family="abstract",
        value=body if valid else "[MISSING]",
        source_label=label,
        rendered_label=label,
        status=status,
        confidence=0.92 if valid else 0.45,
        provenance="NATIVE" if spans and all(block.source == "NATIVE" for block in spans) else "LAYOUT_RECOVERED",
        page_start=min((block.page_index for block in spans), default=None),
        page_end=max((block.page_index for block in spans), default=None),
        source_span_ids=[block.span_id for block in spans],
        rejection_reasons=list(reasons) if not valid else [],
        source_order=source_order,
    )


def _keyword_field(
    label: str,
    body: str,
    spans: list[LayoutBlock],
    source_order: int,
    reasons: list[str],
) -> MetadataField:
    body = _clean_keyword_body(body)
    valid = _is_valid_keyword_body(body)
    terms: list[str] = []
    # Preserve native block boundaries.  Some layouts place each keyword on a
    # separate block without punctuation (``Cloud Computing`` / ``Analisis
    # Data``); joining first would make these unrelated terms indistinguishable
    # from one long keyword.
    previous_span_text = ""
    previous_previous_span_text = ""
    previous_span: LayoutBlock | None = None
    for index, span in enumerate(spans):
        raw_span_text = clean_text(span.text)
        span_text = raw_span_text
        matched = _match_label(span_text)
        if index == 0 and matched:
            span_text = matched[1]
        span_text = _clean_keyword_body(span_text)
        span_terms = [
            term for term in split_keyword_terms(span_text)
            if clean_text(term)
        ]
        # A line break inside one keyword phrase has no source delimiter:
        # ``information`` / ``extraction,`` must remain one term, while
        # title-cased blocks such as ``Cloud Computing`` / ``Analisis Data``
        # remain separate terms.
        if (
            terms
            and span_terms
            and previous_span_text
            and not re.search(r"[,;|•·.!?:]\s*$", previous_span_text)
            and span_terms[0][:1].islower()
        ):
            terms[-1] = f"{terms[-1]} {span_terms.pop(0)}".strip()
        elif (
            terms
            and span_terms
            and previous_span is not None
            and abs(span.bbox[1] - previous_span.bbox[1]) <= 2.0
            and span.bbox[0] >= previous_span.bbox[2] - 2.0
            and not re.search(r"[,;|•·.!?:]\s*$", previous_span_text)
        ):
            # A single keyword can be emitted as adjacent blocks on one
            # visual row (``Network`` + ``System``). Geometry is stronger
            # evidence here than title casing, while explicit punctuation
            # still ends a term.
            terms[-1] = f"{terms[-1]} {span_terms.pop(0)}".strip()
        elif (
            terms
            and span_terms
            and len(terms[-1].split()) == 1
            and not re.search(r"[,;|•·.!?:]\s*$", previous_span_text)
            and re.match(r"^\s*[^,;|•·]+\s*[,;|•·]", raw_span_text)
            and "," in previous_span_text
        ):
            # The preceding line ended after a one-word fragment and the new
            # line immediately delimits its first word. This is the common
            # PDF line-wrap shape for ``Hasil`` / ``Belajar,``.
            terms[-1] = f"{terms[-1]} {span_terms.pop(0)}".strip()
        elif (
            terms
            and span_terms
            and len(terms[-1].split()) >= 2
            and not re.search(r"[,;|•·.!?:]\s*$", previous_span_text)
            and (
                re.match(r"^\s*[^,;|•·]+\s*[,;|•·]", raw_span_text)
                or "," in previous_span_text
            )
        ):
            # A line whose first term is delimited, or whose preceding list
            # already contains an internal delimiter, is strong visual-wrap
            # evidence for a continuation (``Islamic Boarding`` / ``School``).
            # The previous multi-word guard avoids merging ordinary one-word
            # keyword rows emitted as independent blocks.
            terms[-1] = f"{terms[-1]} {span_terms.pop(0)}".strip()
        terms.extend(span_terms)
        previous_previous_span_text = previous_span_text
        previous_span_text = raw_span_text
        previous_span = span
    # Preserve each explicit native line as a separate term.  Without a source
    # delimiter, merging the last two lines turns two valid keywords such as
    # ``Arsitektur`` and ``Metodologi`` into one false term.  Hyphenated line
    # wrapping is already handled by the punctuation branches above.
    if not terms:
        terms = [clean_text(term) for term in split_keyword_terms(body) if clean_text(term)]
    terms = [term for term in terms if not re.fullmatch(
        r"\d+\s*[-–—]\s*\d+\s+(?:key\s*words?|keywords?)",
        term,
        flags=re.IGNORECASE,
    )]
    valid = bool(terms) and len(terms) <= 32 and all(1 <= len(term.split()) <= 12 for term in terms)
    value: str | list[str] = terms if valid else "[MISSING]"
    status = "EXPLICIT" if valid else "AMBIGUOUS"
    return MetadataField(
        field_key="keywords",
        family="keywords",
        value=value,
        source_label=label,
        rendered_label=label,
        status=status,
        confidence=0.90 if valid else 0.35,
        provenance="NATIVE" if spans and all(block.source == "NATIVE" for block in spans) else "LAYOUT_RECOVERED",
        page_start=min((block.page_index for block in spans), default=None),
        page_end=max((block.page_index for block in spans), default=None),
        source_span_ids=[block.span_id for block in spans],
        rejection_reasons=list(reasons) + ([] if valid else ["keyword_not_list_like"]),
        source_order=source_order,
    )


def _headerless_abstract(
    blocks: list[LayoutBlock],
    title_order: int,
    source_order: int,
) -> MetadataField | None:
    for block in blocks:
        if block.reading_order <= title_order or block.page_index > 1:
            continue
        if _is_page_edge(block) or _is_body_heading(block.text, page_index=block.page_index) or _match_label(block.text):
            continue
        body = clean_text(block.text)
        if len(body.split()) < 35 or len(re.findall(r"[.!?]", body)) < 2:
            continue
        if ADMIN_NOISE_RE.search(body):
            continue
        language = language_for("", body)
        field_key = "abstract_id" if language == "id" else "abstract_en" if language == "en" else "abstract_unknown"
        return MetadataField(
            field_key=field_key,
            family="abstract",
            value=body,
            source_label=None,
            rendered_label="Abstrak" if language == "id" else "Abstract",
            status="RECOVERED",
            confidence=0.66,
            provenance="LAYOUT_RECOVERED",
            page_start=block.page_index,
            page_end=block.page_index,
            source_span_ids=[block.span_id],
            rejection_reasons=["headerless_recovery"],
            source_order=source_order,
        )
    return None


def extract_metadata(pages: list[PageEvidence]) -> MetadataExtraction:
    blocks = _flatten_blocks(pages)
    result = MetadataExtraction()
    candidates = _title_candidates(blocks)
    result.title_candidates = candidates
    primary, ambiguous = _select_title(candidates)
    if primary is None:
        result.fields.append(
            MetadataField(
                field_key="title",
                family="title",
                value="[MISSING]",
                source_label=None,
                rendered_label="Title",
                status="AMBIGUOUS" if ambiguous else "MISSING",
                confidence=float((ambiguous or {}).get("confidence", 0.0)),
                provenance="MISSING",
                rejection_reasons=(ambiguous or {}).get("reasons", ["no_title_candidate"]),
                source_order=0,
            )
        )
    else:
        result.fields.append(
            MetadataField(
                field_key="title",
                family="title",
                value=primary["value"],
                source_label=None,
                rendered_label="Title",
                status=primary["status"],
                confidence=primary["confidence"],
                provenance="NATIVE",
                page_start=primary["page_index"],
                page_end=primary["page_index"],
                source_span_ids=list(primary["source_span_ids"]),
                source_order=primary["source_order"],
            )
        )
        alternate = _bilingual_alternate(primary, candidates)
        if alternate:
            result.fields.append(
                MetadataField(
                    field_key="title_alternate",
                    family="title_alternate",
                    value=alternate["value"],
                    source_label=None,
                    rendered_label="Title Alternate",
                    status=alternate["status"],
                    confidence=alternate["confidence"],
                    provenance="NATIVE",
                    page_start=alternate["page_index"],
                    page_end=alternate["page_index"],
                    source_span_ids=list(alternate["source_span_ids"]),
                    source_order=alternate["source_order"],
                )
            )
    anchors: list[tuple[int, LayoutBlock, str, str, str]] = []
    for index, block in enumerate(blocks):
        matched = _match_label(block.text)
        if not matched:
            continue
        label, tail = matched
        family = label_family(label)
        if family not in {"abstract", "keywords"}:
            continue
        anchors.append((index, block, label, tail, family))
        result.metadata_anchors.append(
            {
                "block_index": index,
                "page_index": block.page_index,
                "label": label,
                "family": family,
                "source_span_id": block.span_id,
            }
        )
    metadata_fields: list[MetadataField] = []
    for index, block, label, tail, family in anchors:
        body, spans, reasons = _metadata_body(blocks, index, tail, family)
        if family == "abstract":
            metadata_fields.append(_abstract_field(label, body, spans, block.reading_order, reasons))
        else:
            metadata_fields.append(_keyword_field(label, body, spans, block.reading_order, reasons))
    abstract_keys = {field_item.field_key for field_item in metadata_fields if field_item.family == "abstract"}
    title_order = max(
        (field_item.source_order for field_item in result.fields if field_item.family == "title"),
        default=0,
    )
    if not abstract_keys:
        recovered = _headerless_abstract(blocks, title_order, 1)
        if recovered:
            metadata_fields.append(recovered)
    if not metadata_fields or not any(field_item.family == "abstract" for field_item in metadata_fields):
        metadata_fields.append(
            MetadataField(
                field_key="abstract",
                family="abstract",
                value="[MISSING]",
                source_label=None,
                rendered_label="Abstract",
                status="MISSING",
                confidence=0.0,
                provenance="MISSING",
                rejection_reasons=["no_abstract_candidate"],
                source_order=10_000,
            )
        )
    if not any(field_item.family == "keywords" for field_item in metadata_fields):
        metadata_fields.append(
            MetadataField(
                field_key="keywords",
                family="keywords",
                value="[MISSING]",
                source_label=None,
                rendered_label="Keywords",
                status="MISSING",
                confidence=0.0,
                provenance="MISSING",
                rejection_reasons=["no_explicit_keyword_candidate"],
                source_order=10_001,
            )
        )
    result.fields.extend(sorted(metadata_fields, key=lambda field_item: field_item.source_order))
    return result

# Metadata rendering

METADATA_FAMILIES = {"title", "title alternate", "alternate title", "abstract", "abstrak", "abstraksi", "abstrack", "abstraction", "keywords", "keyword", "key word", "key words", "kata kunci", "kata kata kunci", "kata-kata kunci", "index terms", "k eywords"}
PUBLISHABLE_STATUSES = {"EXPLICIT", "RECOVERED"}
_KEYWORD_PROSE_RE = re.compile(
    r"(?i)\b(?:this\s+study|this\s+research|penelitian\s+ini|bertujuan|"
    r"the\s+results|hasil\s+penelitian|conclusion|kesimpulan)\b"
)


def normalize_filename(filename: str) -> str:
    original = unicodedata.normalize("NFKC", Path(str(filename or "").strip()).name).strip()
    suffix = Path(original).suffix.casefold()
    stem = original[:-len(Path(original).suffix)] if suffix else original
    stem = stem.casefold()
    stem = re.sub(r"[^\w]+", "-", stem, flags=re.UNICODE)
    stem = re.sub(r"-{2,}", "-", stem).strip("-")
    if not stem:
        stem = "document"
    return f"{stem}{suffix}" if suffix else stem


def is_publishable(field: MetadataField | None) -> bool:
    if not field or field.status not in PUBLISHABLE_STATUSES:
        return False
    return _value_text(field.value).strip().casefold() != "[missing]"


def _split_retrieval_h2_sections(markdown: str) -> list[tuple[int, str, str]]:
    """Split the already-built retrieval view without reclassifying body text."""
    heading_pattern = re.compile(r"(?m)^##\s+(.+?)\s*$")
    matches = list(heading_pattern.finditer(str(markdown or "")))
    sections: list[tuple[int, str, str]] = []
    for index, match in enumerate(matches):
        label = match.group(1).strip()
        label = re.sub(r"\s*[:：]\s*$", "", label).strip()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        body = str(markdown[match.end():end] or "").strip()
        sections.append((index, label, body))
    return sections


def _metadata_section_family(label: str) -> str | None:
    normalized = normalize_label(label).rstrip(":").strip()
    normalized = re.sub(r"\s*\((?:recovered|inferred|fallback)\)$", "", normalized)
    if normalized in {"alternate title", "title alternate"}:
        return "title_alternate"
    family = label_family(normalized)
    return family


def _metadata_signature(value: str | list[str]) -> str:
    return re.sub(r"\W+", " ", _value_text(value).casefold()).strip()


def _keyword_terms(value: str) -> list[str]:
    value = _clean_keyword_body(value)
    return [
        clean_text(term)
        for term in split_keyword_terms(value)
        if clean_text(term)
    ]


def _abstract_language(value: str, label: str = "") -> str:
    """Prefer body-language evidence when source labels are misleading."""
    body_language = language_for("", value)
    return body_language if body_language in {"id", "en"} else language_for(label, value)


def _split_mixed_language_text(value: str) -> list[tuple[str, str]]:
    """Find a language transition inside one extractor-collapsed paragraph."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", value) if part.strip()]
    if len(sentences) < 4:
        return [(value, _abstract_language(value))]

    groups: list[tuple[str, str]] = []
    current: list[str] = []
    current_language = "unknown"
    for sentence in sentences:
        sentence_language = _abstract_language(sentence)
        current_words = len(" ".join(current).split())
        if (
            current
            and sentence_language in {"id", "en"}
            and current_language in {"id", "en"}
            and sentence_language != current_language
            and current_words >= 30
        ):
            groups.append((" ".join(current), current_language))
            current = [sentence]
            current_language = sentence_language
            continue
        current.append(sentence)
        if current_language == "unknown" and sentence_language in {"id", "en"}:
            current_language = sentence_language
    if current:
        groups.append((" ".join(current), current_language))
    if len(groups) >= 2 and all(len(text.split()) >= 20 for text, _ in groups):
        return groups
    return [(value, _abstract_language(value))]


def _split_abstract_body(label: str, body: str) -> list[tuple[str, str, str]]:
    """Split one rendered abstract section when two language bodies were merged."""
    raw_parts = [part.strip() for part in re.split(r"\n\s*\n", str(body or "")) if part.strip()]
    if len(raw_parts) <= 1:
        value = clean_text(body)
        value = re.split(
            r"(?i)\s+\b(?:index\s+terms?|keywords?|key\s+words?|"
            r"kata[-\s]+kunci)\s*[—–:-]\s*",
            value,
            maxsplit=1,
        )[0].strip()
        if not value:
            return []
        return [
            (label, part, language or _abstract_language(part, label))
            for part, language in _split_mixed_language_text(value)
        ]

    groups: list[tuple[str, str, str]] = []
    for raw_part in raw_parts:
        value = clean_text(raw_part)
        value = re.split(
            r"(?i)\s+\b(?:index\s+terms?|keywords?|key\s+words?|"
            r"kata[-\s]+kunci)\s*[—–:-]\s*",
            value,
            maxsplit=1,
        )[0].strip()
        if not value:
            continue
        language = _abstract_language(value, label)
        if groups and language in {"id", "en"} and groups[-1][2] == language:
            groups[-1] = (groups[-1][0], f"{groups[-1][1]}\n\n{value}", language)
        elif groups and language == "unknown":
            groups[-1] = (groups[-1][0], f"{groups[-1][1]}\n\n{value}", groups[-1][2])
        else:
            groups.append((label, value, language))
    return groups


def _clean_layout_abstract(value: str) -> str:
    """Remove only layout-side article-history fragments from native evidence."""
    cleaned = clean_text(value)
    cleaned = re.sub(
        r"(?i)\b(?:article\s+history|riwayat\s+artikel)\b\s*",
        " ",
        cleaned,
    )
    cleaned = re.sub(
        r"(?i)\b(?:received|revised|accepted|published|submitted|diterima|direvisi|"
        r"disetujui|diterbitkan)\s*:?\s*"
        r"(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+[A-Za-z]+\s+\d{4}|"
        r"[A-Za-z]+\s+\d{1,2},?\s+\d{4})",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"(?i)\(diisi\s+editor\)", " ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _usable_layout_field(field: MetadataField, family: str) -> MetadataField | None:
    if field.status not in PUBLISHABLE_STATUSES:
        return None
    if family in {"title", "title_alternate"}:
        value = clean_text(_value_text(field.value))
        words = value.split()
        if not 3 <= len(words) <= 40 or not value:
            return None
        if re.search(
            r"(?i)\b(?:author|authors|affiliation|issn|doi|"
            r"received|accepted|published|page|hlm)\b|@|https?://|www\.",
            value,
        ):
            return None
        return MetadataField(
            field_key=field.field_key,
            family=field.family,
            value=value,
            source_label=field.source_label,
            rendered_label=field.rendered_label,
            status="EXPLICIT",
            confidence=field.confidence,
            provenance=field.provenance,
            page_start=field.page_start,
            page_end=field.page_end,
            source_span_ids=list(field.source_span_ids),
            rejection_reasons=list(field.rejection_reasons),
            source_order=field.source_order,
            synthetic=field.synthetic,
        )
    if family == "abstract":
        value = _clean_layout_abstract(_value_text(field.value))
        if len(value.split()) < 20:
            return None
        return MetadataField(
            field_key=field.field_key,
            family=field.family,
            value=value,
            source_label=field.source_label,
            rendered_label=field.rendered_label,
            status="EXPLICIT",
            confidence=field.confidence,
            provenance=field.provenance,
            page_start=field.page_start,
            page_end=field.page_end,
            source_span_ids=list(field.source_span_ids),
            rejection_reasons=list(field.rejection_reasons),
            source_order=field.source_order,
            synthetic=field.synthetic,
        )
    if family == "keywords":
        terms = field.value if isinstance(field.value, list) else _keyword_terms(_value_text(field.value))
        terms = [clean_text(term) for term in terms if clean_text(term)]
        if not terms or len(terms) > 32:
            return None
        return MetadataField(
            field_key=field.field_key,
            family=field.family,
            value=terms,
            source_label=field.source_label,
            rendered_label=field.rendered_label,
            status="EXPLICIT",
            confidence=field.confidence,
            provenance=field.provenance,
            page_start=field.page_start,
            page_end=field.page_end,
            source_span_ids=list(field.source_span_ids),
            rejection_reasons=list(field.rejection_reasons),
            source_order=field.source_order,
            synthetic=field.synthetic,
        )
    return None


def _field_word_count(field: MetadataField) -> int:
    return len(_value_text(field.value).split())


_METADATA_ADMIN_MARKERS = (
    "author", "authors", "affiliation", "university", "universitas",
    "corresponding", "email", "issn", "doi", "article history",
    "received", "accepted", "published", "references", "acknowledg",
    "funding", "copyright", "license",
)

_TITLE_ADMIN_MARKERS = (
    "author", "authors", "affiliation", "issn", "doi", "received",
    "accepted", "published", "page", "hlm",
)


def _metadata_tokens(value: str | list[str]) -> set[str]:
    return {
        token
        for token in re.findall(r"[\wÀ-ÖØ-öø-ÿ]+", _value_text(value).casefold())
        if len(token) > 1
    }


def _metadata_overlap(left: str | list[str], right: str | list[str]) -> float:
    left_tokens = _metadata_tokens(left)
    right_tokens = _metadata_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / max(min(len(left_tokens), len(right_tokens)), 1)


def _metadata_candidate_is_clean(field: MetadataField | None, family: str) -> bool:
    if not is_publishable(field):
        return False
    value = _value_text(field.value)
    lowered = value.casefold()
    marker_hits = sum(marker in lowered for marker in _METADATA_ADMIN_MARKERS)
    if re.search(r"https?://|www\.|\b10\.\d{4,9}/", lowered):
        return False
    if re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", value):
        return False
    if marker_hits >= 2:
        return False
    if family in {"title", "title_alternate"}:
        words = value.split()
        return bool(
            3 <= len(words) <= 40
            and not re.search(
                r"(?i)\b(?:author|authors|affiliation|issn|doi|"
                r"received|accepted|published|page|hlm)\b|@|https?://|www\.",
                value,
            )
        )
    if family == "abstract":
        if _field_word_count(field) < 20:
            return False
        # A layout candidate must remain one contiguous abstract, not a
        # concatenation of a heading, author block, or article-history tail.
        if re.search(
            r"(?im)(?:^|\n)\s*(?:#{1,6}\s+)?(?:keywords?|key\s+words?|"
            r"kata[-\s]+kunci|references?|daftar\s+pustaka)\s*[:：-]",
            value,
        ):
            return False
        return True
    terms = field.value if isinstance(field.value, list) else _keyword_terms(value)
    if not terms or len(terms) > 32 or _KEYWORD_PROSE_RE.search(value):
        return False
    if any(len(term.split()) > 10 for term in terms):
        return False
    if any(
        len(term.split()) >= 4
        and re.search(
            r"(?i)\b(?:this|that|these|those|the|and|or|is|are|was|were|"
            r"be|been|being|should|would|could|with|from|into|than)\b",
            term,
        )
        for term in terms
    ):
        return False
    if len(re.findall(r"[.!?](?:\s|$)", value)) >= 2:
        return False
    return True


def _layout_abstract_is_safe_replacement(
    base_abstracts: list[MetadataField],
    layout_abstracts: list[MetadataField],
) -> bool:
    if not layout_abstracts or not all(
        _metadata_candidate_is_clean(field, "abstract") for field in layout_abstracts
    ):
        return False
    if not base_abstracts:
        return True
    # Compare language fields one-to-one.  An extractor may collapse a
    # bilingual pair into one native candidate; replacing two correctly
    # separated retrieval fields with that candidate would silently change
    # language assignment and inflate precision errors.
    base_by_key: dict[str, list[MetadataField]] = {}
    layout_by_key: dict[str, list[MetadataField]] = {}
    for field in base_abstracts:
        base_by_key.setdefault(field.field_key, []).append(field)
    for field in layout_abstracts:
        layout_by_key.setdefault(field.field_key, []).append(field)
    if set(base_by_key) != set(layout_by_key):
        # Retrieval Markdown can expose one language-neutral abstract when a
        # bilingual front matter was column-interleaved.  Native geometry may
        # still provide the complete, language-separated pair.  Permit that
        # bounded repair only when there is exactly one ambiguous base field,
        # at least two clean layout fields, and one layout candidate materially
        # overlaps the base evidence.
        if not (
            len(base_abstracts) == 1
            and len(layout_abstracts) >= 2
            and base_abstracts[0].field_key in {"abstract", "abstract_id", "abstract_en"}
            and any(
                _metadata_overlap(_value_text(field.value), _value_text(base_abstracts[0].value)) >= 0.70
                for field in layout_abstracts
            )
        ):
            return False
        return True
    for field_key, base_fields in base_by_key.items():
        layout_fields = layout_by_key[field_key]
        if len(base_fields) != len(layout_fields):
            return False
        for base_field, layout_field in zip(base_fields, layout_fields):
            base_text = _value_text(base_field.value)
            layout_text = _value_text(layout_field.value)
            base_words = len(base_text.split())
            layout_words = len(layout_text.split())
            # Native layout is preferred when it is at least approximately the
            # same amount of text as the retrieval projection.  This repairs a
            # column-interleaved base field without accepting a short fragment;
            # the overlap gate keeps unrelated layout blocks out.
            if (
                layout_words < max(20, int(base_words * 0.90))
                or _metadata_overlap(layout_text, base_text) < 0.70
            ):
                return False
    return True


def _layout_keywords_are_safe_replacement(
    base_keywords: list[MetadataField],
    layout_keywords: list[MetadataField],
) -> bool:
    if not layout_keywords or not all(
        _metadata_candidate_is_clean(field, "keywords") for field in layout_keywords
    ):
        return False
    if not base_keywords:
        return True
    base_text = " ".join(_value_text(field.value) for field in base_keywords)
    layout_text = " ".join(_value_text(field.value) for field in layout_keywords)
    base_count = sum(len(field.value) if isinstance(field.value, list) else len(_keyword_terms(_value_text(field.value))) for field in base_keywords)
    layout_count = sum(len(field.value) if isinstance(field.value, list) else len(_keyword_terms(_value_text(field.value))) for field in layout_keywords)
    return (
        layout_count >= base_count
        and _metadata_overlap(layout_text, base_text) >= 0.70
    )


def _layout_title_is_safe_replacement(
    base_titles: list[MetadataField],
    layout_titles: list[MetadataField],
) -> bool:
    if not layout_titles or not all(
        _metadata_candidate_is_clean(field, "title") for field in layout_titles
    ):
        return False
    if not base_titles or _title_field_is_suspicious(base_titles[0]):
        return True
    base_text = " ".join(_value_text(field.value) for field in base_titles)
    layout_text = " ".join(_value_text(field.value) for field in layout_titles)
    return (
        len(layout_text.split()) >= len(base_text.split()) + 2
        and _metadata_overlap(layout_text, base_text) >= 0.70
    )


def _replace_family_fields(
    fields: list[MetadataField],
    family: str,
    replacement: list[MetadataField],
) -> list[MetadataField]:
    retained = [field for field in fields if field.family != family]
    retained.extend(replacement)
    return sorted(retained, key=lambda field: (field.source_order, field.family))


def _title_field_is_suspicious(field: MetadataField | None) -> bool:
    if not is_publishable(field):
        return True
    value = _value_text(field.value)
    words = value.split()
    title_tokens = re.findall(r"[\wÀ-ÖØ-öø-ÿ]+", value.casefold())
    lowered = value.casefold()
    return bool(
        len(words) < 4
        or len(words) > 40
        or any(marker in lowered for marker in _TITLE_ADMIN_MARKERS)
        or re.search(r"(?i)\b(?:page|hlm)\.?\s*\d+|@|https?://|www\.", value)
        or re.match(r"^\s*[A-Z]\.", value)
        or re.search(r"\s-\s", value)
        or len(title_tokens) >= 8 and title_tokens[0] == title_tokens[-1]
        or len(words) <= 5 and value.isupper()
    )


def extract_metadata_from_retrieval(markdown: str) -> MetadataExtraction:
    """Project metadata from the semantic builder's rendered decisions.

    The semantic retrieval builder has already resolved boundaries and removed
    noise. This function only projects those decisions into the existing
    MetadataExtraction contract; it must not infer a second title or boundary.
    """
    result = MetadataExtraction()
    seen: set[tuple[str, str]] = set()
    abstract_parts: list[tuple[str, str, str, int]] = []

    for source_order, label, body in _split_retrieval_h2_sections(markdown):
        family = _metadata_section_family(label)
        if family is None:
            continue

        value_text = clean_text(body)
        if not value_text or value_text.casefold() == "[missing]":
            continue

        if family == "title_alternate":
            field_key = "title_alternate"
            value: str | list[str] = value_text
            rendered_label = "Title Alternate"
            language = "unknown"
        elif family == "title":
            field_key = "title"
            value = value_text
            rendered_label = "Title"
            language = "unknown"
        elif family == "abstract":
            for part_label, part_value, part_language in _split_abstract_body(label, body):
                if not part_value or part_value.casefold() == "[missing]":
                    continue
                abstract_parts.append((part_label, part_value, part_language, source_order))
            continue
        else:
            terms = _keyword_terms(body)
            if not terms or len(terms) > 32:
                continue
            field_key = "keywords"
            value = terms
            rendered_label = label
            language = language_for(label, value_text)

        signature = _metadata_signature(value)
        dedupe_key = (family, signature)
        if not signature or dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        result.fields.append(
            MetadataField(
                field_key=field_key,
                family=family,
                value=value,
                source_label=label,
                rendered_label=rendered_label,
                status="EXPLICIT",
                confidence=0.95,
                provenance="RETRIEVAL_BUILDER",
                source_span_ids=[],
                source_order=source_order,
            )
        )
        result.metadata_anchors.append(
            {
                "source_order": source_order,
                "label": label,
                "family": family,
                "provenance": "RETRIEVAL_BUILDER",
            }
        )

    for label, value_text, language, source_order in abstract_parts:
        field_key = (
            "abstract_id" if language == "id"
            else "abstract_en" if language == "en"
            else "abstract_unknown"
        )
        rendered_label = re.sub(
            r"\s*\((?:recovered|inferred|fallback)\)$",
            "",
            label,
            flags=re.IGNORECASE,
        ).strip()
        signature = _metadata_signature(value_text)
        dedupe_key = ("abstract", signature)
        if not signature or dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        result.fields.append(
            MetadataField(
                field_key=field_key,
                family="abstract",
                value=value_text,
                source_label=rendered_label,
                rendered_label=rendered_label,
                status="EXPLICIT",
                confidence=0.95,
                provenance="RETRIEVAL_BUILDER",
                source_span_ids=[],
                source_order=source_order,
            )
        )
        result.metadata_anchors.append(
            {
                "source_order": source_order,
                "label": rendered_label,
                "family": "abstract",
                "provenance": "RETRIEVAL_BUILDER",
            }
        )

    # Consecutive fragments from one source-language abstract are one field.
    # This is common when a PDF extractor emits a line break as a repeated H2.
    abstract_fields = [field for field in result.fields if field.family == "abstract"]
    merged_abstracts: list[MetadataField] = []
    for field in abstract_fields:
        language = _abstract_language(_value_text(field.value), field.rendered_label)
        if merged_abstracts:
            previous = merged_abstracts[-1]
            previous_language = _abstract_language(_value_text(previous.value), previous.rendered_label)
            same_label = normalize_label(previous.rendered_label) == normalize_label(field.rendered_label)
            if same_label and language == previous_language and language in {"id", "en"}:
                previous.value = f"{_value_text(previous.value)}\n\n{_value_text(field.value)}"
                continue
        merged_abstracts.append(field)
    result.fields = _replace_family_fields(result.fields, "abstract", merged_abstracts)

    if not any(field.family == "title" for field in result.fields):
        result.fields.append(
            MetadataField(
                field_key="title",
                family="title",
                value="[MISSING]",
                source_label=None,
                rendered_label="Title",
                status="MISSING",
                confidence=0.0,
                provenance="MISSING",
                synthetic=True,
                source_order=0,
            )
        )
    if not any(field.family == "abstract" for field in result.fields):
        result.fields.append(
            MetadataField(
                field_key="abstract",
                family="abstract",
                value="[MISSING]",
                source_label=None,
                rendered_label="Abstract",
                status="MISSING",
                confidence=0.0,
                provenance="MISSING",
                synthetic=True,
                source_order=10_000,
            )
        )
    if not any(field.family == "keywords" for field in result.fields):
        result.fields.append(
            MetadataField(
                field_key="keywords",
                family="keywords",
                value="[MISSING]",
                source_label=None,
                rendered_label="Keywords",
                status="MISSING",
                confidence=0.0,
                provenance="MISSING",
                synthetic=True,
                source_order=10_001,
            )
        )

    result.fields.sort(key=lambda field: (field.source_order, field.family))
    return result


def extract_metadata_with_layout(
    markdown: str,
    layout_evidence: list[Any] | None = None,
    *,
    prefer_explicit_retrieval_metadata: bool = False,
) -> MetadataExtraction:
    """Use native geometry only when it is materially better than raw Markdown.

    The semantic builder remains the authority for title and section order. Native
    line geometry is used as a bounded metadata repair for column-interleaved
    front matter, where a Markdown extractor can merge two columns into one
    paragraph and truncate an otherwise complete abstract.
    """
    retrieval = extract_metadata_from_retrieval(markdown)
    if not layout_evidence:
        return retrieval

    try:
        layout = extract_metadata(layout_evidence)
    except Exception:
        return retrieval

    layout_titles = [
        candidate
        for field in layout.fields
        if field.family == "title"
        for candidate in [_usable_layout_field(field, "title")]
        if candidate is not None
    ]
    layout_alternates = [
        candidate
        for field in layout.fields
        if field.family == "title_alternate"
        for candidate in [_usable_layout_field(field, "title_alternate")]
        if candidate is not None
    ]
    base_titles = [field for field in retrieval.fields if field.family == "title"]
    bilingual_base_matches_alternate = bool(
        base_titles
        and layout_titles
        and layout_alternates
        and _metadata_overlap(
            _value_text(base_titles[0].value),
            _value_text(layout_alternates[0].value),
        ) >= 0.85
        and _metadata_overlap(
            _value_text(base_titles[0].value),
            _value_text(layout_titles[0].value),
        ) < 0.70
    )
    if bilingual_base_matches_alternate or _layout_title_is_safe_replacement(base_titles, layout_titles):
        retrieval.fields = _replace_family_fields(
            retrieval.fields,
            "title",
            [layout_titles[0]],
        )

    base_alternates = [
        field for field in retrieval.fields if field.family == "title_alternate"
    ]
    if layout_alternates and (
        not base_alternates
        or any(_title_field_is_suspicious(field) for field in base_alternates)
    ):
        retrieval.fields = _replace_family_fields(
            retrieval.fields,
            "title_alternate",
            [layout_alternates[0]],
        )
    elif base_alternates and all(
        _title_field_is_suspicious(field) for field in base_alternates
    ):
        # An unverified alternate must not survive as source metadata.  The
        # primary title remains independently publishable under the contract.
        retrieval.fields = _replace_family_fields(
            retrieval.fields,
            "title_alternate",
            [],
        )

    base_abstracts = [
        field for field in retrieval.fields
        if field.family == "abstract" and _field_word_count(field) >= 20
    ]
    layout_abstracts = [
        candidate
        for field in layout.fields
        if field.family == "abstract"
        for candidate in [_usable_layout_field(field, "abstract")]
        if candidate is not None
    ]
    base_max = max((_field_word_count(field) for field in base_abstracts), default=0)
    layout_max = max((_field_word_count(field) for field in layout_abstracts), default=0)
    base_text = " ".join(_value_text(field.value) for field in base_abstracts)
    layout_keyword_terms = [
        term
        for field in layout.fields
        if field.family == "keywords"
        for term in (
            field.value if isinstance(field.value, list) else _keyword_terms(_value_text(field.value))
        )
    ]
    column_interleave_signal = sum(
        1
        for term in layout_keyword_terms
        if len(term.split()) >= 2
        and term != term.casefold()
        and term in base_text
    )
    use_layout_abstracts = _layout_abstract_is_safe_replacement(
        base_abstracts,
        layout_abstracts,
    )
    if use_layout_abstracts and not prefer_explicit_retrieval_metadata:
        retrieval.fields = _replace_family_fields(retrieval.fields, "abstract", layout_abstracts)

    base_keywords = [field for field in retrieval.fields if field.family == "keywords" and is_publishable(field)]
    layout_keywords = [
        candidate
        for field in layout.fields
        if field.family == "keywords"
        for candidate in [_usable_layout_field(field, "keywords")]
        if candidate is not None
    ]
    base_keyword_count = sum(len(field.value) if isinstance(field.value, list) else len(_keyword_terms(_value_text(field.value))) for field in base_keywords)
    layout_keyword_count = sum(len(field.value) if isinstance(field.value, list) else len(_keyword_terms(_value_text(field.value))) for field in layout_keywords)
    if (
        not prefer_explicit_retrieval_metadata
        and _layout_keywords_are_safe_replacement(base_keywords, layout_keywords)
    ):
        retrieval.fields = _replace_family_fields(retrieval.fields, "keywords", layout_keywords)

    retrieval.fields.sort(key=lambda field: (field.source_order, field.family))
    return retrieval


def _value_text(value: str | list[str]) -> str:
    if isinstance(value, list):
        return "; ".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "").strip()


def _field_heading(field: MetadataField) -> str:
    if field.family == "title":
        return field.rendered_label or "Title"
    if field.family == "title_alternate":
        return "Title Alternate"
    return field.rendered_label or ("Abstract" if field.family == "abstract" else "Keywords")


def render_filename_header(normalized_filename: str) -> str:
    return f"## Filename\n{normalized_filename}"


def render_metadata_prefix(extraction: MetadataExtraction, normalized_filename: str) -> str:
    fields = sorted(extraction.fields, key=lambda field: (field.source_order, field.family))
    rendered: list[str] = [render_filename_header(normalized_filename)]
    seen_keys: set[tuple[str, str]] = set()
    title_fields = [field for field in fields if field.family == "title"]
    if not title_fields:
        title_fields = [
            MetadataField(
                field_key="title",
                family="title",
                value="[MISSING]",
                source_label=None,
                rendered_label="Title",
                status="MISSING",
                confidence=0.0,
                provenance="MISSING",
                source_order=0,
            )
        ]
    for field in title_fields:
        if field.family == "title_alternate":
            continue
        key = (_field_heading(field), _value_text(field.value))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        rendered.extend([f"## {_field_heading(field)}", _value_text(field.value) or "[MISSING]"])
    alternates = [field for field in fields if field.family == "title_alternate" and is_publishable(field)]
    for field in alternates:
        rendered.extend(["## Title Alternate", _value_text(field.value)])
    abstracts = [field for field in fields if field.family == "abstract"]
    if not abstracts:
        abstracts = [
            MetadataField(
                field_key="abstract",
                family="abstract",
                value="[MISSING]",
                source_label=None,
                rendered_label="Abstract",
                status="MISSING",
                confidence=0.0,
                provenance="MISSING",
                source_order=10_000,
            )
        ]
    for field in abstracts:
        key = (_field_heading(field), _value_text(field.value))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        rendered.extend([f"## {_field_heading(field)}", _value_text(field.value) or "[MISSING]"])
    keywords = [field for field in fields if field.family == "keywords"]
    if not keywords:
        keywords = [
            MetadataField(
                field_key="keywords",
                family="keywords",
                value="[MISSING]",
                source_label=None,
                rendered_label="Keywords",
                status="MISSING",
                confidence=0.0,
                provenance="MISSING",
                source_order=10_001,
            )
        ]
    for field in keywords:
        key = (_field_heading(field), _value_text(field.value))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        value = _value_text(field.value) or "[MISSING]"
        if field.status not in PUBLISHABLE_STATUSES:
            value = "[MISSING]"
        rendered.extend([f"## {_field_heading(field)}", value])
    return "\n\n".join(rendered)


def _heading_is_metadata(label: str) -> bool:
    return _metadata_section_family(label) is not None


def remove_existing_metadata_sections(markdown: str) -> str:
    heading_pattern = re.compile(r"(?m)^##\s+(.+?)\s*$")
    matches = list(heading_pattern.finditer(markdown or ""))
    if not matches:
        return str(markdown or "").strip()
    retained: list[str] = []
    for index, match in enumerate(matches):
        label = match.group(1).strip()
        next_start = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        body = markdown[match.end():next_start].strip()
        if _heading_is_metadata(label):
            continue
        retained.extend([f"## {label}", body] if body else [f"## {label}"])
    return "\n\n".join(part for part in retained if part).strip()


def render_public_views(
    *,
    raw_source_markdown: str,
    retrieval_markdown: str,
    extraction: MetadataExtraction,
    normalized_filename: str,
) -> tuple[str, str]:
    prefix = render_metadata_prefix(extraction, normalized_filename)
    filename_header = render_filename_header(normalized_filename)
    raw_body = str(raw_source_markdown or "").strip()
    retrieval_body = remove_existing_metadata_sections(retrieval_markdown)
    # Raw view retains source extraction after the identity header. The parsed
    # metadata projection belongs to retrieval, preventing duplicate headings.
    raw_public = "\n\n".join(part for part in (filename_header, raw_body) if part).strip()
    retrieval_public = "\n\n".join(part for part in (prefix, retrieval_body) if part).strip()
    return raw_public, retrieval_public


def metadata_fields_to_dict(extraction: MetadataExtraction) -> dict[str, Any]:
    return extraction.to_dict()

# DocumentParser orchestration

logger = logging.getLogger(__name__)

OCR_PAGE_TIMEOUT = 30  # detik maksimum per halaman OCR
OCR_METADATA_PAGE_LIMIT = 2  # OCR gambar hanya pada halaman metadata PDF digital
# Embedded figures are retained as image markers in Raw Markdown.  At most one
# first-page image receives OCR in the digital branch; this prevents figure OCR
# from creating latency spikes while leaving native narrative text untouched.
OCR_METADATA_IMAGE_LIMIT = 1
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".jpx")
IMAGE_PAGE_RE = re.compile(
    r"-(?P<page>\d{4})-\d{2}\.(?:png|jpe?g|webp|jpx)$",
    flags=re.IGNORECASE,
)
FAST_LAYOUT_PAGE_LIMIT = 3  # pymupdf4llm hanya untuk front matter sensitif
PAGE_TOKEN_RECALL_THRESHOLD = 0.995
PARSER_VERSION = "fork3-structured-layout-v1"
SOURCE_ENUMERATOR_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)+[.)]?|\d+[.)]|[A-Z](?:\.[A-Z])?[.)])\s+",
    flags=re.IGNORECASE,
)
ROMAN_ENUMERATOR_RE = re.compile(
    r"^\s*(?P<roman>[IVXLC]+)[.)]\s+",
    flags=re.IGNORECASE,
)
BARE_NUMERIC_SECTION_RE = re.compile(
    r"^\s*(?P<number>\d{1,2})\s+(?P<label>[A-Z][A-Za-z])\b"
)

class DocumentParser:
    def __init__(self):
        self.ocr_engine = RapidOCR()
        self._ocr_lock = threading.Lock()

    def _ocr_single_page_result(self, img_bytes: bytes) -> Any:
        """
        OCR satu halaman dengan timeout protection.
        Menggunakan threading.Thread.join(timeout) agar kompatibel lintas OS.
        """
        result_container = []
        error_container = []

        def _run():
            try:
                with self._ocr_lock:
                    result, _ = self.ocr_engine(img_bytes)
                result_container.append(result)
            except Exception as e:
                error_container.append(e)

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(timeout=OCR_PAGE_TIMEOUT)

        if t.is_alive():
            logger.warning(f"[DocumentParser] OCR timeout setelah {OCR_PAGE_TIMEOUT}s, halaman dilewati.")
            return []

        if error_container:
            raise error_container[0]

        return result_container[0] if result_container else []

    def _ocr_single_page(self, img_bytes: bytes) -> str:
        result = self._ocr_single_page_result(img_bytes)
        if result:
            return "\n".join([item[1] for item in result])
        return ""

    def is_gibberish(self, pdf_path: str, threshold: float = 0.6) -> bool:
        """
        Menghitung rasio karakter alfabetis vs non-alfabetis.
        Mengembalikan True jika rasio valid < threshold (default 60%).
        """
        doc = None
        try:
            doc = fitz.open(pdf_path)
            total_chars = 0
            valid_chars = 0

            # Cek 3 halaman pertama untuk kecepatan
            for i in range(min(3, len(doc))):
                text = doc[i].get_text()
                total_chars += len(text)
                for char in text:
                    if char.isalpha() or char.isspace():
                        valid_chars += 1

            if total_chars == 0:
                return True

            ratio = valid_chars / total_chars
            return ratio < threshold
        except Exception as e:
            logger.error(f"[DocumentParser] Error pada is_gibberish: {e}", exc_info=True)
            return True
        finally:
            if doc is not None:
                doc.close()

    def _full_ocr(self, pdf_path: str, document: fitz.Document | None = None) -> str:
        """Fallback ke OCR penuh jika PDF terdeteksi sebagai scan/gibberish."""
        owns_document = document is None
        document = document or fitz.open(pdf_path)
        try:
            full_text = []
            for page_num in range(len(document)):
                page = document[page_num]
                pix = page.get_pixmap(dpi=150)
                img_bytes = pix.tobytes("png")
                page_text = self._ocr_single_page(img_bytes)
                if page_text:
                    full_text.append(page_text)

            if not full_text:
                raise RuntimeError(f"_full_ocr menghasilkan teks kosong untuk {pdf_path}")

            return "\n\n".join(full_text)
        except Exception as e:
            logger.error(f"[DocumentParser] Error pada _full_ocr: {e}", exc_info=True)
            raise
        finally:
            if owns_document:
                document.close()

    @staticmethod
    def _normalize_temp_image_links(md_text: str) -> str:
        """Remove ephemeral temporary-directory prefixes from raw image markers."""
        return re.sub(
            r"(!\[[^]]*\]\()([^)]*/)([^/()]+\.(?:png|jpe?g|webp|jpx))(\))",
            r"\1\3\4",
            md_text,
            flags=re.IGNORECASE,
        )

    def _inject_image_ocr(
        self,
        md_text: str,
        *,
        img_file: str,
        ocr_text: str,
    ) -> str:
        injection = f"\n\n> **[Teks Gambar Hasil OCR - {img_file}]**:\n{ocr_text}\n"
        md_img_pattern = re.compile(r"!\[.*?\]\([^)]*" + re.escape(img_file) + r"\)")
        if md_img_pattern.search(md_text):
            return md_img_pattern.sub(injection, md_text)
        return md_text + injection

    def _collect_ocr_candidates(self, temp_dir: str) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        image_files = [
            img_file
            for img_file in sorted(os.listdir(temp_dir))
            if img_file.casefold().endswith(IMAGE_SUFFIXES)
        ]
        metadata_images: list[tuple[str, int | None]] = []
        for img_file in image_files:
            page_match = IMAGE_PAGE_RE.search(img_file)
            page_number = int(page_match.group("page")) if page_match else None
            if page_number is None or page_number <= OCR_METADATA_PAGE_LIMIT:
                metadata_images.append((img_file, page_number))
        selected_metadata_images = {
            img_file
            for img_file, _ in metadata_images[:OCR_METADATA_IMAGE_LIMIT]
        }

        for img_file in image_files:
            page_match = IMAGE_PAGE_RE.search(img_file)
            page_number = int(page_match.group("page")) if page_match else None
            if (
                page_number is not None
                and page_number <= OCR_METADATA_PAGE_LIMIT
                and img_file not in selected_metadata_images
            ):
                candidates.append(
                    {
                        "img_file": img_file,
                        "img_path": os.path.join(temp_dir, img_file),
                        "ocr_text": "",
                        "normalized_text": "",
                        "keep": False,
                        "assessment": {
                            "keep": False,
                            "score": 0.0,
                            "reasons": ["ocr_skipped_metadata_image_limit"],
                            "normalized_text": "",
                        },
                        "page_number": page_number,
                    }
                )
                continue
            if page_number is not None and page_number > OCR_METADATA_PAGE_LIMIT:
                candidates.append(
                    {
                        "img_file": img_file,
                        "img_path": os.path.join(temp_dir, img_file),
                        "ocr_text": "",
                        "normalized_text": "",
                        "keep": False,
                        "assessment": {
                            "keep": False,
                            "score": 0.0,
                            "reasons": ["ocr_skipped_non_metadata_page"],
                            "normalized_text": "",
                        },
                        "page_number": page_number,
                    }
                )
                continue
            if page_number is None and img_file not in selected_metadata_images:
                candidates.append(
                    {
                        "img_file": img_file,
                        "img_path": os.path.join(temp_dir, img_file),
                        "ocr_text": "",
                        "normalized_text": "",
                        "keep": False,
                        "assessment": {
                            "keep": False,
                            "score": 0.0,
                            "reasons": ["ocr_skipped_unknown_page_limit"],
                            "normalized_text": "",
                        },
                        "page_number": None,
                    }
                )
                continue

            img_path = os.path.join(temp_dir, img_file)
            try:
                with open(img_path, "rb") as image_file:
                    image_bytes = image_file.read()
                result = self._ocr_single_page_result(image_bytes)
                ocr_text = ""
                if result:
                    ocr_text = "\n".join([item[1] for item in result])

                normalized_text = normalize_ocr_text(ocr_text)
                assessment = score_ocr_text(normalized_text)
                candidates.append(
                    {
                        "img_file": img_file,
                        "img_path": img_path,
                        "ocr_text": ocr_text,
                        "normalized_text": normalized_text,
                        "keep": assessment.keep,
                        "assessment": assessment.to_dict(),
                        "page_number": page_number,
                    }
                )
            except Exception as ocr_err:
                logger.warning(f"[DocumentParser] OCR failed for {img_file}: {ocr_err}")
                candidates.append(
                    {
                        "img_file": img_file,
                        "img_path": img_path,
                        "ocr_text": "",
                        "normalized_text": "",
                        "keep": False,
                        "assessment": {
                            "keep": False,
                            "score": 0.0,
                            "reasons": ["ocr_exception"],
                            "normalized_text": "",
                        },
                        "error": str(ocr_err),
                        "page_number": page_number,
                    }
                )
        return candidates

    @staticmethod
    def _page_token_recall(raw_text: str, pages: list[dict[str, Any]] | None) -> float:
        """Measure whether page evidence retains the raw text token stream."""
        if not pages:
            return 0.0
        token_pattern = re.compile(r"[\wÀ-ÖØ-öø-ÿ]+(?:['’-][\wÀ-ÖØ-öø-ÿ]+)*", re.UNICODE)
        raw_tokens = token_pattern.findall(str(raw_text or "").casefold())
        page_text = "\n\n".join(
            str(page.get("markdown", page.get("text", "")) or "")
            for page in pages
            if isinstance(page, dict)
        )
        page_tokens = token_pattern.findall(page_text.casefold())
        if not raw_tokens:
            return 0.0
        available = Counter(page_tokens)
        covered = sum(min(count, available[token]) for token, count in Counter(raw_tokens).items())
        return covered / len(raw_tokens)

    @staticmethod
    def _native_source_depth(text: str) -> int:
        value = str(text or "").strip()
        numeric = re.match(r"^(\d+(?:\.\d+)*)(?:[.)]|\s+)", value)
        if numeric:
            return len(numeric.group(1).split("."))
        if re.match(r"^[A-Z](?:\.[A-Z])?[.)]\s+", value, flags=re.IGNORECASE):
            return 1
        if re.match(r"^[IVXLC]+[.)]\s+", value, flags=re.IGNORECASE):
            return 1
        return 1

    @staticmethod
    def _roman_value(value: str) -> int:
        values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
        total = 0
        previous = 0
        for char in reversed(str(value or "").upper()):
            current = values.get(char, 0)
            if current < previous:
                total -= current
            else:
                total += current
                previous = current
        return total

    @classmethod
    def _has_source_enumerator(cls, text: str) -> bool:
        if SOURCE_ENUMERATOR_RE.match(text):
            remainder = SOURCE_ENUMERATOR_RE.sub("", text, count=1).strip()
            return any(character.isalpha() for character in remainder)

        roman = ROMAN_ENUMERATOR_RE.match(text)
        if roman:
            remainder = ROMAN_ENUMERATOR_RE.sub("", text, count=1).strip()
            return (
                cls._roman_value(roman.group("roman")) <= 20
                and any(character.isalpha() for character in remainder)
            )

        bare = BARE_NUMERIC_SECTION_RE.match(text)
        if not bare or int(bare.group("number")) > 20:
            return False

        lowered = text.casefold()
        return not any(
            marker in lowered
            for marker in (
                "universitas",
                "university",
                "politeknik",
                "fakultas",
                "faculty",
                "department",
                "departemen",
            )
        )

    @classmethod
    def _looks_like_native_heading(
        cls,
        block: LayoutBlock,
        previous: LayoutBlock | None,
        following: LayoutBlock | None,
    ) -> tuple[bool, int]:
        text = re.sub(r"\s+", " ", str(block.text or "")).strip()
        if not text:
            return False, 1

        normalized = normalize_semantic_heading(text)
        direct_family = DIRECT_FAMILY_ALIASES.get(normalized)

        word_count = len(text.split())
        if word_count == 0 or word_count > 18:
            return False, 1
        if text.endswith((".", "?", "!", ";", ",")):
            return False, 1

        has_enumerator = cls._has_source_enumerator(text)
        previous_gap = 0.0
        following_gap = 0.0
        if previous is not None and previous.page_index == block.page_index:
            previous_gap = block.bbox[1] - previous.bbox[3]
        if following is not None and following.page_index == block.page_index:
            following_gap = following.bbox[1] - block.bbox[3]

        isolated = previous_gap >= 3.0 or following_gap >= 3.0
        bold_tiebreaker = bool(block.font_flags & 16)
        if direct_family:
            # In multi-column tables, bold cells commonly contain the lone
            # lowercase word ``references``.  Treating that cell as a terminal
            # heading drops all following narrative.  Genuine section markers
            # are normally title-cased/uppercase or aligned to the body left
            # margin; preserve those forms and demote only this weak marker.
            if (
                direct_family in {"references", "appendix"}
                and text == text.casefold()
                and len(text.split()) <= 2
                and block.bbox[0] > 140.0
            ):
                return False, 1
            # Metadata labels can be adjacent to the two-column abstract body.
            # Body section aliases, however, must not be accepted when the line
            # overlaps a table cell or another column fragment.
            if direct_family.startswith("metadata_"):
                return True, DocumentParser._native_source_depth(text)
            if previous_gap < -1.5 or following_gap < -1.5:
                previous_text = (
                    re.sub(r"\s+", " ", str(previous.text or "")).strip()
                    if previous is not None
                    else ""
                )
                section_prefix = bool(
                    re.fullmatch(
                        r"(?:[IVXLC]+|\d+(?:\.\d+)*)[.)]?",
                        previous_text,
                        flags=re.IGNORECASE,
                    )
                )
                bullet_prefix = bool(
                    previous_text
                    and not any(character.isalnum() for character in previous_text)
                )
                uppercase_heading = text.isupper() and bold_tiebreaker
                if text.isupper() and section_prefix:
                    return True, DocumentParser._native_source_depth(text)
                if uppercase_heading and previous_gap >= 8.0:
                    return True, DocumentParser._native_source_depth(text)
                if (
                    direct_family == "conclusion"
                    and text.isupper()
                    and following_gap >= 3.0
                    and (bullet_prefix or section_prefix)
                ):
                    return True, DocumentParser._native_source_depth(text)
                return False, 1
            return True, DocumentParser._native_source_depth(text)
        is_heading = has_enumerator and isolated and (
            bold_tiebreaker or word_count <= 12
        )
        return is_heading, DocumentParser._native_source_depth(text) if is_heading else 1

    @staticmethod
    def _same_native_paragraph(
        previous: LayoutBlock | None,
        current: LayoutBlock,
    ) -> bool:
        if previous is None:
            return False
        if previous.page_index != current.page_index:
            return False
        if previous.column_id != current.column_id:
            return False
        vertical_gap = current.bbox[1] - previous.bbox[3]
        return -1.5 <= vertical_gap <= max(6.0, previous.font_size * 0.75)

    @staticmethod
    def _join_native_lines(lines: list[str]) -> str:
        result = ""
        for line in lines:
            value = re.sub(r"\s+", " ", str(line or "")).strip()
            if not value:
                continue
            if not result:
                result = value
            elif result.endswith("-") and value[:1].islower():
                result = result[:-1] + value
            else:
                result = f"{result} {value}"
        return result.strip()

    @classmethod
    def _render_layout_markdown(
        cls,
        layout_evidence: list[PageEvidence],
        *,
        start_page: int = 0,
    ) -> str:
        """Render native PDF lines while retaining structural heading boundaries."""
        output: list[str] = []

        for page in layout_evidence[start_page:]:
            blocks = sorted(
                [
                    block
                    for block in page.blocks
                    if block.source == "NATIVE"
                    and block.region_id != "page_edge"
                    and str(block.text or "").strip()
                ],
                key=lambda block: block.reading_order,
            )
            body_lines: list[str] = []
            previous_body: LayoutBlock | None = None

            def flush_body() -> None:
                nonlocal body_lines
                paragraph = cls._join_native_lines(body_lines)
                if paragraph:
                    output.append(paragraph)
                body_lines = []

            for index, block in enumerate(blocks):
                previous = blocks[index - 1] if index else None
                following = blocks[index + 1] if index + 1 < len(blocks) else None
                is_heading, source_depth = cls._looks_like_native_heading(
                    block,
                    previous,
                    following,
                )

                if is_heading:
                    flush_body()
                    marker = "##" if source_depth <= 1 else "###"
                    output.append(f"{marker} {block.text.strip()}")
                    previous_body = None
                    continue

                if not cls._same_native_paragraph(previous_body, block):
                    flush_body()
                body_lines.append(block.text)
                previous_body = block

            flush_body()

        return "\n\n".join(
            part.strip() for part in output if part and part.strip()
        ).strip()

    @classmethod
    def _native_tail_markdown(
        cls,
        document: fitz.Document,
        *,
        start_page: int,
        temp_dir: str,
        source_filename: str,
        layout_evidence: list[PageEvidence],
    ) -> str:
        """Render digital body pages without page OCR or column flattening."""
        rendered = cls._render_layout_markdown(
            layout_evidence,
            start_page=start_page,
        )
        source_stem = os.path.basename(source_filename)
        image_markers: list[str] = []

        for page_index in range(start_page, len(document)):
            page = document[page_index]
            seen_xrefs: set[int] = set()
            for image_index, image_info in enumerate(page.get_images(full=True)):
                xref = int(image_info[0])
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                rects = page.get_image_rects(xref)
                if not rects:
                    continue
                try:
                    extracted = document.extract_image(xref) or {}
                    image_bytes = extracted.get("image")
                    extension = re.sub(
                        r"[^a-z0-9]", "", str(extracted.get("ext", "png")).casefold()
                    ) or "png"
                    filename = f"{source_stem}-{page_index + 1:04d}-{image_index:02d}.{extension}"
                    image_path = os.path.join(temp_dir, filename)
                    if not image_bytes:
                        pixmap = page.get_pixmap(clip=rects[0], dpi=150, alpha=False)
                        if pixmap.width <= 0 or pixmap.height <= 0:
                            continue
                        pixmap.save(image_path)
                    else:
                        with open(image_path, "wb") as image_file:
                            image_file.write(image_bytes)
                    image_markers.append(f"![Image]({filename})")
                except Exception as image_error:
                    logger.debug(
                        "[DocumentParser] Native image retention skipped %s: %s",
                        filename,
                        image_error,
                    )

        if image_markers:
            rendered = "\n\n".join(
                part for part in (rendered, *image_markers) if part
            )
        return rendered.strip()

    def _build_bundle_from_base(
        self,
        base_md_text: str,
        *,
        source_mode: str,
        pages: list[dict[str, Any]] | None = None,
        candidates: list[dict[str, Any]] | None = None,
        layout_evidence: list[Any] | None = None,
        original_filename: str = "",
        input_sha256: str = "",
    ) -> ParsedPdfBundle:
        candidates = candidates or []
        raw_markdown = self._normalize_temp_image_links(base_md_text)
        ocr_kept: list[dict[str, Any]] = []
        ocr_rejected: list[dict[str, Any]] = []

        for candidate in candidates:
            img_file = candidate.get("img_file", "")
            ocr_text = str(candidate.get("ocr_text", "") or "").strip()
            keep = bool(candidate.get("keep"))

            if not ocr_text:
                ocr_rejected.append(candidate)
                continue

            raw_markdown = self._inject_image_ocr(raw_markdown, img_file=img_file, ocr_text=ocr_text)
            if keep:
                ocr_kept.append(candidate)
            else:
                ocr_rejected.append(candidate)

        # raw_source_markdown keeps source extraction and image OCR sidecars intact.
        raw_source_markdown = raw_markdown.strip()
        structured_source = ""
        if layout_evidence and all(
            hasattr(page, "blocks") for page in layout_evidence
        ):
            # ``base_md_text`` already contains the fast p4llm front matter and
            # the native-layout tail. Keep both views: p4llm is materially more
            # reliable for title/abstract/keywords, while native layout avoids
            # a second full-document conversion and preserves body order.
            if len(layout_evidence) > FAST_LAYOUT_PAGE_LIMIT:
                structured_source = self._render_layout_markdown(
                    layout_evidence,
                    start_page=FAST_LAYOUT_PAGE_LIMIT,
                )
        retrieval_source = raw_source_markdown
        page_token_recall = self._page_token_recall(retrieval_source, pages)
        # The raw branch may contain image-OCR sidecars that are intentionally
        # absent from native page evidence.  That must not disqualify geometry
        # evidence for the Retrieval view: using the flattened raw tail here
        # re-introduces two-column interleaving and can make a table cell such as
        # ``references`` terminate the whole article.  Raw remains unchanged;
        # Retrieval uses the already-built page-aware evidence whenever it is
        # available, with the p4llm front matter retained as page 0.
        layout_safe = bool(layout_evidence and pages and len(pages) > 1)
        retrieval_pages = pages if layout_safe else None
        if layout_safe:
            retrieval_source = "\n\n".join(
                str(page.get("markdown", "") or "")
                for page in pages
                if isinstance(page, dict) and str(page.get("markdown", "") or "").strip()
            ).strip()
        retrieval_base = build_retrieval_markdown(
            retrieval_source,
            pages=retrieval_pages,
            strict_headings=layout_safe,
        )
        # Layout metadata extraction is bounded to the front matter and is
        # already paid for by build_layout_evidence.  Run it deterministically
        # so a non-empty but contaminated Markdown field cannot suppress a
        # higher-fidelity native candidate.
        # Article-Info tables are explicit source spans.  A native layout pass
        # can interleave their right-column abstract with the first body page;
        # build the metadata candidate from the faithful raw table and prevent
        # the contaminated layout candidate from replacing it.  This branch is
        # deterministic and bounded to documents that actually contain the
        # source table, so normal documents keep the existing latency path.
        explicit_article_info_table = bool(re.search(
            r"(?im)^\s*\|\s*(?:Article\s+Info|Informasi\s+Artikel)\s*\|\s*Abstract\s*\|",
            raw_source_markdown,
        ))
        metadata_source = (
            build_retrieval_markdown(raw_source_markdown)
            if explicit_article_info_table
            else retrieval_base
        )
        base_extraction = extract_metadata_with_layout(
            metadata_source,
            layout_evidence[:FAST_LAYOUT_PAGE_LIMIT] if layout_evidence else None,
            prefer_explicit_retrieval_metadata=explicit_article_info_table,
        )
        abstract_fields = [
            field
            for field in base_extraction.fields
            if field.family == "abstract"
            and field.status in {"EXPLICIT", "RECOVERED"}
            and str(field.value).strip().casefold() != "[missing]"
        ]
        keyword_fields = [
            field
            for field in base_extraction.fields
            if field.family == "keywords"
            and field.status in {"EXPLICIT", "RECOVERED"}
            and str(field.value).strip().casefold() != "[missing]"
        ]
        abstract_word_count = max(
            (
                len(
                    (
                        field.value
                        if isinstance(field.value, str)
                        else " ".join(str(item) for item in field.value)
                    ).split()
                )
                for field in abstract_fields
            ),
            default=0,
        )
        metadata_needs_layout_repair = (
            not abstract_fields
            or abstract_word_count < 20
            or not keyword_fields
        )
        # Keep the variable as an audit-friendly decision point.  The bounded
        # layout pass above is now always performed; this avoids a false
        # ``non-empty means correct`` shortcut without adding another PDF pass.
        extraction = base_extraction
        source_filename = original_filename or "document.pdf"
        normalized = normalize_filename(source_filename)
        raw_public, retrieval_public = render_public_views(
            raw_source_markdown=raw_source_markdown,
            retrieval_markdown=retrieval_base,
            extraction=extraction,
            normalized_filename=normalized,
        )
        existing_title = next(
            (
                _value_text(field.value)
                for field in extraction.fields
                if field.family == "title"
            ),
            "",
        )
        title_resolution = _resolve_retrieval_title(
            raw_public,
            [page.to_dict() for page in (layout_evidence or [])],
            existing_title,
        )
        retrieval_public = _rewrite_retrieval_title(
            retrieval_public,
            title_resolution.title,
        )
        run_id = f"fork3-{input_sha256[:16]}" if input_sha256 else ""
        return ParsedPdfBundle(
            raw_markdown_full=raw_public,
            retrieval_markdown=retrieval_public,
            ocr_kept=ocr_kept,
            ocr_rejected=ocr_rejected,
            source_mode=source_mode,
            original_filename=source_filename,
            normalized_filename=normalized,
            raw_source_markdown=raw_source_markdown,
            metadata_fields=extraction.to_dict(),
            layout_evidence=[page.to_dict() for page in (layout_evidence or [])],
            parser_version=PARSER_VERSION,
            input_sha256=input_sha256,
            run_id=run_id,
        )

    def _build_full_ocr_bundle(
        self,
        pdf_path: str,
        document: fitz.Document | None = None,
    ) -> ParsedPdfBundle:
        owns_document = document is None
        document = document or fitz.open(pdf_path)
        try:
            page_evidence = build_layout_evidence(
                document,
                [],
                ocr_callback=self._ocr_single_page_result,
                ocr_page_indices=set(range(len(document))),
            )
            full_text = "\n\n".join(
                block.text
                for page in page_evidence
                for block in sorted(page.blocks, key=lambda item: item.reading_order)
                if block.text.strip()
            ).strip()
            if not full_text:
                raise RuntimeError(f"_full_ocr menghasilkan teks kosong untuk {pdf_path}")
            source_filename = os.path.basename(pdf_path)
            normalized = normalize_filename(source_filename)
            retrieval_base = build_retrieval_markdown(full_text)
            extraction = extract_metadata_with_layout(retrieval_base, page_evidence)
            raw_public, retrieval_public = render_public_views(
                raw_source_markdown=full_text,
                retrieval_markdown=retrieval_base,
                extraction=extraction,
                normalized_filename=normalized,
            )
            existing_title = next(
                (
                    _value_text(field.value)
                    for field in extraction.fields
                    if field.family == "title"
                ),
                "",
            )
            title_resolution = _resolve_retrieval_title(
                raw_public,
                [page.to_dict() for page in page_evidence],
                existing_title,
            )
            retrieval_public = _rewrite_retrieval_title(
                retrieval_public,
                title_resolution.title,
            )
            with open(pdf_path, "rb") as pdf_file:
                input_sha256 = hashlib.sha256(pdf_file.read()).hexdigest()
            run_id = f"fork3-{input_sha256[:16]}"
            return ParsedPdfBundle(
                raw_markdown_full=raw_public,
                retrieval_markdown=retrieval_public,
                raw_source_markdown=full_text,
                metadata_fields=extraction.to_dict(),
                layout_evidence=[page.to_dict() for page in page_evidence],
                original_filename=source_filename,
                normalized_filename=normalized,
                input_sha256=input_sha256,
                run_id=run_id,
                parser_version=PARSER_VERSION,
                ocr_kept=[
                    {
                        "page_index": page.page_index,
                        "quality_mode": page.quality_mode,
                        "ocr_char_count": page.ocr_char_count,
                        "ocr_elapsed_seconds": page.ocr_elapsed_seconds,
                    }
                    for page in page_evidence
                    if page.ocr_char_count
                ],
                ocr_rejected=[],
                source_mode="scan",
            )
        finally:
            if owns_document:
                document.close()

    @staticmethod
    def _page_chunks_to_markdown(result: Any) -> tuple[str, list[dict[str, Any]]]:
        """Normalize pymupdf4llm page chunks; fall back when API shape changes."""
        if not isinstance(result, list):
            return "", []
        pages: list[dict[str, Any]] = []
        for page_index, chunk in enumerate(result):
            if not isinstance(chunk, dict):
                continue
            text = str(chunk.get("text", "") or "").strip()
            if text:
                pages.append(
                    {
                        "page_index": page_index,
                        "markdown": text,
                        "chunk": dict(chunk),
                        "metadata": dict(chunk.get("metadata", {}) or {}) if isinstance(chunk.get("metadata", {}), dict) else {},
                        "toc_items": list(chunk.get("toc_items", []) or []),
                        "tables": list(chunk.get("tables", []) or []),
                        "images": list(chunk.get("images", []) or []),
                        "graphics": list(chunk.get("graphics", []) or []),
                        "page_boxes": (
                            chunk.get("metadata", {}).get("page_boxes", {})
                            if isinstance(chunk.get("metadata", {}), dict)
                            else {}
                        ),
                    }
                )
        return "\n\n".join(page["markdown"] for page in pages).strip(), pages

    @classmethod
    def _layout_pages_to_markdown(
        cls,
        layout_evidence: list[PageEvidence],
        *,
        start_page: int = 0,
    ) -> list[dict[str, Any]]:
        """Keep native body pages as retrieval-only structural evidence."""
        pages: list[dict[str, Any]] = []
        for page in layout_evidence[start_page:]:
            markdown = cls._render_layout_markdown([page])
            if not markdown:
                continue
            pages.append(
                {
                    "page_index": page.page_index,
                    "markdown": markdown,
                    "page_boxes": {
                        "page_width": page.page_width,
                        "page_height": page.page_height,
                    },
                }
            )
        return pages

    def _extract_retention_markdown(
        self,
        pymupdf4llm: Any,
        pdf_path: str,
        temp_dir: str,
        document: fitz.Document | None = None,
        layout_evidence: list[Any] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Extract raw retention Markdown, retaining page edges for later filtering."""
        kwargs = {
            "write_images": True,
            "image_path": temp_dir,
            "image_format": "png",
            "header": True,
            "footer": True,
            "margins": 0,
            "use_ocr": False,
        }
        source = document if document is not None else pdf_path
        document_page_count = len(document) if document is not None else 0
        metadata_pages = list(range(min(FAST_LAYOUT_PAGE_LIMIT, document_page_count)))
        head_kwargs = dict(kwargs)
        head_kwargs["pages"] = metadata_pages
        head_markdown = str(
            pymupdf4llm.to_markdown(source, page_chunks=False, **head_kwargs) or ""
        ).strip()
        # Keep the exact front-matter Markdown as one structural page. Page
        # chunks from p4llm can interleave columns and damage metadata spans;
        # the raw head remains authoritative for title/abstract/keywords.
        head_pages = (
            [{"page_index": 0, "markdown": head_markdown}]
            if head_markdown
            else []
        )
        if not head_markdown or document is None or document_page_count <= FAST_LAYOUT_PAGE_LIMIT:
            return head_markdown, head_pages
        tail_markdown = self._native_tail_markdown(
            document,
            start_page=FAST_LAYOUT_PAGE_LIMIT,
            temp_dir=temp_dir,
            source_filename=os.path.basename(pdf_path),
            layout_evidence=layout_evidence or [],
        )
        tail_pages = self._layout_pages_to_markdown(
            layout_evidence or [],
            start_page=FAST_LAYOUT_PAGE_LIMIT,
        )
        return "\n\n".join(
            part for part in (head_markdown, tail_markdown) if part
        ).strip(), [*head_pages, *tail_pages]

    def _extract_with_pymupdf4llm_bundle(
        self,
        pdf_path: str,
        document: fitz.Document | None = None,
    ) -> ParsedPdfBundle:
        """
        Ekstraksi teks digital ke Markdown menggunakan pymupdf4llm.
        Menggunakan tempfile untuk menyimpan gambar, melakukan OCR pada gambar,
        dan menginjeksikan teks hasil OCR kembali ke dalam Markdown.

        FIX: Menambahkan `use_ocr=False` untuk menghindari TypeError: 'NoneType' object is not iterable
        dari engine OCR bawaan pymupdf4llm.
        """
        import pymupdf4llm

        owns_document = document is None
        document = document or fitz.open(pdf_path)
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                layout_evidence = build_layout_evidence(document, [])
                md_text, pages = self._extract_retention_markdown(
                    pymupdf4llm,
                    pdf_path,
                    temp_dir,
                    document=document,
                    layout_evidence=layout_evidence,
                )
                if not md_text:
                    # A digital document must not be sent through page OCR merely
                    # because the p4llm front-matter extraction returned empty.
                    # Native layout is already available and remains the source
                    # of truth for the digital text branch.
                    md_text = self._render_layout_markdown(layout_evidence)
                    if not md_text:
                        raise RuntimeError(
                            "Digital PDF produced no native text or retention Markdown"
                        )

                candidates = self._collect_ocr_candidates(temp_dir)
                # A digital PDF must use its native text layer for page content.
                # OCR is reserved for embedded article images below; page OCR is
                # only entered through _build_full_ocr_bundle for scan documents.
                with open(pdf_path, "rb") as pdf_file:
                    input_sha256 = hashlib.sha256(pdf_file.read()).hexdigest()
                bundle = self._build_bundle_from_base(
                    md_text,
                    source_mode="digital",
                    pages=pages,
                    candidates=candidates,
                    layout_evidence=layout_evidence,
                    original_filename=os.path.basename(pdf_path),
                    input_sha256=input_sha256,
                )
                return bundle
            except Exception as e:
                logger.error(
                    f"[DocumentParser] Error pada _extract_with_pymupdf4llm: {type(e).__name__}: {e}",
                    exc_info=True,
                )
                native_markdown = self._render_layout_markdown(layout_evidence)
                if native_markdown:
                    with open(pdf_path, "rb") as pdf_file:
                        input_sha256 = hashlib.sha256(pdf_file.read()).hexdigest()
                    return self._build_bundle_from_base(
                        native_markdown,
                        source_mode="digital",
                        pages=self._layout_pages_to_markdown(layout_evidence),
                        candidates=[],
                        layout_evidence=layout_evidence,
                        original_filename=os.path.basename(pdf_path),
                        input_sha256=input_sha256,
                    )
                raise
            finally:
                if owns_document:
                    document.close()

    def _extract_with_pymupdf4llm(self, pdf_path: str) -> str:
        return self._extract_with_pymupdf4llm_bundle(pdf_path).raw_markdown_full

    def _is_gibberish_document(self, document: fitz.Document, threshold: float = 0.6) -> bool:
        total_chars = 0
        valid_chars = 0
        for index in range(min(3, len(document))):
            text = document[index].get_text()
            total_chars += len(text)
            valid_chars += sum(1 for char in text if char.isalpha() or char.isspace())
        if total_chars == 0:
            return True
        return valid_chars / total_chars < threshold

    def parse_pdf_bundle(self, pdf_path: str) -> ParsedPdfBundle:
        """Return both retention and retrieval views for the same PDF."""
        document = fitz.open(pdf_path)
        try:
            if self._is_gibberish_document(document):
                logger.info(f"[DocumentParser] PDF terdeteksi sebagai scan/gibberish. Memulai Full OCR...")
                return self._build_full_ocr_bundle(pdf_path, document=document)

            logger.info(f"[DocumentParser] PDF terdeteksi sebagai digital. Memulai ekstraksi Markdown (pymupdf4llm)...")
            return self._extract_with_pymupdf4llm_bundle(pdf_path, document=document)
        finally:
            document.close()

    def parse_pdf(self, pdf_path: str) -> str:
        """
        Fungsi utama Smart Dual-Pass.
        """
        return self.parse_pdf_bundle(pdf_path).raw_markdown_full
