from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import tiktoken
from openpyxl import load_workbook
from pydantic import BaseModel, ConfigDict

SCRIPT_PATH = Path(__file__).resolve()
BACKEND_SRE_ROOT = SCRIPT_PATH.parents[2]
FORK_ROOT = BACKEND_SRE_ROOT / "Evaluation-Testing-IEEE-FORK-5"
SUPPLEMENTARY_ROOT = BACKEND_SRE_ROOT / "Evaluation-Supplementary"
# Keep the repository's canonical ``app`` package first.  The FORK directory
# also contains an older copy of ``app``; putting it first silently shadows
# the root parser/AI implementation and makes diagnostics appear to be
# missing even when they are enabled in the canonical package.
if str(BACKEND_SRE_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRE_ROOT))
if str(FORK_ROOT) not in sys.path:
    sys.path.append(str(FORK_ROOT))

from app.services.parser.document_parser import DocumentParser, ParsedPdfBundle
from app.services.parser.canonical_chunk_registry import (
    canonicalize_chunking_markdown,
    load_or_build_canonical_registry,
    resolve_canonical_document_id,
)
from app.services.parser import mysre_context_bundle
from app.services.ai.structured_output import generate_structured_response
from app.services.ai.ai_gateway import create_synthetic_ai_gateway
from app.services.ingestion import GatewayLLMClientAdapter

try:
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    from deepeval_adapter import GatewayDeepEvalJudgeModel
except Exception:  # pragma: no cover - optional critic dependency
    GEval = None  # type: ignore[assignment]
    LLMTestCase = None  # type: ignore[assignment]
    SingleTurnParams = None  # type: ignore[assignment]
    GatewayDeepEvalJudgeModel = None  # type: ignore[assignment]

LOGGER = logging.getLogger("synthetic_node_references")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

NODE_DATASET_DIR = SUPPLEMENTARY_ROOT / "SYNTHETIC-DATASET" / "NODE"
V2_ROOT = NODE_DATASET_DIR
ANCHORS_DIR = NODE_DATASET_DIR / "ANCHORS"
CONTEXT_BUNDLES_DIR = V2_ROOT / "CONTEXT-BUNDLES"
OUTPUT_DIR = V2_ROOT / "OUTPUT"
ANCHOR_INDEX_PATH = ANCHORS_DIR / "annotation_query_index.json"
MANIFEST_PATH = CONTEXT_BUNDLES_DIR / "manifest.jsonl"
DOCUMENT_CACHE_FILENAME = "synthetic_node_references_cache.jsonl"

DEFAULT_ANNOTATION_PATH = ANCHORS_DIR / "pdf-sample-dataset-annotation.xlsx"
DEFAULT_INPUT_DIR = SUPPLEMENTARY_ROOT / "SAMPLE-PDF"

ANCHOR_INDEX_VERSION = "annotation_query_index.v1"
CONTEXT_BUILD_CONTRACT_VERSION = "synthetic-node-references-v2.context.2026-10-18.canonical-registry"
EVAL_CRITIC_THRESHOLD = 0.68
MAX_INPUT_CONTEXT_TOKENS = 5000
CHUNK_REGISTRY_DIR = NODE_DATASET_DIR / "CHUNK-REGISTRY"

# Pillar order is fixed across the bundle.
PILLARS: tuple[str, ...] = ("background", "methodology", "gap", "objective", "futurework")

_ENCODER = tiktoken.get_encoding("cl100k_base")


# ---------------------------------------------------------------------------
# Pydantic payload (public node schema, mirrors V1)
# ---------------------------------------------------------------------------


class NodePillarSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    background: str
    methodology: str
    gap: str
    objective: str
    futurework: str


class NodeEvidenceSnippetSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    background: list[str]
    methodology: list[str]
    gap: list[str]
    objective: list[str]
    futurework: list[str]


class SyntheticNodeReferencePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    abstract: str
    keywords: list[str]
    pillars: NodePillarSet
    evidence_snippets: NodeEvidenceSnippetSet


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SyntheticNodeInput:
    doc_id: str
    source_file: str
    pdf_path: Path
    parsed_bundle: Optional[ParsedPdfBundle] = None


@dataclass
class AnchorRecord:
    anchor_id: str
    ordinal: int
    page_marker: str
    marker_kind: str
    quote: str
    segments: list[str] = field(default_factory=list)


@dataclass
class AnchorMatch:
    anchor: AnchorRecord
    pillar: str
    parent_chunk_id: Optional[str] = None
    match_mode: str = "miss"
    char_span: Optional[tuple[int, int]] = None
    score: float = 0.0
    match_quality: str = "unresolved"
    coverage_ratio: float = 0.0
    miss_reason: str = ""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _append_jsonl(path: Path, row: dict[str, Any], lock: Any = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False)
    if lock is not None:
        with lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
    else:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def document_cache_path(output_dir: Path = OUTPUT_DIR) -> Path:
    """Return the append-only generation cache for one output directory."""
    return output_dir / DOCUMENT_CACHE_FILENAME


def load_document_cache(
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, dict[str, Any]]:
    """Load the latest cache entry for each document.

    The cache is append-only. Malformed historical lines are ignored so one
    damaged record does not prevent resuming all other documents.
    """
    path = document_cache_path(output_dir)
    latest: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return latest

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                LOGGER.warning("Ignoring malformed cache line %s:%d", path, line_number)
                continue
            if not isinstance(row, dict) or not row.get("doc_id"):
                LOGGER.warning("Ignoring invalid cache row %s:%d", path, line_number)
                continue
            latest[str(row["doc_id"])] = row
    return latest


def append_document_cache_entry(
    output_dir: Path,
    entry: dict[str, Any],
    lock: Any = None,
) -> None:
    """Append one generation attempt to the document cache."""
    _append_jsonl(document_cache_path(output_dir), entry, lock=lock)


def _output_file_is_valid(path: Path, *, doc_id: str, source_file: str) -> bool:
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("doc_id") != doc_id or record.get("source_file") != source_file:
            return False
        SyntheticNodeReferencePayload.model_validate(record["node"])
    except Exception:
        return False
    return True


def is_document_cache_hit(
    pdf_path: Path,
    doc_id: str,
    output_path: Path,
    output_dir: Path,
    entry: Optional[dict[str, Any]],
) -> bool:
    """Return whether a prior successful generation can be safely reused."""
    if not entry or entry.get("status") != "success":
        return False
    if entry.get("doc_id") != doc_id or entry.get("source_file") != pdf_path.name:
        return False
    if entry.get("output_path") != output_path.name:
        return False
    try:
        output_path.relative_to(output_dir)
    except ValueError:
        return False
    return _output_file_is_valid(
        output_path,
        doc_id=doc_id,
        source_file=pdf_path.name,
    )


def load_latest_context_manifest(
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, dict[str, Any]]:
    """Load the latest context-build record for each document.

    The manifest is append-only so a failed or interrupted run does not erase
    the previous audit trail. The last valid row for a document is the active
    cache record.
    """
    latest: dict[str, dict[str, Any]] = {}
    if not manifest_path.exists():
        return latest
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                LOGGER.warning(
                    "Ignoring malformed context manifest line %s:%d",
                    manifest_path,
                    line_number,
                )
                continue
            if isinstance(row, dict) and row.get("doc_id"):
                latest[str(row["doc_id"])] = row
    return latest


def is_context_bundle_cache_hit(
    *,
    pdf_path: Path,
    anchor_index_path: Path,
    bundle_path: Path,
    manifest_row: Optional[dict[str, Any]],
) -> bool:
    """Return whether a context bundle is valid for the current inputs.

    Existence alone is deliberately insufficient: a changed PDF, changed
    anchor index, changed build contract, or edited bundle must trigger a
    rebuild. This keeps context retrieval deterministic while retaining the
    append-only manifest history.
    """
    if not manifest_row or manifest_row.get("status") != "built":
        return False
    if manifest_row.get("context_contract_version") != CONTEXT_BUILD_CONTRACT_VERSION:
        return False
    if not bundle_path.exists():
        return False
    try:
        if manifest_row.get("source_sha256") != _file_sha256(pdf_path):
            return False
        if manifest_row.get("anchor_index_sha256") != _file_sha256(anchor_index_path):
            return False
        if manifest_row.get("bundle_sha256") != _file_sha256(bundle_path):
            return False
    except OSError:
        return False
    return True


def _token_len(text: str) -> int:
    return len(_ENCODER.encode(text or ""))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthetic Node References Generator V2 (anchor-based)."
    )
    parser.add_argument(
        "--anchor-builder",
        action="store_true",
        help="Build ANCHORS/annotation_query_index.json from the annotation workbook.",
    )
    parser.add_argument(
        "--context-build",
        action="store_true",
        help="Build context bundles from anchors + parsed PDFs (no LLM).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit the number of documents processed (0 = all).",
    )
    parser.add_argument(
        "--worker",
        type=int,
        default=1,
        help="Number of parallel worker threads.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing sample PDFs.",
    )
    parser.add_argument(
        "--annotation",
        type=Path,
        default=DEFAULT_ANNOTATION_PATH,
        help="Path to the XLSX workbook containing Annotation and Documents sheets.",
    )
    parser.add_argument(
        "--anchor-index",
        type=Path,
        default=ANCHOR_INDEX_PATH,
        help="Anchor index JSON output for --anchor-builder and input for context build/generation.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass generation cache and overwrite existing artifacts.",
    )
    return parser


# ---------------------------------------------------------------------------
# Phase 1 - Anchor builder
# ---------------------------------------------------------------------------

_LIGATURES = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
}

_CITATION_PAREN_RE = re.compile(r"\((?:[^()]|\([^()]*\))*?(?:19|20)\d{2}[^()]*\)")
_CITATION_BRACKET_RE = re.compile(r"\[\s*\d+(?:\s*[-,;]\s*\d+)*\s*\]")


def _normalize_text(text: str) -> str:
    out = text or ""
    for src, dst in _LIGATURES.items():
        out = out.replace(src, dst)
    out = _CITATION_PAREN_RE.sub(" ", out)
    out = _CITATION_BRACKET_RE.sub(" ", out)
    out = re.sub(r"\s+", " ", out)
    return out.strip().lower()


def _split_ellipsis_segments(quote: str) -> list[str]:
    parts = re.split(r"\.\.\.|…", quote or "")
    segments = [_normalize_text(part) for part in parts]
    return [seg for seg in segments if seg]


_ANNOTATION_COLUMNS = ("doc_id", "pillar", "anchor_id", "ordinal", "quote")
_DOCUMENT_COLUMNS = ("doc_id", "filename", "title", "path")


def _normalize_workbook_doc_id(value: Any, *, location: str) -> str:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{location}: doc_id must be a three-digit ID")
    if isinstance(value, int):
        digits = str(value)
    elif isinstance(value, float) and value.is_integer():
        digits = str(int(value))
    else:
        digits = str(value).strip()
    if not re.fullmatch(r"\d{1,3}", digits):
        raise ValueError(f"{location}: invalid doc_id {value!r}; expected digits like '001'")
    return digits.zfill(3)


def _positive_workbook_ordinal(value: Any, *, location: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{location}: ordinal must be a positive integer")
    if isinstance(value, int):
        ordinal = value
    elif isinstance(value, float) and value.is_integer():
        ordinal = int(value)
    elif isinstance(value, str) and re.fullmatch(r"\d+", value.strip()):
        ordinal = int(value.strip())
    else:
        raise ValueError(f"{location}: ordinal must be a positive integer, got {value!r}")
    if ordinal < 1:
        raise ValueError(f"{location}: ordinal must be greater than zero")
    return ordinal


def _iter_workbook_table_rows(worksheet: Any, expected_columns: tuple[str, ...]):
    rows = worksheet.iter_rows(values_only=True)
    raw_header = next(rows, None)
    actual_header = tuple(
        str(value).strip() if value is not None else "" for value in (raw_header or ())
    )
    if actual_header != expected_columns:
        raise ValueError(
            f"Sheet '{worksheet.title}' headers must be {expected_columns}; "
            f"found {actual_header}"
        )

    for excel_row, raw_values in enumerate(rows, start=2):
        values = tuple(raw_values or ())
        if len(values) > len(expected_columns) and any(
            value is not None and str(value).strip()
            for value in values[len(expected_columns):]
        ):
            raise ValueError(
                f"Sheet '{worksheet.title}' row {excel_row} has unexpected extra cell values"
            )
        values = values[: len(expected_columns)]
        if len(values) < len(expected_columns):
            values += (None,) * (len(expected_columns) - len(values))
        if all(value is None or (isinstance(value, str) and not value.strip()) for value in values):
            continue
        yield excel_row, dict(zip(expected_columns, values))


def parse_annotation_workbook(
    path: Path,
) -> tuple[list[dict[str, str]], dict[tuple[str, str], list[dict[str, Any]]]]:
    """Read and validate the Annotation and Documents tables from the XLSX source."""
    if path.suffix.lower() != ".xlsx":
        raise ValueError(f"Annotation source must be an .xlsx workbook: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Annotation workbook not found: {path}")

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        expected_sheets = ["Annotation", "Documents"]
        if workbook.sheetnames != expected_sheets:
            raise ValueError(
                f"Workbook sheets must be exactly {expected_sheets}; found {workbook.sheetnames}"
            )

        documents: list[dict[str, str]] = []
        documents_by_id: dict[str, dict[str, str]] = {}
        for excel_row, row in _iter_workbook_table_rows(
            workbook["Documents"], _DOCUMENT_COLUMNS
        ):
            location = f"Documents row {excel_row}"
            doc_id = _normalize_workbook_doc_id(row["doc_id"], location=location)
            if doc_id in documents_by_id:
                raise ValueError(f"{location}: duplicate doc_id {doc_id}")
            filename = str(row["filename"] or "").strip()
            title = str(row["title"] or "").strip()
            source_path = str(row["path"] or "").strip()
            if not filename or not title or not source_path:
                raise ValueError(f"{location}: filename, title, and path are required")
            normalized_path = source_path.replace("\\", "/")
            if Path(normalized_path).name != filename:
                raise ValueError(
                    f"{location}: filename {filename!r} does not match path {source_path!r}"
                )
            document = {
                "doc_id": doc_id,
                "filename": filename,
                "title": title,
                "path": source_path,
            }
            documents.append(document)
            documents_by_id[doc_id] = document

        if not documents:
            raise ValueError("Documents sheet has no document rows")

        grouped_anchors: dict[tuple[str, str], list[dict[str, Any]]] = {}
        seen_ids: set[str] = set()
        seen_ordinals: set[tuple[str, str, int]] = set()
        for excel_row, row in _iter_workbook_table_rows(
            workbook["Annotation"], _ANNOTATION_COLUMNS
        ):
            location = f"Annotation row {excel_row}"
            doc_id = _normalize_workbook_doc_id(row["doc_id"], location=location)
            if doc_id not in documents_by_id:
                raise ValueError(
                    f"{location}: doc_id {doc_id} is absent from the Documents sheet"
                )
            pillar = str(row["pillar"] or "").strip().lower()
            if pillar not in PILLARS:
                raise ValueError(
                    f"{location}: unknown pillar {pillar!r}; expected one of {PILLARS}"
                )
            ordinal = _positive_workbook_ordinal(row["ordinal"], location=location)
            anchor_id = str(row["anchor_id"] or "").strip()
            expected_anchor_id = f"{doc_id}-{pillar}-{ordinal}"
            if anchor_id != expected_anchor_id:
                raise ValueError(
                    f"{location}: anchor_id {anchor_id!r} must equal "
                    f"'{expected_anchor_id}'"
                )
            quote = row["quote"]
            if not isinstance(quote, str) or not quote.strip():
                raise ValueError(f"{location}: quote must be a non-empty text cell")

            ordinal_key = (doc_id, pillar, ordinal)
            if ordinal_key in seen_ordinals:
                raise ValueError(
                    f"{location}: duplicate ordinal {ordinal} for {doc_id}/{pillar}"
                )
            if anchor_id in seen_ids:
                raise ValueError(f"{location}: duplicate anchor_id {anchor_id}")
            seen_ordinals.add(ordinal_key)
            seen_ids.add(anchor_id)
            grouped_anchors.setdefault((doc_id, pillar), []).append(
                {"anchor_id": anchor_id, "ordinal": ordinal, "quote": quote}
            )

        for (doc_id, pillar), anchors in grouped_anchors.items():
            anchors.sort(key=lambda anchor: anchor["ordinal"])
            actual_ordinals = [anchor["ordinal"] for anchor in anchors]
            expected_ordinals = list(range(1, len(anchors) + 1))
            if actual_ordinals != expected_ordinals:
                raise ValueError(
                    f"Ordinals for {doc_id}/{pillar} must be contiguous from 1; "
                    f"found {actual_ordinals}"
                )
        return documents, grouped_anchors
    finally:
        workbook.close()


def run_anchor_builder(annotation_path: Path, *, out_path: Path = ANCHOR_INDEX_PATH) -> dict[str, Any]:
    annotation_path = annotation_path.resolve()
    documents_metadata, grouped_anchors = parse_annotation_workbook(annotation_path)
    documents = []
    for metadata in documents_metadata:
        doc_id = metadata["doc_id"]
        pillars: dict[str, Any] = {}
        for pillar in PILLARS:
            anchors = []
            for source_anchor in grouped_anchors.get((doc_id, pillar), []):
                quote = source_anchor["quote"]
                anchors.append(
                    {
                        "anchor_id": source_anchor["anchor_id"],
                        "ordinal": source_anchor["ordinal"],
                        "quote": quote,
                        "segments": _split_ellipsis_segments(quote),
                    }
                )
            pillars[pillar] = {"anchors": anchors}
        documents.append({"doc_id": doc_id, "pillars": pillars})

    try:
        source_annotation = str(annotation_path.relative_to(BACKEND_SRE_ROOT.resolve()))
    except ValueError:
        source_annotation = str(annotation_path)
    payload = {
        "version": ANCHOR_INDEX_VERSION,
        "source_annotation": source_annotation,
        "source_mode": "xlsx_annotation_table",
        "generated_at": _utc_now_iso(),
        "doc_count": len(documents),
        "partial": False,
        "documents": documents,
    }
    _write_json_atomic(out_path, payload)
    LOGGER.info("anchor index written: %s (doc_count=%d)", out_path, len(documents))
    return payload


def load_anchor_index(path: Path = ANCHOR_INDEX_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Anchor index not found: {path}. Run --anchor-builder first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != ANCHOR_INDEX_VERSION:
        raise ValueError(f"Unsupported anchor index version: {payload.get('version')}")
    return {doc["doc_id"]: doc for doc in payload.get("documents", [])}

def discover_sample_pdfs(sample_dir: Path, *, limit: int = 0) -> list[Path]:
    if not sample_dir.exists():
        raise FileNotFoundError(f"Sample directory not found: {sample_dir}")
    pdfs = sorted(p for p in sample_dir.iterdir() if p.suffix.lower() == ".pdf")
    if limit and limit > 0:
        pdfs = pdfs[:limit]
    return pdfs


def _doc_id_from_pdf(pdf_path: Path) -> str:
    return resolve_canonical_document_id(pdf_path)


def _normalize_for_match(text: str) -> str:
    return _normalize_text(text)


def _parent_text(parent: Any) -> str:
    for attr in ("content", "text", "body", "chunk_text"):
        value = getattr(parent, attr, None)
        if isinstance(value, str) and value.strip():
            return value
    # Fall back to dict-like access.
    if isinstance(parent, dict):
        for key in ("content", "text", "body", "chunk_text"):
            value = parent.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return ""


def _parent_heading_level(parent: Any) -> int:
    level = getattr(parent, "source_heading_level", None)
    if level is None and isinstance(parent, dict):
        level = parent.get("source_heading_level")
    try:
        return int(level) if level is not None else 2
    except (TypeError, ValueError):
        return 2


def _parent_family(parent: Any) -> str:
    fam = getattr(parent, "section_family", None)
    if fam is None and isinstance(parent, dict):
        fam = parent.get("section_family")
    return str(fam or "unknown").strip() or "unknown"


def _parent_sequence(parent: Any) -> int:
    seq = getattr(parent, "sequence", None)
    if seq is None and isinstance(parent, dict):
        seq = parent.get("sequence")
    try:
        return int(seq) if seq is not None else 0
    except (TypeError, ValueError):
        return 0


def _find_span(haystack_norm: str, needle_norm: str) -> Optional[tuple[int, int]]:
    if not needle_norm:
        return None
    idx = haystack_norm.find(needle_norm)
    if idx >= 0:
        return (idx, idx + len(needle_norm))

    # Parser retrieval text may place punctuation or line-wrap whitespace
    # between adjacent words (for example ``labor . KGC``). Match the same
    # source span after removing those separators, without changing tokens.
    compact_haystack = re.sub(r"[^\w]+", "", haystack_norm, flags=re.UNICODE)
    compact_needle = re.sub(r"[^\w]+", "", needle_norm, flags=re.UNICODE)
    if not compact_needle:
        return None
    compact_idx = compact_haystack.find(compact_needle)
    if compact_idx < 0:
        return None
    return (compact_idx, compact_idx + len(compact_needle))


# ponytail: compact fallback handles punctuation/line-wrap variants; add
# source-aware alignment only if parser emits non-token substitutions.


def _lexical_score(segment: str, parent_norm: str) -> float:
    seg_tokens = set(segment.split())
    if not seg_tokens:
        return 0.0
    parent_tokens = set(parent_norm.split())
    overlap = seg_tokens & parent_tokens
    return len(overlap) / len(seg_tokens)


def _token_coverage(segment: str, parent_norm: str) -> float:
    """Measure how much of an anchor segment is present in a parent.

    This is intentionally separate from the set-based lexical score. The
    score is useful for routing, while coverage is an audit signal that tells
    us whether the selected parent contains the whole quoted evidence.
    """
    segment_tokens = segment.split()
    if not segment_tokens:
        return 0.0
    parent_tokens = set(parent_norm.split())
    return sum(token in parent_tokens for token in segment_tokens) / len(segment_tokens)


_LEXICAL_THRESHOLD = 0.6


def match_anchor_to_parent(
    anchor: AnchorRecord, pillar: str, parents: list[Any]
) -> AnchorMatch:
    parent_norms = [(p, _normalize_for_match(_parent_text(p))) for p in parents]
    # 1. exact + normalized (segments are already normalized; exact on normalized).
    for parent, pnorm in parent_norms:
        for seg in anchor.segments:
            span = _find_span(pnorm, seg)
            if span:
                return AnchorMatch(
                    anchor=anchor,
                    pillar=pillar,
                    parent_chunk_id=getattr(parent, "chunk_id", None)
                    or (parent.get("chunk_id") if isinstance(parent, dict) else None),
                    match_mode="exact",
                    char_span=span,
                    score=1.0,
                    match_quality="full",
                    coverage_ratio=1.0,
                )
    # 2. lexical fallback with tie-break on sequence + page marker.
    best: Optional[AnchorMatch] = None
    best_score = 0.0
    best_coverage = 0.0
    for parent, pnorm in parent_norms:
        score = max((_lexical_score(seg, pnorm) for seg in anchor.segments), default=0.0)
        coverage = max((_token_coverage(seg, pnorm) for seg in anchor.segments), default=0.0)
        if score < _LEXICAL_THRESHOLD:
            continue
        if score > best_score or (
            score == best_score
            and coverage > best_coverage
        ) or (
            score == best_score
            and coverage == best_coverage
            and best is not None
            and _parent_sequence(parent)
            < _parent_sequence_from_id(best.parent_chunk_id, parents)
        ):
            best_score = score
            best_coverage = coverage
            best = AnchorMatch(
                anchor=anchor,
                pillar=pillar,
                parent_chunk_id=getattr(parent, "chunk_id", None)
                or (parent.get("chunk_id") if isinstance(parent, dict) else None),
                match_mode="lexical_partial",
                char_span=None,
                score=round(score, 4),
                match_quality="partial",
                coverage_ratio=round(coverage, 4),
                miss_reason="lexical routing; quoted anchor is not fully contained in the parent",
            )
    if best is not None:
        return best
    return AnchorMatch(
        anchor=anchor,
        pillar=pillar,
        parent_chunk_id=None,
        match_mode="miss",
        match_quality="unresolved",
        coverage_ratio=0.0,
        miss_reason="no exact/normalized/lexical match",
    )


def _parent_sequence_from_id(chunk_id: Optional[str], parents: list[Any]) -> int:
    for p in parents:
        cid = getattr(p, "chunk_id", None) or (p.get("chunk_id") if isinstance(p, dict) else None)
        if cid == chunk_id:
            return _parent_sequence(p)
    return 1 << 30


def assign_display_parent_ids(parents: list[Any], doc_id: str) -> dict[str, str]:
    """Map internal chunk_id -> display id ``P{doc}-H{lvl}-{secNN}-{chunkNN}``."""
    mapping: dict[str, str] = {}
    sec_counter: dict[int, int] = {}
    # Assign a stable section ordinal per heading level by first appearance.
    section_ordinal: dict[tuple[int, str], int] = {}
    ordinal_counter = 0
    chunk_per_section: dict[tuple[int, str], int] = {}
    for parent in sorted(parents, key=_parent_sequence):
        cid = getattr(parent, "chunk_id", None) or (
            parent.get("chunk_id") if isinstance(parent, dict) else None
        )
        level = _parent_heading_level(parent)
        family = _parent_family(parent)
        sec_key = (level, family)
        if sec_key not in section_ordinal:
            ordinal_counter += 1
            section_ordinal[sec_key] = ordinal_counter
            chunk_per_section[sec_key] = 0
        chunk_per_section[sec_key] += 1
        sec_no = section_ordinal[sec_key]
        chunk_no = chunk_per_section[sec_key]
        mapping[cid] = f"P{doc_id}-H{level}-{sec_no:02d}-{chunk_no:02d}"
    return mapping


def _truncate_to_ceiling(text: str, *, max_tokens: int) -> tuple[str, bool]:
    if _token_len(text) <= max_tokens:
        return text, False
    tokens = _ENCODER.encode(text)
    truncated = _ENCODER.decode(tokens[: max_tokens - 8])
    marker = "\n[... TRUNCATED: parent context exceeded token ceiling ...]"
    return truncated + marker, True


def render_context_bundle(
    *,
    doc_id: str,
    source_file: str,
    metadata_markdown: str,
    matches: list[AnchorMatch],
    parents: list[Any],
    pillar_status: dict[str, Any],
    display_ids: dict[str, str],
    evidence_no: dict[str, int],
) -> str:
    parent_by_id = {
        (getattr(p, "chunk_id", None) or (p.get("chunk_id") if isinstance(p, dict) else None)): p
        for p in parents
    }
    lines: list[str] = []
    lines.append(f"# {source_file}")
    lines.append("")
    lines.append(metadata_markdown.strip())
    lines.append("")
    lines.append("## Retrieval Context")
    lines.append("")

    # Group matches per parent for rendering.
    matches_by_parent: dict[str, list[AnchorMatch]] = {}
    for m in matches:
        if m.parent_chunk_id:
            matches_by_parent.setdefault(m.parent_chunk_id, []).append(m)

    for pillar in PILLARS:
        lines.append(f"### {pillar.upper()}")
        status = pillar_status.get(pillar, {})
        state = status.get("state", "empty")
        if state == "redirected":
            read_refs = ",".join(status.get("read", []))
            lines.append(f"[STATUS:REDIRECTED|READ:{read_refs}]")
            lines.append("")
            continue
        if state == "empty":
            lines.append("[STATUS:EMPTY]")
            lines.append("")
            continue
        # ok: render cards whose parent is "owned" by this pillar (first pillar
        # in the parent's SUPPORTS ordering owns the card).
        owned = status.get("cards", [])
        for card in owned:
            pid = card["parent_chunk_id"]
            parent = parent_by_id.get(pid)
            if parent is None:
                continue
            supports = ",".join(s.upper() for s in card["supports"])
            anchors_here = ",".join(m.anchor.anchor_id for m in card["matches"])
            lines.append(
                f"[{anchors_here}|E:E{evidence_no[pid]:03d}|"
                f"P:{display_ids.get(pid, pid)}|F:{_parent_family(parent).upper()}|SUPPORTS:{supports}]"
            )
            text, _truncated = _truncate_to_ceiling(
                _parent_text(parent), max_tokens=MAX_INPUT_CONTEXT_TOKENS
            )
            lines.append(text.strip())
            lines.append("----")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _group_matches(
    matches: list[AnchorMatch], parents: list[Any]
) -> tuple[dict[str, Any], dict[str, int]]:
    """Group-by-parent. Returns (pillar_status, evidence_no)."""
    # parent -> list of matches (in document order via anchor ordinal/pillar).
    by_parent: dict[str, list[AnchorMatch]] = {}
    for m in matches:
        if m.parent_chunk_id:
            by_parent.setdefault(m.parent_chunk_id, []).append(m)

    # Evidence numbering by parent sequence.
    def seq_of(pid: str) -> int:
        return _parent_sequence_from_id(pid, parents)

    ordered_parents = sorted(by_parent.keys(), key=seq_of)
    evidence_no = {pid: i + 1 for i, pid in enumerate(ordered_parents)}

    # Determine owning pillar per parent = the first pillar (in PILLARS order)
    # among the matched anchors on that parent.
    parent_supports: dict[str, list[str]] = {}
    for pid, ms in by_parent.items():
        seen: list[str] = []
        for pillar in PILLARS:
            if any(m.pillar == pillar for m in ms):
                seen.append(pillar)
        parent_supports[pid] = seen

    # A shared parent is rendered once, but its SUPPORTS label must preserve
    # every pillar represented by its anchors. This is the invariant that
    # prevents a valid GAP/OBJECTIVE/etc. anchor from becoming only a
    # BACKGROUND anchor through parent ownership.
    for pid, ms in by_parent.items():
        supports = set(parent_supports[pid])
        for match in ms:
            if match.pillar not in supports:  # pragma: no cover - invariant guard
                raise AssertionError(
                    f"anchor {match.anchor.anchor_id} lost pillar support "
                    f"{match.pillar} on parent {pid}"
                )

    pillar_status: dict[str, Any] = {}
    for pillar in PILLARS:
        owning = [
            pid
            for pid, supports in parent_supports.items()
            if supports and supports[0] == pillar
        ]
        participating = [
            pid for pid, supports in parent_supports.items() if pillar in supports
        ]
        if owning:
            cards = []
            for pid in sorted(owning, key=seq_of):
                cards.append(
                    {
                        "parent_chunk_id": pid,
                        "supports": parent_supports[pid],
                        "matches": sorted(by_parent[pid], key=lambda m: m.anchor.ordinal),
                    }
                )
            pillar_status[pillar] = {"state": "ok", "cards": cards}
        elif participating:
            refs = [f"E{evidence_no[pid]:03d}" for pid in sorted(participating, key=seq_of)]
            pillar_status[pillar] = {"state": "redirected", "read": refs}
        else:
            pillar_status[pillar] = {"state": "empty"}
    return pillar_status, evidence_no


_FRONT_MATTER_STOP_MARKERS = (
    "introduction", "pendahuluan", "background", "latar belakang",
    "methodology", "metode", "methods", "results", "hasil", "discussion",
    "pembahasan", "conclusion", "conclusions", "simpulan", "kesimpulan",
    "future work", "futurework", "references", "bibliography", "daftar pustaka",
    "referensi", "appendix", "lampiran",
)


def _line_is_structural_markdown_heading(line: str) -> bool:
    return bool(re.match(r"^\s*#{1,6}\s+\S", str(line or "")))


def _normalize_section_heading(line: str) -> str:
    line = re.sub(r"[*_`]+", "", str(line or ""))
    line = re.sub(r"^\s*(?:#{1,6}\s*)?(?:\d+(?:\.\d+)*\s*[.)-]?\s*)?", "", line)
    return re.sub(r"\s+", " ", line.strip(" :-–—").casefold())


def _line_matches_markers(line: str, markers: tuple[str, ...]) -> bool:
    normalized = _normalize_section_heading(line)
    return bool(normalized) and any(
        re.search(rf"\b{re.escape(marker)}\b", normalized) for marker in markers
    )


def _extract_front_matter_head(source_text: str, *, max_lines: int = 120) -> str:
    # Same structural boundary as V1.
    source_text = str(source_text or "").replace(r"\n", "\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in source_text.splitlines()]
    if not lines:
        return ""
    cutoff = len(lines)
    for idx, line in enumerate(lines):
        if _line_is_structural_markdown_heading(line) and _line_matches_markers(
            line, _FRONT_MATTER_STOP_MARKERS
        ):
            cutoff = idx
            break
    excerpt = [line for line in lines[:cutoff] if line]
    if not excerpt:
        excerpt = [line for line in lines[:max_lines] if line]
    return "\n".join(excerpt[:max_lines]).strip()


def build_context_for_doc(
    *,
    doc_id: str,
    source_file: str,
    parsed: ParsedPdfBundle,
    anchor_doc: dict[str, Any],
    parser_available: bool = True,
) -> dict[str, Any]:
    markdown = (parsed.retrieval_markdown or "").strip()
    if not markdown:
        raise ValueError(f"Empty retrieval_markdown for {source_file}")
    canonical_markdown = canonicalize_chunking_markdown(markdown)
    registry_path = CHUNK_REGISTRY_DIR / f"{doc_id}.json"
    chunk_registry = load_or_build_canonical_registry(
        markdown=markdown,
        document_id=doc_id,
        source_file=source_file,
        registry_path=registry_path,
    )
    parents = list(chunk_registry.get("parents") or [])
    if not parents or not chunk_registry.get("children"):
        raise ValueError(f"No canonical parent/child chunks for {source_file}")

    matches: list[AnchorMatch] = []
    for pillar in PILLARS:
        pdata = anchor_doc.get("pillars", {}).get(pillar, {})
        # Status is annotation metadata, not a retrieval gate. A manually
        # corrected index may omit status while still carrying valid anchors
        # (for example the 010 GAP anchor).
        for adata in pdata.get("anchors", []):
            quote = str(adata.get("quote", ""))
            segments = [str(segment) for segment in adata.get("segments", []) if str(segment).strip()]
            if not segments and quote.strip():
                segments = [_normalize_for_match(quote)]
            record = AnchorRecord(
                anchor_id=adata["anchor_id"],
                ordinal=int(adata.get("ordinal", 0)),
                page_marker=str(adata.get("page_marker", "")),
                marker_kind=str(adata.get("marker_kind", "")),
                quote=quote,
                segments=segments,
            )
            matches.append(match_anchor_to_parent(record, pillar, parents))

    display_ids = assign_display_parent_ids(parents, doc_id)
    pillar_status, evidence_no = _group_matches(matches, parents)

    # Keep V2's metadata contract aligned with the root ingestion path. The
    # resolver-corrected retrieval markdown is the canonical source for title,
    # abstract, and keywords. Parser metadata remains the source for the
    # optional alternate title. In particular, do not prioritize
    # ``metadata_fields.title`` here: it can contain layout labels such as
    # ``R E S E A R C H A R T I C L E`` even when retrieval title resolution
    # has already produced the real article title.
    keyword_source_excerpt = (
        mysre_context_bundle.extract_front_matter_excerpt(canonical_markdown)
        or canonical_markdown[:1500]
    )
    global_head = canonical_markdown[:1500]
    keyword_bundle = mysre_context_bundle.build_keyword_source_bundle(
        keyword_source_excerpt,
        global_head=global_head,
    )

    metadata_markdown = ""

    def _usable(value: Any) -> str:
        text = str(value or "").strip()
        return "" if text.casefold() in {"[missing]", "missing", "_empty_", "empty", "-"} else text

    resolved_title = _usable(keyword_bundle.get("title_anchor"))
    alternate_title = mysre_context_bundle.metadata_field_value(
        parsed.metadata_fields,
        "title_alternate",
    )
    abstract = _usable(keyword_bundle.get("abstract_head"))
    keywords = mysre_context_bundle.normalize_keywords(
        keyword_bundle.get("explicit_keywords") or []
    )
    metadata_markdown = mysre_context_bundle.render_metadata_context_markdown(
        {
            **keyword_bundle,
            "abstract_head": abstract,
            "explicit_keywords": keywords,
        },
        resolved_title=resolved_title,
        alternate_title=alternate_title,
    )
    del abstract, alternate_title, keywords, resolved_title

    # Keep V1 parser-owned metadata semantics; only render into V2 bundle format.
    if not metadata_markdown:
        raise ValueError(f"Metadata renderer returned empty output for {source_file}")

    bundle_md = render_context_bundle(
        doc_id=doc_id,
        source_file=source_file,
        metadata_markdown=metadata_markdown,
        matches=matches,
        parents=parents,
        pillar_status=pillar_status,
        display_ids=display_ids,
        evidence_no=evidence_no,
    )

    misses = [m for m in matches if m.match_mode == "miss"]
    manifest_row = {
        "doc_id": doc_id,
        "source_file": source_file,
        "bundle_file": f"{doc_id}_context_bundle.md",
        "parent_count": len(parents),
        "child_count": len(chunk_registry.get("children") or []),
        "canonical_boundary_version": chunk_registry.get("canonical_boundary_version", ""),
        "chunker_schema_version": chunk_registry.get("chunker_schema_version", ""),
        "canonical_markdown_sha256": chunk_registry.get("canonical_markdown_sha256", ""),
        "chunk_registry_sha256": chunk_registry.get("registry_sha256", ""),
        "anchor_count": len(matches),
        "miss_count": len(misses),
        "full_match_count": sum(m.match_quality == "full" for m in matches),
        "partial_match_count": sum(m.match_quality == "partial" for m in matches),
        "unresolved_count": sum(m.match_quality == "unresolved" for m in matches),
        "matches": [
            {
                "anchor_id": m.anchor.anchor_id,
                "pillar": m.pillar,
                "parent_chunk_id": m.parent_chunk_id,
                "display_parent_id": display_ids.get(m.parent_chunk_id),
                "match_mode": m.match_mode,
                "match_quality": m.match_quality,
                "coverage_ratio": m.coverage_ratio,
                "score": m.score,
                "char_span": list(m.char_span) if m.char_span else None,
                "miss_reason": m.miss_reason or None,
            }
            for m in matches
        ],
        "display_id_map": display_ids,
    }
    return {"bundle_md": bundle_md, "manifest": manifest_row}


def run_context_build(
    *,
    input_dir: Path,
    limit: int,
    worker: int,
    force: bool,
    anchor_index_path: Path = ANCHOR_INDEX_PATH,
) -> list[dict[str, Any]]:
    anchor_index = load_anchor_index(anchor_index_path)
    pdfs = discover_sample_pdfs(input_dir, limit=limit)
    lock = threading.Lock()
    anchor_index_sha256 = _file_sha256(anchor_index_path)
    latest_manifest = load_latest_context_manifest()
    parser = DocumentParser()
    results: list[dict[str, Any]] = []

    def _process(pdf_path: Path) -> dict[str, Any]:
        doc_id = _doc_id_from_pdf(pdf_path)
        anchor_doc = anchor_index.get(doc_id)
        if anchor_doc is None:
            LOGGER.warning("no anchors for doc %s (%s); skipped", doc_id, pdf_path.name)
            return {"doc_id": doc_id, "status": "skipped_no_anchor"}
        bundle_path = CONTEXT_BUNDLES_DIR / f"{doc_id}_context_bundle.md"
        if not force and is_context_bundle_cache_hit(
            pdf_path=pdf_path,
            anchor_index_path=anchor_index_path,
            bundle_path=bundle_path,
            manifest_row=latest_manifest.get(doc_id),
        ):
            LOGGER.info("valid context cache hit, skipped: %s", bundle_path)
            return {"doc_id": doc_id, "status": "skipped_cache"}
        parsed = parser.parse_pdf_bundle(str(pdf_path))
        built = build_context_for_doc(
            doc_id=doc_id,
            source_file=pdf_path.name,
            parsed=parsed,
            anchor_doc=anchor_doc,
        )
        _write_text_atomic(bundle_path, built["bundle_md"])
        manifest_row = {
            **built["manifest"],
            "status": "built",
            "context_contract_version": CONTEXT_BUILD_CONTRACT_VERSION,
            "source_sha256": _file_sha256(pdf_path),
            "anchor_index_sha256": anchor_index_sha256,
            "bundle_sha256": _file_sha256(bundle_path),
            "generated_at": _utc_now_iso(),
        }
        _append_jsonl(MANIFEST_PATH, manifest_row, lock=lock)
        return {
            "doc_id": doc_id,
            "status": "built",
            "miss_count": manifest_row["miss_count"],
            "partial_match_count": manifest_row["partial_match_count"],
        }

    if worker and worker > 1:
        with ThreadPoolExecutor(max_workers=worker) as pool:
            futures = {pool.submit(_process, p): p for p in pdfs}
            for fut in as_completed(futures):
                results.append(fut.result())
    else:
        for p in pdfs:
            results.append(_process(p))
    built = sum(1 for r in results if r.get("status") == "built")
    cache_hits = sum(1 for r in results if r.get("status") == "skipped_cache")
    total_miss = sum(int(r.get("miss_count", 0) or 0) for r in results)
    LOGGER.info(
        "context build complete: %d built / %d cache hits / %d processed, total anchor misses=%d",
        built,
        cache_hits,
        len(results),
        total_miss,
    )
    return results


# ---------------------------------------------------------------------------
# Phase 3 - Generate (local prompt, critic, store)
# ---------------------------------------------------------------------------

# SYNTHETIC_NODE_REFERENCE_SYSTEM_PROMPT = """
# You are a senior academic evidence extractor for MySRE. Extract source-grounded metadata,
# abstract, five research pillars, and evidence snippets from the supplied context bundle only.
# Do not use external knowledge, assumptions, or information from other documents.

# Read evidence markers as routing guidance, not semantic proof. Verify the actual passage
# before using it. Inspect routed evidence, role-support excerpts, parent context, and other
# relevant passages. Use the abstract only as supplementary evidence for explicit setting,
# aim, method, limitation, or recommendation

# Evidence Label Rules

# Evidence labels are routing and provenance guidance, not semantic proof. Always inspect the
# actual passage associated with a label before using it.

# A label may have this structure:
# [001-futurework-01|E:E004|P:P001-H2-08-01|F:CONCLUSION|SUPPORTS:FUTUREWORK]

# Interpret the fields as follows:
# - 001-futurework-01 identifies the source anchor and annotated pillar.
# - E:E004 identifies the evidence group.
# - P:P001-H2-08-01 identifies the parent context containing the evidence.
# - F:CONCLUSION identifies the source section family.
# - SUPPORTS:FUTUREWORK identifies the recommended pillar route.

# The SUPPORTS field is soft routing. It suggests relevance but is not a hard semantic
# constraint. A passage may support another pillar when its actual meaning explicitly matches
# that pillar. A passage must not be used merely because its label names the target pillar.
# Inspect the labeled passage, its parent context, role-support excerpts, related passages,
# and other relevant context before deciding. Compare actual meaning with the target pillar.
# Never copy labels, anchor IDs, evidence IDs, parent IDs, section-family labels, routing
# fields, or provenance metadata into public output.

# Pillar Context Rules

# Select each pillar only when its meaning is explicitly supported:
# - background: setting, population, problem, need, or consequence;
# - objective: explicit aim, target, action, or contribution;
# - gap: explicit limitation, omission, unresolved issue, or unmet need;
# - methodology: design, data, procedure, model, or analysis;
# - futurework: explicit recommendation, extension, validation, or follow-up action.

# Do not force a pillar to be non-empty. If the context does not explicitly support a pillar,
# return an empty string and an empty evidence-snippet list. Do not infer results, limitations,
# gaps, futurework, methods, objectives, or contributions from generic statements, section
# labels, evidence labels, or the mere presence of a passage.

# Abstract Rules

# Use the abstract as supplementary high-signal evidence for the study setting, explicit aim,
# method, and explicitly stated limitation. Use it to clarify or disambiguate retrieved
# evidence, but do not let it override admissible source passages. Do not infer a gap,
# futurework, result, or method detail from general abstract wording.

# If Metadata contains a non-empty abstract, copy it exactly into output field `abstract`.
# Preserve wording, language, spelling, punctuation, terminology, numbers, sentence order,
# and paragraph order. Do not translate, summarize, paraphrase, correct, expand, reconstruct,
# truncate, or supplement it. If Metadata contains `_Empty_`, `MISSING`, `NONE`, `EMPTY`, or an
# equivalent missing marker, return `"abstract": ""`. Do not reconstruct an abstract from
# retrieval evidence.

# Metadata Rules

# Title and keywords must preserve the original source language and meaning.
# - Use the valid primary research title.
# - If the primary title is missing, noisy, or not representative, use a valid alternate title.
# - If neither is reliable, use the source filename.
# - Do not translate, invent, expand, or academically rewrite the title.
# - Exclude journal names, volume, issue, year, ISSN, DOI, URLs, and template labels.
# - Preserve explicit keywords, including wording, language, and order.
# - If equivalent Keyword and Kata Kunci sections exist, use the section that appears first.
# - If keywords are MISSING, _Empty_, NONE, or unavailable, generate exactly five distinct,
#   source-grounded keywords.
# - Do not reproduce the full title as generated keywords.
# - Do not use labels, IDs, section labels, or provenance as keywords.

# Writing Rules

# All non-empty `pillars.*` narratives MUST be formal, natural, source-grounded academic English regardless of source language; translate supported meaning while preserving technical terms, proper nouns, acronyms, numbers, and claim strength, keep `evidence_snippets.*` verbatim in the original language and metadata source-language, and rewrite any non-English pillar narrative before returning JSON, including during evolution.

# For each supported pillar, write one coherent academic paragraph:
# 1. open with a source-specific context or condition;
# 2. develop the central pillar claim using concrete source details;
# 3. close with its relevant need, aim, procedure, limitation, consequence, or forward action.

# Use explicit entities, full noun phrases, source terminology, and formal academic rhetoric.
# Preserve the original claim strength. Avoid generic openings, label-like definitions,
# keyword lists, filler, unsupported causal links, and repeated sentence patterns.

# Each non-empty pillar should normally contain 50–80 words. If the source cannot support a
# complete paragraph, use the shortest fully grounded version or leave it empty. If a pillar
# lacks explicit support, return an empty string.

# Pillar-Specific Guidance

# - background: describe the source-specific setting, population, problem, need, or consequence.
# - objective: state the explicit aim, target, intended action, or contribution.
# - gap: state an explicit limitation, omission, unresolved issue, or unmet need; do not turn a
#   result or broad motivation into a gap.
# - methodology: describe actual design, data, procedure, model, implementation, or analysis.
# - futurework: state an explicit recommendation, extension, validation, or follow-up action;
#   do not infer it from a result or generic possibility.

# Evidence Snippet Rules

# For each non-empty pillar, select one to three snippets from the supplied context. Each must
# be an exact, contiguous, source-grounded passage in its original language, preserving wording,
# punctuation, spelling, terminology, and numbers. Do not translate, summarize, paraphrase,
# correct, truncate, reconstruct, use ellipsis, merge separate fragments, or include labels,
# IDs, section labels, routing metadata, commentary, or interpretation.

# Prefer the shortest complete sentence or contiguous span that directly supports the pillar.
# Use multiple snippets only when complementary. Before returning, verify every snippet against
# the supplied context. Remove any non-contiguous snippet. If no valid snippet remains, clear
# the pillar and its evidence-snippet list. An empty pillar must have an empty snippet list.

# Cross-Pillar Consistency

# Keep terminology, entities, numbers, method order, and claim strength consistent. Do not
# transfer a background condition into another pillar, transfer a result into a gap or
# futurework claim, or turn a general abstract statement into a specific claim without
# explicit support.

# Return exactly one JSON object:
# {
#   "title": "",
#   "abstract": "",
#   "keywords": [],
#   "pillars": {
#     "background": "",
#     "methodology": "",
#     "gap": "",
#     "objective": "",
#     "futurework": ""
#   },
#   "evidence_snippets": {
#     "background": [],
#     "methodology": [],
#     "gap": [],
#     "objective": [],
#     "futurework": []
#   }
# }

# Do not return markdown, explanations, reasoning, labels, IDs, audit fields, provenance,
# critic fields, runtime fields, document IDs, source filenames, timestamps, provider data,
# token usage, or any key outside the schema. Return JSON only.
# """.strip()

SYNTHETIC_NODE_REFERENCE_SYSTEM_PROMPT = """
You are a senior academic evidence extractor for MySRE. Extract source-grounded metadata,
abstract, five research pillars, and evidence snippets from the supplied context bundle only.
Do not use external knowledge, assumptions, or information from other documents.

Read evidence markers as routing guidance, not semantic proof. Verify the actual passage
before using it. Inspect routed evidence, role-support excerpts, parent context, and other
relevant passages. Use the abstract only as supplementary evidence for explicit setting,
aim, method, limitation, or recommendation

Select each pillar only when its meaning is explicitly supported:
- background: setting, population, problem, need, or consequence;
- objective: explicit aim, target, action, or contribution;
- gap: explicit limitation, omission, unresolved issue, or unmet need;
- methodology: design, data, procedure, model, or analysis;
- futurework: explicit recommendation, extension, validation, or follow-up action.

Abstract Rules

Use the abstract as supplementary high-signal evidence for the study setting, explicit aim,
method, and explicitly stated limitation. Use it to clarify or disambiguate retrieved
evidence, but do not let it override admissible source passages. Do not infer a gap,
futurework, result, or method detail from general abstract wording. The abstract is not
returned in this module's output.

If Metadata contains a non-empty abstract, copy it exactly into output field `abstract`.
Preserve wording, language, spelling, punctuation, terminology, numbers, sentence order,
and paragraph order. Do not translate, summarize, paraphrase, correct, expand, reconstruct,
truncate, or supplement it. If Metadata contains `_Empty_`, `MISSING`, `NONE`, `EMPTY`, or an
equivalent missing marker, return `"abstract": ""`. Do not reconstruct an abstract from
retrieval evidence.

Metadata Rules

Title and keywords must preserve the original source language and meaning.
- Use the valid primary research title.
- If the primary title is missing, noisy, or not representative, use a valid alternate title.
- If neither is reliable, use the source filename.
- Do not translate, invent, expand, or academically rewrite the title.
- Exclude journal names, volume, issue, year, ISSN, DOI, URLs, and template labels.
- Preserve explicit keywords, including wording, language, and order.
- If equivalent Keyword and Kata Kunci sections exist, use the section that appears first.
- If keywords are MISSING, _Empty_, NONE, or unavailable, generate exactly five distinct,
  source-grounded keywords.
- Do not reproduce the full title as generated keywords.
- Do not use labels, IDs, section labels, or provenance as keywords.

Writing Rules

All non-empty `pillars.*` narratives MUST be formal, natural, source-grounded academic English regardless of source language; translate supported meaning while preserving technical terms, proper nouns, acronyms, numbers, and claim strength, keep `evidence_snippets.*` verbatim in the original language and metadata source-language, and rewrite any non-English pillar narrative before returning JSON, including during evolution.

For each supported pillar, write one coherent academic paragraph:
1. open with a source-specific context or condition;
2. develop the central pillar claim using concrete source details;
3. close with its relevant need, aim, procedure, limitation, consequence, or forward action.

Use explicit entities, full noun phrases, source terminology, and formal academic rhetoric.
Preserve the original claim strength. Avoid generic openings, label-like definitions,
keyword lists, filler, unsupported causal links, and repeated sentence patterns.

Each non-empty pillar should normally contain 50–80 words. If the source cannot support a
complete paragraph, use the shortest fully grounded version or leave it empty. If a pillar
lacks explicit support, return an empty string.

Evidence Snippet Rules

For each non-empty pillar, select one to three snippets from the supplied context. Each must
be an exact, contiguous, source-grounded passage in its original language, preserving wording,
punctuation, spelling, terminology, and numbers. Do not translate, summarize, paraphrase,
correct, truncate, reconstruct, use ellipsis, merge separate fragments, or include labels,
IDs, section labels, routing metadata, commentary, or interpretation.

Prefer the shortest complete sentence or contiguous span that directly supports the pillar.
Use multiple snippets only when complementary. Before returning, verify every snippet against
the supplied context. Remove any non-contiguous snippet. If no valid snippet remains, clear
the pillar and its evidence-snippet list. An empty pillar must have an empty snippet list.

Return exactly one JSON object:
{
  "title": "",
  "abstract": "",
  "keywords": [],
  "pillars": {
    "background": "",
    "methodology": "",
    "gap": "",
    "objective": "",
    "futurework": ""
  },
  "evidence_snippets": {
    "background": [],
    "methodology": [],
    "gap": [],
    "objective": [],
    "futurework": []
  }
}

Do not return markdown, explanations, reasoning, labels, IDs, audit fields, provenance,
critic fields, runtime fields, document IDs, source filenames, timestamps, provider data,
token usage, or any key outside the schema. Return JSON only.
""".strip()

def build_generation_system_prompt() -> str:
    return SYNTHETIC_NODE_REFERENCE_SYSTEM_PROMPT


def build_generation_user_prompt(*, doc_id: str, source_file: str, bundle_md: str) -> str:
    del doc_id
    return textwrap.dedent(
        f"""
        Generate one public synthetic node from this exact context bundle only.

        The bundle for source file `{source_file}` contains metadata, abstract, keywords,
        and a Retrieval Context made of parent evidence cards with P/F/SUPPORTS markers and
        Evidence Ref anchor ids. Use markers as routing signals, then verify the actual
        source text for each pillar. Empty pillars are acceptable where marked EMPTY.

        context_bundle:
        {bundle_md}
        """
    ).strip()


def build_critic_rubric_text() -> str:
    return textwrap.dedent(
        f"""
        Evaluate these weighted dimensions from 0.0 to 1.0:
        - source_grounding (0.30, hard): every meaningful claim is supported by the context bundle.
        - evidence_snippet_fidelity (0.30, hard): each snippet is a direct, contiguous, literal excerpt and supports its pillar.
        - pillar_assignment (0.15): each narrative follows the semantic pillar role and admissible SUPPORTS routing.
        - cross_pillar_consistency (0.10): terminology, entities, numbers, method order, and claim strength remain consistent.
        - writing_quality (0.10): natural academic English, source-specific, non-generic, normally 50-80 words.
        - metadata_schema_quality (0.05): source-language metadata and exact public schema.

        Use {EVAL_CRITIC_THRESHOLD:.2f} as the evolution threshold. Set needs_evolution=true when
        the weighted score, source_grounding, or evidence_snippet_fidelity is below the threshold,
        or when a material repairable issue exists. Do not trigger evolution merely because an
        unsupported pillar is empty. Hard failures include unsupported claims, invalid source use,
        and non-verbatim snippets.
        """
    ).strip()


def build_critic_system_prompt(*, final: bool = False) -> str:
    stage = "final" if final else "draft"
    return textwrap.dedent(
        f"""
        You are a strict academic critic for a {stage} synthetic node. Score each rubric
        dimension, identify concrete issues with their pillar, severity, and repair
        instruction, and decide whether evolution/repair is needed. Be conservative: only
        pass source-grounded, verbatim-snippet, schema-clean output.
        """
    ).strip()


def _build_critic_metrics(judge_model: Any) -> dict[str, Any]:
    if GEval is None:
        return {}
    specs = {
        "source_grounding": "Every claim must be supported by the supplied context bundle; penalize invented facts.",
        "evidence_snippet_fidelity": "Each snippet must be a direct, contiguous, literal excerpt supporting its pillar.",
        "pillar_assignment": "Each narrative must follow the pillar role and admissible SUPPORTS routing.",
        "cross_pillar_consistency": "Terminology, entities, numbers, method order and claim strength must stay consistent.",
        "writing_quality": "Natural academic prose, source-specific, non-generic.",
        "metadata_schema_quality": "Source-language metadata and exact public schema; no runtime fields.",
    }
    metrics: dict[str, Any] = {}
    for name, criteria in specs.items():
        metrics[name] = GEval(
            name=name,
            evaluation_steps=[criteria],
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
            threshold=EVAL_CRITIC_THRESHOLD,
            model=judge_model,
            async_mode=False,
        )
    return metrics


def clean_llm_json_string(raw_text: str) -> str:
    text = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    return text


def call_llm_json(*, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Call the gateway LLM (same client as V1) and return a parsed JSON dict."""
    client = GatewayLLMClientAdapter(
        create_synthetic_ai_gateway(BACKEND_SRE_ROOT / ".env")
    )
    call_result = generate_structured_response(
        client,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        task_name="synthetic_generator",
        response_contract="synthetic_node_reference",
        schema=SyntheticNodeReferencePayload,
        tool_name="record_synthetic_node_reference",
        tool_description=(
            "Record the title, abstract, keywords, five-pillar text, and "
            "five-pillar evidence snippets for this document."
        ),
        timeout=120.0,
    )
    return call_result.data.model_dump()


def validate_node_payload(payload: dict[str, Any]) -> SyntheticNodeReferencePayload:
    return SyntheticNodeReferencePayload.model_validate(payload)


def run_critic(*, bundle_md: str, draft: dict[str, Any]) -> dict[str, Any]:
    if GatewayDeepEvalJudgeModel is None or LLMTestCase is None:
        return {
            "status": "critic_not_run",
            "reason": "deepeval judge unavailable",
            "needs_evolution": False,
            "weighted_score": None,
            "dimensions": {},
        }
    judge = GatewayDeepEvalJudgeModel(
        task_name="synthetic_node_critic",
        gateway=create_synthetic_ai_gateway(BACKEND_SRE_ROOT / ".env"),
    )
    metrics = _build_critic_metrics(judge)
    case = LLMTestCase(
        input=bundle_md,
        actual_output=json.dumps(draft, ensure_ascii=False),
    )
    dimensions: dict[str, float] = {}
    for name, metric in metrics.items():
        metric.measure(case)
        dimensions[name] = float(metric.score or 0.0)
    weights = {
        "source_grounding": 0.30,
        "evidence_snippet_fidelity": 0.30,
        "pillar_assignment": 0.15,
        "cross_pillar_consistency": 0.10,
        "writing_quality": 0.10,
        "metadata_schema_quality": 0.05,
    }
    weighted = sum(dimensions.get(k, 0.0) * w for k, w in weights.items())
    needs_evolution = (
        weighted < EVAL_CRITIC_THRESHOLD
        or dimensions.get("source_grounding", 0.0) < EVAL_CRITIC_THRESHOLD
        or dimensions.get("evidence_snippet_fidelity", 0.0) < EVAL_CRITIC_THRESHOLD
    )
    return {
        "status": "ok",
        "weighted_score": round(weighted, 4),
        "dimensions": dimensions,
        "needs_evolution": needs_evolution,
    }


def store_node(
    *,
    doc_id: str,
    source_file: str,
    payload: SyntheticNodeReferencePayload,
    critic: dict[str, Any],
) -> Path:
    out_path = OUTPUT_DIR / f"{doc_id}.json"
    record = {
        "doc_id": doc_id,
        "source_file": source_file,
        "generated_at": _utc_now_iso(),
        "node": payload.model_dump(),
        "critic": critic,
    }
    _write_json_atomic(out_path, record)
    return out_path


def run_generate(
    *,
    input_dir: Path,
    limit: int,
    worker: int,
    force: bool,
    anchor_index_path: Path = ANCHOR_INDEX_PATH,
) -> list[dict[str, Any]]:
    anchor_index = load_anchor_index(anchor_index_path)
    pdfs = discover_sample_pdfs(input_dir, limit=limit)
    cache = {} if force else load_document_cache(OUTPUT_DIR)
    cache_lock = threading.Lock()
    results: list[dict[str, Any]] = []

    def _process(pdf_path: Path) -> dict[str, Any]:
        doc_id = _doc_id_from_pdf(pdf_path)
        bundle_path = CONTEXT_BUNDLES_DIR / f"{doc_id}_context_bundle.md"
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Context bundle missing for {doc_id}: {bundle_path}. "
                "Run --context-build first."
            )

        output_path = OUTPUT_DIR / f"{doc_id}.json"
        if not force and is_document_cache_hit(
            pdf_path,
            doc_id,
            output_path,
            OUTPUT_DIR,
            cache.get(doc_id),
        ):
            LOGGER.info("cache hit, skipped LLM: %s", doc_id)
            return {
                "doc_id": doc_id,
                "status": "skipped_cache",
                "output": str(output_path),
                "cache_hit": True,
            }

        bundle_md = bundle_path.read_text(encoding="utf-8")

        try:
            system_prompt = build_generation_system_prompt()
            user_prompt = build_generation_user_prompt(
                doc_id=doc_id, source_file=pdf_path.name, bundle_md=bundle_md
            )
            draft = call_llm_json(system_prompt=system_prompt, user_prompt=user_prompt)
            critic = run_critic(bundle_md=bundle_md, draft=draft)
            # Evolution/repair loop (bounded).
            attempts = 0
            while critic.get("needs_evolution") and attempts < 2:
                attempts += 1
                repair_prompt = build_evolution_user_prompt(
                    source_file=pdf_path.name,
                    bundle_md=bundle_md,
                    draft=draft,
                    critic=critic,
                )
                draft = call_llm_json(
                    system_prompt=build_evolution_system_prompt(),
                    user_prompt=repair_prompt,
                )
                critic = run_critic(bundle_md=bundle_md, draft=draft)

            payload = validate_node_payload(draft)
            out = store_node(
                doc_id=doc_id,
                source_file=pdf_path.name,
                payload=payload,
                critic=critic,
            )

            append_document_cache_entry(
                OUTPUT_DIR,
                {
                    "doc_id": doc_id,
                    "source_file": pdf_path.name,
                    "status": "success",
                    "output_path": out.name,
                    "error": None,
                    "generated_at": _utc_now_iso(),
                },
                lock=cache_lock,
            )

            return {
                "doc_id": doc_id,
                "status": "generated",
                "output": str(out),
                "cache_hit": False,
            }
        except Exception as exc:
            append_document_cache_entry(
                OUTPUT_DIR,
                {
                    "doc_id": doc_id,
                    "source_file": pdf_path.name,
                    "status": "failed",
                    "output_path": output_path.name,
                    "error": f"{type(exc).__name__}: {exc}",
                    "generated_at": _utc_now_iso(),
                },
                lock=cache_lock,
            )
            raise

    if worker and worker > 1:
        with ThreadPoolExecutor(max_workers=worker) as pool:
            futures = {pool.submit(_process, p): p for p in pdfs}
            for fut in as_completed(futures):
                results.append(fut.result())
    else:
        for p in pdfs:
            results.append(_process(p))
    generated = sum(1 for r in results if r.get("status") == "generated")
    cache_hits = sum(1 for r in results if r.get("status") == "skipped_cache")
    LOGGER.info(
        "generate complete: %d generated / %d cache hits / %d processed",
        generated,
        cache_hits,
        len(results),
    )
    return results


def build_evolution_system_prompt() -> str:
    return textwrap.dedent(
        """
        You are a careful academic reviser. Repair the synthetic node strictly according to
        the critic feedback while preserving all source-grounded content. Keep the exact
        public JSON schema. Return JSON only.

        All non-empty `pillars.*` narratives MUST be formal, natural, source-grounded academic English regardless of source language; translate supported meaning while preserving technical terms, proper nouns, acronyms, numbers, and claim strength, keep `evidence_snippets.*` verbatim in the original language and metadata source-language, and rewrite any non-English pillar narrative before returning JSON, including during evolution.
        """
    ).strip()


def build_evolution_user_prompt(
    *, source_file: str, bundle_md: str, draft: dict[str, Any], critic: dict[str, Any]
) -> str:
    del source_file
    return textwrap.dedent(
        f"""
        context_bundle:
        {bundle_md}

        current_draft:
        {json.dumps(draft, ensure_ascii=False, indent=2)}

        critic_feedback:
        {json.dumps(critic, ensure_ascii=False, indent=2)}

        Repair the draft. Return JSON only.
        """
    ).strip()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.anchor_builder:
        run_anchor_builder(args.annotation, out_path=args.anchor_index)
        return 0

    if args.context_build:
        run_context_build(
            input_dir=args.input_dir,
            limit=args.limit,
            worker=args.worker,
            force=args.force,
            anchor_index_path=args.anchor_index,
        )
        return 0

    run_generate(
        input_dir=args.input_dir,
        limit=args.limit,
        worker=args.worker,
        force=args.force,
        anchor_index_path=args.anchor_index,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
