from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from dotenv import load_dotenv

SCRIPT_PATH = Path(__file__).resolve()
BACKEND_SRE_ROOT = SCRIPT_PATH.parents[2]
load_dotenv(dotenv_path=BACKEND_SRE_ROOT / ".env", override=False)

import evaluation_utils as eval_utils


PROJECT_ROOT = SCRIPT_PATH.parents[1]
SYNTHETIC_NODE_REFERENCE_DIR = PROJECT_ROOT / "SYNTHETIC-DATASET" / "NODE"
SYNTHETIC_EDGE_REFERENCE_DIR = PROJECT_ROOT / "SYNTHETIC-DATASET" / "EDGE"
NODE_MODE_TO_DIR = {
    "node-baseline": PROJECT_ROOT / "BASELINE-OUTPUT" / "NODE",
    "node-mysre": PROJECT_ROOT / "MYSRE-OUTPUT" / "NODE",
    "node-mysre-twostep": PROJECT_ROOT / "MYSRE-OUTPUT" / "NODE",
    "node-mysre-archetype": PROJECT_ROOT / "MYSRE-OUTPUT" / "NODE",
    "node-mysre-rerank": PROJECT_ROOT / "MYSRE-RERANK-OUTPUT" / "NODE",
    "node-old-mysre": PROJECT_ROOT / "OLD-MYSRE-OUTPUT" / "NODE",
}
EDGE_MODE_TO_DIR = {
    "edge-baseline": PROJECT_ROOT / "BASELINE-OUTPUT" / "EDGE",
    "edge-mysre": PROJECT_ROOT / "MYSRE-OUTPUT" / "EDGE",
    "edge-old-mysre": PROJECT_ROOT / "OLD-MYSRE-OUTPUT" / "EDGE",
}
NODE_MODE_TO_SYSTEM = {
    "node-baseline": "baseline",
    "node-mysre": "mysre",
    "node-mysre-twostep": "mysre_twostep",
    "node-mysre-archetype": "mysre_archetype",
    "node-mysre-rerank": "mysre_rerank",
    "node-old-mysre": "old_mysre",
}
EDGE_MODE_TO_SYSTEM = {
    "edge-baseline": "baseline",
    "edge-mysre": "mysre",
    "edge-old-mysre": "old_mysre",
}
NODE_REFERENCE_TYPE = "synthetic_node_reference"
EDGE_REFERENCE_TYPE = "synthetic_edge_reference"
EDGE_MATRIX_ROOT = PROJECT_ROOT / "EVALUATION-OUTPUT" / "MATRIX"
NODE_PILLARS = ("background", "methodology", "gap", "objective", "futurework")
NODE_PILLAR_SET = frozenset(NODE_PILLARS)
NODE_MODES = tuple(NODE_MODE_TO_SYSTEM.keys())
EDGE_MODES = ("edge-baseline", "edge-mysre", "edge-old-mysre")
# LLM-as-judge is exposed for node modes only; edge uses the count-matrix command.
SUPPORTED_MODES = NODE_MODES
MAX_EVALUATION_ATTEMPTS = 3
PROGRESS_LOG_INTERVAL = 25
RESULT_FLUSH_INTERVAL = 25

logger = logging.getLogger("orchestrator_evaluator")
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )
logger.setLevel(logging.INFO)


def resolve_default_node_evaluator() -> Callable[..., dict[str, Any]]:
    from deepeval_adapter import evaluate_node_row

    return evaluate_node_row


def resolve_default_edge_evaluator() -> Callable[..., dict[str, Any]]:
    from deepeval_adapter import evaluate_edge_row

    return evaluate_edge_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Node AI-judge evaluator; edge evaluation is confusion-matrix-only.",
    )
    parser.add_argument(
        "--mode",
        required=False,
        choices=SUPPORTED_MODES,
        help="Node AI-judge mode.",
    )
    parser.add_argument(
        "--mode-matrix",
        dest="mode_matrix",
        choices=EDGE_MODES,
        help="Build a read-only edge confusion matrix without LLM evaluation.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on node evaluation rows or edge matrix pairs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force reevaluation even if cache is valid.",
    )
    parser.add_argument(
        "--doc-ids",
        nargs="*",
        default=None,
        help="Optional node document filter. Valid only for node modes.",
    )
    parser.add_argument(
        "--synthetic-node-reference-dir",
        type=Path,
        default=SYNTHETIC_NODE_REFERENCE_DIR,
        help="Node reference directory (node modes only).",
    )
    parser.add_argument(
        "--skip-missing-references",
        action="store_true",
        help="Evaluate only runner documents with a synthetic node reference; report skipped IDs.",
    )
    parser.add_argument(
        "--pair-ids",
        nargs="*",
        default=None,
        help="Optional edge pair filter. Valid only with --mode-matrix.",
    )
    args = parser.parse_args()
    validate_args(args)
    return args


def validate_args(args: argparse.Namespace) -> None:
    if bool(args.mode) == bool(args.mode_matrix):
        raise SystemExit("Provide exactly one of --mode or --mode-matrix.")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be >= 1.")
    if args.mode_matrix:
        if args.doc_ids or args.skip_missing_references or args.synthetic_node_reference_dir != SYNTHETIC_NODE_REFERENCE_DIR:
            raise SystemExit("Node reference options are not valid for matrix mode.")
        if args.force:
            raise SystemExit("--force is not valid for matrix mode.")
        return
    if args.mode in NODE_MODES and args.pair_ids:
        raise SystemExit("--pair-ids is only valid for edge matrix modes.")


def canonical_file_key(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return eval_utils.canonical_doc_id(text).lower()


def normalize_text_block(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def normalize_snippets(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [normalize_text_block(item) for item in value if normalize_text_block(item)]
    text = normalize_text_block(value)
    return [text] if text else []


def canonical_pair_lookup_key(source_doc: Any, target_doc: Any) -> str:
    return eval_utils.canonical_pair_key(source_doc, target_doc).lower()


def mode_paths(mode: str) -> tuple[Path | None, Path | None]:
    return (
        eval_utils.EVALUATOR_CACHE_JSONL_PATHS.get(mode),
        eval_utils.EVALUATOR_RESULT_JSON_PATHS.get(mode),
    )


def build_progress_state(*, total_rows: int) -> dict[str, Any]:
    return {
        "rows_total": total_rows,
        "rows_processed": 0,
        "cache_hit_count": 0,
        "evaluated_count": 0,
        "failure_count": 0,
        "stale_count": 0,
        "last_row_key": None,
    }


def should_emit_progress(progress_state: dict[str, Any]) -> bool:
    processed = int(progress_state.get("rows_processed") or 0)
    total = int(progress_state.get("rows_total") or 0)
    if processed <= 0:
        return False
    if processed == 1 or processed == total:
        return True
    if processed % PROGRESS_LOG_INTERVAL == 0:
        return True
    return False


def should_flush_partial_result(progress_state: dict[str, Any]) -> bool:
    processed = int(progress_state.get("rows_processed") or 0)
    total = int(progress_state.get("rows_total") or 0)
    if processed <= 0:
        return False
    if processed == 1 or processed == total:
        return True
    if processed % RESULT_FLUSH_INTERVAL == 0:
        return True
    return False


def log_mode_start(
    *,
    mode: str,
    limit: int | None,
    force: bool,
    doc_ids: list[str] | None = None,
    pair_ids: list[str] | None = None,
) -> None:
    cache_path, result_path = mode_paths(mode)
    logger.info(
        "mode_start mode=%s cache_path=%s result_path=%s limit=%s force=%s doc_ids=%s pair_ids=%s",
        mode,
        cache_path,
        result_path,
        limit,
        force,
        doc_ids or [],
        pair_ids or [],
    )


def log_stage(mode: str, stage: str, **fields: Any) -> None:
    suffix = " ".join(f"{key}={fields[key]}" for key in sorted(fields))
    if suffix:
        logger.info("%s mode=%s %s", stage, mode, suffix)
        return
    logger.info("%s mode=%s", stage, mode)


def log_progress(mode: str, progress_state: dict[str, Any]) -> None:
    logger.info(
        "mode_progress mode=%s processed=%s total=%s cache_hit_count=%s evaluated_count=%s stale_count=%s failure_count=%s last_row_key=%s",
        mode,
        progress_state.get("rows_processed"),
        progress_state.get("rows_total"),
        progress_state.get("cache_hit_count"),
        progress_state.get("evaluated_count"),
        progress_state.get("stale_count"),
        progress_state.get("failure_count"),
        progress_state.get("last_row_key"),
    )


def log_mode_done(mode: str, payload: dict[str, Any], progress_state: dict[str, Any]) -> None:
    summary = payload.get("summary") or {}
    cache_path, result_path = mode_paths(mode)
    logger.info(
        "mode_done mode=%s rows_processed=%s total_rows=%s failed_rows=%s result_path=%s cache_path=%s",
        mode,
        progress_state.get("rows_processed"),
        summary.get("total_rows"),
        summary.get("failed_rows"),
        result_path,
        cache_path,
    )


def log_mode_failure(mode: str, exc: Exception, progress_state: dict[str, Any]) -> None:
    cache_path, result_path = mode_paths(mode)
    logger.error(
        "mode_failed mode=%s rows_total=%s rows_processed=%s cache_path=%s result_path=%s last_row_key=%s error=%s",
        mode,
        progress_state.get("rows_total"),
        progress_state.get("rows_processed"),
        cache_path,
        result_path,
        progress_state.get("last_row_key"),
        exc,
    )


def load_node_runner_outputs(mode: str) -> list[dict[str, Any]]:
    source_dir = NODE_MODE_TO_DIR[mode]
    if not source_dir.exists():
        raise FileNotFoundError(f"Node source directory not found: {source_dir}")

    records_by_doc_id: dict[str, dict[str, Any]] = {}
    duplicate_doc_ids: dict[str, list[str]] = {}
    node_glob_pattern = "*.json" if mode == "node-old-mysre" else "*_node.json"
    for path in sorted(source_dir.glob(node_glob_pattern)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_artifact_path"] = str(path)
        source_file = str(
            payload.get("file_name")
            or payload.get("doc_title")
            or (payload.get("data") or {}).get("metadata", {}).get("title")
            or ""
        ).strip()
        doc_id = (
            canonical_file_key(payload.get("file_name"))
            or canonical_file_key(payload.get("doc_title"))
            or canonical_file_key(payload.get("doc_id"))
            or canonical_file_key((payload.get("data") or {}).get("metadata", {}).get("title"))
            or canonical_file_key(payload.get("node_id"))
        )
        if not doc_id:
            continue
        if doc_id in records_by_doc_id:
            duplicate_doc_ids.setdefault(doc_id, []).append(str(path))
            continue
        records_by_doc_id[doc_id] = payload

    if duplicate_doc_ids:
        fragments: list[str] = []
        for doc_id, paths in sorted(duplicate_doc_ids.items()):
            primary = records_by_doc_id[doc_id].get("_artifact_path")
            all_paths = [str(primary)] + paths if primary else paths
            fragments.append(f"{doc_id}: {', '.join(all_paths)}")
        raise ValueError(
            "Duplicate node runner artifacts detected for the same document: "
            + "; ".join(fragments)
        )

    return list(records_by_doc_id.values())


def load_synthetic_node_references(reference_dir: Path | None = None) -> list[dict[str, Any]]:
    reference_dir = reference_dir or SYNTHETIC_NODE_REFERENCE_DIR
    if not reference_dir.exists():
        raise FileNotFoundError(
            f"Synthetic node reference directory not found: {reference_dir}"
        )

    records: list[dict[str, Any]] = []
    for path in sorted(reference_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_artifact_path"] = str(path)
        payload["_artifact_doc_id"] = path.stem
        records.append(payload)
    if not records:
        raise ValueError(f"No synthetic node reference JSON files found in: {reference_dir}")
    return records


def _node_reference_content(record: dict[str, Any]) -> dict[str, Any]:
    nested = record.get("node")
    return nested if isinstance(nested, dict) else record


def _node_reference_source_file(record: dict[str, Any]) -> str:
    metadata = record.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    content = _node_reference_content(record)
    return str(
        metadata.get("source_file")
        or record.get("source_file")
        or content.get("source_file")
        or ""
    ).strip()


def _node_reference_title(record: dict[str, Any]) -> str:
    content = _node_reference_content(record)
    return str(record.get("title") or content.get("title") or "").strip()


def build_node_reference_lookup(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    collisions: dict[str, list[str]] = {}
    for record in records:
        keys = {
            canonical_file_key(_node_reference_source_file(record)),
            canonical_file_key(_node_reference_title(record)),
            canonical_file_key(record.get("doc_id")),
            canonical_file_key(record.get("_artifact_doc_id")),
        }
        for key in keys:
            if not key:
                continue
            existing = lookup.get(key)
            if existing is None:
                lookup[key] = record
                continue
            if existing is record:
                continue
            collisions.setdefault(key, []).append(
                _node_reference_source_file(record)
                or _node_reference_title(record)
                or str(record.get("doc_id") or record.get("_artifact_doc_id") or key)
            )

    if collisions:
        fragments: list[str] = []
        for key, values in sorted(collisions.items()):
            existing = lookup[key]
            primary = (
                _node_reference_source_file(existing)
                or _node_reference_title(existing)
                or str(existing.get("doc_id") or existing.get("_artifact_doc_id") or key)
            )
            fragments.append(f"{key}: {', '.join([primary] + values)}")
        raise ValueError(
            "Synthetic node reference key collision detected: " + "; ".join(fragments)
        )
    return lookup


def filtered_doc_id_set(doc_ids: list[str] | None) -> set[str] | None:
    if not doc_ids:
        return None
    values = {canonical_file_key(item) for item in doc_ids if canonical_file_key(item)}
    return values or None


def load_node_alias_lookup() -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}
    for record in load_synthetic_node_references():
        doc_id = canonical_file_key(record.get("doc_id") or record.get("_artifact_doc_id"))
        source_file = _node_reference_source_file(record)
        title = _node_reference_title(record)
        payload = {
            "doc_id": doc_id,
            "source_file": source_file,
            "title": title,
        }
        keys = {
            doc_id,
            canonical_file_key(source_file),
            canonical_file_key(title),
            canonical_file_key(f"{title}.pdf") if title else "",
        }
        for key in keys:
            if key:
                lookup.setdefault(key, payload)
    return lookup


def resolve_doc_alias(alias_lookup: dict[str, dict[str, str]], value: Any) -> dict[str, str] | None:
    return alias_lookup.get(canonical_file_key(value))


def source_artifact_base(path_text: str) -> str:
    stem = Path(path_text).stem
    if stem.endswith("_edge"):
        stem = stem[:-5]
    return canonical_file_key(stem)


def candidate_is_preferred_source(record: dict[str, Any]) -> bool:
    artifact_base = source_artifact_base(str(record.get("_artifact_path") or ""))
    source_key = canonical_file_key(record.get("source_doc"))
    return bool(artifact_base and source_key and artifact_base == source_key)


def edge_runner_records_equivalent(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_cmp = {
        "pair_doc": str(left.get("pair_doc") or "").strip(),
        "source_doc": str(left.get("source_doc") or "").strip(),
        "target_doc": str(left.get("target_doc") or "").strip(),
        "evaluations": left.get("evaluations") or {},
        "resolved_source_doc_id": str(left.get("resolved_source_doc_id") or "").strip(),
        "resolved_target_doc_id": str(left.get("resolved_target_doc_id") or "").strip(),
    }
    right_cmp = {
        "pair_doc": str(right.get("pair_doc") or "").strip(),
        "source_doc": str(right.get("source_doc") or "").strip(),
        "target_doc": str(right.get("target_doc") or "").strip(),
        "evaluations": right.get("evaluations") or {},
        "resolved_source_doc_id": str(right.get("resolved_source_doc_id") or "").strip(),
        "resolved_target_doc_id": str(right.get("resolved_target_doc_id") or "").strip(),
    }
    return left_cmp == right_cmp


def select_edge_runner_candidate(
    pair_key: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(candidates) == 1:
        return candidates[0]

    preferred = [item for item in candidates if candidate_is_preferred_source(item)]
    if len(preferred) == 1:
        return preferred[0]
    if len(preferred) > 1:
        if all(edge_runner_records_equivalent(preferred[0], item) for item in preferred[1:]):
            return preferred[0]
        details = ", ".join(str(item.get("_artifact_path") or "") for item in preferred)
        raise ValueError(
            f"Conflicting preferred edge runner artifacts detected for pair_key={pair_key}: {details}"
        )

    if all(edge_runner_records_equivalent(candidates[0], item) for item in candidates[1:]):
        return candidates[0]

    details = ", ".join(str(item.get("_artifact_path") or "") for item in candidates)
    raise ValueError(
        f"Conflicting edge runner artifacts detected for pair_key={pair_key}: {details}"
    )


def load_edge_runner_outputs(
    mode: str,
    *,
    alias_lookup: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    source_dir = EDGE_MODE_TO_DIR[mode]
    system = EDGE_MODE_TO_SYSTEM[mode]
    if not source_dir.exists():
        raise FileNotFoundError(f"Edge source directory not found: {source_dir}")

    grouped_candidates: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(source_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = [payload] if isinstance(payload, dict) else payload if isinstance(payload, list) else []
        if not items:
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            normalized = eval_utils.normalize_edge_runner_record(item, system)
            normalized["_artifact_path"] = str(path)
            source_alias = resolve_doc_alias(alias_lookup, normalized.get("source_doc"))
            target_alias = resolve_doc_alias(alias_lookup, normalized.get("target_doc"))
            normalized["resolved_source_doc_id"] = str(
                (source_alias or {}).get("doc_id") or canonical_file_key(normalized.get("source_doc"))
            ).strip()
            normalized["resolved_target_doc_id"] = str(
                (target_alias or {}).get("doc_id") or canonical_file_key(normalized.get("target_doc"))
            ).strip()
            pair_key = eval_utils.canonical_pair_key(
                normalized["resolved_source_doc_id"],
                normalized["resolved_target_doc_id"],
            )
            if not pair_key.strip():
                continue
            grouped_candidates.setdefault(pair_key, []).append(normalized)

    resolved: list[dict[str, Any]] = []
    for pair_key in sorted(grouped_candidates.keys()):
        resolved.append(select_edge_runner_candidate(pair_key, grouped_candidates[pair_key]))
    return resolved


def load_synthetic_edge_references() -> list[dict[str, Any]]:
    if not SYNTHETIC_EDGE_REFERENCE_DIR.exists():
        raise FileNotFoundError(
            f"Synthetic edge reference directory not found: {SYNTHETIC_EDGE_REFERENCE_DIR}"
        )

    records: list[dict[str, Any]] = []
    for path in sorted(SYNTHETIC_EDGE_REFERENCE_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_artifact_path"] = str(path)
        records.append(payload)
    return records


def build_edge_reference_lookup(
    records: list[dict[str, Any]],
    *,
    alias_lookup: dict[str, dict[str, str]],
) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    collisions: dict[str, list[str]] = {}
    for record in records:
        source_doc_id = canonical_file_key(record.get("source_doc_id"))
        target_doc_id = canonical_file_key(record.get("target_doc_id"))
        pair_key = eval_utils.canonical_pair_key(source_doc_id, target_doc_id)
        if not pair_key.strip():
            continue

        source_alias = (
            resolve_doc_alias(alias_lookup, record.get("source_doc"))
            or resolve_doc_alias(alias_lookup, source_doc_id)
            or resolve_doc_alias(alias_lookup, (record.get("metadata") or {}).get("source_file_pair", [None])[0])
        )
        target_alias = (
            resolve_doc_alias(alias_lookup, record.get("target_doc"))
            or resolve_doc_alias(alias_lookup, target_doc_id)
            or resolve_doc_alias(alias_lookup, (record.get("metadata") or {}).get("source_file_pair", [None, None])[1])
        )
        enriched = dict(record)
        enriched["resolved_source_doc_id"] = source_doc_id
        enriched["resolved_target_doc_id"] = target_doc_id
        enriched["resolved_source_label"] = str(
            (source_alias or {}).get("source_file")
            or (source_alias or {}).get("title")
            or record.get("source_doc")
            or ""
        ).strip()
        enriched["resolved_target_label"] = str(
            (target_alias or {}).get("source_file")
            or (target_alias or {}).get("title")
            or record.get("target_doc")
            or ""
        ).strip()

        existing = lookup.get(pair_key)
        if existing is None:
            lookup[pair_key] = enriched
            continue
        if existing == enriched:
            continue
        collisions.setdefault(pair_key, []).append(str(record.get("_artifact_path") or pair_key))

    if collisions:
        fragments: list[str] = []
        for pair_key, values in sorted(collisions.items()):
            primary = str((lookup[pair_key] or {}).get("_artifact_path") or pair_key)
            fragments.append(f"{pair_key}: {', '.join([primary] + values)}")
        raise ValueError("Synthetic edge reference collision detected: " + "; ".join(fragments))
    return lookup


def filtered_pair_id_set(pair_ids: list[str] | None) -> set[str] | None:
    if not pair_ids:
        return None
    values = {str(item or "").strip() for item in pair_ids if str(item or "").strip()}
    return values or None


def select_edge_runner_records(
    *,
    runner_records: list[dict[str, Any]],
    reference_lookup: dict[str, dict[str, Any]],
    pair_filters: set[str] | None,
    pair_limit: int | None,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    missing_references: list[str] = []

    for record in runner_records:
        pair_key = eval_utils.canonical_pair_key(
            record.get("resolved_source_doc_id"),
            record.get("resolved_target_doc_id"),
        )
        reference = reference_lookup.get(pair_key)
        if reference is None:
            missing_references.append(str(record.get("pair_doc") or pair_key))
            continue

        edge_ref_id = str(reference.get("edge_ref_id") or "").strip()
        if pair_filters and edge_ref_id not in pair_filters:
            continue

        selected.append(record)
        if pair_limit is not None and len(selected) >= pair_limit:
            break

    if missing_references:
        unique_missing = ", ".join(sorted(set(missing_references)))
        raise ValueError(f"Missing synthetic edge reference for runner outputs: {unique_missing}")

    return selected


def collect_completed_edge_pairs(records: list[dict[str, Any]]) -> tuple[dict[str, set[str]], set[str]]:
    pillar_index: dict[str, set[str]] = {}
    for record in records:
        edge_ref_id = str(record.get("edge_ref_id") or "").strip()
        pillar = str(record.get("pillar") or "").strip().lower()
        if not edge_ref_id or pillar not in NODE_PILLAR_SET:
            continue
        pillar_index.setdefault(edge_ref_id, set()).add(pillar)

    completed_pair_ids = {
        edge_ref_id
        for edge_ref_id, pillars in pillar_index.items()
        if pillars >= NODE_PILLAR_SET
    }
    return pillar_index, completed_pair_ids


def merge_edge_records(
    existing_records: list[dict[str, Any]],
    new_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged_lookup = build_edge_record_lookup(existing_records)
    for record in new_records:
        row_key = eval_utils.build_edge_row_key(
            record.get("system"),
            record.get("edge_ref_id"),
            record.get("pillar"),
        )
        merged_lookup[row_key] = record

    return sorted(
        merged_lookup.values(),
        key=lambda item: (
            str(item.get("edge_ref_id") or ""),
            str(item.get("pillar") or ""),
        ),
    )


def select_edge_runner_records_with_resume(
    *,
    runner_records: list[dict[str, Any]],
    reference_lookup: dict[str, dict[str, Any]],
    pair_filters: set[str] | None,
    pair_limit: int | None,
    completed_pair_ids: set[str],
    force: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eligible_records: list[tuple[str, dict[str, Any]]] = []
    uncovered_records: list[tuple[str, dict[str, Any]]] = []
    missing_references: list[str] = []

    for record in runner_records:
        pair_key = eval_utils.canonical_pair_key(
            record.get("resolved_source_doc_id"),
            record.get("resolved_target_doc_id"),
        )
        reference = reference_lookup.get(pair_key)
        if reference is None:
            missing_references.append(str(record.get("pair_doc") or pair_key))
            continue

        edge_ref_id = str(reference.get("edge_ref_id") or "").strip()
        if pair_filters and edge_ref_id not in pair_filters:
            continue

        eligible_records.append((edge_ref_id, record))
        if edge_ref_id not in completed_pair_ids:
            uncovered_records.append((edge_ref_id, record))

    if missing_references:
        unique_missing = ", ".join(sorted(set(missing_references)))
        raise ValueError(f"Missing synthetic edge reference for runner outputs: {unique_missing}")

    if pair_filters:
        resume_mode = "explicit_pair_ids"
        queue = eligible_records
    elif force:
        resume_mode = "force_subset"
        queue = eligible_records
    else:
        resume_mode = "uncovered_pair"
        queue = uncovered_records

    selected_queue = queue[:pair_limit] if pair_limit is not None else list(queue)
    selected_records = [record for _, record in selected_queue]
    selected_pair_ids = [edge_ref_id for edge_ref_id, _ in selected_queue]
    eligible_pair_ids = {edge_ref_id for edge_ref_id, _ in eligible_records}

    return selected_records, {
        "resume_mode": resume_mode,
        "completed_pairs": len(eligible_pair_ids & completed_pair_ids),
        "remaining_pairs": max(len(queue) - len(selected_records), 0),
        "selected_pairs": len(selected_records),
        "selected_pair_ids": selected_pair_ids,
        "eligible_pairs": len(eligible_records),
        "uncovered_pairs": len(uncovered_records),
    }


def flatten_node_rows(
    *,
    system: str,
    runner_records: list[dict[str, Any]],
    reference_lookup: dict[str, dict[str, Any]],
    doc_filters: set[str] | None,
    skip_missing_references: bool = False,
    missing_reference_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing_references: list[str] = []

    for record in runner_records:
        metadata_title = (record.get("data") or {}).get("metadata", {}).get("title")
        source_file = str(
            record.get("file_name")
            or record.get("doc_title")
            or metadata_title
            or ""
        ).strip()
        doc_id = (
            canonical_file_key(record.get("file_name"))
            or canonical_file_key(record.get("doc_title"))
            or canonical_file_key(record.get("doc_id"))
            or canonical_file_key(metadata_title)
            or canonical_file_key(record.get("node_id"))
        )
        if not doc_id:
            continue
        if doc_filters and doc_id not in doc_filters:
            continue

        reference = reference_lookup.get(doc_id)
        if reference is None:
            missing_references.append(source_file or doc_id)
            continue

        runner_pillars = ((record.get("data") or {}).get("pillars") or {})
        reference_node = reference.get("node") or reference
        reference_pillars = reference_node.get("pillars") or {}
        reference_snippet_map = reference_node.get("evidence_snippets") or {}

        reference_source_file = str(
            (reference.get("metadata") or {}).get("source_file")
            or reference.get("source_file")
            or reference.get("_artifact_doc_id")
            or reference_node.get("title")
            or source_file
        ).strip()

        for pillar in NODE_PILLARS:
            rows.append(
                {
                    "system": system,
                    "doc_id": doc_id,
                    "source_file": source_file or reference_source_file,
                    "pillar": pillar,
                    "runner_output": normalize_text_block(runner_pillars.get(pillar)),
                    "reference_output": normalize_text_block(reference_pillars.get(pillar)),
                    "reference_snippets": normalize_snippets(reference_snippet_map.get(pillar)),
                }
            )

    if missing_references and missing_reference_ids is not None:
        missing_reference_ids.extend(sorted(set(missing_references)))
    if missing_references and not skip_missing_references:
        unique_missing = ", ".join(sorted(set(missing_references)))
        raise ValueError(f"Missing synthetic node reference for runner outputs: {unique_missing}")

    return rows


def flatten_edge_rows(
    *,
    system: str,
    runner_records: list[dict[str, Any]],
    reference_lookup: dict[str, dict[str, Any]],
    pair_filters: set[str] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing_references: list[str] = []

    for record in runner_records:
        pair_key = eval_utils.canonical_pair_key(
            record.get("resolved_source_doc_id"),
            record.get("resolved_target_doc_id"),
        )
        reference = reference_lookup.get(pair_key)
        if reference is None:
            missing_references.append(str(record.get("pair_doc") or pair_key))
            continue

        edge_ref_id = str(reference.get("edge_ref_id") or "").strip()
        if pair_filters and edge_ref_id not in pair_filters:
            continue

        evaluations = record.get("evaluations") or {}
        reference_evaluations = reference.get("evaluations") or {}
        supporting_evidence = reference.get("supporting_evidence") or {}

        pair_doc = str(record.get("pair_doc") or "").strip()
        source_doc_id = str(reference.get("resolved_source_doc_id") or "").strip()
        target_doc_id = str(reference.get("resolved_target_doc_id") or "").strip()
        if not pair_doc:
            pair_doc = (
                f"{reference.get('resolved_source_label') or reference.get('source_doc')} -> "
                f"{reference.get('resolved_target_label') or reference.get('target_doc')}"
            ).strip()

        for pillar in NODE_PILLARS:
            runner_eval = evaluations.get(pillar) or {}
            reference_eval = reference_evaluations.get(pillar) or {}
            evidence = supporting_evidence.get(pillar) or {}
            rows.append(
                {
                    "system": system,
                    "edge_ref_id": edge_ref_id,
                    "pair_doc": pair_doc,
                    "source_doc_id": source_doc_id,
                    "target_doc_id": target_doc_id,
                    "pillar": pillar,
                    "runner_has_edge": int(runner_eval.get("has_edge", 0) or 0),
                    "runner_reasoning": normalize_text_block(runner_eval.get("reasoning")),
                    "reference_has_edge": int(reference_eval.get("has_edge", 0) or 0),
                    "reference_reasoning": normalize_text_block(reference_eval.get("reasoning")),
                    "source_snippets": normalize_snippets(evidence.get("source_snippets")),
                    "target_snippets": normalize_snippets(evidence.get("target_snippets")),
                }
            )

    if missing_references:
        unique_missing = ", ".join(sorted(set(missing_references)))
        raise ValueError(f"Missing synthetic edge reference for runner outputs: {unique_missing}")

    return rows


def build_record_lookup(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for record in records:
        row_key = eval_utils.build_node_row_key(
            record.get("system"),
            record.get("doc_id"),
            record.get("pillar"),
        )
        lookup[row_key] = record
    return lookup


def build_edge_record_lookup(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for record in records:
        row_key = eval_utils.build_edge_row_key(
            record.get("system"),
            record.get("edge_ref_id"),
            record.get("pillar"),
        )
        lookup[row_key] = record
    return lookup


def collect_record_models(records: list[dict[str, Any]], field_name: str) -> str | list[str] | None:
    models = sorted(
        {
            str(record.get(field_name) or "").strip()
            for record in records
            if str(record.get(field_name) or "").strip()
        }
    )
    if not models:
        return None
    if len(models) == 1:
        return models[0]
    return models


def cached_record_matches_row(
    cached_record: dict[str, Any] | None,
    row: dict[str, Any],
    expected_input_hash: str,
) -> bool:
    if not isinstance(cached_record, dict):
        return False
    if cached_record.get("status") != "success":
        return False
    if cached_record.get("judge_correctness_score") is None:
        return False
    if cached_record.get("judge_faithfulness_score") is None:
        return False
    cached_hash = eval_utils.build_node_input_hash(
        system=cached_record.get("system"),
        doc_id=cached_record.get("doc_id"),
        pillar=cached_record.get("pillar"),
        runner_output=cached_record.get("runner_output"),
        reference_output=cached_record.get("reference_output"),
        reference_snippets=cached_record.get("reference_snippets"),
    )
    if cached_hash != expected_input_hash:
        return False
    return (
        str(cached_record.get("source_file") or "").strip()
        == str(row.get("source_file") or "").strip()
    )


def evaluate_node_rows(
    *,
    mode: str,
    rows: list[dict[str, Any]],
    force: bool,
    evaluator_fn: Callable[..., dict[str, Any]],
    progress_callback: Callable[[list[dict[str, Any]], dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    cache_by_row = eval_utils.load_mode_runtime_cache(mode)
    previous_payload = eval_utils.load_mode_result_payload(
        mode,
        default={"metadata": {}, "summary": {}, "records": [], "grouped_view": {}},
    )
    previous_records = build_record_lookup(previous_payload.get("records") or [])

    records: list[dict[str, Any]] = []
    progress_state = build_progress_state(total_rows=len(rows))
    for row in rows:
        row_key = eval_utils.build_node_row_key(
            row["system"],
            row["doc_id"],
            row["pillar"],
        )
        input_hash = eval_utils.build_node_input_hash(
            system=row["system"],
            doc_id=row["doc_id"],
            pillar=row["pillar"],
            runner_output=row["runner_output"],
            reference_output=row["reference_output"],
            reference_snippets=row["reference_snippets"],
        )

        cached_entry = cache_by_row.get(row_key)
        cached_record = previous_records.get(row_key)
        cache_is_stale = cached_entry is not None and eval_utils.is_cache_entry_stale(
            cached_entry,
            input_hash,
        )
        can_reuse = (
            not force
            and cached_entry is not None
            and not cache_is_stale
            and cached_entry.get("status") == "success"
            and cached_record is not None
            and cached_record_matches_row(cached_record, row, input_hash)
        )
        if can_reuse:
            records.append(cached_record)
            progress_state["rows_processed"] += 1
            progress_state["cache_hit_count"] += 1
            progress_state["last_row_key"] = row_key
            if progress_callback is not None:
                progress_callback(records, dict(progress_state))
            continue
        if cached_entry is not None:
            progress_state["stale_count"] += 1

        result = evaluate_with_retry(
            mode=mode,
            row_key=row_key,
            input_hash=input_hash,
            row=row,
            start_attempt=derive_start_attempt(cached_entry),
            evaluator_fn=evaluator_fn,
        )
        records.append(result)
        progress_state["rows_processed"] += 1
        progress_state["evaluated_count"] += 1
        progress_state["last_row_key"] = row_key
        if result.get("status") != "success":
            progress_state["failure_count"] += 1
        if progress_callback is not None:
            progress_callback(records, dict(progress_state))
    return records


def derive_start_attempt(cache_entry: dict[str, Any] | None) -> int:
    if not isinstance(cache_entry, dict):
        return 1
    attempt = cache_entry.get("attempt")
    if isinstance(attempt, int) and attempt >= 1:
        return attempt + 1
    return 1


def evaluate_with_retry(
    *,
    mode: str,
    row_key: str,
    input_hash: str,
    row: dict[str, Any],
    start_attempt: int,
    evaluator_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    last_result: dict[str, Any] | None = None
    attempt = start_attempt
    while attempt < start_attempt + MAX_EVALUATION_ATTEMPTS:
        eval_utils.append_mode_runtime_cache_entry(
            mode,
            {
                "row_key": row_key,
                "input_hash": input_hash,
                "status": "running",
                "attempt": attempt,
                "error": None,
            },
        )
        try:
            result = evaluator_fn(
                system=row["system"],
                doc_id=row["doc_id"],
                source_file=row["source_file"],
                pillar=row["pillar"],
                runner_output=row["runner_output"],
                reference_output=row["reference_output"],
                reference_snippets=row["reference_snippets"],
            )
        except Exception as exc:  # noqa: BLE001
            result = {
                "status": "failed",
                "system": row["system"],
                "doc_id": row["doc_id"],
                "source_file": row["source_file"],
                "pillar": row["pillar"],
                "runner_output": row["runner_output"],
                "reference_output": row["reference_output"],
                "reference_snippets": row["reference_snippets"],
                "judge_correctness_score": None,
                "judge_faithfulness_score": None,
                "judge_label": "fail",
                "judge_reason": "",
                "error": str(exc),
            }
        final_status = "success" if result.get("status") == "success" else "failed"
        eval_utils.append_mode_runtime_cache_entry(
            mode,
            {
                "row_key": row_key,
                "input_hash": input_hash,
                "status": final_status,
                "attempt": attempt,
                "error": result.get("error"),
            },
        )
        last_result = result
        if final_status == "success":
            return result
        attempt += 1

    if last_result is None:
        raise RuntimeError(f"Node evaluation did not produce a result for row_key={row_key}")
    return last_result


def build_node_grouped_view(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, Any] = {}
    sorted_records = sorted(
        records,
        key=lambda item: (
            str(item.get("doc_id") or ""),
            str(item.get("pillar") or ""),
        ),
    )
    for record in sorted_records:
        doc_id = str(record.get("doc_id") or "").strip()
        if not doc_id:
            continue
        bucket = grouped.setdefault(
            doc_id,
            {
                "source_file": str(record.get("source_file") or "").strip(),
                "pillars": {},
            },
        )
        bucket["pillars"][str(record.get("pillar") or "").strip()] = {
            "status": record.get("status"),
            "runner_output": record.get("runner_output"),
            "reference_output": record.get("reference_output"),
            "reference_snippets": record.get("reference_snippets"),
            "judge_correctness_score": record.get("judge_correctness_score"),
            "judge_faithfulness_score": record.get("judge_faithfulness_score"),
            "judge_label": record.get("judge_label"),
            "judge_reason": record.get("judge_reason"),
            "error": record.get("error"),
        }
    return grouped


def build_node_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_rows = len(records)
    grouped_doc_ids = {str(record.get("doc_id") or "").strip() for record in records if record.get("doc_id")}
    evaluated_records = [
        record
        for record in records
        if record.get("status") == "success"
        and record.get("judge_correctness_score") is not None
        and record.get("judge_faithfulness_score") is not None
    ]
    failed_rows = sum(1 for record in records if record.get("status") == "failed")
    pass_count = sum(1 for record in evaluated_records if record.get("judge_label") == "pass")
    correctness_scores = [
        float(record["judge_correctness_score"])
        for record in evaluated_records
    ]
    faithfulness_scores = [
        float(record["judge_faithfulness_score"])
        for record in evaluated_records
    ]
    evaluated_rows = len(evaluated_records)
    return {
        "total_documents": len(grouped_doc_ids),
        "total_rows": total_rows,
        "evaluated_rows": evaluated_rows,
        "failed_rows": failed_rows,
        "mean_correctness_score": round(mean(correctness_scores), 6) if correctness_scores else None,
        "mean_faithfulness_score": round(mean(faithfulness_scores), 6) if faithfulness_scores else None,
        "pass_rate": round(pass_count / evaluated_rows, 6) if evaluated_rows else None,
    }


def build_node_result_payload(
    *,
    mode: str,
    records: list[dict[str, Any]],
    limit: int | None,
    force: bool,
    doc_ids: list[str] | None,
    result_status: str = "success",
    rows_processed: int | None = None,
    rows_total: int | None = None,
    last_row_key: str | None = None,
    reference_directory: Path | None = None,
    reference_file_count: int = 0,
    matched_reference_document_count: int = 0,
    skipped_reference_ids: list[str] | None = None,
) -> dict[str, Any]:
    grouped_view = build_node_grouped_view(records)
    summary = build_node_summary(records)
    return {
        "metadata": {
            "mode": mode,
            "system": NODE_MODE_TO_SYSTEM[mode],
            "reference_type": NODE_REFERENCE_TYPE,
            "generated_at": eval_utils.now_iso(),
            "limit": limit,
            "force": force,
            "doc_ids": doc_ids or [],
            "result_status": result_status,
            "model_llm": collect_record_models(records, "judge_model_llm"),
            "rows_processed": rows_processed,
            "rows_total": rows_total,
            "last_row_key": last_row_key,
            "reference_scope": {
                "directory": str(reference_directory) if reference_directory else str(SYNTHETIC_NODE_REFERENCE_DIR),
                "reference_files": reference_file_count,
                "matched_documents": matched_reference_document_count,
                "documents_in_result": len(grouped_view),
                "skipped_missing_reference_doc_ids": sorted(set(skipped_reference_ids or [])),
            },
        },
        "summary": summary,
        "records": records,
        "grouped_view": grouped_view,
    }


def run_node_mode(
    *,
    mode: str,
    limit: int | None,
    force: bool,
    doc_ids: list[str] | None,
    synthetic_node_reference_dir: Path = SYNTHETIC_NODE_REFERENCE_DIR,
    skip_missing_references: bool = False,
    evaluator_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if evaluator_fn is None:
        evaluator_fn = resolve_default_node_evaluator()
    system = NODE_MODE_TO_SYSTEM[mode]
    eval_utils.ensure_evaluator_output_dirs()
    log_mode_start(mode=mode, limit=limit, force=force, doc_ids=doc_ids)

    records: list[dict[str, Any]] = []
    skipped_reference_ids: list[str] = []
    matched_document_count = 0
    reference_file_count = 0
    progress_state = build_progress_state(total_rows=0)
    try:
        runner_records = load_node_runner_outputs(mode)
        log_stage(mode, "load_runner_outputs", count=len(runner_records), system=system)
        synthetic_refs = load_synthetic_node_references(synthetic_node_reference_dir)
        reference_file_count = len(synthetic_refs)
        log_stage(mode, "load_synthetic_references", count=len(synthetic_refs))
        reference_lookup = build_node_reference_lookup(synthetic_refs)
        log_stage(mode, "reference_lookup_ready", count=len(reference_lookup))
        rows = flatten_node_rows(
            system=system,
            runner_records=runner_records,
            reference_lookup=reference_lookup,
            doc_filters=filtered_doc_id_set(doc_ids),
            skip_missing_references=skip_missing_references,
            missing_reference_ids=skipped_reference_ids,
        )
        if skipped_reference_ids:
            logger.warning(
                "node_reference_scope mode=%s matched_documents=%s skipped_missing_reference=%s skipped_doc_ids=%s",
                mode,
                len({row["doc_id"] for row in rows}),
                len(skipped_reference_ids),
                ",".join(skipped_reference_ids),
            )
        matched_document_count = len({row["doc_id"] for row in rows})
        if skip_missing_references and matched_document_count == 0:
            raise ValueError("No runner documents matched the available synthetic node references.")
        log_stage(mode, "flatten_rows", count=len(rows))
        if limit is not None:
            rows = rows[:limit]
            log_stage(mode, "limit_applied", count=len(rows), limit=limit)
        progress_state = build_progress_state(total_rows=len(rows))

        def on_progress(current_records: list[dict[str, Any]], current_state: dict[str, Any]) -> None:
            nonlocal records, progress_state
            records = list(current_records)
            progress_state = dict(current_state)
            if should_emit_progress(progress_state):
                log_progress(mode, progress_state)
            if should_flush_partial_result(progress_state):
                partial_payload = build_node_result_payload(
                    mode=mode,
                    records=records,
                    limit=limit,
                    force=force,
                    doc_ids=doc_ids,
                    result_status="running",
                    rows_processed=progress_state.get("rows_processed"),
                    rows_total=progress_state.get("rows_total"),
                    last_row_key=progress_state.get("last_row_key"),
                    reference_directory=synthetic_node_reference_dir,
                    reference_file_count=reference_file_count,
                    matched_reference_document_count=matched_document_count,
                    skipped_reference_ids=skipped_reference_ids,
                )
                eval_utils.write_mode_result_payload(mode, partial_payload)
                log_stage(
                    mode,
                    "result_flush",
                    rows_processed=progress_state.get("rows_processed"),
                    status="running",
                )

        records = evaluate_node_rows(
            mode=mode,
            rows=rows,
            force=force,
            evaluator_fn=evaluator_fn,
            progress_callback=on_progress,
        )
        payload = build_node_result_payload(
            mode=mode,
            records=records,
            limit=limit,
            force=force,
            doc_ids=doc_ids,
            result_status="success",
            rows_processed=progress_state.get("rows_processed"),
            rows_total=progress_state.get("rows_total"),
            last_row_key=progress_state.get("last_row_key"),
            reference_directory=synthetic_node_reference_dir,
            reference_file_count=reference_file_count,
            matched_reference_document_count=matched_document_count,
            skipped_reference_ids=skipped_reference_ids,
        )
        eval_utils.write_mode_result_payload(mode, payload)
        log_stage(mode, "result_flush", rows_processed=progress_state.get("rows_processed"), status="success")
        log_mode_done(mode, payload, progress_state)
        return payload
    except Exception as exc:
        payload = build_node_result_payload(
            mode=mode,
            records=records,
            limit=limit,
            force=force,
            doc_ids=doc_ids,
            result_status="failed",
            rows_processed=progress_state.get("rows_processed"),
            rows_total=progress_state.get("rows_total"),
            last_row_key=progress_state.get("last_row_key"),
            reference_directory=synthetic_node_reference_dir,
            reference_file_count=reference_file_count,
            matched_reference_document_count=matched_document_count,
            skipped_reference_ids=skipped_reference_ids,
        )
        eval_utils.write_mode_result_payload(mode, payload)
        log_stage(mode, "result_flush", rows_processed=progress_state.get("rows_processed"), status="failed")
        log_mode_failure(mode, exc, progress_state)
        raise


def cached_edge_record_matches_row(
    cached_record: dict[str, Any] | None,
    row: dict[str, Any],
    expected_input_hash: str,
) -> bool:
    if not isinstance(cached_record, dict):
        return False
    if cached_record.get("status") != "success":
        return False
    if cached_record.get("judge_correctness_score") is None:
        return False
    if cached_record.get("judge_faithfulness_score") is None:
        return False
    cached_hash = eval_utils.build_edge_input_hash(
        system=cached_record.get("system"),
        edge_ref_id=cached_record.get("edge_ref_id"),
        pillar=cached_record.get("pillar"),
        runner_has_edge=cached_record.get("runner_has_edge"),
        runner_reasoning=cached_record.get("runner_reasoning"),
        reference_has_edge=cached_record.get("reference_has_edge"),
        reference_reasoning=cached_record.get("reference_reasoning"),
        source_snippets=cached_record.get("source_snippets"),
        target_snippets=cached_record.get("target_snippets"),
    )
    if cached_hash != expected_input_hash:
        return False
    return (
        str(cached_record.get("pair_doc") or "").strip()
        == str(row.get("pair_doc") or "").strip()
        and str(cached_record.get("source_doc_id") or "").strip()
        == str(row.get("source_doc_id") or "").strip()
        and str(cached_record.get("target_doc_id") or "").strip()
        == str(row.get("target_doc_id") or "").strip()
    )


def evaluate_edge_rows(
    *,
    mode: str,
    rows: list[dict[str, Any]],
    force: bool,
    evaluator_fn: Callable[..., dict[str, Any]],
    progress_callback: Callable[[list[dict[str, Any]], dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    cache_by_row = eval_utils.load_mode_runtime_cache(mode)
    previous_payload = eval_utils.load_mode_result_payload(
        mode,
        default={"metadata": {}, "summary": {}, "records": [], "grouped_view": {}},
    )
    previous_records = build_edge_record_lookup(previous_payload.get("records") or [])

    records: list[dict[str, Any]] = []
    progress_state = build_progress_state(total_rows=len(rows))
    for row in rows:
        row_key = eval_utils.build_edge_row_key(
            row["system"],
            row["edge_ref_id"],
            row["pillar"],
        )
        input_hash = eval_utils.build_edge_input_hash(
            system=row["system"],
            edge_ref_id=row["edge_ref_id"],
            pillar=row["pillar"],
            runner_has_edge=row["runner_has_edge"],
            runner_reasoning=row["runner_reasoning"],
            reference_has_edge=row["reference_has_edge"],
            reference_reasoning=row["reference_reasoning"],
            source_snippets=row["source_snippets"],
            target_snippets=row["target_snippets"],
        )

        cached_entry = cache_by_row.get(row_key)
        cached_record = previous_records.get(row_key)
        cache_is_stale = cached_entry is not None and eval_utils.is_cache_entry_stale(
            cached_entry,
            input_hash,
        )
        can_reuse = (
            not force
            and cached_entry is not None
            and not cache_is_stale
            and cached_entry.get("status") == "success"
            and cached_record is not None
            and cached_edge_record_matches_row(cached_record, row, input_hash)
        )
        if can_reuse:
            records.append(cached_record)
            progress_state["rows_processed"] += 1
            progress_state["cache_hit_count"] += 1
            progress_state["last_row_key"] = row_key
            if progress_callback is not None:
                progress_callback(records, dict(progress_state))
            continue
        if cached_entry is not None:
            progress_state["stale_count"] += 1

        result = evaluate_edge_with_retry(
            mode=mode,
            row_key=row_key,
            input_hash=input_hash,
            row=row,
            start_attempt=derive_start_attempt(cached_entry),
            evaluator_fn=evaluator_fn,
        )
        records.append(result)
        progress_state["rows_processed"] += 1
        progress_state["evaluated_count"] += 1
        progress_state["last_row_key"] = row_key
        if result.get("status") != "success":
            progress_state["failure_count"] += 1
        if progress_callback is not None:
            progress_callback(records, dict(progress_state))
    return records


def evaluate_edge_with_retry(
    *,
    mode: str,
    row_key: str,
    input_hash: str,
    row: dict[str, Any],
    start_attempt: int,
    evaluator_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    last_result: dict[str, Any] | None = None
    attempt = start_attempt
    while attempt < start_attempt + MAX_EVALUATION_ATTEMPTS:
        eval_utils.append_mode_runtime_cache_entry(
            mode,
            {
                "row_key": row_key,
                "input_hash": input_hash,
                "status": "running",
                "attempt": attempt,
                "error": None,
            },
        )
        try:
            result = evaluator_fn(
                system=row["system"],
                edge_ref_id=row["edge_ref_id"],
                pair_doc=row["pair_doc"],
                source_doc_id=row["source_doc_id"],
                target_doc_id=row["target_doc_id"],
                pillar=row["pillar"],
                runner_has_edge=row["runner_has_edge"],
                runner_reasoning=row["runner_reasoning"],
                reference_has_edge=row["reference_has_edge"],
                reference_reasoning=row["reference_reasoning"],
                source_snippets=row["source_snippets"],
                target_snippets=row["target_snippets"],
            )
        except Exception as exc:  # noqa: BLE001
            result = {
                "status": "failed",
                "system": row["system"],
                "edge_ref_id": row["edge_ref_id"],
                "pair_doc": row["pair_doc"],
                "source_doc_id": row["source_doc_id"],
                "target_doc_id": row["target_doc_id"],
                "pillar": row["pillar"],
                "runner_has_edge": row["runner_has_edge"],
                "reference_has_edge": row["reference_has_edge"],
                "confusion_class": "unknown",
                "runner_reasoning": row["runner_reasoning"],
                "reference_reasoning": row["reference_reasoning"],
                "source_snippets": row["source_snippets"],
                "target_snippets": row["target_snippets"],
                "judge_correctness_score": None,
                "judge_faithfulness_score": None,
                "judge_label": "fail",
                "judge_reason": "",
                "error": str(exc),
            }
            if row["runner_has_edge"] == 1 and row["reference_has_edge"] == 1:
                result["confusion_class"] = "TP"
            elif row["runner_has_edge"] == 1 and row["reference_has_edge"] == 0:
                result["confusion_class"] = "FP"
            elif row["runner_has_edge"] == 0 and row["reference_has_edge"] == 1:
                result["confusion_class"] = "FN"
            else:
                result["confusion_class"] = "TN"
        final_status = "success" if result.get("status") == "success" else "failed"
        eval_utils.append_mode_runtime_cache_entry(
            mode,
            {
                "row_key": row_key,
                "input_hash": input_hash,
                "status": final_status,
                "attempt": attempt,
                "error": result.get("error"),
            },
        )
        last_result = result
        if final_status == "success":
            return result
        attempt += 1

    if last_result is None:
        raise RuntimeError(f"Edge evaluation did not produce a result for row_key={row_key}")
    return last_result


def build_edge_grouped_view(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, Any] = {}
    sorted_records = sorted(
        records,
        key=lambda item: (
            str(item.get("edge_ref_id") or ""),
            str(item.get("pillar") or ""),
        ),
    )
    for record in sorted_records:
        edge_ref_id = str(record.get("edge_ref_id") or "").strip()
        if not edge_ref_id:
            continue
        bucket = grouped.setdefault(
            edge_ref_id,
            {
                "pair_doc": str(record.get("pair_doc") or "").strip(),
                "source_doc_id": str(record.get("source_doc_id") or "").strip(),
                "target_doc_id": str(record.get("target_doc_id") or "").strip(),
                "pillars": {},
            },
        )
        bucket["pillars"][str(record.get("pillar") or "").strip()] = {
            "status": record.get("status"),
            "runner_has_edge": record.get("runner_has_edge"),
            "reference_has_edge": record.get("reference_has_edge"),
            "confusion_class": record.get("confusion_class"),
            "runner_reasoning": record.get("runner_reasoning"),
            "reference_reasoning": record.get("reference_reasoning"),
            "source_snippets": record.get("source_snippets"),
            "target_snippets": record.get("target_snippets"),
            "judge_correctness_score": record.get("judge_correctness_score"),
            "judge_faithfulness_score": record.get("judge_faithfulness_score"),
            "judge_label": record.get("judge_label"),
            "judge_reason": record.get("judge_reason"),
            "error": record.get("error"),
        }
    return grouped


def build_edge_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_rows = len(records)
    total_pairs = len(
        {
            str(record.get("edge_ref_id") or "").strip()
            for record in records
            if str(record.get("edge_ref_id") or "").strip()
        }
    )
    evaluated_records = [
        record
        for record in records
        if record.get("status") == "success"
        and record.get("judge_correctness_score") is not None
        and record.get("judge_faithfulness_score") is not None
    ]
    failed_rows = sum(1 for record in records if record.get("status") == "failed")
    pass_count = sum(1 for record in evaluated_records if record.get("judge_label") == "pass")
    correctness_scores = [float(record["judge_correctness_score"]) for record in evaluated_records]
    faithfulness_scores = [float(record["judge_faithfulness_score"]) for record in evaluated_records]
    evaluated_rows = len(evaluated_records)

    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for record in records:
        confusion_class = str(record.get("confusion_class") or "").strip()
        if confusion_class in counts:
            counts[confusion_class] += 1
    precision_denominator = counts["TP"] + counts["FP"]
    recall_denominator = counts["TP"] + counts["FN"]
    precision = counts["TP"] / precision_denominator if precision_denominator else None
    recall = counts["TP"] / recall_denominator if recall_denominator else None
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "total_pairs": total_pairs,
        "total_rows": total_rows,
        "evaluated_rows": evaluated_rows,
        "failed_rows": failed_rows,
        "classification": {
            "TP": counts["TP"],
            "FP": counts["FP"],
            "FN": counts["FN"],
            "TN": counts["TN"],
            "precision": round(precision, 6) if precision is not None else None,
            "recall": round(recall, 6) if recall is not None else None,
            "f1": round(f1, 6) if f1 is not None else None,
        },
        "semantic": {
            "mean_correctness_score": round(mean(correctness_scores), 6) if correctness_scores else None,
            "mean_faithfulness_score": round(mean(faithfulness_scores), 6) if faithfulness_scores else None,
            "pass_rate": round(pass_count / evaluated_rows, 6) if evaluated_rows else None,
        },
    }


def _matrix_binary(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    text = str(value or "").strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return 1
    if text in {"0", "false", "no", "n"}:
        return 0
    return None


def _matrix_pair_key(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    for delimiter in ("->", "::", "__"):
        if delimiter in text:
            left, right = [part.strip() for part in text.split(delimiter, 1)]
            return eval_utils.canonical_pair_key(left, right).lower()
    if text.count("_") == 1:
        left, right = [part.strip() for part in text.split("_", 1)]
        return eval_utils.canonical_pair_key(left, right).lower()
    return text.lower()


def _matrix_pair_id(source_doc_id: Any, target_doc_id: Any) -> str:
    source = eval_utils.canonical_doc_id(source_doc_id)
    target = eval_utils.canonical_doc_id(target_doc_id)
    return f"{source}_{target}" if source and target else ""


def _matrix_classification(prediction: int, reference: int) -> str:
    if prediction == 1 and reference == 1:
        return "TP"
    if prediction == 1 and reference == 0:
        return "FP"
    if prediction == 0 and reference == 1:
        return "FN"
    return "TN"


def _matrix_metric_block(counts: dict[str, int]) -> dict[str, Any]:
    tp = counts["TP"]
    fp = counts["FP"]
    fn = counts["FN"]
    tn = counts["TN"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _matrix_add_classification(counts: dict[str, int], label: str) -> None:
    if label not in counts:
        raise ValueError(f"Unknown confusion label: {label}")
    counts[label] += 1


def build_edge_matrix_payload(
    *,
    mode: str,
    reference_lookup: dict[str, dict[str, Any]],
    runner_records: list[dict[str, Any]],
    pair_filters: set[str] | None = None,
    pair_limit: int | None = None,
) -> dict[str, Any]:
    """Build a deterministic pair-by-pillar confusion matrix without LLM calls."""
    runner_by_pair: dict[str, dict[str, Any]] = {}
    for record in runner_records:
        pair_key = eval_utils.canonical_pair_key(
            record.get("resolved_source_doc_id") or record.get("source_doc"),
            record.get("resolved_target_doc_id") or record.get("target_doc"),
        ).lower()
        if pair_key:
            runner_by_pair[pair_key] = record

    selected_references: list[tuple[str, dict[str, Any]]] = []
    for pair_key, reference in reference_lookup.items():
        normalized_pair_key = str(pair_key).lower()
        edge_ref_id = str(reference.get("edge_ref_id") or "").strip()
        display_pair_id = _matrix_pair_id(
            reference.get("source_doc_id"),
            reference.get("target_doc_id"),
        )
        filter_key = _matrix_pair_key(edge_ref_id or display_pair_id)
        if pair_filters and filter_key not in pair_filters:
            continue
        selected_references.append((normalized_pair_key, reference))

    selected_references.sort(
        key=lambda item: (
            _matrix_pair_id(
                item[1].get("source_doc_id"),
                item[1].get("target_doc_id"),
            ),
            str(item[1].get("edge_ref_id") or ""),
        )
    )
    if pair_limit is not None:
        selected_references = selected_references[:pair_limit]

    rows: list[dict[str, Any]] = []
    micro_counts = {label: 0 for label in ("TP", "FP", "FN", "TN")}
    pillar_counts = {
        pillar: {label: 0 for label in ("TP", "FP", "FN", "TN")}
        for pillar in NODE_PILLARS
    }
    document_counts = {label: 0 for label in ("TP", "FP", "FN", "TN")}

    for pair_key, reference in selected_references:
        runner = runner_by_pair.get(pair_key)
        reference_evaluations = reference.get("evaluations") or {}
        runner_evaluations = (runner or {}).get("evaluations") or {}
        reference_by_pillar: dict[str, int] = {}
        runner_by_pillar: dict[str, int] = {}
        confusion_by_pillar: dict[str, str] = {}

        for pillar in NODE_PILLARS:
            reference_value = _matrix_binary(
                (reference_evaluations.get(pillar) or {}).get("has_edge")
            )
            if reference_value is None:
                raise ValueError(
                    f"Synthetic reference has invalid has_edge for "
                    f"{reference.get('edge_ref_id') or pair_key}/{pillar}"
                )
            runner_value = _matrix_binary(
                (runner_evaluations.get(pillar) or {}).get("has_edge")
            )
            runner_value = 0 if runner_value is None else runner_value
            label = _matrix_classification(runner_value, reference_value)
            reference_by_pillar[pillar] = reference_value
            runner_by_pillar[pillar] = runner_value
            confusion_by_pillar[pillar] = label
            _matrix_add_classification(micro_counts, label)
            _matrix_add_classification(pillar_counts[pillar], label)

        document_prediction = int(any(runner_by_pillar.values()))
        document_reference = int(any(reference_by_pillar.values()))
        document_label = _matrix_classification(document_prediction, document_reference)
        _matrix_add_classification(document_counts, document_label)

        source_doc_id = str(reference.get("source_doc_id") or "").strip()
        target_doc_id = str(reference.get("target_doc_id") or "").strip()
        rows.append(
            {
                "pair_id": _matrix_pair_id(source_doc_id, target_doc_id),
                "edge_ref_id": str(reference.get("edge_ref_id") or "").strip(),
                "pair_doc": str(reference.get("pair_doc") or "").strip(),
                "source_doc_id": source_doc_id,
                "target_doc_id": target_doc_id,
                "runner_pair_present": runner is not None,
                "runner_has_edge": runner_by_pillar,
                "reference_has_edge": reference_by_pillar,
                "confusion": confusion_by_pillar,
                "document_level": {
                    "runner_has_edge": document_prediction,
                    "reference_has_edge": document_reference,
                    "confusion": document_label,
                },
            }
        )

    pillar_metrics = {
        pillar: _matrix_metric_block(pillar_counts[pillar])
        for pillar in NODE_PILLARS
    }
    macro_precision = sum(item["precision"] for item in pillar_metrics.values()) / len(NODE_PILLARS)
    macro_recall = sum(item["recall"] for item in pillar_metrics.values()) / len(NODE_PILLARS)
    macro_f1 = sum(item["f1"] for item in pillar_metrics.values()) / len(NODE_PILLARS)

    return {
        "metadata": {
            "mode_matrix": mode,
            "system": EDGE_MODE_TO_SYSTEM[mode],
            "generated_at": eval_utils.now_iso(),
            "pair_count": len(rows),
            "pillar_count": len(NODE_PILLARS),
            "decision_count": len(rows) * len(NODE_PILLARS),
            "missing_runner_pair_means_all_pillars_zero": True,
            "document_level_definition": "A pair is positive when at least one of its five pillars has has_edge=1.",
        },
        "summary": {
            "micro": {
                "unit": "pillar_decision",
                **_matrix_metric_block(micro_counts),
            },
            "macro": {
                "unit": "mean_of_five_pillar_metrics",
                "precision": round(macro_precision, 6),
                "recall": round(macro_recall, 6),
                "f1": round(macro_f1, 6),
                "by_pillar": pillar_metrics,
            },
            "document_level": {
                "unit": "pair_any_pillar_positive",
                **_matrix_metric_block(document_counts),
            },
        },
        "rows": rows,
    }


def render_edge_matrix_markdown(payload: dict[str, Any]) -> str:
    metadata = payload.get("metadata") or {}
    summary = payload.get("summary") or {}
    lines = [
        f"# Edge Confusion Matrix: {metadata.get('system', '')}",
        "",
        f"- Generated at: {metadata.get('generated_at', '')}",
        f"- Pairs: {metadata.get('pair_count', 0)}",
        f"- Decisions: {metadata.get('decision_count', 0)}",
        "",
        "## P/R/F1 Summary",
        "",
        "| Level | Unit | TP | FP | FN | TN | Precision | Recall | F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for level in ("micro", "macro", "document_level"):
        block = summary.get(level) or {}
        lines.append(
            "| {level} | {unit} | {tp} | {fp} | {fn} | {tn} | {precision:.6f} | {recall:.6f} | {f1:.6f} |".format(
                level=level,
                unit=block.get("unit", ""),
                tp=block.get("TP", "-"),
                fp=block.get("FP", "-"),
                fn=block.get("FN", "-"),
                tn=block.get("TN", "-"),
                precision=float(block.get("precision", 0.0)),
                recall=float(block.get("recall", 0.0)),
                f1=float(block.get("f1", 0.0)),
            )
        )

    lines.extend(["", "## Macro Metrics by Pillar", ""])
    lines.extend([
        "| Pillar | TP | FP | FN | TN | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pillar in NODE_PILLARS:
        block = (summary.get("macro") or {}).get("by_pillar", {}).get(pillar) or {}
        lines.append(
            "| {pillar} | {tp} | {fp} | {fn} | {tn} | {precision:.6f} | {recall:.6f} | {f1:.6f} |".format(
                pillar=pillar,
                tp=block.get("TP", 0),
                fp=block.get("FP", 0),
                fn=block.get("FN", 0),
                tn=block.get("TN", 0),
                precision=float(block.get("precision", 0.0)),
                recall=float(block.get("recall", 0.0)),
                f1=float(block.get("f1", 0.0)),
            )
        )

    lines.extend(["", "## Pair x Pillar Confusion Matrix", ""])
    lines.extend([
        "| pair_id | Background | Methodology | Gap | Objective | Futurework |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for row in payload.get("rows") or []:
        confusion = row.get("confusion") or {}
        lines.append(
            "| {pair_id} | {background} | {methodology} | {gap} | {objective} | {futurework} |".format(
                pair_id=row.get("pair_id", ""),
                background=confusion.get("background", ""),
                methodology=confusion.get("methodology", ""),
                gap=confusion.get("gap", ""),
                objective=confusion.get("objective", ""),
                futurework=confusion.get("futurework", ""),
            )
        )
    return "\n".join(lines).rstrip() + "\n"


def write_edge_matrix_outputs(payload: dict[str, Any]) -> dict[str, Path]:
    EDGE_MATRIX_ROOT.mkdir(parents=True, exist_ok=True)
    system = str((payload.get("metadata") or {}).get("system") or "edge").strip()
    json_path = EDGE_MATRIX_ROOT / f"edge_{system}_matrix.json"
    markdown_path = EDGE_MATRIX_ROOT / f"edge_{system}_matrix.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_edge_matrix_markdown(payload), encoding="utf-8")
    return {"json_path": json_path, "markdown_path": markdown_path}


def run_edge_matrix_mode(
    *,
    mode: str,
    limit: int | None,
    pair_ids: list[str] | None,
) -> dict[str, Any]:
    alias_lookup = load_node_alias_lookup()
    runner_records = load_edge_runner_outputs(mode, alias_lookup=alias_lookup)
    reference_lookup = build_edge_reference_lookup(
        load_synthetic_edge_references(),
        alias_lookup=alias_lookup,
    )
    pair_filters = {
        _matrix_pair_key(value)
        for value in (pair_ids or [])
        if _matrix_pair_key(value)
    }
    payload = build_edge_matrix_payload(
        mode=mode,
        reference_lookup=reference_lookup,
        runner_records=runner_records,
        pair_filters=pair_filters or None,
        pair_limit=limit,
    )
    paths = write_edge_matrix_outputs(payload)
    logger.info(
        "matrix_done mode=%s pairs=%s json_path=%s markdown_path=%s",
        mode,
        (payload.get("metadata") or {}).get("pair_count"),
        paths["json_path"],
        paths["markdown_path"],
    )
    return payload


def build_edge_result_payload(
    *,
    mode: str,
    records: list[dict[str, Any]],
    limit: int | None,
    force: bool,
    pair_ids: list[str] | None,
    result_status: str = "success",
    rows_processed: int | None = None,
    rows_total: int | None = None,
    last_row_key: str | None = None,
    resume_mode: str | None = None,
    completed_pairs: int | None = None,
    remaining_pairs: int | None = None,
    selected_pair_ids: list[str] | None = None,
) -> dict[str, Any]:
    grouped_view = build_edge_grouped_view(records)
    summary = build_edge_summary(records)
    return {
        "metadata": {
            "mode": mode,
            "system": EDGE_MODE_TO_SYSTEM[mode],
            "reference_type": EDGE_REFERENCE_TYPE,
            "generated_at": eval_utils.now_iso(),
            "limit": limit,
            "limit_scope": "pair",
            "force": force,
            "pair_ids": pair_ids or [],
            "result_status": result_status,
            "model_llm": collect_record_models(records, "judge_model_llm"),
            "rows_processed": rows_processed,
            "rows_total": rows_total,
            "last_row_key": last_row_key,
            "resume_mode": resume_mode,
            "completed_pairs": completed_pairs,
            "remaining_pairs": remaining_pairs,
            "selected_pair_ids": selected_pair_ids or [],
        },
        "summary": summary,
        "records": records,
        "grouped_view": grouped_view,
    }


def run_edge_mode(
    *,
    mode: str,
    limit: int | None,
    force: bool,
    pair_ids: list[str] | None,
    evaluator_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if evaluator_fn is None:
        evaluator_fn = resolve_default_edge_evaluator()
    system = EDGE_MODE_TO_SYSTEM[mode]
    eval_utils.ensure_evaluator_output_dirs()
    log_mode_start(mode=mode, limit=limit, force=force, pair_ids=pair_ids)

    records: list[dict[str, Any]] = []
    progress_state = build_progress_state(total_rows=0)
    previous_records: list[dict[str, Any]] = []
    selection_state: dict[str, Any] = {
        "resume_mode": None,
        "completed_pairs": 0,
        "remaining_pairs": 0,
        "selected_pairs": 0,
        "selected_pair_ids": [],
    }
    try:
        alias_lookup = load_node_alias_lookup()
        log_stage(mode, "load_node_alias_lookup", count=len(alias_lookup))
        runner_records = load_edge_runner_outputs(mode, alias_lookup=alias_lookup)
        log_stage(mode, "load_runner_outputs", count=len(runner_records), system=system)
        synthetic_refs = load_synthetic_edge_references()
        log_stage(mode, "load_synthetic_references", count=len(synthetic_refs))
        reference_lookup = build_edge_reference_lookup(
            synthetic_refs,
            alias_lookup=alias_lookup,
        )
        log_stage(mode, "reference_lookup_ready", count=len(reference_lookup))
        pair_filters = filtered_pair_id_set(pair_ids)
        previous_payload = eval_utils.load_mode_result_payload(
            mode,
            default={"metadata": {}, "summary": {}, "records": [], "grouped_view": {}},
        )
        previous_records = previous_payload.get("records") or []
        _, completed_pair_ids = collect_completed_edge_pairs(previous_records)
        selected_runner_records, selection_state = select_edge_runner_records_with_resume(
            runner_records=runner_records,
            reference_lookup=reference_lookup,
            pair_filters=pair_filters,
            pair_limit=limit,
            completed_pair_ids=completed_pair_ids,
            force=force,
        )
        log_stage(
            mode,
            "resume_selection",
            resume_mode=selection_state.get("resume_mode"),
            completed_pairs=selection_state.get("completed_pairs"),
            remaining_pairs=selection_state.get("remaining_pairs"),
            selected_pairs=selection_state.get("selected_pairs"),
            selected_pair_ids=selection_state.get("selected_pair_ids"),
        )
        log_stage(
            mode,
            "pair_limit_applied",
            pair_count=len(selected_runner_records),
            limit=limit,
            pair_filters=len(pair_filters) if pair_filters else 0,
        )
        rows = flatten_edge_rows(
            system=system,
            runner_records=selected_runner_records,
            reference_lookup=reference_lookup,
            pair_filters=None,
        )
        log_stage(mode, "flatten_rows", count=len(rows))
        progress_state = build_progress_state(total_rows=len(rows))

        def on_progress(current_records: list[dict[str, Any]], current_state: dict[str, Any]) -> None:
            nonlocal records, progress_state
            records = list(current_records)
            progress_state = dict(current_state)
            if should_emit_progress(progress_state):
                log_progress(mode, progress_state)
            if should_flush_partial_result(progress_state):
                merged_records = merge_edge_records(previous_records, records)
                partial_payload = build_edge_result_payload(
                    mode=mode,
                    records=merged_records,
                    limit=limit,
                    force=force,
                    pair_ids=pair_ids,
                    result_status="running",
                    rows_processed=progress_state.get("rows_processed"),
                    rows_total=progress_state.get("rows_total"),
                    last_row_key=progress_state.get("last_row_key"),
                    resume_mode=selection_state.get("resume_mode"),
                    completed_pairs=selection_state.get("completed_pairs"),
                    remaining_pairs=selection_state.get("remaining_pairs"),
                    selected_pair_ids=selection_state.get("selected_pair_ids"),
                )
                eval_utils.write_mode_result_payload(mode, partial_payload)
                log_stage(
                    mode,
                    "result_flush",
                    rows_processed=progress_state.get("rows_processed"),
                    status="running",
                )

        records = evaluate_edge_rows(
            mode=mode,
            rows=rows,
            force=force,
            evaluator_fn=evaluator_fn,
            progress_callback=on_progress,
        )
        merged_records = merge_edge_records(previous_records, records)
        payload = build_edge_result_payload(
            mode=mode,
            records=merged_records,
            limit=limit,
            force=force,
            pair_ids=pair_ids,
            result_status="success",
            rows_processed=progress_state.get("rows_processed"),
            rows_total=progress_state.get("rows_total"),
            last_row_key=progress_state.get("last_row_key"),
            resume_mode=selection_state.get("resume_mode"),
            completed_pairs=selection_state.get("completed_pairs"),
            remaining_pairs=selection_state.get("remaining_pairs"),
            selected_pair_ids=selection_state.get("selected_pair_ids"),
        )
        eval_utils.write_mode_result_payload(mode, payload)
        log_stage(mode, "result_flush", rows_processed=progress_state.get("rows_processed"), status="success")
        log_mode_done(mode, payload, progress_state)
        return payload
    except Exception as exc:
        merged_records = merge_edge_records(previous_records, records) if previous_records else list(records)
        payload = build_edge_result_payload(
            mode=mode,
            records=merged_records,
            limit=limit,
            force=force,
            pair_ids=pair_ids,
            result_status="failed",
            rows_processed=progress_state.get("rows_processed"),
            rows_total=progress_state.get("rows_total"),
            last_row_key=progress_state.get("last_row_key"),
            resume_mode=selection_state.get("resume_mode"),
            completed_pairs=selection_state.get("completed_pairs"),
            remaining_pairs=selection_state.get("remaining_pairs"),
            selected_pair_ids=selection_state.get("selected_pair_ids"),
        )
        eval_utils.write_mode_result_payload(mode, payload)
        log_stage(mode, "result_flush", rows_processed=progress_state.get("rows_processed"), status="failed")
        log_mode_failure(mode, exc, progress_state)
        raise


def main() -> int:
    args = parse_args()
    if args.mode_matrix:
        run_edge_matrix_mode(
            mode=args.mode_matrix,
            limit=args.limit,
            pair_ids=args.pair_ids,
        )
        return 0
    if args.mode in NODE_MODES:
        run_node_mode(
            mode=args.mode,
            limit=args.limit,
            force=args.force,
            doc_ids=args.doc_ids,
            synthetic_node_reference_dir=args.synthetic_node_reference_dir,
            skip_missing_references=args.skip_missing_references,
        )
        return 0
    raise SystemExit(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
