"""Evaluation helpers for the IEEE ablation study.

This module provides:
- artifact loaders
- judge record flattening
- matrix builders
- graph topology helpers powered by networkx
- report payload generation
- simple evaluator runners used by the orchestrator
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Iterator

import networkx as nx

SCRIPT_PATH = Path(__file__).resolve()
BACKEND_SRE_ROOT = SCRIPT_PATH.parents[2]
FORK_ROOT = SCRIPT_PATH.parents[1]
if str(FORK_ROOT) not in sys.path:
    sys.path.insert(0, str(FORK_ROOT))
if str(BACKEND_SRE_ROOT) not in sys.path:
    sys.path.append(str(BACKEND_SRE_ROOT))

from evaluation_prompts import PILLARS
from app.services.ingestion import create_gateway_llm_client
from app.services.ai.structured_output import JSONParseConfig, parse_llm_json_object


EVALUATION_ROOT = SCRIPT_PATH.parents[1]
PROJECT_ROOT = EVALUATION_ROOT

OUTPUT_ROOT = PROJECT_ROOT / "EVALUATION-OUTPUT"
CACHE_ROOT = OUTPUT_ROOT / "CACHE"
RESULTS_ROOT = OUTPUT_ROOT / "RESULTS"
REPORT_ROOT = OUTPUT_ROOT / "REPORT"
EVIDENCE_PACK_DIR = OUTPUT_ROOT / "evidence_pack_outputs"
EDGE_GT_PATH = OUTPUT_ROOT / "edge_ground_truth_output.json"

BASELINE_NODE_DIR = PROJECT_ROOT / "BASELINE-OUTPUT" / "NODE"
BASELINE_EDGE_DIR = PROJECT_ROOT / "BASELINE-OUTPUT" / "EDGE"
MYSRE_NODE_DIR = PROJECT_ROOT / "MYSRE-OUTPUT" / "NODE"
MYSRE_EDGE_DIR = PROJECT_ROOT / "MYSRE-OUTPUT" / "EDGE"
OLD_MYSRE_NODE_DIR = PROJECT_ROOT / "OLD-MYSRE-OUTPUT" / "NODE"
OLD_MYSRE_EDGE_DIR = PROJECT_ROOT / "OLD-MYSRE-OUTPUT" / "EDGE"

EVALUATOR_CACHE_JSONL_PATHS = {
    "node-baseline": CACHE_ROOT / "evaluation_cache_node_baseline.jsonl",
    "node-mysre": CACHE_ROOT / "evaluation_cache_node_mysre.jsonl",
    "node-mysre-twostep": CACHE_ROOT / "evaluation_cache_node_mysre_twostep.jsonl",
    "node-mysre-archetype": CACHE_ROOT / "evaluation_cache_node_mysre_archetype.jsonl",
    "node-mysre-rerank": CACHE_ROOT / "evaluation_cache_node_mysre_rerank.jsonl",
    "node-old-mysre": CACHE_ROOT / "evaluation_cache_node_old_mysre.jsonl",
    "edge-baseline": CACHE_ROOT / "evaluation_cache_edge_baseline.jsonl",
    "edge-mysre": CACHE_ROOT / "evaluation_cache_edge_mysre.jsonl",
    "edge-mysre-rerank": CACHE_ROOT / "evaluation_cache_edge_mysre_rerank.jsonl",
    "edge-old-mysre": CACHE_ROOT / "evaluation_cache_edge_old_mysre.jsonl",
}
EVALUATOR_RESULT_JSON_PATHS = {
    "node-baseline": RESULTS_ROOT / "node_baseline_results.json",
    "node-mysre": RESULTS_ROOT / "node_mysre_results.json",
    "node-mysre-twostep": RESULTS_ROOT / "node_mysre_twostep_results.json",
    "node-mysre-archetype": RESULTS_ROOT / "node_mysre_archetype_results.json",
    "node-mysre-rerank": RESULTS_ROOT / "node_mysre_rerank_results.json",
    "node-old-mysre": RESULTS_ROOT / "node_old_mysre_results.json",
    "edge-baseline": RESULTS_ROOT / "edge_baseline_results.json",
    "edge-mysre": RESULTS_ROOT / "edge_mysre_results.json",
    "edge-mysre-rerank": RESULTS_ROOT / "edge_mysre_rerank_results.json",
    "edge-old-mysre": RESULTS_ROOT / "edge_old_mysre_results.json",
}
EVALUATOR_REPORT_JSON_PATH = REPORT_ROOT / "evaluation_report.json"
EVALUATOR_REPORT_MD_PATH = REPORT_ROOT / "evaluation_report.md"

SYSTEMS = ("baseline", "mysre", "mysre_twostep", "mysre_archetype", "mysre_rerank", "old_mysre")
METRICS = ("answer_relevancy", "faithfulness", "correctness")
VALID_EVALUATOR_CACHE_STATUSES = {"running", "success", "failed", "stale"}
TZ = timezone(timedelta(hours=7))


def now_iso() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")


def ensure_output_dirs() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)


def ensure_evaluator_output_dirs() -> dict[str, Path]:
    ensure_output_dirs()
    return {
        "output_root": OUTPUT_ROOT,
        "cache_root": CACHE_ROOT,
        "results_root": RESULTS_ROOT,
        "report_root": REPORT_ROOT,
        "cache_paths": dict(EVALUATOR_CACHE_JSONL_PATHS),
        "result_paths": dict(EVALUATOR_RESULT_JSON_PATHS),
        "report_json_path": EVALUATOR_REPORT_JSON_PATH,
        "report_md_path": EVALUATOR_REPORT_MD_PATH,
    }


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return copy.deepcopy(default)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    ensure_output_dirs()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp_path.replace(path)


def write_markdown(path: Path, content: str) -> None:
    ensure_output_dirs()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(content)
        if not content.endswith("\n"):
            handle.write("\n")
    tmp_path.replace(path)


def build_node_row_key(system: str, doc_id: Any, pillar: str) -> str:
    return f"{normalize_system_name(system)}::{canonical_doc_id(doc_id)}::{str(pillar or '').strip().lower()}"


def build_edge_row_key(system: str, edge_ref_id: Any, pillar: str) -> str:
    return f"{normalize_system_name(system)}::{str(edge_ref_id or '').strip()}::{str(pillar or '').strip().lower()}"


def build_node_input_hash(
    *,
    system: str,
    doc_id: Any,
    pillar: str,
    runner_output: Any,
    reference_output: Any,
    reference_snippets: list[str] | tuple[str, ...] | None,
) -> str:
    payload = {
        "system": normalize_system_name(system),
        "doc_id": canonical_doc_id(doc_id),
        "pillar": str(pillar or "").strip().lower(),
        "runner_output": str(runner_output or ""),
        "reference_output": str(reference_output or ""),
        "reference_snippets": [str(item or "") for item in (reference_snippets or [])],
    }
    return _stable_payload_hash(payload)


def build_edge_input_hash(
    *,
    system: str,
    edge_ref_id: Any,
    pillar: str,
    runner_has_edge: Any,
    runner_reasoning: Any,
    reference_has_edge: Any,
    reference_reasoning: Any,
    source_snippets: list[str] | tuple[str, ...] | None,
    target_snippets: list[str] | tuple[str, ...] | None,
) -> str:
    payload = {
        "system": normalize_system_name(system),
        "edge_ref_id": str(edge_ref_id or "").strip(),
        "pillar": str(pillar or "").strip().lower(),
        "runner_has_edge": _coerce_binary(runner_has_edge),
        "runner_reasoning": str(runner_reasoning or ""),
        "reference_has_edge": _coerce_binary(reference_has_edge),
        "reference_reasoning": str(reference_reasoning or ""),
        "source_snippets": [str(item or "") for item in (source_snippets or [])],
        "target_snippets": [str(item or "") for item in (target_snippets or [])],
    }
    return _stable_payload_hash(payload)


def load_latest_jsonl_cache_entries(
    cache_path: str | Path,
    *,
    key_field: str = "row_key",
) -> dict[str, dict[str, Any]]:
    path = Path(cache_path)
    if not path.exists():
        return {}

    latest: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL cache row at {path}:{line_number}."
                ) from exc
            if not isinstance(payload, dict):
                raise ValueError(
                    f"Invalid cache row shape at {path}:{line_number}; expected object."
                )
            cache_key = payload.get(key_field)
            if not isinstance(cache_key, str) or not cache_key.strip():
                raise ValueError(
                    f"Missing cache key '{key_field}' at {path}:{line_number}."
                )
            latest[cache_key] = payload
    return latest


def load_mode_runtime_cache(mode: str) -> dict[str, dict[str, Any]]:
    path = EVALUATOR_CACHE_JSONL_PATHS.get(mode)
    if path is None:
        raise ValueError(f"unknown mode: {mode}")
    return load_latest_jsonl_cache_entries(path, key_field="row_key")


def append_mode_runtime_cache_entry(mode: str, entry: dict[str, Any]) -> None:
    path = EVALUATOR_CACHE_JSONL_PATHS.get(mode)
    if path is None:
        raise ValueError(f"unknown mode: {mode}")
    _validate_runtime_cache_entry(entry)
    ensure_evaluator_output_dirs()
    payload = dict(entry)
    payload.setdefault("updated_at", now_iso())
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def is_cache_entry_stale(entry: dict[str, Any] | None, expected_input_hash: str) -> bool:
    if not isinstance(entry, dict):
        return True
    row_hash = entry.get("input_hash")
    if not isinstance(row_hash, str) or not row_hash.strip():
        return True
    return row_hash != expected_input_hash


def load_mode_result_payload(mode: str, default: Any = None) -> Any:
    path = EVALUATOR_RESULT_JSON_PATHS.get(mode)
    if path is None:
        raise ValueError(f"unknown mode: {mode}")
    return load_json(path, default)


def write_mode_result_payload(mode: str, payload: Any) -> None:
    path = EVALUATOR_RESULT_JSON_PATHS.get(mode)
    if path is None:
        raise ValueError(f"unknown mode: {mode}")
    ensure_evaluator_output_dirs()
    write_json(path, payload)


def _stable_payload_hash(payload: dict[str, Any]) -> str:
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _validate_runtime_cache_entry(entry: dict[str, Any]) -> None:
    if not isinstance(entry, dict):
        raise ValueError("Cache entry must be a JSON object.")
    row_key = entry.get("row_key")
    if not isinstance(row_key, str) or not row_key.strip():
        raise ValueError("Cache entry requires non-empty 'row_key'.")
    input_hash = entry.get("input_hash")
    if not isinstance(input_hash, str) or not input_hash.strip():
        raise ValueError("Cache entry requires non-empty 'input_hash'.")
    status = entry.get("status")
    if status not in VALID_EVALUATOR_CACHE_STATUSES:
        raise ValueError(
            f"Cache entry status must be one of {sorted(VALID_EVALUATOR_CACHE_STATUSES)}."
        )
    attempt = entry.get("attempt")
    if not isinstance(attempt, int) or attempt < 1:
        raise ValueError("Cache entry 'attempt' must be an integer >= 1.")
    error = entry.get("error")
    if error is not None and not isinstance(error, str):
        raise ValueError("Cache entry 'error' must be a string or null.")


def normalize_system_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"baseline", "base"}:
        return "baseline"
    if text in {"mysre", "my_sre", "my-sre"}:
        return "mysre"
    if text in {"mysre_archetype", "mysre-archetype", "node-mysre-archetype", "my_sre_archetype", "my-sre-archetype"}:
        return "mysre_archetype"
    if text in {"mysre_twostep", "mysre-two-step", "mysre-twostep", "my_sre_twostep", "my-sre-twostep"}:
        return "mysre_twostep"
    if text in {"mysre_rerank", "mysre-rerank", "my_sre_rerank", "my-sre-rerank"}:
        return "mysre_rerank"
    if text in {"old_mysre", "old-mysre", "oldmysre"}:
        return "old_mysre"
    return text


def canonical_doc_id(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    stem = text.replace("\\", "/").split("/")[-1]
    if stem.lower().endswith(".pdf"):
        stem = stem[:-4]
    return stem.strip()


def canonical_pair_doc(source_doc: Any, target_doc: Any) -> str:
    return f"{source_doc} -> {target_doc}".strip()


def canonical_pair_key(source_doc: Any, target_doc: Any) -> str:
    left = canonical_doc_id(source_doc)
    right = canonical_doc_id(target_doc)
    ordered = sorted([left, right])
    return " :: ".join(ordered)


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_binary(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in {0, 1}:
        return int(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "pass", "match"}:
        return 1
    if text in {"0", "false", "no", "n", "reject", "no_match"}:
        return 0
    return None


def _coerce_score_block(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return {
            "score": _coerce_float(block.get("score"), 0.0),
            "reason": str(block.get("reason", "") or ""),
        }
    return {"score": 0.0, "reason": ""}


def _ensure_list(payload: Any) -> list[Any]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("items", "records", "data", "edges", "artifacts", "documents", "results"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    return [payload]


def _normalize_edge_gate(value: Any) -> list[str] | None:
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value if str(item).strip()]
        return items
    text = str(value).strip()
    return [text] if text else None


def _normalize_edge_runner_block(block: Any, system: str | None = None) -> dict[str, Any]:
    payload = block if isinstance(block, dict) else {}
    has_edge = _coerce_binary(payload.get("has_edge"))
    if has_edge is None:
        has_edge = 0
    reasoning = str(payload.get("reasoning", "") or "")
    gate = _normalize_edge_gate(payload.get("gate"))
    failed_at = payload.get("failed_at")
    if failed_at in {None, ""}:
        failed_at = None
    else:
        failed_at = str(failed_at).strip()
    if gate is None and normalize_system_name(system) == "mysre" and has_edge == 0:
        gate = []
    if gate == [] and normalize_system_name(system) == "baseline":
        gate = None
    return {
        "has_edge": has_edge,
        "reasoning": reasoning,
        "gate": gate,
        "failed_at": failed_at,
    }


def normalize_edge_runner_record(record: dict[str, Any], system: str | None = None) -> dict[str, Any]:
    system_name = normalize_system_name(system or record.get("system") or record.get("variant"))
    raw_evaluations = record.get("evaluations")
    normalized_evaluations: dict[str, dict[str, Any]] = {}
    if isinstance(raw_evaluations, dict) and raw_evaluations:
        for pillar in PILLARS:
            normalized_evaluations[pillar] = _normalize_edge_runner_block(raw_evaluations.get(pillar), system_name)
    else:
        pillar = str(record.get("pillar") or record.get("category") or "").strip().lower()
        if pillar in PILLARS:
            normalized_evaluations[pillar] = _normalize_edge_runner_block(record, system_name)
        else:
            normalized_evaluations = {
                pillar_name: _normalize_edge_runner_block({}, system_name)
                for pillar_name in PILLARS
            }
    for pillar in PILLARS:
        normalized_evaluations.setdefault(pillar, _normalize_edge_runner_block({}, system_name))
    normalized = copy.deepcopy(record)
    normalized["system"] = system_name
    normalized["variant"] = system_name
    normalized["pair_doc"] = str(
        record.get("pair_doc") or canonical_pair_doc(record.get("source_doc"), record.get("target_doc"))
    ).strip()
    normalized["source_doc"] = str(record.get("source_doc") or "").strip()
    normalized["target_doc"] = str(record.get("target_doc") or "").strip()
    normalized["edge_generate_latency"] = _coerce_float(record.get("edge_generate_latency"), 0.0)
    normalized["edge_token_in"] = _coerce_int(record.get("edge_token_in"), 0)
    normalized["edge_token_out"] = _coerce_int(record.get("edge_token_out"), 0)
    normalized["edge_cost"] = _coerce_float(record.get("edge_cost"), 0.0)
    normalized["evaluations"] = normalized_evaluations
    return normalized


def _default_edge_pair_record(
    *,
    system: str,
    source_doc: Any,
    target_doc: Any,
    pair_doc: Any | None = None,
) -> dict[str, Any]:
    system_name = normalize_system_name(system)
    source_text = str(source_doc or "").strip()
    target_text = str(target_doc or "").strip()
    pair_text = str(pair_doc or canonical_pair_doc(source_text, target_text)).strip()
    return {
        "system": system_name,
        "variant": system_name,
        "pair_doc": pair_text,
        "source_doc": source_text,
        "target_doc": target_text,
        "edge_generate_latency": 0.0,
        "edge_token_in": 0,
        "edge_token_out": 0,
        "edge_cost": 0.0,
        "evaluations": {pillar: _normalize_edge_runner_block({}, system_name) for pillar in PILLARS},
    }


def _edge_runner_pair_keys(record: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    pair_doc = str(record.get("pair_doc") or "").strip()
    source_doc = str(record.get("source_doc") or "").strip()
    target_doc = str(record.get("target_doc") or "").strip()
    if pair_doc:
        keys.append(pair_doc)
    if source_doc and target_doc:
        keys.append(canonical_pair_doc(source_doc, target_doc))
        keys.append(canonical_pair_doc(target_doc, source_doc))
        keys.append(canonical_pair_key(source_doc, target_doc))
    return list(dict.fromkeys(keys))


def _edge_runner_lookup(records: Iterable[dict[str, Any]], system: str) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for item in records:
        payload = item.get("payload")
        record = payload if isinstance(payload, dict) else item
        normalized = normalize_edge_runner_record(record, system)
        for key in _edge_runner_pair_keys(normalized):
            lookup.setdefault(key, normalized)
    return lookup


def _iter_json_files(directory: Path) -> Iterator[Path]:
    if not directory.exists():
        return iter(())
    return iter(sorted(directory.glob("*.json"), key=lambda item: item.name.lower()))


def load_mode_evaluator_cache(mode: str) -> dict[str, Any]:
    path = MODE_CACHE_PATHS.get(mode)
    if path is None:
        raise ValueError(f"unknown mode: {mode}")
    payload = load_json(path, {})
    return payload if isinstance(payload, dict) else {}


def save_mode_evaluator_cache(mode: str, payload: dict[str, Any]) -> None:
    path = MODE_CACHE_PATHS.get(mode)
    if path is None:
        raise ValueError(f"unknown mode: {mode}")
    write_json(path, payload)


def _resolve_runner_dir(system: str, kind: str) -> Path:
    system = normalize_system_name(system)
    if system == "baseline":
        return BASELINE_NODE_DIR if kind == "node" else BASELINE_EDGE_DIR
    if system in {"mysre", "mysre_archetype"}:
        return MYSRE_NODE_DIR if kind == "node" else MYSRE_EDGE_DIR
    if system == "old_mysre":
        return OLD_MYSRE_NODE_DIR if kind == "node" else OLD_MYSRE_EDGE_DIR
    raise ValueError(f"unknown system: {system}")


def _load_artifact_file(path: Path) -> Any:
    return load_json(path, default=None)


def _attach_artifact_metadata(record: dict[str, Any], artifact_path: Path, family: str, system: str | None) -> dict[str, Any]:
    enriched = copy.deepcopy(record)
    enriched["artifact_path"] = str(artifact_path)
    enriched["artifact_file"] = artifact_path.name
    enriched["artifact_family"] = family
    if system:
        enriched["system"] = normalize_system_name(system)
    return enriched


def load_node_runner_artifacts(system: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    systems = [normalize_system_name(system)] if system else list(SYSTEMS)
    records: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()
    for sys_name in systems:
        if sys_name not in SYSTEMS:
            continue
        runner_dir = _resolve_runner_dir(sys_name, "node")
        if runner_dir in seen_dirs:
            continue
        seen_dirs.add(runner_dir)
        for path in _iter_json_files(runner_dir):
            payload = _load_artifact_file(path)
            if not isinstance(payload, dict):
                continue
            enriched = _attach_artifact_metadata(payload, path, "node_runner", sys_name)
            records.append(
                {
                    **enriched,
                    "payload": enriched,
                    "artifact_path": str(path),
                    "artifact_file": path.name,
                    "artifact_family": "node_runner",
                    "system": sys_name,
                }
            )
            if limit is not None and len(records) >= limit:
                return records[:limit]
    return records


def load_edge_runner_artifacts(system: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    systems = [normalize_system_name(system)] if system else list(SYSTEMS)
    records: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()
    for sys_name in systems:
        if sys_name not in SYSTEMS:
            continue
        runner_dir = _resolve_runner_dir(sys_name, "edge")
        if runner_dir in seen_dirs:
            continue
        seen_dirs.add(runner_dir)
        for path in _iter_json_files(runner_dir):
            payload = _load_artifact_file(path)
            for item in _ensure_list(payload):
                if not isinstance(item, dict):
                    continue
                normalized_item = normalize_edge_runner_record(item, sys_name)
                enriched = _attach_artifact_metadata(normalized_item, path, "edge_runner", sys_name)
                records.append(
                    {
                        **enriched,
                        "payload": enriched,
                        "artifact_path": str(path),
                        "artifact_file": path.name,
                        "artifact_family": "edge_runner",
                        "system": sys_name,
                    }
                )
                if limit is not None and len(records) >= limit:
                    return records[:limit]
    return records


def load_evidence_packs(limit: int | None = None, directory: Path | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    source_dir = directory or EVIDENCE_PACK_DIR
    for path in _iter_json_files(source_dir):
        payload = _load_artifact_file(path)
        for item in _ensure_list(payload):
            if isinstance(item, dict):
                records.append(_attach_artifact_metadata(item, path, "evidence_pack", None))
            if limit is not None and len(records) >= limit:
                return records[:limit]
    return records


def load_edge_ground_truth_packs(
    path: Path | None = None,
    limit: int | None = None,
    directory: Path | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if directory is not None:
        for file_path in _iter_json_files(directory):
            payload = _load_artifact_file(file_path)
            for item in _ensure_list(payload):
                if isinstance(item, dict):
                    records.append(_attach_artifact_metadata(item, file_path, "edge_ground_truth", None))
                if limit is not None and len(records) >= limit:
                    return records[:limit]
        return records

    gt_path = path or EDGE_GT_PATH
    payload = _load_artifact_file(gt_path)
    for item in _ensure_list(payload):
        if isinstance(item, dict):
            records.append(_attach_artifact_metadata(item, gt_path, "edge_ground_truth", None))
        if limit is not None and len(records) >= limit:
            return records[:limit]
    return records


def load_judge_artifacts(path: Path | str, limit: int | None = None) -> list[dict[str, Any]]:
    source = Path(path)
    records: list[dict[str, Any]] = []
    if source.is_dir():
        for file_path in _iter_json_files(source):
            payload = _load_artifact_file(file_path)
            for item in _ensure_list(payload):
                if isinstance(item, dict):
                    records.append(_attach_artifact_metadata(item, file_path, "judge_artifact", None))
                if limit is not None and len(records) >= limit:
                    return records[:limit]
        return records

    payload = _load_artifact_file(source)
    for item in _ensure_list(payload):
        if isinstance(item, dict):
            records.append(_attach_artifact_metadata(item, source, "judge_artifact", None))
        if limit is not None and len(records) >= limit:
            return records[:limit]
    return records


def _metric_block(record: dict[str, Any], metric_name: str) -> dict[str, Any]:
    block = record.get(metric_name)
    if isinstance(block, dict):
        return _coerce_score_block(block)
    nested = record.get("evaluations")
    if isinstance(nested, dict) and metric_name in nested:
        return _coerce_score_block(nested.get(metric_name))
    return {"score": 0.0, "reason": ""}


def flatten_node_judge_record(record: dict[str, Any]) -> dict[str, Any]:
    answer = _metric_block(record, "answer_relevancy")
    faithfulness = _metric_block(record, "faithfulness")
    correctness = _metric_block(record, "correctness")
    system = normalize_system_name(record.get("system") or record.get("variant"))
    doc_id = canonical_doc_id(record.get("doc_id") or record.get("evidence_pack_id") or record.get("file_name"))
    doc_title = str(record.get("doc_title") or record.get("evidence_title") or record.get("file_name") or "")
    return {
        "system": system,
        "variant": system,
        "doc_id": doc_id,
        "doc_title": doc_title,
        "pillar": str(record.get("pillar") or "").strip().lower(),
        "evidence_pack_id": canonical_doc_id(record.get("evidence_pack_id") or doc_id),
        "answer_relevancy": answer["score"],
        "faithfulness": faithfulness["score"],
        "correctness": correctness["score"],
        "answer_relevancy_reason": answer["reason"],
        "faithfulness_reason": faithfulness["reason"],
        "correctness_reason": correctness["reason"],
        "artifact_path": record.get("artifact_path", ""),
    }


def flatten_edge_judge_record(record: dict[str, Any]) -> dict[str, Any]:
    answer = _metric_block(record, "answer_relevancy")
    faithfulness = _metric_block(record, "faithfulness")
    correctness = _metric_block(record, "correctness")
    system = normalize_system_name(record.get("system") or record.get("variant"))
    pair_doc = str(record.get("pair_doc") or canonical_pair_doc(record.get("source_doc"), record.get("target_doc"))).strip()
    source_doc = str(record.get("source_doc") or "").strip()
    target_doc = str(record.get("target_doc") or "").strip()
    runner = record.get("runner_edge_output")
    if not isinstance(runner, dict):
        runner = {}
    runner_has_edge = _coerce_binary(runner.get("has_edge"))
    if runner_has_edge is None:
        runner_has_edge = _coerce_binary(record.get("has_edge"))
    runner_reasoning = str(runner.get("reasoning", record.get("reasoning", "")) or "")
    runner_gate = runner.get("gate", record.get("gate"))
    runner_failed_at = runner.get("failed_at", record.get("failed_at"))
    if runner_failed_at in {None, ""}:
        runner_failed_at = None
    else:
        runner_failed_at = str(runner_failed_at).strip()
    truth = _coerce_binary(record.get("ground_truth_label"))
    row = {
        "system": system,
        "variant": system,
        "edge_gt_pack_id": canonical_doc_id(record.get("edge_gt_pack_id") or record.get("artifact_file") or "edge_gt"),
        "pair_doc": pair_doc,
        "source_doc": source_doc,
        "target_doc": target_doc,
        "pillar": str(record.get("pillar") or "").strip().lower(),
        "source_evidence_id": canonical_doc_id(record.get("source_evidence_id") or source_doc),
        "target_evidence_id": canonical_doc_id(record.get("target_evidence_id") or target_doc),
        "answer_relevancy": answer["score"],
        "faithfulness": faithfulness["score"],
        "correctness": correctness["score"],
        "answer_relevancy_reason": answer["reason"],
        "faithfulness_reason": faithfulness["reason"],
        "correctness_reason": correctness["reason"],
        "runner_has_edge": runner_has_edge,
        "runner_reasoning": runner_reasoning,
        "runner_gate": runner_gate,
        "runner_failed_at": runner_failed_at,
        "ground_truth_label": truth,
        "artifact_path": record.get("artifact_path", ""),
    }
    if runner_has_edge is not None and truth is not None:
        if runner_has_edge == 1 and truth == 1:
            row["confusion"] = "TP"
        elif runner_has_edge == 1 and truth == 0:
            row["confusion"] = "FP"
        elif runner_has_edge == 0 and truth == 1:
            row["confusion"] = "FN"
        else:
            row["confusion"] = "TN"
    else:
        row["confusion"] = None
    return row


def build_node_detail_matrix(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [flatten_node_judge_record(record) for record in records]


def build_edge_score_matrix(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [flatten_edge_judge_record(record) for record in records]


def build_edge_count_matrix(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in build_edge_score_matrix(records):
        rows.append(
            {
                "system": row["system"],
                "variant": row["variant"],
                "edge_gt_pack_id": row["edge_gt_pack_id"],
                "pair_doc": row["pair_doc"],
                "pillar": row["pillar"],
                "runner_has_edge": row.get("runner_has_edge"),
                "runner_reasoning": row.get("runner_reasoning"),
                "runner_gate": row.get("runner_gate"),
                "runner_failed_at": row.get("runner_failed_at"),
                "ground_truth_label": row.get("ground_truth_label"),
                "TP": int(row.get("confusion") == "TP"),
                "FP": int(row.get("confusion") == "FP"),
                "FN": int(row.get("confusion") == "FN"),
                "TN": int(row.get("confusion") == "TN"),
            }
        )
    return rows


def _group_rows_by_system(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[normalize_system_name(row.get("system") or row.get("variant"))].append(row)
    return dict(grouped)


def _safe_mean(values: Iterable[float]) -> float:
    data = [float(value) for value in values if value is not None]
    if not data:
        return 0.0
    return round(mean(data), 6)


def build_node_summary_matrix(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped = _group_rows_by_system(rows)
    summary: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        system_rows = grouped.get(system, [])
        summary[system] = {
            "count": len(system_rows),
            "answer_relevancy_mean": _safe_mean(row.get("answer_relevancy", 0.0) for row in system_rows),
            "faithfulness_mean": _safe_mean(row.get("faithfulness", 0.0) for row in system_rows),
            "correctness_mean": _safe_mean(row.get("correctness", 0.0) for row in system_rows),
        }
    return summary


def _confusion_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for row in rows:
        pred = _coerce_binary(row.get("runner_has_edge"))
        truth = _coerce_binary(row.get("ground_truth_label"))
        if pred is None or truth is None:
            continue
        if pred == 1 and truth == 1:
            counts["TP"] += 1
        elif pred == 1 and truth == 0:
            counts["FP"] += 1
        elif pred == 0 and truth == 1:
            counts["FN"] += 1
        else:
            counts["TN"] += 1
    return counts


def precision(tp: int, fp: int) -> float:
    denominator = tp + fp
    if denominator <= 0:
        return 0.0
    return round(tp / denominator, 6)


def recall(tp: int, fn: int) -> float:
    denominator = tp + fn
    if denominator <= 0:
        return 0.0
    return round(tp / denominator, 6)


def f1_score(precision_value: float, recall_value: float) -> float:
    denominator = precision_value + recall_value
    if denominator <= 0:
        return 0.0
    return round((2 * precision_value * recall_value) / denominator, 6)


def build_edge_summary_matrix(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped = _group_rows_by_system(rows)
    summary: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        system_rows = grouped.get(system, [])
        counts = _confusion_counts(system_rows)
        p = precision(counts["TP"], counts["FP"])
        r = recall(counts["TP"], counts["FN"])
        summary[system] = {
            "count": len(system_rows),
            "TP": counts["TP"],
            "FP": counts["FP"],
            "FN": counts["FN"],
            "TN": counts["TN"],
            "precision": p,
            "recall": r,
            "f1": f1_score(p, r),
            "answer_relevancy_mean": _safe_mean(row.get("answer_relevancy", 0.0) for row in system_rows),
            "faithfulness_mean": _safe_mean(row.get("faithfulness", 0.0) for row in system_rows),
            "correctness_mean": _safe_mean(row.get("correctness", 0.0) for row in system_rows),
        }
    return summary


def _edge_endpoints(record: dict[str, Any]) -> tuple[str | None, str | None, str | None, str | None, float]:
    source = record.get("source_id") or record.get("source_doc")
    target = record.get("target_id") or record.get("target_doc")
    if not source or not target:
        pair_doc = str(record.get("pair_doc") or "")
        if "->" in pair_doc:
            left, right = [part.strip() for part in pair_doc.split("->", 1)]
            source = source or left
            target = target or right
    if not source or not target:
        return None, None, None, None, 0.0
    source_key = canonical_doc_id(source)
    target_key = canonical_doc_id(target)
    source_label = str(record.get("source_doc") or source_key)
    target_label = str(record.get("target_doc") or target_key)
    if not source_key or not target_key:
        return None, None, None, None, 0.0
    weight = _coerce_float(record.get("score") or record.get("edge_score") or 1.0, 1.0)
    return source_key, target_key, source_label, target_label, weight


def build_undirected_graph(edge_records: Iterable[dict[str, Any]]) -> nx.Graph:
    graph = nx.Graph()
    for record in edge_records:
        source_key, target_key, source_label, target_label, weight = _edge_endpoints(record)
        if not source_key or not target_key:
            continue
        graph.add_node(source_key, label=source_label)
        graph.add_node(target_key, label=target_label)
        existing_weight = graph.get_edge_data(source_key, target_key, default={}).get("weight", 0.0)
        graph.add_edge(
            source_key,
            target_key,
            weight=round(existing_weight + weight, 6),
            pair_doc=str(record.get("pair_doc") or canonical_pair_doc(source_label, target_label)),
            system=normalize_system_name(record.get("system") or record.get("variant")),
        )
    return graph


def build_topology_summary(graph: nx.Graph) -> dict[str, Any]:
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    if node_count == 0:
        return {
            "nodes": 0,
            "edges": 0,
            "average_degree": 0.0,
            "average_weighted_degree": 0.0,
            "diameter": 0,
            "graph_density": 0.0,
            "average_path_length": 0.0,
        }

    degrees = dict(graph.degree())
    weighted_degrees = dict(graph.degree(weight="weight"))
    average_degree = _safe_mean(degrees.values())
    average_weighted_degree = _safe_mean(weighted_degrees.values())
    density = round(nx.density(graph), 6)

    if edge_count == 0:
        diameter = 0
        average_path_length = 0.0
    else:
        if node_count == 1:
            diameter = 0
            average_path_length = 0.0
        else:
            if nx.is_connected(graph):
                work_graph = graph
            else:
                largest_nodes = max(nx.connected_components(graph), key=len)
                work_graph = graph.subgraph(largest_nodes).copy()
            if work_graph.number_of_nodes() <= 1:
                diameter = 0
                average_path_length = 0.0
            else:
                diameter = int(nx.diameter(work_graph))
                average_path_length = round(nx.average_shortest_path_length(work_graph), 6)

    return {
        "nodes": node_count,
        "edges": edge_count,
        "average_degree": round(average_degree, 6),
        "average_weighted_degree": round(average_weighted_degree, 6),
        "diameter": diameter,
        "graph_density": density,
        "average_path_length": average_path_length,
    }


def _topology_edge_weight(row: dict[str, Any]) -> float:
    evaluations = row.get("evaluations")
    if isinstance(evaluations, dict):
        positive = sum(
            1
            for pillar in PILLARS
            if _coerce_binary((evaluations.get(pillar) or {}).get("has_edge")) == 1
        )
        return float(positive)
    runner_has_edge = _coerce_binary(row.get("runner_has_edge"))
    return float(1 if runner_has_edge == 1 else 0)


def _build_topology_rows_by_system(
    node_records: Iterable[dict[str, Any]],
    edge_records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped_nodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    grouped_edges: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in node_records:
        system = normalize_system_name(row.get("system") or row.get("variant"))
        if system not in SYSTEMS:
            continue
        doc_id = canonical_doc_id(row.get("doc_id") or row.get("doc_title") or row.get("title"))
        if not doc_id:
            continue
        grouped_nodes[system].append(
            {
                "system": system,
                "doc_id": doc_id,
                "label": str(row.get("doc_title") or row.get("title") or row.get("doc_id") or "").strip(),
            }
        )

    aggregated_edges: dict[tuple[str, str], dict[str, Any]] = {}
    for row in edge_records:
        system = normalize_system_name(row.get("system") or row.get("variant"))
        if system not in SYSTEMS:
            continue
        weight = _topology_edge_weight(row)
        if weight <= 0:
            continue
        source_doc = str(row.get("source_doc") or row.get("source_id") or "").strip()
        target_doc = str(row.get("target_doc") or row.get("target_id") or "").strip()
        if not source_doc or not target_doc:
            pair_doc = str(row.get("pair_doc") or "")
            if "->" in pair_doc:
                left, right = [part.strip() for part in pair_doc.split("->", 1)]
                source_doc = source_doc or left
                target_doc = target_doc or right
        if not source_doc or not target_doc:
            continue
        pair_key = canonical_pair_key(source_doc, target_doc)
        cache_key = (system, pair_key)
        current = aggregated_edges.get(cache_key)
        if current is None:
            aggregated_edges[cache_key] = {
                "system": system,
                "variant": system,
                "source_doc": source_doc,
                "target_doc": target_doc,
                "pair_doc": str(row.get("pair_doc") or canonical_pair_doc(source_doc, target_doc)).strip(),
                "score": weight,
            }
        else:
            current["score"] = round(_coerce_float(current.get("score"), 0.0) + weight, 6)
    for item in aggregated_edges.values():
        grouped_edges[item["system"]].append(item)
    return {
        system: {
            "nodes": grouped_nodes.get(system, []),
            "edges": grouped_edges.get(system, []),
        }
        for system in SYSTEMS
    }


def _build_topology_graph_by_system(
    node_records: Iterable[dict[str, Any]],
    edge_records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped = _build_topology_rows_by_system(node_records, edge_records)
    summary: dict[str, Any] = {}
    for system in SYSTEMS:
        graph = nx.Graph()
        system_nodes = grouped.get(system, {}).get("nodes", [])
        system_edges = grouped.get(system, {}).get("edges", [])
        for node in system_nodes:
            graph.add_node(node["doc_id"], label=node.get("label", ""))
        summary[system] = build_topology_summary(build_undirected_graph(system_edges) if not system_nodes else graph)
        if system_nodes:
            graph = nx.Graph()
            for node in system_nodes:
                graph.add_node(node["doc_id"], label=node.get("label", ""))
            for edge in system_edges:
                source_key, target_key, source_label, target_label, weight = _edge_endpoints(edge)
                if not source_key or not target_key:
                    continue
                graph.add_node(source_key, label=source_label)
                graph.add_node(target_key, label=target_label)
                existing_weight = graph.get_edge_data(source_key, target_key, default={}).get("weight", 0.0)
                graph.add_edge(
                    source_key,
                    target_key,
                    weight=round(existing_weight + weight, 6),
                    pair_doc=str(edge.get("pair_doc") or canonical_pair_doc(source_label, target_label)),
                    system=normalize_system_name(edge.get("system") or edge.get("variant")),
                )
            summary[system] = build_topology_summary(graph)
    return summary


def _record_has_positive_edge(record: dict[str, Any]) -> bool:
    evaluations = record.get("evaluations")
    if isinstance(evaluations, dict) and evaluations:
        for pillar in PILLARS:
            block = evaluations.get(pillar)
            if isinstance(block, dict) and _coerce_binary(block.get("has_edge")) == 1:
                return True
        return False
    return _coerce_binary(record.get("runner_has_edge")) == 1 or _coerce_binary(record.get("has_edge")) == 1


def build_topology_matrix(
    node_records: Iterable[dict[str, Any]],
    edge_records: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    return _build_topology_graph_by_system(node_records, edge_records)


def build_topology_summary_by_system(
    node_records: Iterable[dict[str, Any]],
    edge_records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    return build_topology_matrix(node_records, edge_records)


def _sum_cost(rows: Iterable[dict[str, Any]], key: str) -> float:
    return round(sum(_coerce_float(row.get(key), 0.0) for row in rows), 6)


def build_cost_summary(
    node_records: Iterable[dict[str, Any]],
    edge_records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    node_grouped = _group_rows_by_system(node_records)
    edge_grouped = _group_rows_by_system(edge_records)
    summary: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        system_nodes = node_grouped.get(system, [])
        system_edges = edge_grouped.get(system, [])
        system_node_metrics = [
            row.get("metrics", {}) if isinstance(row.get("metrics"), dict) else {}
            for row in system_nodes
        ]
        node_total_cost = _sum_cost(
            system_node_metrics,
            "total_cost",
        )
        edge_total_cost = _sum_cost(system_edges, "edge_cost")
        summary[system] = {
            "node_total_cost": node_total_cost,
            "edge_total_cost": edge_total_cost,
            "grand_total_cost": round(node_total_cost + edge_total_cost, 6),
            "avg_node_latency": _safe_mean(row.get("total_latency", 0.0) for row in system_node_metrics),
            "avg_edge_latency": _safe_mean(row.get("edge_generate_latency", 0.0) for row in system_edges),
            "node_count": len(system_nodes),
            "edge_row_count": len(system_edges),
        }
    return summary


def build_control_pair_audit(edge_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    audit: list[dict[str, Any]] = []
    for row in edge_rows:
        pred = _coerce_binary(row.get("runner_has_edge"))
        truth = _coerce_binary(row.get("ground_truth_label"))
        if pred is None or truth is None or pred == truth:
            continue
        if pred == 1 and truth == 1:
            confusion = "TP"
        elif pred == 1 and truth == 0:
            confusion = "FP"
        elif pred == 0 and truth == 1:
            confusion = "FN"
        else:
            confusion = "TN"
        audit.append(
            {
                "system": row.get("system"),
                "edge_gt_pack_id": row.get("edge_gt_pack_id"),
                "pair_doc": row.get("pair_doc"),
                "pillar": row.get("pillar"),
                "runner_has_edge": pred,
                "ground_truth_label": truth,
                "confusion": confusion,
                "runner_gate": row.get("runner_gate"),
                "runner_failed_at": row.get("runner_failed_at"),
                "artifact_path": row.get("artifact_path"),
            }
        )
    return audit


def build_node_detail_matrix(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [flatten_node_judge_record(record) for record in records]


def build_node_summary_matrix(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped = _group_rows_by_system(rows)
    summary: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        system_rows = grouped.get(system, [])
        summary[system] = {
            "count": len(system_rows),
            "answer_relevancy_mean": _safe_mean(row.get("answer_relevancy", 0.0) for row in system_rows),
            "faithfulness_mean": _safe_mean(row.get("faithfulness", 0.0) for row in system_rows),
            "correctness_mean": _safe_mean(row.get("correctness", 0.0) for row in system_rows),
        }
    return summary


def build_edge_score_matrix(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [flatten_edge_judge_record(record) for record in records]


def build_report_payload(
    *,
    node_judge_records: Iterable[dict[str, Any]] | None = None,
    edge_judge_records: Iterable[dict[str, Any]] | None = None,
    node_runner_records: Iterable[dict[str, Any]] | None = None,
    edge_runner_records: Iterable[dict[str, Any]] | None = None,
    control_pair_audit: Iterable[dict[str, Any]] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    node_detail_rows = build_node_detail_matrix(node_judge_records or [])
    edge_score_rows = build_edge_score_matrix(edge_judge_records or [])
    edge_count_rows = build_edge_count_matrix(edge_judge_records or [])
    node_summary = build_node_summary_matrix(node_detail_rows)
    edge_summary = build_edge_summary_matrix(edge_score_rows)
    topology_summary = build_topology_summary_by_system(
        list(node_runner_records or []),
        list(edge_runner_records or edge_count_rows),
    )
    cost_summary = build_cost_summary(node_runner_records or [], edge_runner_records or [])
    audit_rows = list(control_pair_audit or build_control_pair_audit(edge_count_rows))
    confusion_summary = {
        system: {
            "TP": edge_summary[system]["TP"],
            "FP": edge_summary[system]["FP"],
            "FN": edge_summary[system]["FN"],
            "TN": edge_summary[system]["TN"],
            "precision": edge_summary[system]["precision"],
            "recall": edge_summary[system]["recall"],
            "f1": edge_summary[system]["f1"],
        }
        for system in SYSTEMS
    }
    return {
        "generated_at": generated_at or now_iso(),
        "node_detail_matrix": node_detail_rows,
        "node_summary_matrix": node_summary,
        "edge_score_matrix": edge_score_rows,
        "edge_count_matrix": edge_count_rows,
        "edge_summary_matrix": edge_summary,
        "confusion_matrix_results": confusion_summary,
        "topology_results": topology_summary,
        "cost_summary": cost_summary,
        "control_pair_audit": audit_rows,
    }


def _markdown_table(headers: list[str], rows: Iterable[Iterable[Any]]) -> str:
    normalized_rows = [list("" if item is None else str(item) for item in row) for row in rows]
    header_line = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = "\n".join("| " + " | ".join(row) + " |" for row in normalized_rows)
    return "\n".join([header_line, separator, body]).strip()


def render_markdown_report(payload: dict[str, Any]) -> str:
    lines: list[str] = ["# Evaluation Report", ""]
    lines.append(f"- Generated at: {payload.get('generated_at', '')}")
    lines.append("")

    node_summary = payload.get("node_summary_matrix", {})
    lines.append("## Node Summary")
    lines.append(
        _markdown_table(
            ["Metrics", "Baseline", "MySRE"],
            [
                ["Answer Relevancy Mean", node_summary.get("baseline", {}).get("answer_relevancy_mean", 0.0), node_summary.get("mysre", {}).get("answer_relevancy_mean", 0.0)],
                ["Faithfulness Mean", node_summary.get("baseline", {}).get("faithfulness_mean", 0.0), node_summary.get("mysre", {}).get("faithfulness_mean", 0.0)],
                ["Correctness Mean", node_summary.get("baseline", {}).get("correctness_mean", 0.0), node_summary.get("mysre", {}).get("correctness_mean", 0.0)],
            ],
        )
    )
    lines.append("")

    edge_summary = payload.get("edge_summary_matrix", {})
    lines.append("## Edge Summary")
    lines.append(
        _markdown_table(
            ["Metrics", "Baseline", "MySRE"],
            [
                ["Precision", edge_summary.get("baseline", {}).get("precision", 0.0), edge_summary.get("mysre", {}).get("precision", 0.0)],
                ["Recall", edge_summary.get("baseline", {}).get("recall", 0.0), edge_summary.get("mysre", {}).get("recall", 0.0)],
                ["F1", edge_summary.get("baseline", {}).get("f1", 0.0), edge_summary.get("mysre", {}).get("f1", 0.0)],
                ["Answer Relevance Mean", edge_summary.get("baseline", {}).get("answer_relevancy_mean", 0.0), edge_summary.get("mysre", {}).get("answer_relevancy_mean", 0.0)],
                ["Faithfulness Mean", edge_summary.get("baseline", {}).get("faithfulness_mean", 0.0), edge_summary.get("mysre", {}).get("faithfulness_mean", 0.0)],
                ["Correctness Mean", edge_summary.get("baseline", {}).get("correctness_mean", 0.0), edge_summary.get("mysre", {}).get("correctness_mean", 0.0)],
            ],
        )
    )
    lines.append("")

    topology = payload.get("topology_results", {})
    topology_baseline = topology.get("baseline", {}) if isinstance(topology, dict) else {}
    topology_mysre = topology.get("mysre", {}) if isinstance(topology, dict) else {}
    if not topology_baseline and not topology_mysre and isinstance(topology, dict):
        topology_baseline = topology
        topology_mysre = {}
    lines.append("## Topology Summary")
    lines.append(
        _markdown_table(
            ["Metric", "Baseline", "MySRE"],
            [
                ["nodes", topology_baseline.get("nodes", 0), topology_mysre.get("nodes", 0)],
                ["edges", topology_baseline.get("edges", 0), topology_mysre.get("edges", 0)],
                ["average_degree", topology_baseline.get("average_degree", 0.0), topology_mysre.get("average_degree", 0.0)],
                ["average_weighted_degree", topology_baseline.get("average_weighted_degree", 0.0), topology_mysre.get("average_weighted_degree", 0.0)],
                ["diameter", topology_baseline.get("diameter", 0), topology_mysre.get("diameter", 0)],
                ["graph_density", topology_baseline.get("graph_density", 0.0), topology_mysre.get("graph_density", 0.0)],
                ["average_path_length", topology_baseline.get("average_path_length", 0.0), topology_mysre.get("average_path_length", 0.0)],
            ],
        )
    )
    lines.append("")

    cost_summary = payload.get("cost_summary", {})
    lines.append("## Cost Summary")
    lines.append(
        _markdown_table(
            ["Metrics", "Baseline", "MySRE"],
            [
                ["Node Total Cost", cost_summary.get("baseline", {}).get("node_total_cost", 0.0), cost_summary.get("mysre", {}).get("node_total_cost", 0.0)],
                ["Edge Total Cost", cost_summary.get("baseline", {}).get("edge_total_cost", 0.0), cost_summary.get("mysre", {}).get("edge_total_cost", 0.0)],
                ["Grand Total Cost", cost_summary.get("baseline", {}).get("grand_total_cost", 0.0), cost_summary.get("mysre", {}).get("grand_total_cost", 0.0)],
                ["Avg Node Latency", cost_summary.get("baseline", {}).get("avg_node_latency", 0.0), cost_summary.get("mysre", {}).get("avg_node_latency", 0.0)],
                ["Avg Edge Latency", cost_summary.get("baseline", {}).get("avg_edge_latency", 0.0), cost_summary.get("mysre", {}).get("avg_edge_latency", 0.0)],
            ],
        )
    )
    lines.append("")

    return "\n".join(lines).strip() + "\n"


def write_report_outputs(payload: dict[str, Any]) -> None:
    write_json(REPORT_JSON_PATH, payload)
    write_json(CONFUSION_MATRIX_PATH, payload.get("confusion_matrix_results", {}))
    write_json(TOPOLOGY_RESULTS_PATH, payload.get("topology_results", {}))
    write_json(CONTROL_PAIR_AUDIT_PATH, payload.get("control_pair_audit", []))
    write_markdown(REPORT_MD_PATH, render_markdown_report(payload))


def _match_evidence_pack_by_doc(doc_title: str, evidence_packs: list[dict[str, Any]]) -> dict[str, Any] | None:
    target = canonical_doc_id(doc_title)
    for pack in evidence_packs:
        candidates = [
            canonical_doc_id(pack.get("doc_title")),
            canonical_doc_id(pack.get("title")),
            canonical_doc_id(pack.get("evidence_pack_id")),
        ]
        if target in candidates:
            return pack
    return None


def _pillar_chunk_from_payload(payload: dict[str, Any], pillar: str) -> str:
    chunks = payload.get("chunks")
    if isinstance(chunks, list):
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            if str(chunk.get("pillar", "")).strip().lower() != pillar:
                continue
            text = chunk.get("text") or chunk.get("chunk") or ""
            if text:
                return str(text)
    if isinstance(chunks, dict):
        candidate = chunks.get(pillar)
        if isinstance(candidate, dict):
            return str(candidate.get("text") or candidate.get("chunk") or "")
        if candidate is not None:
            return str(candidate)
    value = payload.get(pillar)
    if isinstance(value, dict):
        return str(value.get("text") or value.get("chunk") or "")
    return str(value or "")


def _edge_gt_lookup(edge_gt_items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for item in edge_gt_items:
        pair_doc = str(item.get("pair_doc", "") or "").strip()
        if pair_doc:
            lookup[pair_doc] = item
        source_doc = item.get("source_doc")
        target_doc = item.get("target_doc")
        if source_doc and target_doc:
            lookup[canonical_pair_key(source_doc, target_doc)] = item
            lookup[canonical_pair_doc(source_doc, target_doc)] = item
            lookup[canonical_pair_doc(target_doc, source_doc)] = item
    return lookup


def _call_llm_json(system_prompt: str, user_prompt: str) -> dict[str, Any]:
    client = create_gateway_llm_client()
    response = client.chat.completions.create(
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=1.0,
        timeout=120.0,
    )
    raw = response.choices[0].message.content if response and response.choices else None
    if not raw:
        raise ValueError("empty llm response")
    result = parse_llm_json_object(
        raw,
        config=JSONParseConfig(expected_type="object", context="evaluation-utils-judge"),
    )
    if not result.success or not isinstance(result.data, dict):
        raise ValueError("Evaluation judge JSON parse failed: " + "; ".join(result.errors))
    return result.data


def _node_judge_item(system: str, node_artifact: dict[str, Any], evidence_pack: dict[str, Any], pillar: str, judge_payload: dict[str, Any]) -> dict[str, Any]:
    extracted_output = str(node_artifact.get("data", {}).get("pillars", {}).get(pillar, "") or "")
    return {
        "artifact_type": "node_judge",
        "system": system,
        "doc_id": evidence_pack.get("evidence_pack_id") or canonical_doc_id(node_artifact.get("doc_title")),
        "doc_title": str(node_artifact.get("doc_title", "") or evidence_pack.get("doc_title", "")),
        "pillar": pillar,
        "evidence_pack_id": evidence_pack.get("evidence_pack_id"),
        "extracted_output": extracted_output,
        "answer_relevancy": _coerce_score_block(judge_payload.get("answer_relevancy")),
        "faithfulness": _coerce_score_block(judge_payload.get("faithfulness")),
        "correctness": _coerce_score_block(judge_payload.get("correctness")),
        "judge_payload": judge_payload,
        "evidence_pack": evidence_pack,
    }


def _edge_judge_item(system: str, edge_artifact: dict[str, Any], edge_gt_item: dict[str, Any], pillar: str, judge_payload: dict[str, Any]) -> dict[str, Any]:
    source_evidence = dict(edge_gt_item.get("source_evidence", {}) or {})
    target_evidence = dict(edge_gt_item.get("target_evidence", {}) or {})
    runner_edge_output = edge_artifact.get("runner_edge_output", {})
    if not isinstance(runner_edge_output, dict):
        runner_edge_output = {}
    return {
        "artifact_type": "edge_judge",
        "system": system,
        "edge_gt_pack_id": edge_gt_item.get("edge_gt_pack_id"),
        "pair_doc": edge_gt_item.get("pair_doc") or edge_artifact.get("pair_doc"),
        "source_doc": edge_gt_item.get("source_doc") or edge_artifact.get("source_doc"),
        "target_doc": edge_gt_item.get("target_doc") or edge_artifact.get("target_doc"),
        "pillar": pillar,
        "source_evidence_id": source_evidence.get("evidence_pack_id") or canonical_doc_id(edge_gt_item.get("source_doc")),
        "target_evidence_id": target_evidence.get("evidence_pack_id") or canonical_doc_id(edge_gt_item.get("target_doc")),
        "source_evidence": source_evidence,
        "target_evidence": target_evidence,
        "runner_edge_output": runner_edge_output,
        "ground_truth_label": _coerce_binary(edge_gt_item.get(pillar)),
        "answer_relevancy": _coerce_score_block(judge_payload.get("answer_relevancy")),
        "faithfulness": _coerce_score_block(judge_payload.get("faithfulness")),
        "correctness": _coerce_score_block(judge_payload.get("correctness")),
        "judge_payload": judge_payload,
    }


def run_node_evaluation(system: str, limit: int | None = None, **_kwargs: Any) -> dict[str, Any]:
    runner_items = load_node_runner_artifacts(system, limit=limit)
    evidence_packs = load_evidence_packs(limit=limit)
    records: list[dict[str, Any]] = []
    for item in runner_items:
        payload = item["payload"]
        if not isinstance(payload, dict):
            continue
        metadata = payload.get("data", {}).get("metadata", {}) if isinstance(payload.get("data"), dict) else {}
        node_doc_label = str(
            payload.get("doc_title")
            or payload.get("doc_id")
            or metadata.get("title")
            or ""
        )
        evidence_pack = _match_evidence_pack_by_doc(node_doc_label, evidence_packs)
        if evidence_pack is None:
            continue
        for pillar in PILLARS:
            prompt = build_node_judge_prompt(
                system=system,
                doc_id=str(evidence_pack.get("evidence_pack_id", "")),
                doc_title=str(node_doc_label or evidence_pack.get("doc_title", "")),
                pillar=pillar,
                evidence_pack_id=str(evidence_pack.get("evidence_pack_id", "")),
                evidence_title=str(evidence_pack.get("title", "") or evidence_pack.get("doc_title", "") or ""),
                evidence_abstract=str(evidence_pack.get("abstract", "") or ""),
                evidence_pillar_text=str(evidence_pack.get(pillar, "") or ""),
                evidence_chunk=_pillar_chunk_from_payload(evidence_pack, pillar),
                extracted_output=str(payload.get("data", {}).get("pillars", {}).get(pillar, "") or ""),
            )
            judge_payload = _call_llm_json(prompt["system"], prompt["user"])
            records.append(_node_judge_item(system, payload, evidence_pack, pillar, judge_payload))
    detail_matrix = build_node_detail_matrix(records)
    summary_matrix = build_node_summary_matrix(detail_matrix)
    result = {
        "system": system,
        "generated_at": now_iso(),
        "items": records,
        "detail_matrix": detail_matrix,
        "summary_matrix": summary_matrix,
    }
    write_json(NODE_RESULT_PATHS[system], result)
    write_json(NODE_PILLAR_PATHS[system], detail_matrix)
    return result


def run_edge_evaluation(system: str, limit: int | None = None, **_kwargs: Any) -> dict[str, Any]:
    node_items = load_node_runner_artifacts(system, limit=limit)
    runner_items = load_edge_runner_artifacts(system, limit=limit)
    edge_gt_items = load_edge_ground_truth_packs(limit=None)
    edge_gt_lookup = _edge_gt_lookup(edge_gt_items)
    runner_lookup = _edge_runner_lookup(runner_items, system)

    node_titles: list[str] = []
    seen_titles: set[str] = set()
    for item in node_items:
        payload = item.get("payload")
        if not isinstance(payload, dict):
            continue
        title = str(payload.get("doc_title") or payload.get("file_name") or payload.get("doc_id") or "").strip()
        if not title:
            continue
        key = canonical_doc_id(title)
        if not key or key in seen_titles:
            continue
        seen_titles.add(key)
        node_titles.append(title)

    records: list[dict[str, Any]] = []
    seen_pair_keys: set[str] = set()
    for left_title, right_title in combinations(node_titles, 2):
        pair_key = canonical_pair_key(left_title, right_title)
        if pair_key in seen_pair_keys:
            continue
        seen_pair_keys.add(pair_key)

        edge_gt_item = (
            edge_gt_lookup.get(pair_key)
            or edge_gt_lookup.get(canonical_pair_doc(left_title, right_title))
            or edge_gt_lookup.get(canonical_pair_doc(right_title, left_title))
        )
        if edge_gt_item is None:
            continue

        runner_record = (
            runner_lookup.get(pair_key)
            or runner_lookup.get(canonical_pair_doc(left_title, right_title))
            or runner_lookup.get(canonical_pair_doc(right_title, left_title))
            or _default_edge_pair_record(
                system=system,
                source_doc=left_title,
                target_doc=right_title,
                pair_doc=edge_gt_item.get("pair_doc"),
            )
        )
        runner_record = normalize_edge_runner_record(runner_record, system)
        runner_record["source_doc"] = str(runner_record.get("source_doc") or left_title).strip()
        runner_record["target_doc"] = str(runner_record.get("target_doc") or right_title).strip()
        runner_record["pair_doc"] = str(
            runner_record.get("pair_doc") or edge_gt_item.get("pair_doc") or canonical_pair_doc(left_title, right_title)
        ).strip()
        for pillar_name in PILLARS:
            runner_record["evaluations"].setdefault(pillar_name, _normalize_edge_runner_block({}, system))

        for pillar in PILLARS:
            runner_edge_output = dict(runner_record["evaluations"].get(pillar, {}) or {})
            prompt = build_edge_judge_prompt(
                system=system,
                pair_doc=str(edge_gt_item.get("pair_doc", runner_record.get("pair_doc", ""))),
                source_doc=str(edge_gt_item.get("source_doc", runner_record.get("source_doc", ""))),
                target_doc=str(edge_gt_item.get("target_doc", runner_record.get("target_doc", ""))),
                pillar=pillar,
                source_evidence_id=str((edge_gt_item.get("source_evidence", {}) or {}).get("evidence_pack_id", "") or canonical_doc_id(edge_gt_item.get("source_doc", runner_record.get("source_doc", "")))),
                target_evidence_id=str((edge_gt_item.get("target_evidence", {}) or {}).get("evidence_pack_id", "") or canonical_doc_id(edge_gt_item.get("target_doc", runner_record.get("target_doc", "")))),
                source_evidence_title=str((edge_gt_item.get("source_evidence", {}) or {}).get("title", "") or (edge_gt_item.get("source_evidence", {}) or {}).get("doc_title", "") or edge_gt_item.get("source_doc", runner_record.get("source_doc", ""))),
                source_evidence_abstract=str((edge_gt_item.get("source_evidence", {}) or {}).get("abstract", "") or ""),
                source_pillar_text=str((edge_gt_item.get("source_evidence", {}) or {}).get(pillar, "") or edge_gt_item.get(pillar, "") or ""),
                source_chunk=_pillar_chunk_from_payload(dict(edge_gt_item.get("source_evidence", {}) or {}), pillar),
                target_evidence_title=str((edge_gt_item.get("target_evidence", {}) or {}).get("title", "") or (edge_gt_item.get("target_evidence", {}) or {}).get("doc_title", "") or edge_gt_item.get("target_doc", runner_record.get("target_doc", ""))),
                target_evidence_abstract=str((edge_gt_item.get("target_evidence", {}) or {}).get("abstract", "") or ""),
                target_pillar_text=str((edge_gt_item.get("target_evidence", {}) or {}).get(pillar, "") or edge_gt_item.get(pillar, "") or ""),
                target_chunk=_pillar_chunk_from_payload(dict(edge_gt_item.get("target_evidence", {}) or {}), pillar),
                runner_edge_output=runner_edge_output,
                ground_truth_label=_coerce_int(edge_gt_item.get(pillar, 0)),
                edge_gt_pack_id=str(edge_gt_item.get("edge_gt_pack_id", "")),
            )
            judge_payload = _call_llm_json(prompt["system"], prompt["user"])
            records.append(
                _edge_judge_item(
                    system,
                    {
                        "pair_doc": runner_record["pair_doc"],
                        "source_doc": runner_record["source_doc"],
                        "target_doc": runner_record["target_doc"],
                        "runner_edge_output": runner_edge_output,
                    },
                    edge_gt_item,
                    pillar,
                    judge_payload,
                )
            )

    count_matrix = build_edge_count_matrix(records)
    score_matrix = build_edge_score_matrix(records)
    summary_matrix = build_edge_summary_matrix(score_matrix)
    topology_results = build_topology_matrix(node_items, runner_items)
    cost_summary = build_cost_summary(node_items, runner_items)
    control_pair_audit = build_control_pair_audit(count_matrix)
    result = {
        "system": system,
        "generated_at": now_iso(),
        "items": records,
        "count_matrix": count_matrix,
        "score_matrix": score_matrix,
        "summary_matrix": summary_matrix,
        "topology": topology_results,
        "cost_summary": cost_summary,
        "control_pair_audit": control_pair_audit,
    }
    write_json(EDGE_RESULT_PATHS[system], result)
    write_json(EDGE_PILLAR_PATHS[system], score_matrix)
    return result


def run_node_baseline_evaluation(limit: int | None = None, **kwargs: Any) -> dict[str, Any]:
    return run_node_evaluation("baseline", limit=limit, **kwargs)


def run_node_mysre_evaluation(limit: int | None = None, **kwargs: Any) -> dict[str, Any]:
    return run_node_evaluation("mysre", limit=limit, **kwargs)


def run_edge_baseline_evaluation(limit: int | None = None, **kwargs: Any) -> dict[str, Any]:
    return run_edge_evaluation("baseline", limit=limit, **kwargs)


def run_edge_mysre_evaluation(limit: int | None = None, **kwargs: Any) -> dict[str, Any]:
    return run_edge_evaluation("mysre", limit=limit, **kwargs)


def build_evaluation_report(
    *,
    node_baseline: dict[str, Any] | None = None,
    node_mysre: dict[str, Any] | None = None,
    edge_baseline: dict[str, Any] | None = None,
    edge_mysre: dict[str, Any] | None = None,
    **_kwargs: Any,
) -> dict[str, Any]:
    if node_baseline is None:
        node_baseline = load_json(NODE_RESULT_PATHS["baseline"], {"summary_matrix": {}})
    if node_mysre is None:
        node_mysre = load_json(NODE_RESULT_PATHS["mysre"], {"summary_matrix": {}})
    if edge_baseline is None:
        edge_baseline = load_json(EDGE_RESULT_PATHS["baseline"], {"summary_matrix": {}, "count_matrix": [], "topology": {}, "cost_summary": {}, "control_pair_audit": []})
    if edge_mysre is None:
        edge_mysre = load_json(EDGE_RESULT_PATHS["mysre"], {"summary_matrix": {}, "count_matrix": [], "topology": {}, "cost_summary": {}, "control_pair_audit": []})

    report = build_report_payload(
        node_judge_records=(node_baseline.get("items", []) or []) + (node_mysre.get("items", []) or []),
        edge_judge_records=(edge_baseline.get("items", []) or []) + (edge_mysre.get("items", []) or []),
        node_runner_records=load_node_runner_artifacts("baseline") + load_node_runner_artifacts("mysre"),
        edge_runner_records=load_edge_runner_artifacts("baseline") + load_edge_runner_artifacts("mysre"),
        control_pair_audit=(edge_baseline.get("control_pair_audit", []) or []) + (edge_mysre.get("control_pair_audit", []) or []),
    )
    write_report_outputs(report)
    return report


def summarize_system_rows(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return build_node_summary_matrix(rows)


def load_mode_runner_artifacts(mode: str, limit: int | None = None) -> list[dict[str, Any]]:
    mode = normalize_system_name(mode)
    if mode in SYSTEMS:
        return load_node_runner_artifacts(mode, limit=limit)
    if mode.startswith("node-"):
        return load_node_runner_artifacts(mode.split("-", 1)[1], limit=limit)
    if mode.startswith("edge-"):
        return load_edge_runner_artifacts(mode.split("-", 1)[1], limit=limit)
    return []


def write_report_outputs(payload: dict[str, Any]) -> None:
    write_json(REPORT_JSON_PATH, payload)
    write_json(CONFUSION_MATRIX_PATH, payload.get("confusion_matrix_results", {}))
    write_json(TOPOLOGY_RESULTS_PATH, payload.get("topology_results", {}))
    write_json(CONTROL_PAIR_AUDIT_PATH, payload.get("control_pair_audit", []))
    write_markdown(REPORT_MD_PATH, render_markdown_report(payload))


# === REPORT MODE - NEW SCHEMA BUILDERS ===
# Builders below consume the new evaluator result JSON schema:
#   judge_correctness_score, judge_faithfulness_score, judge_label,
#   confusion_class, status, system, pillar, ...
# They are intentionally namespaced with the "_new_" prefix to keep the
# legacy builders above untouched and avoid accidental schema mixing.


def _group_new_records_by_system(
    records: Iterable[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {system: [] for system in SYSTEMS}
    for record in records:
        sys_name = normalize_system_name(record.get("system"))
        if sys_name in grouped:
            grouped[sys_name].append(record)
    return grouped


def _evaluated_new_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    evaluated: list[dict[str, Any]] = []
    for record in records:
        if record.get("status") != "success":
            continue
        if record.get("judge_correctness_score") is None:
            continue
        if record.get("judge_faithfulness_score") is None:
            continue
        evaluated.append(record)
    return evaluated


def _new_semantic_block(records: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = _evaluated_new_records(records)
    correctness_scores = [float(item["judge_correctness_score"]) for item in evaluated]
    faithfulness_scores = [float(item["judge_faithfulness_score"]) for item in evaluated]
    pass_count = sum(1 for item in evaluated if item.get("judge_label") == "pass")
    evaluated_rows = len(evaluated)
    return {
        "mean_correctness_score": round(mean(correctness_scores), 6) if correctness_scores else None,
        "mean_faithfulness_score": round(mean(faithfulness_scores), 6) if faithfulness_scores else None,
        "pass_rate": round(pass_count / evaluated_rows, 6) if evaluated_rows else None,
    }


def build_new_node_summary_matrix(
    records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped = _group_new_records_by_system(records)
    result: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        sys_records = grouped[system]
        semantic = _new_semantic_block(sys_records)
        result[system] = {
            "total_node_rows": len(sys_records),
            "mean_correctness_score": semantic["mean_correctness_score"],
            "mean_faithfulness_score": semantic["mean_faithfulness_score"],
            "pass_rate": semantic["pass_rate"],
        }
    return result


def build_new_node_pillar_summary_matrix(
    records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    records_list = list(records)
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for pillar in PILLARS:
        pillar_records = [record for record in records_list if str(record.get("pillar") or "").strip().lower() == pillar]
        grouped = _group_new_records_by_system(pillar_records)
        result[pillar] = {}
        for system in SYSTEMS:
            result[pillar][system] = _new_semantic_block(grouped[system])
    return result


def _new_classification_block(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for record in records:
        confusion = str(record.get("confusion_class") or "").strip()
        if confusion in counts:
            counts[confusion] += 1
    precision_value = precision(counts["TP"], counts["FP"])
    recall_value = recall(counts["TP"], counts["FN"])
    precision_denominator = counts["TP"] + counts["FP"]
    recall_denominator = counts["TP"] + counts["FN"]
    if (precision_denominator + recall_denominator) <= 0 or (precision_value + recall_value) <= 0:
        f1 = None
    else:
        f1 = f1_score(precision_value, recall_value)
    return {
        "TP": counts["TP"],
        "FP": counts["FP"],
        "FN": counts["FN"],
        "TN": counts["TN"],
        "precision": precision_value if precision_denominator > 0 else None,
        "recall": recall_value if recall_denominator > 0 else None,
        "f1": f1,
    }


def build_new_edge_classification_summary_matrix(
    records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped = _group_new_records_by_system(records)
    result: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        result[system] = _new_classification_block(grouped[system])
    return result


def build_new_edge_pillar_classification_summary_matrix(
    records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    records_list = list(records)
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for pillar in PILLARS:
        pillar_records = [record for record in records_list if str(record.get("pillar") or "").strip().lower() == pillar]
        grouped = _group_new_records_by_system(pillar_records)
        result[pillar] = {}
        for system in SYSTEMS:
            result[pillar][system] = _new_classification_block(grouped[system])
    return result


def build_new_edge_semantic_summary_matrix(
    records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped = _group_new_records_by_system(records)
    result: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        result[system] = _new_semantic_block(grouped[system])
    return result


def _topology_summary_with_components(graph: nx.Graph) -> dict[str, Any]:
    summary = build_topology_summary(graph)
    summary["connected_components"] = int(nx.number_connected_components(graph))
    return summary


def _build_topology_graph_for_system(
    *,
    system: str,
    node_artifacts: list[dict[str, Any]],
    edge_artifacts: list[dict[str, Any]],
) -> nx.Graph:
    graph = nx.Graph()
    seen_nodes: set[str] = set()
    for artifact in node_artifacts:
        payload = artifact.get("payload") if isinstance(artifact.get("payload"), dict) else artifact
        if not isinstance(payload, dict):
            continue
        title = str(
            payload.get("file_name")
            or payload.get("doc_title")
            or payload.get("doc_id")
            or (payload.get("data") or {}).get("metadata", {}).get("title")
            or ""
        ).strip()
        if not title:
            continue
        doc_id = canonical_doc_id(title)
        if not doc_id or doc_id in seen_nodes:
            continue
        seen_nodes.add(doc_id)
        graph.add_node(doc_id, label=title)

    aggregated_edges: dict[tuple[str, str], dict[str, Any]] = {}
    for artifact in edge_artifacts:
        payload = artifact.get("payload") if isinstance(artifact.get("payload"), dict) else artifact
        if not isinstance(payload, dict):
            continue
        evaluations = payload.get("evaluations") or {}
        if not isinstance(evaluations, dict):
            continue
        positive_count = 0
        for pillar in PILLARS:
            block = evaluations.get(pillar) or {}
            if isinstance(block, dict) and _coerce_binary(block.get("has_edge")) == 1:
                positive_count += 1
        if positive_count <= 0:
            continue
        source_doc = str(payload.get("source_doc") or "").strip()
        target_doc = str(payload.get("target_doc") or "").strip()
        if not source_doc or not target_doc:
            continue
        source_key = canonical_doc_id(source_doc)
        target_key = canonical_doc_id(target_doc)
        if not source_key or not target_key or source_key == target_key:
            continue
        edge_key = tuple(sorted([source_key, target_key]))
        current = aggregated_edges.get(edge_key)
        if current is None:
            aggregated_edges[edge_key] = {
                "source_key": source_key,
                "target_key": target_key,
                "source_label": source_doc,
                "target_label": target_doc,
                "weight": float(positive_count),
            }
        else:
            current["weight"] = round(float(current["weight"]) + float(positive_count), 6)

    for edge in aggregated_edges.values():
        if edge["source_key"] not in graph:
            graph.add_node(edge["source_key"], label=edge["source_label"])
        if edge["target_key"] not in graph:
            graph.add_node(edge["target_key"], label=edge["target_label"])
        graph.add_edge(
            edge["source_key"],
            edge["target_key"],
            weight=edge["weight"],
            system=system,
        )
    return graph


def build_new_topology_matrix(
    *,
    node_records: Iterable[dict[str, Any]],
    edge_records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    graph_by_system: dict[str, nx.Graph] = {
        system: nx.Graph(name=f"{system}_topology_graph")
        for system in SYSTEMS
    }

    for record in node_records:
        system = normalize_system_name(record.get("system"))
        if system not in graph_by_system:
            continue
        doc_id = canonical_doc_id(record.get("doc_id"))
        source_file = str(record.get("source_file") or "").strip()
        if not doc_id:
            continue
        graph = graph_by_system[system]
        if doc_id not in graph:
            graph.add_node(doc_id, label=source_file or doc_id)

    aggregated_edges: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        system: {}
        for system in SYSTEMS
    }
    for record in edge_records:
        system = normalize_system_name(record.get("system"))
        if system not in aggregated_edges:
            continue
        if _coerce_int(record.get("runner_has_edge"), 0) != 1:
            continue
        source_doc_id = canonical_doc_id(record.get("source_doc_id"))
        target_doc_id = canonical_doc_id(record.get("target_doc_id"))
        if not source_doc_id or not target_doc_id or source_doc_id == target_doc_id:
            continue
        edge_key = tuple(sorted([source_doc_id, target_doc_id]))
        current = aggregated_edges[system].get(edge_key)
        if current is None:
            aggregated_edges[system][edge_key] = {
                "source_key": source_doc_id,
                "target_key": target_doc_id,
                "weight": 1.0,
            }
        else:
            current["weight"] = round(float(current["weight"]) + 1.0, 6)

    result: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        graph = graph_by_system[system]
        for edge in aggregated_edges[system].values():
            if edge["source_key"] not in graph:
                graph.add_node(edge["source_key"], label=edge["source_key"])
            if edge["target_key"] not in graph:
                graph.add_node(edge["target_key"], label=edge["target_key"])
            graph.add_edge(
                edge["source_key"],
                edge["target_key"],
                weight=edge["weight"],
                system=system,
            )
        result[system] = _topology_summary_with_components(graph)
    return result


def _node_cost_row_from_artifact(
    *,
    system: str,
    artifact: dict[str, Any],
) -> dict[str, Any] | None:
    payload = artifact.get("payload") if isinstance(artifact.get("payload"), dict) else artifact
    if not isinstance(payload, dict):
        return None
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    source_file = str(
        payload.get("file_name")
        or payload.get("doc_id")
        or payload.get("doc_title")
        or (payload.get("data") or {}).get("metadata", {}).get("title")
        or ""
    ).strip()
    doc_id = canonical_doc_id(source_file) or canonical_doc_id(payload.get("node_id"))
    if not doc_id:
        return None
    status_value = payload.get("status")
    if not status_value:
        status_value = metrics.get("status") if isinstance(metrics.get("status"), str) else "unknown"
    return {
        "system": system,
        "doc_id": doc_id,
        "source_file": source_file,
        "pages": _coerce_int(metrics.get("pages"), 0),
        "llm_token_in": _coerce_int(
            metrics.get("node_llm_token_in")
            if metrics.get("node_llm_token_in") is not None
            else metrics.get("token_llm_in"),
            0,
        ),
        "llm_token_out": _coerce_int(
            metrics.get("node_llm_token_out")
            if metrics.get("node_llm_token_out") is not None
            else metrics.get("token_llm_out"),
            0,
        ),
        "embedding_token": _coerce_int(
            metrics.get("node_embedding_token")
            if metrics.get("node_embedding_token") is not None
            else metrics.get("token_embed_in"),
            0,
        ),
        "cost_usd": round(_coerce_float(metrics.get("total_cost"), 0.0), 6),
        "latency_seconds": round(_coerce_float(metrics.get("total_latency"), 0.0), 3),
        "status": str(status_value or "unknown").strip(),
    }


def build_new_node_cost_matrix(
    *,
    node_records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for record in node_records:
        system = normalize_system_name(record.get("system"))
        doc_id = canonical_doc_id(record.get("doc_id"))
        source_file = str(record.get("source_file") or "").strip()
        if system not in SYSTEMS or not doc_id:
            continue
        key = (system, doc_id)
        bucket = grouped.setdefault(
            key,
            {
                "system": system,
                "doc_id": doc_id,
                "source_file": source_file,
                "pages": None,
                "llm_token_in": None,
                "llm_token_out": None,
                "embedding_token": None,
                "cost_usd": None,
                "latency_seconds": None,
                "status_values": [],
            },
        )
        if source_file and not bucket["source_file"]:
            bucket["source_file"] = source_file
        status_value = str(record.get("status") or "").strip()
        if status_value:
            bucket["status_values"].append(status_value)

    rows: list[dict[str, Any]] = []
    for bucket in grouped.values():
        status_values = bucket.pop("status_values", [])
        if any(status == "failed" for status in status_values):
            bucket["status"] = "failed"
        elif status_values:
            bucket["status"] = "success"
        else:
            bucket["status"] = "unknown"
        rows.append(bucket)
    rows.sort(key=lambda row: (str(row.get("system") or ""), str(row.get("doc_id") or "")))
    return rows


def build_new_edge_cost_matrix(
    *,
    edge_records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for record in edge_records:
        system = normalize_system_name(record.get("system"))
        edge_ref_id = str(record.get("edge_ref_id") or "").strip()
        pair_doc = str(record.get("pair_doc") or "").strip()
        if system not in SYSTEMS or not edge_ref_id:
            continue
        key = (system, edge_ref_id)
        bucket = grouped.setdefault(
            key,
            {
                "system": system,
                "edge_ref_id": edge_ref_id,
                "pair_doc": pair_doc,
                "llm_token_in": None,
                "llm_token_out": None,
                "cost_usd": None,
                "latency_seconds": None,
                "status_values": [],
            },
        )
        if pair_doc and not bucket["pair_doc"]:
            bucket["pair_doc"] = pair_doc
        status_value = str(record.get("status") or "").strip()
        if status_value:
            bucket["status_values"].append(status_value)

    rows: list[dict[str, Any]] = []
    for bucket in grouped.values():
        status_values = bucket.pop("status_values", [])
        if any(status == "failed" for status in status_values):
            bucket["status"] = "failed"
        elif status_values:
            bucket["status"] = "success"
        else:
            bucket["status"] = "unknown"
        rows.append(bucket)
    rows.sort(key=lambda row: (str(row.get("system") or ""), str(row.get("edge_ref_id") or "")))
    return rows


def build_new_cost_summary_matrix(
    *,
    node_cost_rows: Iterable[dict[str, Any]],
    edge_cost_rows: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    node_rows = list(node_cost_rows)
    edge_rows = list(edge_cost_rows)
    result: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        system_node_rows = [row for row in node_rows if normalize_system_name(row.get("system")) == system]
        system_edge_rows = [row for row in edge_rows if normalize_system_name(row.get("system")) == system]
        node_cost_values = [
            float(row["cost_usd"])
            for row in system_node_rows
            if row.get("cost_usd") is not None
        ]
        edge_cost_values = [
            float(row["cost_usd"])
            for row in system_edge_rows
            if row.get("cost_usd") is not None
        ]
        node_latencies = [
            float(row["latency_seconds"])
            for row in system_node_rows
            if row.get("latency_seconds") is not None
        ]
        edge_latencies = [
            float(row["latency_seconds"])
            for row in system_edge_rows
            if row.get("latency_seconds") is not None
        ]
        node_total = round(sum(node_cost_values), 6) if node_cost_values else None
        edge_total = round(sum(edge_cost_values), 6) if edge_cost_values else None
        grand_total = None
        if node_total is not None or edge_total is not None:
            grand_total = round((node_total or 0.0) + (edge_total or 0.0), 6)
        total_runtime = round(sum(node_latencies) + sum(edge_latencies), 3) if (node_latencies or edge_latencies) else None
        result[system] = {
            "node_total_cost_usd": node_total,
            "edge_total_cost_usd": edge_total,
            "grand_total_cost_usd": grand_total,
            "mean_node_latency_seconds": _safe_mean(node_latencies),
            "mean_edge_latency_seconds": _safe_mean(edge_latencies),
            "total_runtime_seconds": total_runtime,
        }
    return result


def build_new_report_payload(
    *,
    node_baseline_records: Iterable[dict[str, Any]],
    node_mysre_records: Iterable[dict[str, Any]],
    node_mysre_rerank_records: Iterable[dict[str, Any]] = (),
    node_old_mysre_records: Iterable[dict[str, Any]] = (),
    edge_baseline_records: Iterable[dict[str, Any]],
    edge_mysre_records: Iterable[dict[str, Any]],
    edge_mysre_rerank_records: Iterable[dict[str, Any]] = (),
    edge_old_mysre_records: Iterable[dict[str, Any]] = (),
    generated_at: str | None = None,
) -> dict[str, Any]:
    all_node_records = (
        list(node_baseline_records)
        + list(node_mysre_records)
        + list(node_mysre_rerank_records)
        + list(node_old_mysre_records)
    )
    all_edge_records = (
        list(edge_baseline_records)
        + list(edge_mysre_records)
        + list(edge_mysre_rerank_records)
        + list(edge_old_mysre_records)
    )
    rubric_versions = sorted(
        {
            str(record.get("rubric_version") or "").strip()
            for record in all_node_records + all_edge_records
            if str(record.get("rubric_version") or "").strip()
        }
    )
    node_cost_rows = build_new_node_cost_matrix(node_records=all_node_records)
    edge_cost_rows = build_new_edge_cost_matrix(edge_records=all_edge_records)
    return {
        "generated_at": generated_at or now_iso(),
        "rubric_versions": rubric_versions,
        "node_detail_matrix": all_node_records,
        "edge_detail_matrix": all_edge_records,
        "node_summary_matrix": build_new_node_summary_matrix(all_node_records),
        "node_pillar_summary_matrix": build_new_node_pillar_summary_matrix(all_node_records),
        "edge_classification_summary_matrix": build_new_edge_classification_summary_matrix(all_edge_records),
        "edge_pillar_classification_summary_matrix": build_new_edge_pillar_classification_summary_matrix(all_edge_records),
        "edge_semantic_summary_matrix": build_new_edge_semantic_summary_matrix(all_edge_records),
        "topology_matrix": build_new_topology_matrix(
            node_records=all_node_records,
            edge_records=all_edge_records,
        ),
        "node_cost_matrix": node_cost_rows,
        "edge_cost_matrix": edge_cost_rows,
        "cost_summary_matrix": build_new_cost_summary_matrix(
            node_cost_rows=node_cost_rows,
            edge_cost_rows=edge_cost_rows,
        ),
    }


def _format_cell(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, bool):
        return str(value)
    return str(value)


def _format_row(values: list[Any]) -> list[str]:
    return [_format_cell(value) for value in values]


def _system_field(matrix: dict[str, Any], system: str, field: str, default: Any = None) -> Any:
    system_block = matrix.get(system) or {}
    if not isinstance(system_block, dict):
        return default
    value = system_block.get(field)
    return value if value is not None else default


def render_new_markdown_report(payload: dict[str, Any]) -> str:
    lines: list[str] = ["# Evaluation Report", ""]
    lines.append(f"- Generated at: {payload.get('generated_at', '')}")
    rubric_versions = payload.get("rubric_versions") or []
    if rubric_versions:
        lines.append(f"- Rubric versions: {', '.join(str(item) for item in rubric_versions)}")
    lines.append("")

    node_summary = payload.get("node_summary_matrix") or {}
    lines.append("## Node Summary Matrix")
    lines.append(
        _markdown_table(
            ["metric", "Baseline", "MySRE"],
            [
                _format_row(["total_node_rows",
                             _system_field(node_summary, "baseline", "total_node_rows", 0),
                             _system_field(node_summary, "mysre", "total_node_rows", 0)]),
                _format_row(["mean_correctness_score",
                             _system_field(node_summary, "baseline", "mean_correctness_score"),
                             _system_field(node_summary, "mysre", "mean_correctness_score")]),
                _format_row(["mean_faithfulness_score",
                             _system_field(node_summary, "baseline", "mean_faithfulness_score"),
                             _system_field(node_summary, "mysre", "mean_faithfulness_score")]),
                _format_row(["pass_rate",
                             _system_field(node_summary, "baseline", "pass_rate"),
                             _system_field(node_summary, "mysre", "pass_rate")]),
            ],
        )
    )
    lines.append("")

    node_pillar = payload.get("node_pillar_summary_matrix") or {}
    lines.append("## Node Pillar Summary Matrix")
    node_pillar_header = [
        "pillar",
        "Baseline_mean_correctness", "MySRE_mean_correctness",
        "Baseline_mean_faithfulness", "MySRE_mean_faithfulness",
        "Baseline_pass_rate", "MySRE_pass_rate",
    ]
    node_pillar_rows: list[list[str]] = []
    for pillar in PILLARS:
        pillar_block = node_pillar.get(pillar) or {}
        baseline_block = pillar_block.get("baseline") or {}
        mysre_block = pillar_block.get("mysre") or {}
        node_pillar_rows.append(_format_row([
            pillar,
            baseline_block.get("mean_correctness_score"),
            mysre_block.get("mean_correctness_score"),
            baseline_block.get("mean_faithfulness_score"),
            mysre_block.get("mean_faithfulness_score"),
            baseline_block.get("pass_rate"),
            mysre_block.get("pass_rate"),
        ]))
    lines.append(_markdown_table(node_pillar_header, node_pillar_rows))
    lines.append("")

    edge_classification = payload.get("edge_classification_summary_matrix") or {}
    lines.append("## Edge Classification Summary Matrix")
    lines.append(
        _markdown_table(
            ["metric", "Baseline", "MySRE"],
            [
                _format_row(["TP",
                             _system_field(edge_classification, "baseline", "TP", 0),
                             _system_field(edge_classification, "mysre", "TP", 0)]),
                _format_row(["FP",
                             _system_field(edge_classification, "baseline", "FP", 0),
                             _system_field(edge_classification, "mysre", "FP", 0)]),
                _format_row(["FN",
                             _system_field(edge_classification, "baseline", "FN", 0),
                             _system_field(edge_classification, "mysre", "FN", 0)]),
                _format_row(["TN",
                             _system_field(edge_classification, "baseline", "TN", 0),
                             _system_field(edge_classification, "mysre", "TN", 0)]),
                _format_row(["precision",
                             _system_field(edge_classification, "baseline", "precision"),
                             _system_field(edge_classification, "mysre", "precision")]),
                _format_row(["recall",
                             _system_field(edge_classification, "baseline", "recall"),
                             _system_field(edge_classification, "mysre", "recall")]),
                _format_row(["f1",
                             _system_field(edge_classification, "baseline", "f1"),
                             _system_field(edge_classification, "mysre", "f1")]),
            ],
        )
    )
    lines.append("")

    edge_pillar_classification = payload.get("edge_pillar_classification_summary_matrix") or {}
    lines.append("## Edge Pillar Classification Summary Matrix")
    edge_pillar_header = [
        "pillar",
        "Baseline_TP", "Baseline_FP", "Baseline_FN", "Baseline_TN",
        "Baseline_precision", "Baseline_recall", "Baseline_f1",
        "MySRE_TP", "MySRE_FP", "MySRE_FN", "MySRE_TN",
        "MySRE_precision", "MySRE_recall", "MySRE_f1",
    ]
    edge_pillar_rows: list[list[str]] = []
    for pillar in PILLARS:
        pillar_block = edge_pillar_classification.get(pillar) or {}
        baseline_block = pillar_block.get("baseline") or {}
        mysre_block = pillar_block.get("mysre") or {}
        edge_pillar_rows.append(_format_row([
            pillar,
            baseline_block.get("TP", 0), baseline_block.get("FP", 0),
            baseline_block.get("FN", 0), baseline_block.get("TN", 0),
            baseline_block.get("precision"), baseline_block.get("recall"), baseline_block.get("f1"),
            mysre_block.get("TP", 0), mysre_block.get("FP", 0),
            mysre_block.get("FN", 0), mysre_block.get("TN", 0),
            mysre_block.get("precision"), mysre_block.get("recall"), mysre_block.get("f1"),
        ]))
    lines.append(_markdown_table(edge_pillar_header, edge_pillar_rows))
    lines.append("")

    edge_semantic = payload.get("edge_semantic_summary_matrix") or {}
    lines.append("## Edge Semantic Summary Matrix")
    lines.append(
        _markdown_table(
            ["metric", "Baseline", "MySRE"],
            [
                _format_row(["mean_correctness_score",
                             _system_field(edge_semantic, "baseline", "mean_correctness_score"),
                             _system_field(edge_semantic, "mysre", "mean_correctness_score")]),
                _format_row(["mean_faithfulness_score",
                             _system_field(edge_semantic, "baseline", "mean_faithfulness_score"),
                             _system_field(edge_semantic, "mysre", "mean_faithfulness_score")]),
                _format_row(["pass_rate",
                             _system_field(edge_semantic, "baseline", "pass_rate"),
                             _system_field(edge_semantic, "mysre", "pass_rate")]),
            ],
        )
    )
    lines.append("")

    topology_matrix = payload.get("topology_matrix") or {}
    lines.append("## Topology Matrix")
    topology_fields = [
        "nodes",
        "edges",
        "connected_components",
        "graph_density",
        "average_degree",
        "average_weighted_degree",
        "diameter",
        "average_path_length",
    ]
    topology_label_map = {
        "nodes": "node_count",
        "edges": "edge_count",
    }
    topology_rows: list[list[str]] = []
    for field in topology_fields:
        label = topology_label_map.get(field, field)
        topology_rows.append(_format_row([
            label,
            _system_field(topology_matrix, "baseline", field, 0),
            _system_field(topology_matrix, "mysre", field, 0),
        ]))
    lines.append(_markdown_table(["metric", "Baseline", "MySRE"], topology_rows))
    lines.append("")

    node_cost_matrix = payload.get("node_cost_matrix") or []
    lines.append("## Node Cost Matrix")
    node_cost_header = [
        "system", "doc_id", "source_file", "pages",
        "llm_token_in", "llm_token_out", "embedding_token",
        "cost_usd", "latency_seconds", "status",
    ]
    node_cost_table_rows: list[list[str]] = []
    for row in node_cost_matrix:
        node_cost_table_rows.append(_format_row([
            row.get("system", ""),
            row.get("doc_id", ""),
            row.get("source_file", ""),
            row.get("pages", 0),
            row.get("llm_token_in", 0),
            row.get("llm_token_out", 0),
            row.get("embedding_token", 0),
            row.get("cost_usd", 0.0),
            row.get("latency_seconds", 0.0),
            row.get("status", ""),
        ]))
    if not node_cost_table_rows:
        node_cost_table_rows.append(_format_row([""] * len(node_cost_header)))
    lines.append(_markdown_table(node_cost_header, node_cost_table_rows))
    lines.append("")

    edge_cost_matrix = payload.get("edge_cost_matrix") or []
    lines.append("## Edge Cost Matrix")
    edge_cost_header = [
        "system", "edge_ref_id", "pair_doc",
        "llm_token_in", "llm_token_out",
        "cost_usd", "latency_seconds", "status",
    ]
    edge_cost_table_rows: list[list[str]] = []
    for row in edge_cost_matrix:
        edge_cost_table_rows.append(_format_row([
            row.get("system", ""),
            row.get("edge_ref_id", ""),
            row.get("pair_doc", ""),
            row.get("llm_token_in", 0),
            row.get("llm_token_out", 0),
            row.get("cost_usd", 0.0),
            row.get("latency_seconds", 0.0),
            row.get("status", ""),
        ]))
    if not edge_cost_table_rows:
        edge_cost_table_rows.append(_format_row([""] * len(edge_cost_header)))
    lines.append(_markdown_table(edge_cost_header, edge_cost_table_rows))
    lines.append("")

    cost_summary = payload.get("cost_summary_matrix") or {}
    lines.append("## Cost Summary Matrix")
    lines.append(
        _markdown_table(
            ["metric", "Baseline", "MySRE"],
            [
                _format_row(["node_total_cost_usd",
                             _system_field(cost_summary, "baseline", "node_total_cost_usd", 0.0),
                             _system_field(cost_summary, "mysre", "node_total_cost_usd", 0.0)]),
                _format_row(["edge_total_cost_usd",
                             _system_field(cost_summary, "baseline", "edge_total_cost_usd", 0.0),
                             _system_field(cost_summary, "mysre", "edge_total_cost_usd", 0.0)]),
                _format_row(["grand_total_cost_usd",
                             _system_field(cost_summary, "baseline", "grand_total_cost_usd", 0.0),
                             _system_field(cost_summary, "mysre", "grand_total_cost_usd", 0.0)]),
                _format_row(["mean_node_latency_seconds",
                             _system_field(cost_summary, "baseline", "mean_node_latency_seconds", 0.0),
                             _system_field(cost_summary, "mysre", "mean_node_latency_seconds", 0.0)]),
                _format_row(["mean_edge_latency_seconds",
                             _system_field(cost_summary, "baseline", "mean_edge_latency_seconds", 0.0),
                             _system_field(cost_summary, "mysre", "mean_edge_latency_seconds", 0.0)]),
                _format_row(["total_runtime_seconds",
                             _system_field(cost_summary, "baseline", "total_runtime_seconds", 0.0),
                             _system_field(cost_summary, "mysre", "total_runtime_seconds", 0.0)]),
            ],
        )
    )
    lines.append("")

    return "\n".join(lines).strip() + "\n"


def write_new_evaluator_report(payload: dict[str, Any]) -> dict[str, Path]:
    ensure_evaluator_output_dirs()
    write_json(EVALUATOR_REPORT_JSON_PATH, payload)
    write_markdown(EVALUATOR_REPORT_MD_PATH, render_new_markdown_report(payload))
    return {
        "report_json_path": EVALUATOR_REPORT_JSON_PATH,
        "report_md_path": EVALUATOR_REPORT_MD_PATH,
    }


__all__ = [
    "BASELINE_EDGE_DIR",
    "BASELINE_NODE_DIR",
    "CACHE_ROOT",
    "CONFUSION_MATRIX_PATH",
    "CONTROL_PAIR_AUDIT_PATH",
    "EVALUATOR_CACHE_JSONL_PATHS",
    "EVALUATOR_REPORT_JSON_PATH",
    "EVALUATOR_REPORT_MD_PATH",
    "EVALUATOR_RESULT_JSON_PATHS",
    "EDGE_GT_PATH",
    "EDGE_PILLAR_PATHS",
    "EDGE_RESULT_PATHS",
    "EVIDENCE_PACK_DIR",
    "MYSRE_EDGE_DIR",
    "MYSRE_NODE_DIR",
    "NODE_PILLAR_PATHS",
    "NODE_RESULT_PATHS",
    "PROJECT_ROOT",
    "REPORT_ROOT",
    "RESULTS_ROOT",
    "REPORT_JSON_PATH",
    "REPORT_MD_PATH",
    "TOPOLOGY_RESULTS_PATH",
    "append_mode_runtime_cache_entry",
    "build_control_pair_audit",
    "build_edge_input_hash",
    "build_edge_row_key",
    "build_cost_summary",
    "build_edge_count_matrix",
    "build_edge_score_matrix",
    "build_edge_summary_matrix",
    "build_evaluation_report",
    "build_node_input_hash",
    "build_node_row_key",
    "build_node_detail_matrix",
    "build_node_summary_matrix",
    "build_report_payload",
    "build_topology_matrix",
    "build_topology_summary",
    "canonical_doc_id",
    "canonical_pair_doc",
    "ensure_evaluator_output_dirs",
    "f1_score",
    "flatten_edge_judge_record",
    "flatten_node_judge_record",
    "is_cache_entry_stale",
    "load_edge_ground_truth_packs",
    "load_latest_jsonl_cache_entries",
    "load_edge_runner_artifacts",
    "load_evidence_packs",
    "load_judge_artifacts",
    "load_mode_evaluator_cache",
    "load_mode_result_payload",
    "load_mode_runner_artifacts",
    "load_mode_runtime_cache",
    "load_node_runner_artifacts",
    "load_json",
    "normalize_system_name",
    "now_iso",
    "precision",
    "recall",
    "render_markdown_report",
    "run_edge_baseline_evaluation",
    "run_edge_evaluation",
    "run_edge_mysre_evaluation",
    "run_node_baseline_evaluation",
    "run_node_evaluation",
    "run_node_mysre_evaluation",
    "save_mode_evaluator_cache",
    "summarize_system_rows",
    "write_mode_result_payload",
    "write_json",
    "write_markdown",
    "write_report_outputs",
]
