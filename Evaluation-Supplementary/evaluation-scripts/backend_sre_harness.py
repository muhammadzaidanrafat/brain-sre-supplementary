"""Run the existing MySRE ingestion flow for evaluation artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import argparse
import asyncio
from typing import Any, Callable
from uuid import UUID, uuid4


# This script lives below the backend package root. When Python executes a file
# by path, it puts the script directory on sys.path, so add the backend root
# explicitly before the deferred imports of `app` below.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_string = str(PROJECT_ROOT)
if project_root_string in sys.path:
    sys.path.remove(project_root_string)
sys.path.insert(0, project_root_string)


@dataclass(frozen=True)
class PdfInput:
    path: Path
    doc_id: str
    file_name: str
    sha256: str


@dataclass(frozen=True)
class RunIdentity:
    run_id: UUID
    user_id: UUID
    project_id: UUID
    job_ids: dict[str, UUID]


@dataclass(frozen=True)
class JobOutcome:
    doc_id: str
    job_id: str
    progress_stage: str
    progress_done: bool
    node_id: str | None
    status: str
    error_type: str | None
    error_message: str | None


@dataclass(frozen=True)
class ValidationReport:
    passed: bool
    errors: list[str]
    node_count: int
    edge_pair_count: int
    pillar_block_count: int


@dataclass(frozen=True)
class CleanupReport:
    state: str
    graph: dict[str, Any]
    postgres: dict[str, Any]


PILLARS = ("background", "methodology", "gap", "objective", "futurework")
EDGE_TYPE_TO_PILLAR = {
    "SIMILAR_BACKGROUND": "background",
    "SIMILAR_METHODOLOGY": "methodology",
    "SIMILAR_GAP": "gap",
    "SIMILAR_OBJECTIVE": "objective",
    "SIMILAR_FUTUREWORK": "futurework",
}


def discover_pdf_inputs(input_dir: Path, limit: int | None = None) -> list[PdfInput]:
    """Discover immediate-child PDF inputs in a stable, reference-friendly order."""
    directory = Path(input_dir).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"PDF input directory does not exist: {directory}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")

    paths = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.casefold() == ".pdf"
    ]
    paths.sort(key=_pdf_sort_key)
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError(f"No PDF files found in: {directory}")

    results: list[PdfInput] = []
    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    for path in paths:
        doc_id = path.stem.strip()
        normalized_id = doc_id.casefold()
        if not normalized_id:
            raise ValueError(f"PDF filename has an empty document ID: {path.name}")
        if normalized_id in seen_ids:
            raise ValueError(f"Duplicate PDF document ID: {doc_id}")
        try:
            contents = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"PDF is not readable: {path}") from exc
        if not contents:
            raise ValueError(f"PDF is empty: {path}")
        digest = hashlib.sha256(contents).hexdigest()
        duplicate_of = seen_hashes.get(digest)
        if duplicate_of is not None:
            raise ValueError(f"Duplicate PDF content: {path.name} matches {duplicate_of}")
        seen_ids.add(normalized_id)
        seen_hashes[digest] = path.name
        results.append(
            PdfInput(
                path=path,
                doc_id=doc_id,
                file_name=path.name,
                sha256=digest,
            )
        )
    return results


def _pdf_sort_key(path: Path) -> tuple[int, int | str, str]:
    stem = path.stem
    if re.fullmatch(r"\d+", stem):
        return (0, int(stem), stem.casefold())
    return (1, stem.casefold(), path.name.casefold())


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _node_doc_id(node: dict[str, Any]) -> str:
    filename = str(node.get("file_name") or node.get("filename") or "").strip()
    return Path(filename).stem.strip() if filename else ""


def _doc_sort_key(doc_id: str) -> tuple[int, int | str, str]:
    if re.fullmatch(r"\d+", doc_id):
        return (0, int(doc_id), doc_id.casefold())
    return (1, doc_id.casefold(), doc_id.casefold())


def _node_pair_key(source_id: str, target_id: str) -> tuple[str, str]:
    return tuple(sorted((source_id, target_id)))


def _empty_edge_evaluation() -> dict[str, Any]:
    return {
        "has_edge": 0,
        "reasoning": "",
        "relation_type": "none",
        "confidence": None,
        "score": None,
        "gate": [],
        "failed_at": "not_observed",
    }


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _sum_optional(values: Any) -> float | int | None:
    normalized = [_optional_float(value) for value in values]
    present = [value for value in normalized if value is not None]
    if not present:
        return None
    total = sum(present)
    return int(total) if all(value.is_integer() for value in present) else total


def _first_non_empty(values: Any) -> Any:
    return next((value for value in values if value not in (None, "")), None)


def _attempt_candidate_pillars(attempt: dict[str, Any]) -> set[str]:
    values = attempt.get("candidate_pillars") or []
    return {str(value).strip().casefold() for value in values if str(value).strip()}


def _attempt_outcome(attempt: dict[str, Any], pillar: str) -> dict[str, Any]:
    raw = attempt.get("pillar_outcomes_json") or {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = {}
    value = raw.get(pillar, {}) if isinstance(raw, dict) else {}
    return value if isinstance(value, dict) else {}


def _domain_compatibility(
    attempts: list[dict[str, Any]],
    persisted: dict[str, dict[str, Any] | None],
) -> dict[str, Any] | None:
    status = _first_non_empty(
        [item.get("domain_status") for item in attempts]
        + [item.get("domain_status") for item in persisted.values() if item]
    )
    if not status:
        return None
    return {
        "status": str(status),
        "reason": "Persisted relationship or attempt metadata from ArcadeDB",
        "confidence": None,
    }


def build_node_artifacts(
    nodes: list[dict[str, Any]],
    identity: RunIdentity,
) -> list[dict[str, Any]]:
    """Map persisted Literature nodes to the stable evaluator schema."""
    artifacts: list[dict[str, Any]] = []
    for node in sorted(nodes, key=lambda item: _doc_sort_key(_node_doc_id(item))):
        doc_id = _node_doc_id(node)
        if not doc_id:
            raise ValueError("Every exported graph node must have a file_name")
        title = str(node.get("title") or "").strip()
        keywords = node.get("keywords")
        if not isinstance(keywords, list):
            if isinstance(keywords, str) and keywords.strip():
                try:
                    parsed_keywords = json.loads(keywords)
                except json.JSONDecodeError:
                    parsed_keywords = [part.strip() for part in keywords.split(",") if part.strip()]
                keywords = parsed_keywords if isinstance(parsed_keywords, list) else []
            else:
                keywords = []
        pillars = {
            pillar: str(node.get(f"text_{pillar}") or "")
            for pillar in PILLARS
        }
        metrics_status = str(node.get("telemetry_status_value") or "unknown")
        node_status = _normalize_node_status(node.get("status"))
        model_llm = node.get("telemetry_model_llm") or node.get("model_llm")
        artifacts.append(
            {
                "export_run_id": str(identity.run_id),
                "scope": {"user_id": str(identity.user_id), "project_id": str(identity.project_id)},
                "node_id": str(node.get("node_id") or ""),
                "doc_id": doc_id,
                "file_name": str(node.get("file_name") or node.get("filename") or ""),
                "file_hash": node.get("file_hash") or node.get("hash"),
                "status": node_status,
                "artifact_status": "success" if node_status == "success" else node_status,
                "graph_persist_status": "success" if node.get("node_id") else "failed",
                "model_llm": model_llm,
                "provenance": {
                    "source": "arcadedb",
                    "model_llm": model_llm,
                    "recorded_at": node.get("telemetry_recorded_at"),
                    "complete": node_status == "success",
                },
                "data": {
                    "metadata": {"title": title, "keywords": keywords},
                    "pillars": pillars,
                },
                "metrics": {
                    "pages": node.get("telemetry_pages"),
                    "node_parse_latency": node.get("node_parse_latency"),
                    "time_retrieval": node.get("time_retrieval"),
                    "time_llm": node.get("time_llm"),
                    "time_db": node.get("time_db"),
                    "node_extract_latency": node.get("node_extract_latency"),
                    "total_latency": node.get("total_latency"),
                    "latency_unit": "seconds",
                    "token_llm_in": node.get("token_llm_in"),
                    "token_llm_out": node.get("token_llm_out"),
                    "token_embed_in": node.get("token_embed_in"),
                    "token_embed_out": node.get("token_embed_out"),
                    "embedding_dimensions": node.get("embedding_dimensions"),
                    "node_embedding_token": node.get("node_embedding_token"),
                    "token_in": node.get("token_in"),
                    "token_out": node.get("token_out"),
                    "telemetry_error": node.get("telemetry_error"),
                    "status": metrics_status,
                },
                "edge_generation_status": (
                    "completed" if bool(node.get("edges_generated")) else node.get("edge_generation_error") or "pending"
                ),
                "edges_generated": bool(node.get("edges_generated")),
            }
        )
    return artifacts


def _normalize_node_status(value: Any) -> str:
    status = str(value or "unknown").strip().casefold()
    if status in {"completed", "complete", "success", "succeeded", "ready"}:
        return "success"
    if status in {"failed", "error"}:
        return "failed"
    return status


def validate_artifact_set(
    node_artifacts: list[dict[str, Any]],
    edge_artifacts: list[dict[str, Any]],
    expected_doc_ids: list[str],
) -> ValidationReport:
    """Check node inventory, all unordered pairs, scope-independent IDs and pillar blocks."""
    errors: list[str] = []
    expected_docs = set(expected_doc_ids)
    expected_pairs = {
        _pair_id(left, right)
        for left, right in itertools.combinations(sorted(expected_docs, key=_doc_sort_key), 2)
    }
    node_ids = [str(item.get("doc_id") or "") for item in node_artifacts]
    if len(node_artifacts) != len(expected_docs) or set(node_ids) != expected_docs or len(set(node_ids)) != len(node_ids):
        errors.append(
            f"Node inventory mismatch: expected {len(expected_docs)} unique documents, got {len(node_artifacts)}"
        )
    for item in node_artifacts:
        doc_id = str(item.get("doc_id") or "")
        pillars = (item.get("data") or {}).get("pillars") or {}
        if set(pillars) != set(PILLARS):
            errors.append(f"Node {doc_id} must contain exactly the five pillar keys")
        if not item.get("node_id"):
            errors.append(f"Node {doc_id} has no persisted node ID")
        if not item.get("file_hash"):
            errors.append(f"Node {doc_id} has no backend file hash")

    pair_ids = [str(item.get("pair_id") or "") for item in edge_artifacts]
    if len(edge_artifacts) != len(expected_pairs) or set(pair_ids) != expected_pairs or len(set(pair_ids)) != len(pair_ids):
        errors.append(
            f"Edge pair inventory mismatch: expected {len(expected_pairs)} unique pairs, got {len(edge_artifacts)}"
        )
    pillar_count = 0
    for artifact in edge_artifacts:
        pair_id = str(artifact.get("pair_id") or "")
        evaluations = artifact.get("evaluations")
        if not isinstance(evaluations, dict) or set(evaluations) != set(PILLARS):
            present = set(evaluations) if isinstance(evaluations, dict) else set()
            missing = sorted(set(PILLARS) - present)
            errors.append(
                f"Edge pair {pair_id} pillar blocks mismatch; missing={','.join(missing) or 'none'}"
            )
            continue
        pillar_count += len(evaluations)
        for pillar in PILLARS:
            value = evaluations[pillar]
            has_edge = value.get("has_edge") if isinstance(value, dict) else None
            if isinstance(has_edge, bool) or has_edge not in (0, 1):
                errors.append(f"Edge pair {pair_id} pillar {pillar} has_edge must be integer 0 or 1")
    return ValidationReport(
        passed=not errors,
        errors=errors,
        node_count=len(node_artifacts),
        edge_pair_count=len(edge_artifacts),
        pillar_block_count=pillar_count,
    )


def _pair_id(left_doc_id: str, right_doc_id: str) -> str:
    left, right = sorted((left_doc_id, right_doc_id), key=_doc_sort_key)
    return f"{left}_{right}"


def cleanup_after_validation(
    identity: RunIdentity,
    validation: ValidationReport,
    *,
    graph_cleanup: Any,
    graph_verify: Any,
    postgres_cleanup: Any,
    postgres_verify: Any,
    on_progress: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
) -> CleanupReport:
    """Run scoped hard deletes only after artifact validation has passed."""
    graph: dict[str, Any] = {
        "status": "not_started",
        "deleted_counts": {},
        "verified_empty": False,
        "error": None,
    }
    postgres: dict[str, Any] = {
        "status": "not_started",
        "deleted_counts": {},
        "verified_empty": False,
        "error": None,
    }
    if not validation.passed:
        return CleanupReport("VALIDATION_FAILED", graph, postgres)

    try:
        graph["status"] = "deleting"
        if on_progress:
            on_progress("CLEANUP_GRAPH", graph, postgres)
        graph["deleted_counts"] = graph_cleanup(identity)
        graph["status"] = "verifying"
        if on_progress:
            on_progress("CLEANUP_GRAPH", graph, postgres)
        graph["verified_empty"] = bool(graph_verify(identity))
        if not graph["verified_empty"]:
            raise RuntimeError("Graph cleanup verification found remaining run data")
        graph["status"] = "verified_empty"
        if on_progress:
            on_progress("CLEANUP_POSTGRES", graph, postgres)
    except Exception as exc:
        graph["status"] = "failed"
        graph["error"] = type(exc).__name__
        return CleanupReport("CLEANUP_PENDING", graph, postgres)

    try:
        postgres["status"] = "deleting"
        if on_progress:
            on_progress("CLEANUP_POSTGRES", graph, postgres)
        postgres["deleted_counts"] = postgres_cleanup(identity)
        postgres["status"] = "verifying"
        if on_progress:
            on_progress("VERIFY_CLEAN", graph, postgres)
        postgres["verified_empty"] = bool(postgres_verify(identity))
        if not postgres["verified_empty"]:
            raise RuntimeError("PostgreSQL cleanup verification found remaining run data")
        postgres["status"] = "verified_empty"
        if on_progress:
            on_progress("VERIFY_CLEAN", graph, postgres)
    except Exception as exc:
        postgres["status"] = "failed"
        postgres["error"] = type(exc).__name__
        return CleanupReport("CLEANUP_PENDING", graph, postgres)

    return CleanupReport("DONE", graph, postgres)


def job_outcome_from_progress(
    pdf: PdfInput,
    job_id: str,
    progress: Any,
    exception: BaseException | None = None,
) -> JobOutcome:
    """Interpret the backend's terminal progress event; its service returns None."""
    stage = str(_field(progress, "stage", "UNKNOWN") or "UNKNOWN").upper()
    done = bool(_field(progress, "done", False))
    result = _field(progress, "result", None)
    result = result if isinstance(result, dict) else {}
    node_id = str(result.get("node_id") or "").strip() or None
    error_message = str(_field(progress, "error", "") or "").strip() or None
    error_type = None

    if exception is not None:
        error_type = type(exception).__name__
        error_message = str(exception) or error_type
    elif stage != "COMPLETED" or not done or not node_id:
        error_type = "NonTerminalOrFailedProgress"
        error_message = error_message or f"Job ended without a completed node (stage={stage}, done={done})"

    status = "SUCCEEDED" if exception is None and stage == "COMPLETED" and done and node_id else "FAILED"
    return JobOutcome(
        doc_id=pdf.doc_id,
        job_id=str(job_id),
        progress_stage=stage,
        progress_done=done,
        node_id=node_id,
        status=status,
        error_type=error_type,
        error_message=error_message,
    )


@dataclass(frozen=True)
class RunConfig:
    input_dir: Path
    output_root: Path
    user_id: UUID | None
    project_id: UUID | None
    limit: int | None = None
    concurrency: int = 3
    force: bool = False
    cleanup_run_dir: Path | None = None
    export_db: bool = False


@dataclass(frozen=True)
class GraphSnapshot:
    nodes: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    attempts: list[dict[str, Any]]


DEFAULT_INPUT_DIR = Path(__file__).resolve().parents[1] / "SAMPLE-PDF"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "MYSRE-OUTPUT"


def build_run_identity(
    user_id: UUID,
    project_id: UUID,
    pdf_inputs: list[PdfInput],
) -> RunIdentity:
    """Use CLI-supplied user/project UUIDs and allocate run/job UUIDs."""
    return RunIdentity(
        run_id=uuid4(),
        user_id=UUID(str(user_id)),
        project_id=UUID(str(project_id)),
        job_ids={pdf.doc_id: uuid4() for pdf in pdf_inputs},
    )


def validate_config(config: RunConfig, *, environment: str | None = None) -> None:
    selected_environment = (environment if environment is not None else os.getenv("MYSRE_EVALUATION_ENV", ""))
    if selected_environment.strip().casefold() != "test":
        raise RuntimeError("Set MYSRE_EVALUATION_ENV=test to use the evaluation harness")
    if config.cleanup_run_dir is not None:
        if config.export_db:
            raise ValueError("--export-db cannot be used with --cleanup-run-dir")
        if not Path(config.cleanup_run_dir).expanduser().is_dir():
            raise NotADirectoryError(f"Cleanup run directory does not exist: {config.cleanup_run_dir}")
        return
    if not isinstance(config.user_id, UUID):
        raise ValueError("user_id must be a valid UUID")
    if not isinstance(config.project_id, UUID):
        raise ValueError("project_id must be a valid UUID")
    if config.export_db:
        if config.force:
            raise ValueError("--force cannot be used with --export-db")
        if config.limit is not None:
            raise ValueError("--limit cannot be used with --export-db")
        return
    if not 1 <= int(config.concurrency) <= 3:
        raise ValueError("Concurrency must be between 1 and 3")
    if config.limit is not None and config.limit < 1:
        raise ValueError("limit must be at least 1")
    input_dir = Path(config.input_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"PDF input directory does not exist: {input_dir}")


def parse_args(argv: list[str] | None = None) -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Run MySRE ingestion for evaluation or export an existing ArcadeDB project scope."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--user-id", type=UUID, default=None, help="UUID for the evaluation user.")
    parser.add_argument("--project-id", type=UUID, default=None, help="UUID for the evaluation project scope.")
    parser.add_argument(
        "--export-db",
        action="store_true",
        help="Read existing ArcadeDB data for --user-id/--project-id and export node/edge artifacts without ingestion or cleanup.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of sorted PDFs to process; omit to process all PDFs.",
    )
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Hard-delete existing data for this user/project and replace its prior run artifacts.",
    )
    parser.add_argument(
        "--cleanup-run-dir",
        type=Path,
        default=None,
        help="Retry hard cleanup for an already published run in CLEANUP_PENDING state.",
    )
    args = parser.parse_args(argv)
    user_id = args.user_id
    project_id = args.project_id
    if args.cleanup_run_dir is None:
        missing_identity_args = [
            flag
            for flag, value in (("--user-id", user_id), ("--project-id", project_id))
            if value is None
        ]
        if missing_identity_args:
            parser.error("provide both --user-id and --project-id as UUIDs")
    elif user_id is not None or project_id is not None:
        parser.error("user/project IDs are loaded from RUN-STATUS.json with --cleanup-run-dir")
    if args.cleanup_run_dir is not None and args.limit is not None:
        parser.error("--limit cannot be used with --cleanup-run-dir")
    if args.cleanup_run_dir is not None and args.force:
        parser.error("--force cannot be used with --cleanup-run-dir")
    if args.export_db and args.cleanup_run_dir is not None:
        parser.error("--export-db cannot be used with --cleanup-run-dir")
    if args.export_db and args.force:
        parser.error("--force cannot be used with --export-db")
    if args.export_db and args.limit is not None:
        parser.error("--limit cannot be used with --export-db")
    config = RunConfig(
        input_dir=args.input_dir,
        output_root=args.output_root,
        user_id=user_id,
        project_id=project_id,
        export_db=args.export_db,
        limit=args.limit,
        concurrency=args.concurrency,
        force=args.force,
        cleanup_run_dir=args.cleanup_run_dir,
    )
    try:
        validate_config(config)
    except (ValueError, RuntimeError, NotADirectoryError) as exc:
        parser.error(str(exc))
    return config


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def create_run_status(
    config: RunConfig,
    identity: RunIdentity,
    pdf_inputs: list[PdfInput],
    staging_dir: Path,
    published_dir: Path,
) -> dict[str, Any]:
    return {
        "schema_version": "mysre_evaluation_run_status_v1",
        "run_id": str(identity.run_id),
        "user_id": str(identity.user_id),
        "project_id": str(identity.project_id),
        "state": "INITIALIZING",
        "started_at": _utc_now(),
        "finished_at": None,
        "input": {
            "directory": str(Path(config.input_dir).resolve()),
            "limit": config.limit,
            "expected_count": len(pdf_inputs),
            "files": [
                {"doc_id": item.doc_id, "file_name": item.file_name, "sha256": item.sha256}
                for item in pdf_inputs
            ],
        },
        "concurrency": int(config.concurrency),
        "jobs": {"expected": len(pdf_inputs), "succeeded": 0, "failed": 0, "entries": []},
        "artifacts": {
            "staging_directory": str(staging_dir),
            "published_directory": str(published_dir),
            "node_count": 0,
            "edge_pair_count": 0,
            "pillar_block_count": 0,
        },
        "validation": {"passed": False, "checks": [], "errors": []},
        "side_effects": {
            "vector_audit_files": [],
            "postgres_chunk_storage": {
                "status": "skipped",
                "scope": "document_chunk rows only",
                "note": "PostgreSQL PDF FileAsset and ingestion_job persistence remain enabled.",
            },
        },
        "cleanup": {
            "graph": {"status": "not_started", "deleted_counts": {}, "verified_empty": False, "error": None},
            "postgres": {"status": "not_started", "deleted_counts": {}, "verified_empty": False, "error": None},
        },
        "errors": [],
    }


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temp_path = Path(stream.name)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def write_run_status(run_dir: Path, status: dict[str, Any]) -> None:
    write_json_atomic(run_dir / "RUN-STATUS.json", status)


def _safe_error_message(exc: BaseException) -> str:
    message = re.sub(r"(?i)(password|token|api[_-]?key|secret)(\s*[=:]\s*)[^\s,;]+", r"\1\2[REDACTED]", str(exc))
    message = re.sub(r"postgres(?:ql)?://[^\s]+", "postgresql://[REDACTED]", message, flags=re.IGNORECASE)
    return message[:500] or type(exc).__name__


def _record_error(status: dict[str, Any], stage: str, exc: BaseException) -> None:
    status["errors"].append(
        {"stage": stage, "error_type": type(exc).__name__, "message": _safe_error_message(exc)}
    )


def write_run_artifacts(
    run_dir: Path,
    node_artifacts: list[dict[str, Any]],
    edge_artifacts: list[dict[str, Any]],
) -> None:
    node_dir = run_dir / "NODE"
    edge_dir = run_dir / "EDGE"
    node_dir.mkdir(parents=True, exist_ok=True)
    edge_dir.mkdir(parents=True, exist_ok=True)
    for artifact in node_artifacts:
        file_name = f"{artifact['doc_id']}_node.json"
        write_json_atomic(node_dir / file_name, artifact)
    for artifact in edge_artifacts:
        file_name = f"{artifact['pair_id']}.json"
        write_json_atomic(edge_dir / file_name, artifact)


def validate_run_artifacts(
    run_dir: Path,
    expected_doc_ids: list[str],
) -> tuple[ValidationReport, list[dict[str, Any]], list[dict[str, Any]]]:
    node_files = sorted((run_dir / "NODE").glob("*_node.json"))
    edge_files = sorted((run_dir / "EDGE").glob("*.json"))
    errors: list[str] = []
    try:
        nodes = [json.loads(path.read_text(encoding="utf-8")) for path in node_files]
        edges = [json.loads(path.read_text(encoding="utf-8")) for path in edge_files]
    except (OSError, json.JSONDecodeError) as exc:
        report = ValidationReport(False, [f"Malformed artifact JSON: {type(exc).__name__}"], 0, 0, 0)
        return report, [], []
    report = validate_artifact_set(nodes, edges, expected_doc_ids)
    errors.extend(report.errors)
    expected_node_files = {f"{doc_id}_node.json" for doc_id in expected_doc_ids}
    expected_edge_files = {
        f"{_pair_id(left, right)}.json"
        for left, right in itertools.combinations(sorted(expected_doc_ids, key=_doc_sort_key), 2)
    }
    actual_node_files = {path.name for path in node_files}
    actual_edge_files = {path.name for path in edge_files}
    if actual_node_files != expected_node_files:
        errors.append("Node artifact filenames do not match the input document IDs")
    if actual_edge_files != expected_edge_files:
        errors.append("Edge artifact filenames do not match the complete unordered pair roster")
    if any(item.get("status") != "success" or item.get("edges_generated") is not True for item in nodes):
        errors.append("Every node must be successful and have terminal edge generation")
    report = ValidationReport(
        passed=not errors,
        errors=errors,
        node_count=len(nodes),
        edge_pair_count=len(edges),
        pillar_block_count=report.pillar_block_count,
    )
    return report, nodes, edges


async def run_pdf_batch(
    pdf_inputs: list[PdfInput],
    identity: RunIdentity,
    *,
    concurrency: int,
    service: Any | None = None,
    progress_manager: Any | None = None,
) -> list[JobOutcome]:
    """Run sorted batches and inspect terminal progress after every direct service call."""
    if service is None:
        from app.services.mcp_service import run_pdf_job_background

        service = run_pdf_job_background
    if progress_manager is None:
        from app.core.progress import progress_manager as manager

        progress_manager = manager
    outcomes: list[JobOutcome] = []
    for start in range(0, len(pdf_inputs), concurrency):
        batch = pdf_inputs[start : start + concurrency]

        async def run_one(pdf: PdfInput) -> tuple[PdfInput, BaseException | None]:
            try:
                await service(
                    str(identity.job_ids[pdf.doc_id]),
                    pdf.path.read_bytes(),
                    pdf.file_name,
                    str(identity.project_id),
                    str(identity.user_id),
                )
                return pdf, None
            except Exception as exc:
                return pdf, exc

        gathered = await asyncio.gather(*(run_one(pdf) for pdf in batch), return_exceptions=True)
        for pdf, result in zip(batch, gathered):
            exception: BaseException | None
            if isinstance(result, BaseException):
                exception = result
            else:
                _, exception = result
            progress: Any = None
            try:
                progress = await progress_manager.snapshot(str(identity.job_ids[pdf.doc_id]))
            except Exception as snapshot_error:
                exception = exception or snapshot_error
            outcomes.append(
                job_outcome_from_progress(
                    pdf,
                    str(identity.job_ids[pdf.doc_id]),
                    progress,
                    exception=exception,
                )
            )
    return outcomes


def collect_run_graph(
    identity: RunIdentity,
) -> GraphSnapshot:
    """Read all graph records scoped to the run's dedicated user/project IDs."""
    from app.core.database import get_driver

    driver = get_driver()
    params = {"user_id": str(identity.user_id), "project_id": str(identity.project_id)}
    with driver.session() as session:
        nodes = session.run_read(
            """
            MATCH (n:Literature)
            WHERE n.user_id = $user_id AND n.project_id = $project_id
            RETURN elementId(n) AS node_id, n.filename AS file_name, n.hash AS file_hash,
                   n.status AS status, n.title AS title, n.keywords AS keywords,
                   n.text_background AS text_background, n.text_methodology AS text_methodology,
                   n.text_gap AS text_gap, n.text_objective AS text_objective,
                   n.text_futurework AS text_futurework, n.edges_generated AS edges_generated,
                   n.edge_generation_error AS edge_generation_error,
                   n.telemetry_model_llm AS telemetry_model_llm,
                   n.telemetry_recorded_at AS telemetry_recorded_at,
                   n.telemetry_pages AS telemetry_pages, n.node_parse_latency AS node_parse_latency,
                   n.time_retrieval AS time_retrieval, n.time_llm AS time_llm, n.time_db AS time_db,
                   n.node_extract_latency AS node_extract_latency, n.total_latency AS total_latency,
                   n.token_llm_in AS token_llm_in, n.token_llm_out AS token_llm_out,
                   n.token_embed_in AS token_embed_in, n.token_embed_out AS token_embed_out,
                   n.embedding_dimensions AS embedding_dimensions,
                   n.node_embedding_token AS node_embedding_token, n.token_in AS token_in,
                   n.token_out AS token_out, n.telemetry_error AS telemetry_error,
                   n.telemetry_status_value AS telemetry_status_value
            """,
            **params,
        ).data()
        relations = session.run_read(
            """
            MATCH (a:Literature)-[r]->(b:Literature)
            WHERE a.user_id = $user_id AND a.project_id = $project_id
              AND b.user_id = $user_id AND b.project_id = $project_id
            RETURN elementId(r) AS edge_id, elementId(a) AS source_node_id,
                   elementId(b) AS target_node_id, type(r) AS rel_type,
                   r.reasoning AS reasoning, r.relation_type AS semantic_relation_type,
                   r.confidence AS confidence, r.score AS score, r.gate AS gate,
                   r.domain_status AS domain_status, r.model_llm AS model_llm,
                   r.latency_ms AS latency_ms,
                   r.token_in AS token_in, r.token_out AS token_out,
                   r.attempt_count AS attempt_count
            """,
            **params,
        ).data()
        attempt_query = """
            MATCH (a:MYSREEdgeAttempt)
            WHERE a.user_id = $user_id AND a.project_id = $project_id
        """
        attempt_params = dict(params)
        attempt_query += """
            RETURN a.attempt_id AS attempt_id,
                   a.source_node_id AS source_node_id, a.target_node_id AS target_node_id,
                   a.candidate_pillars AS candidate_pillars, a.call_status AS call_status,
                   a.pillar_outcomes_json AS pillar_outcomes_json, a.error AS error,
                   a.model_llm AS model_llm,
                   a.token_in AS token_in, a.token_out AS token_out,
                   a.latency_ms AS latency_ms, a.attempt_count AS attempt_count,
                   a.domain_status AS domain_status
        """
        attempts = session.run_read(attempt_query, **attempt_params).data()
    return GraphSnapshot(nodes=nodes, relations=relations, attempts=attempts)


def hard_delete_graph_scope(
    identity: RunIdentity,
    expected_node_ids: list[str],
) -> dict[str, int]:
    """Delete the run graph through the existing driver without editing app services."""
    from app.core.database import get_driver

    driver = get_driver()
    scope = {"user_id": str(identity.user_id), "project_id": str(identity.project_id)}
    expected = {str(node_id) for node_id in expected_node_ids}
    with driver.session() as session:
        node_rows = session.run_read(
            """
            MATCH (n:Literature)
            WHERE n.user_id = $user_id AND n.project_id = $project_id
            RETURN elementId(n) AS node_id
            """,
            **scope,
        ).data()
        actual = {str(row["node_id"]) for row in node_rows if row.get("node_id")}
        if actual - expected:
            raise ValueError("Evaluation graph scope contains node IDs outside its export allowlist")
        external_edges = session.run_read(
            """
            MATCH (n:Literature)-[r]-(other)
            WHERE n.user_id = $user_id AND n.project_id = $project_id
              AND (coalesce(other.user_id, '') <> $user_id
                   OR coalesce(other.project_id, '') <> $project_id)
            RETURN count(r) AS count
            """,
            **scope,
        ).single() or {"count": 0}
        if int(external_edges.get("count") or 0):
            raise ValueError("Evaluation graph scope has a relationship to a node outside its project")
        attempt_rows = session.run_read(
            """
            MATCH (a:MYSREEdgeAttempt)
            WHERE a.user_id = $user_id AND a.project_id = $project_id
            RETURN a.attempt_id AS attempt_id
            """,
            **scope,
        ).data()

    with driver.transaction() as transaction:
        if attempt_rows:
            transaction.run_write(
                """
                MATCH (a:MYSREEdgeAttempt)
                WHERE a.user_id = $user_id AND a.project_id = $project_id
                DELETE a
                """,
                **scope,
            )
        if actual:
            transaction.run_write(
                """
                MATCH (n:Literature)
                WHERE n.user_id = $user_id AND n.project_id = $project_id
                  AND elementId(n) IN $expected_node_ids
                DETACH DELETE n
                """,
                **scope,
                expected_node_ids=sorted(expected),
            )
    return {"literature_nodes": len(actual), "edge_attempts": len(attempt_rows)}


def verify_graph_scope_empty(identity: RunIdentity) -> bool:
    from app.core.database import get_driver

    with get_driver().session() as session:
        node_count = session.run_read(
            """
            MATCH (n:Literature)
            WHERE n.user_id = $user_id AND n.project_id = $project_id
            RETURN count(n) AS count
            """,
            user_id=str(identity.user_id),
            project_id=str(identity.project_id),
        ).single() or {"count": 0}
        attempt_count = session.run_read(
            """
            MATCH (a:MYSREEdgeAttempt)
            WHERE a.user_id = $user_id AND a.project_id = $project_id
            RETURN count(a) AS count
            """,
            user_id=str(identity.user_id),
            project_id=str(identity.project_id),
        ).single() or {"count": 0}
    return int(node_count.get("count") or 0) == 0 and int(attempt_count.get("count") or 0) == 0


def hard_delete_existing_project_graph_scope(identity: RunIdentity) -> dict[str, int]:
    """Hard-delete every MySRE graph record scoped to the supplied user/project."""
    from app.core.database import get_driver

    driver = get_driver()
    scope = {"user_id": str(identity.user_id), "project_id": str(identity.project_id)}
    with driver.session() as session:
        node_record = session.run_read(
            """
            MATCH (n:Literature)
            WHERE n.user_id = $user_id AND n.project_id = $project_id
            RETURN count(n) AS count
            """,
            **scope,
        ).single() or {"count": 0}
        attempt_record = session.run_read(
            """
            MATCH (a:MYSREEdgeAttempt)
            WHERE a.user_id = $user_id AND a.project_id = $project_id
            RETURN count(a) AS count
            """,
            **scope,
        ).single() or {"count": 0}
        external_edges = session.run_read(
            """
            MATCH (n:Literature)-[r]-(other)
            WHERE n.user_id = $user_id AND n.project_id = $project_id
              AND (coalesce(other.user_id, '') <> $user_id
                   OR coalesce(other.project_id, '') <> $project_id)
            RETURN count(r) AS count
            """,
            **scope,
        ).single() or {"count": 0}

    if int(external_edges.get("count") or 0):
        raise ValueError("Cannot force-refresh this project: its graph has relationships outside the user/project scope")

    counts = {
        "literature_nodes": int(node_record.get("count") or 0),
        "edge_attempts": int(attempt_record.get("count") or 0),
    }
    with driver.transaction() as transaction:
        if counts["edge_attempts"]:
            transaction.run_write(
                """
                MATCH (a:MYSREEdgeAttempt)
                WHERE a.user_id = $user_id AND a.project_id = $project_id
                DETACH DELETE a
                """,
                **scope,
            )
        if counts["literature_nodes"]:
            transaction.run_write(
                """
                MATCH (n:Literature)
                WHERE n.user_id = $user_id AND n.project_id = $project_id
                DETACH DELETE n
                """,
                **scope,
            )
    return counts


def verify_existing_project_graph_scope_empty(identity: RunIdentity) -> bool:
    """Verify no MySRE literature nodes or edge-attempt records remain in scope."""
    from app.core.database import get_driver

    scope = {"user_id": str(identity.user_id), "project_id": str(identity.project_id)}
    with get_driver().session() as session:
        node_record = session.run_read(
            """
            MATCH (n:Literature)
            WHERE n.user_id = $user_id AND n.project_id = $project_id
            RETURN count(n) AS count
            """,
            **scope,
        ).single() or {"count": 0}
        attempt_record = session.run_read(
            """
            MATCH (a:MYSREEdgeAttempt)
            WHERE a.user_id = $user_id AND a.project_id = $project_id
            RETURN count(a) AS count
            """,
            **scope,
        ).single() or {"count": 0}
    return not int(node_record.get("count") or 0) and not int(attempt_record.get("count") or 0)


def hard_delete_postgres_scope(identity: RunIdentity) -> dict[str, int]:
    """Delete run data using the existing PostgreSQL pool in one transaction."""
    from app.services.storage.supabase_client import get_connection_pool

    counts = {"outbox_events": 0, "ingestion_jobs": 0, "document_chunks": 0, "file_assets": 0}
    with get_connection_pool().connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT id::text FROM file_asset WHERE owner_user_id = %s AND project_id = %s",
                (str(identity.user_id), str(identity.project_id)),
            )
            asset_ids = [str(row[0]) for row in cursor.fetchall()]
            if asset_ids:
                cursor.execute(
                    "SELECT count(*) FROM outbox_event WHERE aggregate_type = 'file_asset' AND aggregate_id = ANY(%s)",
                    (asset_ids,),
                )
                expected_outbox_count = int(cursor.fetchone()[0])
                cursor.execute(
                    "DELETE FROM outbox_event WHERE aggregate_type = 'file_asset' AND aggregate_id = ANY(%s)",
                    (asset_ids,),
                )
                counts["outbox_events"] = cursor.rowcount or 0
                if counts["outbox_events"] != expected_outbox_count:
                    raise RuntimeError("PostgreSQL outbox cleanup did not delete the captured asset events")
                cursor.execute(
                    "SELECT count(*) FROM outbox_event WHERE aggregate_type = 'file_asset' AND aggregate_id = ANY(%s)",
                    (asset_ids,),
                )
                if int(cursor.fetchone()[0]) != 0:
                    raise RuntimeError("PostgreSQL outbox cleanup verification found remaining events")

            cursor.execute(
                "DELETE FROM ingestion_job WHERE user_id = %s AND project_id = %s",
                (str(identity.user_id), str(identity.project_id)),
            )
            counts["ingestion_jobs"] = cursor.rowcount or 0
            cursor.execute(
                "DELETE FROM document_chunk WHERE user_id = %s AND project_id = %s",
                (str(identity.user_id), str(identity.project_id)),
            )
            counts["document_chunks"] = cursor.rowcount or 0
            cursor.execute(
                "DELETE FROM file_asset WHERE owner_user_id = %s AND project_id = %s",
                (str(identity.user_id), str(identity.project_id)),
            )
            counts["file_assets"] = cursor.rowcount or 0
            remaining = _postgres_scope_counts(cursor, identity)
            if any(remaining.values()):
                raise RuntimeError("PostgreSQL evaluation cleanup left rows in the run scope")
    return counts


def verify_postgres_scope_empty(identity: RunIdentity) -> bool:
    from app.services.storage.supabase_client import get_connection_pool

    with get_connection_pool().connection() as connection:
        with connection.cursor() as cursor:
            counts = _postgres_scope_counts(cursor, identity)
    return not any(counts.values())


def _postgres_scope_counts(cursor: Any, identity: RunIdentity) -> dict[str, int]:
    scope = (str(identity.user_id), str(identity.project_id))
    counts: dict[str, int] = {}
    for table, owner_column, key in (
        ("file_asset", "owner_user_id", "file_assets"),
        ("ingestion_job", "user_id", "ingestion_jobs"),
        ("document_chunk", "user_id", "document_chunks"),
    ):
        cursor.execute(
            f"SELECT count(*) FROM {table} WHERE {owner_column} = %s AND project_id = %s",
            scope,
        )
        counts[key] = int(cursor.fetchone()[0])
    return counts


def _update_status(status: dict[str, Any], run_dir: Path, state: str) -> None:
    status["state"] = state
    if state.endswith("_FAILED") or state in {"DONE", "CLEANUP_PENDING", "RUN_CANCELLED"}:
        status["finished_at"] = _utc_now()
    write_run_status(run_dir, status)


def _audit_file_inventory(audit_dir: Path, run_dir: Path) -> list[str]:
    if not audit_dir.exists():
        return []
    return sorted(path.relative_to(run_dir).as_posix() for path in audit_dir.rglob("*") if path.is_file())


def _validate_snapshot_against_jobs(
    snapshot: GraphSnapshot,
    pdf_inputs: list[PdfInput],
    outcomes: list[JobOutcome],
) -> list[str]:
    errors: list[str] = []
    expected = {item.doc_id: item for item in pdf_inputs}
    by_doc: dict[str, dict[str, Any]] = {}
    for node in snapshot.nodes:
        doc_id = _node_doc_id(node)
        if doc_id in by_doc:
            errors.append(f"Graph snapshot has duplicate document ID {doc_id}")
        by_doc[doc_id] = node
    if set(by_doc) != set(expected):
        errors.append("Graph node document IDs do not exactly match the successful input inventory")
    outcomes_by_doc = {outcome.doc_id: outcome for outcome in outcomes}
    for doc_id, pdf in expected.items():
        node = by_doc.get(doc_id)
        outcome = outcomes_by_doc.get(doc_id)
        if node is None or outcome is None:
            continue
        if str(node.get("node_id") or "") != str(outcome.node_id or ""):
            errors.append(f"Graph node ID for {doc_id} does not match its completed progress result")
        if Path(str(node.get("file_name") or "")).name.casefold() != pdf.file_name.casefold():
            errors.append(f"Graph filename for {doc_id} does not match the submitted PDF filename")
        if _normalize_node_status(node.get("status")) != "success":
            errors.append(f"Graph node for {doc_id} is not terminal-success")
        if node.get("edges_generated") is not True:
            errors.append(f"Graph edge generation for {doc_id} is not terminal-success")
    return errors


def _skip_postgres_chunk_uploader(*_args: Any, **_kwargs: Any) -> tuple[None, None]:
    """Disable only document_chunk queueing for this harness process."""
    return None, None


def _validate_force_output_directory(
    directory: Path,
    identity: RunIdentity,
    staging_dir: Path,
    published_dir: Path,
) -> None:
    """Refuse to delete an output directory unless its run manifest matches this scope."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Refusing --force on non-directory or symlink output path: {directory}")
    status_path = directory / "RUN-STATUS.json"
    if status_path.is_symlink() or not status_path.is_file():
        raise ValueError(f"Refusing --force: run manifest is missing or unsafe in {directory}")
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Refusing --force: cannot read run manifest in {directory}") from exc
    if not isinstance(status, dict):
        raise ValueError(f"Refusing --force: run manifest is not a JSON object in {directory}")
    if str(status.get("user_id") or "") != str(identity.user_id):
        raise ValueError(f"Refusing --force: user_id in {status_path} does not match --user-id")
    if str(status.get("project_id") or "") != str(identity.project_id):
        raise ValueError(f"Refusing --force: project_id in {status_path} does not match --project-id")
    if status.get("state") in {
        "INITIALIZING",
        "INGESTING",
        "EXPORTING",
        "VALIDATING",
        "PUBLISH_ARTIFACTS",
        "CLEANUP_GRAPH",
        "CLEANUP_POSTGRES",
        "VERIFY_CLEAN",
    }:
        raise ValueError(f"Refusing --force: prior run appears active in state {status.get('state')}")
    artifacts = status.get("artifacts") or {}
    try:
        recorded_staging = Path(artifacts["staging_directory"]).expanduser().resolve()
        recorded_published = Path(artifacts["published_directory"]).expanduser().resolve()
    except (KeyError, TypeError, OSError) as exc:
        raise ValueError(f"Refusing --force: run manifest paths are incomplete in {status_path}") from exc
    if recorded_staging != staging_dir.resolve() or recorded_published != published_dir.resolve():
        raise ValueError(f"Refusing --force: run manifest paths do not match the selected output root")


async def hard_delete_existing_project_scope(identity: RunIdentity) -> dict[str, Any]:
    """Clear and verify existing graph/PostgreSQL records for one exact user/project."""
    from app.core.database import _close_driver, _init_driver
    from app.services.storage.supabase_client import close_connection_pool

    _init_driver()
    try:
        graph_counts = hard_delete_existing_project_graph_scope(identity)
        graph_empty = verify_existing_project_graph_scope_empty(identity)
        if not graph_empty:
            raise RuntimeError("Force refresh could not verify the ArcadeDB project scope is empty")

        try:
            postgres_counts = hard_delete_postgres_scope(identity)
            postgres_empty = verify_postgres_scope_empty(identity)
        except Exception as exc:
            raise RuntimeError(
                "ArcadeDB scope was cleared, but PostgreSQL force cleanup failed; "
                "rerun with the same --user-id and --project-id --force after resolving the PostgreSQL error"
            ) from exc
        if not postgres_empty:
            raise RuntimeError(
                "ArcadeDB scope was cleared, but force refresh could not verify the PostgreSQL project scope is empty; "
                "rerun with the same --user-id and --project-id --force after resolving the PostgreSQL error"
            )
    finally:
        try:
            close_connection_pool()
        finally:
            _close_driver()

    return {
        "graph": {"deleted_counts": graph_counts, "verified_empty": graph_empty},
        "postgres": {"deleted_counts": postgres_counts, "verified_empty": postgres_empty},
    }


def create_db_export_status(
    identity: RunIdentity,
    staging_dir: Path,
    published_dir: Path,
) -> dict[str, Any]:
    """Create a status document for a read-only ArcadeDB export."""
    return {
        "schema_version": "mysre_evaluation_run_status_v1",
        "mode": "export_db",
        "run_id": str(identity.run_id),
        "user_id": str(identity.user_id),
        "project_id": str(identity.project_id),
        "state": "EXPORTING",
        "started_at": _utc_now(),
        "finished_at": None,
        "input": {"source": "ArcadeDB", "expected_count": 0, "files": []},
        "ingestion": {"status": "not_run"},
        "jobs": {"expected": 0, "succeeded": 0, "failed": 0, "entries": [], "status": "not_run"},
        "artifacts": {
            "staging_directory": str(staging_dir),
            "published_directory": str(published_dir),
            "node_count": 0,
            "edge_pair_count": 0,
            "pillar_block_count": 0,
        },
        "validation": {"passed": False, "checks": [], "errors": []},
        "side_effects": {
            "graph_database": "read_only_export",
            "ingestion": "not_run",
            "cleanup": "not_run",
        },
        "cleanup": {
            "graph": {"status": "not_performed", "deleted_counts": {}, "verified_empty": False, "error": None},
            "postgres": {"status": "not_performed", "deleted_counts": {}, "verified_empty": False, "error": None},
        },
        "errors": [],
    }


async def export_existing_project_scope(config: RunConfig) -> dict[str, Any]:
    """Export persisted nodes and edges without ingestion or cleanup."""
    validate_config(config)
    assert config.user_id is not None and config.project_id is not None
    identity = RunIdentity(
        run_id=uuid4(),
        user_id=config.user_id,
        project_id=config.project_id,
        job_ids={},
    )
    output_root = Path(config.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    export_name = f"{identity.project_id}.export-{identity.run_id}"
    staging_dir = output_root / f"{export_name}.staging"
    published_dir = output_root / export_name
    if staging_dir.exists() or staging_dir.is_symlink() or published_dir.exists() or published_dir.is_symlink():
        raise FileExistsError(f"Database export output path already exists: {published_dir}")

    staging_dir.mkdir(parents=True)
    status = create_db_export_status(identity, staging_dir, published_dir)
    write_run_status(staging_dir, status)

    try:
        from app.core.database import _close_driver, _init_driver

        driver_initialized = False
        try:
            _init_driver()
            driver_initialized = True
            snapshot = collect_run_graph(identity)
        finally:
            if driver_initialized:
                _close_driver()

        if not snapshot.nodes:
            raise ValueError(
                "No Literature nodes found in ArcadeDB for the supplied user/project IDs"
            )

        node_artifacts = build_node_artifacts(snapshot.nodes, identity)
        expected_doc_ids = [str(item["doc_id"]) for item in node_artifacts]
        duplicate_doc_ids = sorted(
            {doc_id for doc_id in expected_doc_ids if expected_doc_ids.count(doc_id) > 1},
            key=_doc_sort_key,
        )
        if duplicate_doc_ids:
            raise ValueError(
                "Cannot export duplicate document IDs from the selected project scope: "
                + ", ".join(duplicate_doc_ids)
            )

        edge_artifacts = build_edge_artifacts(
            snapshot.nodes,
            snapshot.relations,
            snapshot.attempts,
            identity,
        )
        status["input"] = {
            "source": "ArcadeDB",
            "expected_count": len(node_artifacts),
            "files": [
                {
                    "doc_id": item["doc_id"],
                    "file_name": item["file_name"],
                    "sha256": item.get("file_hash"),
                }
                for item in node_artifacts
            ],
        }
        status["artifacts"].update(
            {
                "node_count": len(node_artifacts),
                "edge_pair_count": len(edge_artifacts),
                "pillar_block_count": len(edge_artifacts) * len(PILLARS),
            }
        )
        write_run_artifacts(staging_dir, node_artifacts, edge_artifacts)

        validation, parsed_nodes, parsed_edges = validate_run_artifacts(
            staging_dir,
            expected_doc_ids,
        )
        status["validation"] = {
            "passed": validation.passed,
            "checks": [
                "node_inventory",
                "edge_pair_inventory",
                "five_pillar_blocks",
                "node_ids_and_hashes",
                "terminal_node_and_edge_status",
                "json_parse_and_filename_roster",
            ],
            "errors": validation.errors,
        }
        status["artifacts"].update(
            {
                "node_count": len(parsed_nodes),
                "edge_pair_count": len(parsed_edges),
                "pillar_block_count": validation.pillar_block_count,
            }
        )

        os.replace(staging_dir, published_dir)
        status["artifacts"]["staging_directory"] = str(staging_dir)
        status["artifacts"]["published_directory"] = str(published_dir)
        status["state"] = "EXPORT_ONLY_DONE" if validation.passed else "EXPORT_ONLY_VALIDATION_FAILED"
        status["finished_at"] = _utc_now()
        write_run_status(published_dir, status)
        return status
    except Exception as exc:
        _record_error(status, "EXPORTING", exc)
        status["state"] = "EXPORT_ONLY_FAILED"
        status["finished_at"] = _utc_now()
        try:
            write_run_status(staging_dir, status)
        except OSError:
            pass
        return status


async def run_harness(config: RunConfig) -> dict[str, Any]:
    """Run the existing backend service once per PDF, publish, then clean its exact scope."""
    if config.cleanup_run_dir is not None:
        return await retry_published_run_cleanup(config.cleanup_run_dir)
    validate_config(config)
    if config.export_db:
        return await export_existing_project_scope(config)
    pdf_inputs = discover_pdf_inputs(config.input_dir, limit=config.limit)
    output_root = Path(config.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    assert config.user_id is not None and config.project_id is not None
    identity = build_run_identity(config.user_id, config.project_id, pdf_inputs)
    staging_dir = output_root / f"{identity.project_id}.staging"
    published_dir = output_root / str(identity.project_id)
    existing_output_dirs = [
        directory
        for directory in (staging_dir, published_dir)
        if directory.exists() or directory.is_symlink()
    ]
    if existing_output_dirs and not config.force:
        raise FileExistsError("Evaluation run output path already exists; refusing to overwrite")
    if config.force:
        for directory in existing_output_dirs:
            _validate_force_output_directory(directory, identity, staging_dir, published_dir)
        force_refresh_result = await hard_delete_existing_project_scope(identity)
        removed_output_dirs: list[str] = []
        for directory in existing_output_dirs:
            shutil.rmtree(directory)
            removed_output_dirs.append(str(directory))
        force_refresh_status = {
            "enabled": True,
            **force_refresh_result,
            "output_directories_removed": removed_output_dirs,
        }
    else:
        force_refresh_status = {"enabled": False, "output_directories_removed": []}

    staging_dir.mkdir(parents=True)
    (staging_dir / "AUDIT").mkdir()
    status = create_run_status(config, identity, pdf_inputs, staging_dir, published_dir)
    status["force_refresh"] = force_refresh_status
    write_run_status(staging_dir, status)

    current_state = "INITIALIZING"
    active_run_dir = staging_dir
    original_audit_dir: Path | None = None
    ingestion_module: Any | None = None
    storage_package_module: Any | None = None
    supabase_client_module: Any | None = None
    original_package_uploader: Any | None = None
    original_supabase_uploader: Any | None = None
    try:
        from fastapi import FastAPI
        from app.main import app_lifespan
        from app.services import ingestion as ingestion_module_ref
        import app.services.storage as storage_package_ref
        import app.services.storage.supabase_client as supabase_client_module_ref

        ingestion_module = ingestion_module_ref
        original_audit_dir = ingestion_module.VECTOR_AUDIT_DIR
        ingestion_module.VECTOR_AUDIT_DIR = staging_dir / "AUDIT"
        storage_package_module = storage_package_ref
        supabase_client_module = supabase_client_module_ref
        original_package_uploader = storage_package_module.start_uploader_worker
        original_supabase_uploader = supabase_client_module.start_uploader_worker
        storage_package_module.start_uploader_worker = _skip_postgres_chunk_uploader
        supabase_client_module.start_uploader_worker = _skip_postgres_chunk_uploader

        async with app_lifespan(FastAPI()):
            current_state = "INGESTING"
            _update_status(status, staging_dir, current_state)
            outcomes = await run_pdf_batch(
                pdf_inputs,
                identity,
                concurrency=config.concurrency,
            )
            status["jobs"] = {
                "expected": len(pdf_inputs),
                "succeeded": sum(outcome.status == "SUCCEEDED" for outcome in outcomes),
                "failed": sum(outcome.status != "SUCCEEDED" for outcome in outcomes),
                "entries": [
                    {
                        "doc_id": outcome.doc_id,
                        "job_id": outcome.job_id,
                        "stage": outcome.progress_stage,
                        "done": outcome.progress_done,
                        "node_id": outcome.node_id,
                        "error_type": outcome.error_type,
                        "error_message": _safe_error_message(RuntimeError(outcome.error_message)) if outcome.error_message else None,
                    }
                    for outcome in outcomes
                ],
            }
            status["side_effects"]["vector_audit_files"] = _audit_file_inventory(
                staging_dir / "AUDIT", staging_dir
            )
            if status["jobs"]["failed"]:
                failure = RuntimeError(
                    f"{status['jobs']['failed']} of {len(pdf_inputs)} PDF jobs failed terminal progress validation"
                )
                _record_error(status, "INGESTING", failure)
                current_state = "INGESTION_FAILED"
                _update_status(status, staging_dir, current_state)
                return status

            current_state = "EXPORTING"
            _update_status(status, staging_dir, current_state)
            snapshot = collect_run_graph(identity)
            snapshot_errors = _validate_snapshot_against_jobs(snapshot, pdf_inputs, outcomes)
            if snapshot_errors:
                status["validation"] = {
                    "passed": False,
                    "checks": ["progress_graph_correlation"],
                    "errors": snapshot_errors,
                }
                current_state = "EXPORT_FAILED"
                _update_status(status, staging_dir, current_state)
                return status

            node_artifacts = build_node_artifacts(snapshot.nodes, identity)
            edge_artifacts = build_edge_artifacts(
                snapshot.nodes,
                snapshot.relations,
                snapshot.attempts,
                identity,
            )
            write_run_artifacts(staging_dir, node_artifacts, edge_artifacts)
            current_state = "VALIDATING"
            status["artifacts"].update(
                {
                    "node_count": len(node_artifacts),
                    "edge_pair_count": len(edge_artifacts),
                    "pillar_block_count": len(edge_artifacts) * len(PILLARS),
                }
            )
            _update_status(status, staging_dir, current_state)
            validation, parsed_nodes, parsed_edges = validate_run_artifacts(
                staging_dir,
                [item.doc_id for item in pdf_inputs],
            )
            status["validation"] = {
                "passed": validation.passed,
                "checks": [
                    "node_inventory",
                    "edge_pair_inventory",
                    "five_pillar_blocks",
                    "node_ids_and_hashes",
                    "terminal_node_and_edge_status",
                    "json_parse_and_filename_roster",
                ],
                "errors": validation.errors,
            }
            status["artifacts"].update(
                {
                    "node_count": len(parsed_nodes),
                    "edge_pair_count": len(parsed_edges),
                    "pillar_block_count": validation.pillar_block_count,
                }
            )
            if not validation.passed:
                current_state = "VALIDATION_FAILED"
                _update_status(status, staging_dir, current_state)
                return status

            current_state = "PUBLISH_ARTIFACTS"
            _update_status(status, staging_dir, current_state)
            os.replace(staging_dir, published_dir)
            active_run_dir = published_dir
            status["artifacts"]["staging_directory"] = str(staging_dir)
            status["artifacts"]["published_directory"] = str(published_dir)

            def persist_cleanup_progress(
                state: str,
                graph_state: dict[str, Any],
                postgres_state: dict[str, Any],
            ) -> None:
                status["cleanup"] = {"graph": dict(graph_state), "postgres": dict(postgres_state)}
                _update_status(status, active_run_dir, state)

            cleanup_report = cleanup_after_validation(
                identity,
                validation,
                graph_cleanup=lambda run_identity: hard_delete_graph_scope(
                    run_identity,
                    [str(node["node_id"]) for node in snapshot.nodes],
                ),
                graph_verify=verify_graph_scope_empty,
                postgres_cleanup=hard_delete_postgres_scope,
                postgres_verify=verify_postgres_scope_empty,
                on_progress=persist_cleanup_progress,
            )
            status["cleanup"] = {
                "graph": cleanup_report.graph,
                "postgres": cleanup_report.postgres,
            }
            current_state = cleanup_report.state
            _update_status(status, active_run_dir, current_state)
            return status
    except asyncio.CancelledError as exc:
        _record_error(status, current_state, exc)
        current_state = "RUN_CANCELLED"
        try:
            _update_status(status, active_run_dir, current_state)
        except OSError:
            pass
        return status
    except Exception as exc:
        _record_error(status, current_state, exc)
        failure_state = {
            "INITIALIZING": "INITIALIZATION_FAILED",
            "INGESTING": "INGESTION_FAILED",
            "EXPORTING": "EXPORT_FAILED",
            "VALIDATING": "VALIDATION_FAILED",
            "PUBLISH_ARTIFACTS": "PUBLISH_FAILED",
        }.get(current_state, "RUN_FAILED")
        current_state = failure_state
        try:
            _update_status(status, active_run_dir, current_state)
        except OSError:
            pass
        return status
    finally:
        if ingestion_module is not None and original_audit_dir is not None:
            ingestion_module.VECTOR_AUDIT_DIR = original_audit_dir
        if storage_package_module is not None and original_package_uploader is not None:
            storage_package_module.start_uploader_worker = original_package_uploader
        if supabase_client_module is not None and original_supabase_uploader is not None:
            supabase_client_module.start_uploader_worker = original_supabase_uploader


def _load_published_cleanup_context(run_dir: Path) -> tuple[dict[str, Any], RunIdentity, ValidationReport, list[dict[str, Any]]]:
    run_dir = Path(run_dir).expanduser().resolve()
    status_path = run_dir / "RUN-STATUS.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("state") not in {
        "PUBLISH_ARTIFACTS", "CLEANUP_GRAPH", "CLEANUP_POSTGRES", "VERIFY_CLEAN", "CLEANUP_PENDING"
    }:
        raise ValueError("Only a published run with cleanup pending or interrupted can be retried")
    if status.get("validation", {}).get("passed") is not True:
        raise ValueError("Published run status does not record successful artifact validation")
    recorded_dir = Path(status["artifacts"]["published_directory"]).expanduser().resolve()
    if recorded_dir != run_dir:
        raise ValueError("RUN-STATUS.json published directory does not match the selected run directory")

    input_files = status.get("input", {}).get("files") or []
    expected_doc_ids = [str(item.get("doc_id") or "") for item in input_files]
    job_entries = status.get("jobs", {}).get("entries") or []
    if not expected_doc_ids or len(job_entries) != len(expected_doc_ids):
        raise ValueError("Published run status does not contain a complete job roster")
    if (
        status.get("jobs", {}).get("expected") != len(expected_doc_ids)
        or status.get("jobs", {}).get("failed") != 0
        or status.get("jobs", {}).get("succeeded") != len(expected_doc_ids)
    ):
        raise ValueError("A run with failed or incomplete ingestion jobs cannot be cleaned")
    job_ids: dict[str, UUID] = {}
    for entry in job_entries:
        doc_id = str(entry.get("doc_id") or "")
        if doc_id not in expected_doc_ids or entry.get("stage") != "COMPLETED" or entry.get("done") is not True or not entry.get("node_id"):
            raise ValueError("Published run contains a nonterminal or mismatched job entry")
        job_ids[doc_id] = UUID(str(entry["job_id"]))
    if set(job_ids) != set(expected_doc_ids):
        raise ValueError("Published run job entries do not match the PDF input roster")

    identity = RunIdentity(
        run_id=UUID(str(status["run_id"])),
        user_id=UUID(str(status["user_id"])),
        project_id=UUID(str(status["project_id"])),
        job_ids=job_ids,
    )
    validation, nodes, edges = validate_run_artifacts(run_dir, expected_doc_ids)
    if not validation.passed:
        raise ValueError("Published artifacts no longer pass validation: " + "; ".join(validation.errors))
    node_ids_by_doc = {str(entry["doc_id"]): str(entry["node_id"]) for entry in job_entries}
    expected_scope = {"user_id": str(identity.user_id), "project_id": str(identity.project_id)}
    for artifact in nodes:
        if artifact.get("export_run_id") != str(identity.run_id):
            raise ValueError("Node artifact run ID does not match RUN-STATUS.json")
        if artifact.get("scope") != expected_scope:
            raise ValueError("Node artifact scope does not match RUN-STATUS.json")
        if str(artifact.get("node_id") or "") != node_ids_by_doc.get(str(artifact.get("doc_id") or "")):
            raise ValueError("Node artifact ID does not match its completed job record")
    for artifact in edges:
        if artifact.get("export_run_id") != str(identity.run_id) or artifact.get("scope") != expected_scope:
            raise ValueError("Edge artifact run ID or scope does not match RUN-STATUS.json")
    return status, identity, validation, nodes


async def retry_published_run_cleanup(run_dir: Path) -> dict[str, Any]:
    """Retry idempotent run cleanup after validating the already-published outputs."""
    if os.getenv("MYSRE_EVALUATION_ENV", "").strip().casefold() != "test":
        raise RuntimeError("Set MYSRE_EVALUATION_ENV=test to retry evaluation cleanup")
    status, identity, validation, nodes = _load_published_cleanup_context(run_dir)
    active_run_dir = Path(run_dir).expanduser().resolve()
    from fastapi import FastAPI
    from app.main import app_lifespan
    def persist_cleanup_progress(
        state: str,
        graph_state: dict[str, Any],
        postgres_state: dict[str, Any],
    ) -> None:
        status["cleanup"] = {"graph": dict(graph_state), "postgres": dict(postgres_state)}
        _update_status(status, active_run_dir, state)

    async with app_lifespan(FastAPI()):
        cleanup_report = cleanup_after_validation(
            identity,
            validation,
            graph_cleanup=lambda run_identity: hard_delete_graph_scope(
                run_identity,
                [str(node["node_id"]) for node in nodes],
            ),
            graph_verify=verify_graph_scope_empty,
            postgres_cleanup=hard_delete_postgres_scope,
            postgres_verify=verify_postgres_scope_empty,
            on_progress=persist_cleanup_progress,
        )
    status["cleanup"] = {"graph": cleanup_report.graph, "postgres": cleanup_report.postgres}
    _update_status(status, active_run_dir, cleanup_report.state)
    return status


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    try:
        status = asyncio.run(run_harness(config))
    except Exception as exc:
        print(f"Evaluation harness preflight failed: {type(exc).__name__}: {_safe_error_message(exc)}", file=sys.stderr)
        return 2
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if status.get("state") in {"DONE", "EXPORT_ONLY_DONE"} else 1


def build_edge_artifacts(
    nodes: list[dict[str, Any]],
    relations: list[dict[str, Any]],
    attempts: list[dict[str, Any]],
    identity: RunIdentity,
) -> list[dict[str, Any]]:
    """Build one evaluator-compatible edge JSON object for every unordered node pair."""
    ordered_nodes = sorted(nodes, key=lambda node: _doc_sort_key(_node_doc_id(node)))
    node_by_id: dict[str, dict[str, Any]] = {}
    for node in ordered_nodes:
        node_id = str(node.get("node_id") or "").strip()
        doc_id = _node_doc_id(node)
        if not node_id or not doc_id:
            raise ValueError("Every exported graph node must have a node_id and file_name")
        if node_id in node_by_id:
            raise ValueError(f"Duplicate graph node ID in run snapshot: {node_id}")
        node_by_id[node_id] = node

    relation_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for relation in relations:
        source_id = str(relation.get("source_node_id") or "").strip()
        target_id = str(relation.get("target_node_id") or "").strip()
        if source_id not in node_by_id or target_id not in node_by_id or source_id == target_id:
            continue
        pillar = EDGE_TYPE_TO_PILLAR.get(str(relation.get("rel_type") or "").upper())
        if pillar is None:
            continue
        key = (*_node_pair_key(source_id, target_id), pillar)
        if key in relation_map:
            raise ValueError(f"Duplicate persisted relation for pair/pillar: {key}")
        relation_map[key] = relation

    attempts_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for attempt in attempts:
        source_id = str(attempt.get("source_node_id") or "").strip()
        target_id = str(attempt.get("target_node_id") or "").strip()
        if source_id not in node_by_id or target_id not in node_by_id or source_id == target_id:
            continue
        attempts_by_pair.setdefault(_node_pair_key(source_id, target_id), []).append(attempt)

    artifacts: list[dict[str, Any]] = []
    for left, right in itertools.combinations(ordered_nodes, 2):
        left_id = str(left["node_id"])
        right_id = str(right["node_id"])
        pair_nodes = _node_pair_key(left_id, right_id)
        pair_attempts = sorted(
            attempts_by_pair.get(pair_nodes, []),
            key=lambda item: str(item.get("attempt_id") or ""),
        )
        source = left
        target = right
        persisted = {
            pillar: relation_map.get((*pair_nodes, pillar))
            for pillar in PILLARS
        }
        first_relation = next((value for value in persisted.values() if value), None)
        if first_relation:
            source = node_by_id[str(first_relation["source_node_id"])]
            target = node_by_id[str(first_relation["target_node_id"])]

        source_doc_id = _node_doc_id(source)
        target_doc_id = _node_doc_id(target)
        sorted_doc_ids = sorted((_node_doc_id(left), _node_doc_id(right)), key=_doc_sort_key)
        pair_id = f"{sorted_doc_ids[0]}_{sorted_doc_ids[1]}"
        edge_ref_id = f"{sorted_doc_ids[0]}__{sorted_doc_ids[1]}"
        evaluations: dict[str, dict[str, Any]] = {}
        for pillar in PILLARS:
            relation = persisted[pillar]
            evaluation = _empty_edge_evaluation()
            if relation:
                evaluation.update(
                    {
                        "has_edge": 1,
                        "reasoning": str(relation.get("reasoning") or ""),
                        "relation_type": str(relation.get("semantic_relation_type") or "none"),
                        "confidence": _optional_float(relation.get("confidence")),
                        "score": _optional_float(relation.get("score")),
                        "gate": relation.get("gate") if relation.get("gate") is not None else [],
                        "failed_at": None,
                        "edge_rel_id": relation.get("edge_id"),
                    }
                )
            else:
                pillar_attempts = [
                    item for item in pair_attempts
                    if pillar in _attempt_candidate_pillars(item)
                ]
                if pillar_attempts:
                    latest = pillar_attempts[-1]
                    outcome = _attempt_outcome(latest, pillar)
                    evaluation.update(
                        {
                            "failed_at": str(latest.get("call_status") or "not_persisted"),
                            "attempt_outcome_has_edge": bool(outcome.get("has_edge")),
                            "attempt_relation_type": outcome.get("relation_type"),
                            "attempt_confidence": _optional_float(outcome.get("confidence")),
                        }
                    )
            evaluations[pillar] = evaluation

        artifacts.append(
            {
                "export_run_id": str(identity.run_id),
                "scope": {"user_id": str(identity.user_id), "project_id": str(identity.project_id)},
                "pair_id": pair_id,
                "edge_ref_id": edge_ref_id,
                "pair_doc": f"{source['file_name']} -> {target['file_name']}",
                "source_doc": str(source["file_name"]),
                "target_doc": str(target["file_name"]),
                "resolved_source_doc_id": source_doc_id,
                "resolved_target_doc_id": target_doc_id,
                "source_node_id": str(source["node_id"]),
                "target_node_id": str(target["node_id"]),
                "variant": "mysre",
                "system": "mysre",
                "status": "success",
                "artifact_status": "success",
                "graph_persist_status": "success",
                "model_llm": _first_non_empty(
                    [item.get("model_llm") for item in pair_attempts]
                    + [item.get("model_llm") for item in persisted.values() if item]
                ),
                "edge_generate_latency": _sum_optional(item.get("latency_ms") for item in pair_attempts),
                "latency_unit": "ms",
                "token_in": _sum_optional(item.get("token_in") for item in pair_attempts),
                "token_out": _sum_optional(item.get("token_out") for item in pair_attempts),
                "edge_token_in": _sum_optional(item.get("token_in") for item in pair_attempts),
                "edge_token_out": _sum_optional(item.get("token_out") for item in pair_attempts),
                "attempted": bool(pair_attempts),
                "attempt_count": sum(max(int(item.get("attempt_count") or 0), 0) for item in pair_attempts),
                "domain_compatibility": _domain_compatibility(pair_attempts, persisted),
                "error": _first_non_empty([item.get("error") for item in pair_attempts]),
                "evaluations": evaluations,
            }
        )
    return artifacts


if __name__ == "__main__":
    raise SystemExit(main())
