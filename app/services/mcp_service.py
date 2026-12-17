"""MCP service layer for PDF ingestion and PostgreSQL bytea storage.

This module contains the synchronous ingestion pipeline wrappers plus async helpers
for running long-running work in background tasks while publishing progress events.
"""

import asyncio
import hashlib
import logging
import os
import re
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import HTTPException, status

from app.core.config import get_settings
from app.core.progress import progress_manager
from app.services.storage import (
    create_ingestion_job,
    complete_ingestion_job_with_event,
    set_ingestion_job_status,
    soft_delete_file_asset,
    store_file_asset,
)

logger = logging.getLogger(__name__)

_SAFE_STORAGE_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _emit_audit_event(audit_sink: Any | None, stage: str, payload: dict[str, Any]) -> None:
    """Forward optional replay-stage data while preserving the production path."""
    if audit_sink is None:
        return
    try:
        recorder = getattr(audit_sink, "record", None)
        if callable(recorder):
            recorder(stage, payload)
        elif callable(audit_sink):
            audit_sink(stage, payload)
    except Exception:
        logger.warning(
            "Optional root replay audit sink failed at stage %s; continuing job",
            stage,
            exc_info=True,
        )


def normalize_ingestion_project_id(project_id: str | None) -> str:
    """Normalize the canonical project boundary for ingestion services."""
    normalized = (project_id or "").strip()
    return normalized or "workspace-dev-01"


def _to_safe_storage_filename(filename: str) -> str:
    """Return a conservative filename for FileAsset metadata."""
    name = (filename or "upload.pdf").strip()
    name = name.replace("\\", "/").split("/")[-1]  # basename
    name = _SAFE_STORAGE_CHARS_RE.sub("_", name)
    name = re.sub(r"_+", "_", name).strip("._-")
    if not name.lower().endswith(".pdf"):
        name = f"{name}.pdf"
    return name or "upload.pdf"


def _compute_md5(data: bytes) -> str:
    """Compute the canonical SHA-256 hash used for asset/job/chunk identity.

    Args:
        data: Raw file bytes.

    Returns:
        Hex-encoded SHA-256 hash string.
    """
    return hashlib.sha256(data).hexdigest()


async def upload_to_postgres_file_asset_with_path(
    pdf_bytes: bytes,
    filename: str,
    user_id: str | None = None,
    project_id: str | None = None,
) -> tuple[str, str]:
    """Persist PDF bytes in PostgreSQL FileAsset and enqueue ingestion idempotently.

    Args:
        pdf_bytes: Raw PDF file content.
        filename: Target filename in the storage bucket.

    Returns:
        tuple[str, str]: (internal_file_url, file_asset_id)

    Raises:
        HTTPException: When upload fails.
    """

    project_id = normalize_ingestion_project_id(project_id)
    settings = get_settings()
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authenticated user is required")
    if len(pdf_bytes) > settings.file_max_pdf_bytes:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="PDF exceeds configured size limit")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid PDF signature")

    safe_name = _to_safe_storage_filename(filename)
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    def _sync_store() -> tuple[str, str]:
        asset = store_file_asset(
            data=pdf_bytes,
            original_name=safe_name,
            mime_type="application/pdf",
            owner_user_id=user_id,
            project_id=project_id,
            kind="PDF",
        )
        create_ingestion_job(
            file_asset_id=asset["id"],
            file_hash=file_hash,
            user_id=user_id,
            project_id=project_id,
        )
        return f"/api/mcp/files/{asset['id']}", asset["id"]

    return await asyncio.to_thread(_sync_store)


async def upload_to_postgres_file_asset(
    pdf_bytes: bytes,
    filename: str,
    user_id: str | None = None,
    project_id: str | None = None,
) -> str:
    """Persist PDF bytes in PostgreSQL and return an authenticated internal URL.

    Args:
        pdf_bytes: Raw PDF file content.
        filename: Target filename in the storage bucket.

    Returns:
        str: Public URL of the uploaded file.
    """

    internal_url, _ = await upload_to_postgres_file_asset_with_path(
        pdf_bytes,
        filename,
        user_id=user_id,
        project_id=project_id,
    )
    return internal_url


# Compatibility names are retained while callers are migrated in-place.
upload_to_supabase_storage_with_path = upload_to_postgres_file_asset_with_path
upload_to_supabase_storage = upload_to_postgres_file_asset


ProgressCallback = Callable[[str, int, str | None], Awaitable[None]]


async def ingest_pdf_to_arcadedb(
    pdf_bytes: bytes,
    filename: str,
    project_id: str,
    user_id: str | None = None,
    file_asset_id: str | None = None,
    progress_callback: ProgressCallback | None = None,
    storage_path: str | None = None,
    storage_url: str | None = None,
    audit_sink: Any | None = None,
) -> dict[str, Any]:
    """Process PDF through ingestion pipeline and store in ArcadeDB.

    Writes bytes to a temporary file (required by document_parser), then runs the
    extraction pipeline in executor threads. Progress can be reported via an
    optional async callback.

    Args:
        pdf_bytes: Raw PDF file content.
        filename: Original filename for metadata.
        project_id: Project identifier for ArcadeDB scoping.
        user_id: Optional user id for composite isolation.
        progress_callback: Optional callback to publish coarse-grained progress.

    Returns:
        dict[str, Any]: Dictionary with node_id, title, and pillar texts.

    Raises:
        HTTPException: When parsing or extraction fails.
    """

    from app.core.database import get_driver
    graph_backend = get_driver()
    from app.services.ingestion import (
        compute_composite_id,
        create_gateway_llm_client,
        document_parser,
        process_io_bound_pdf,
    )
    from app.services.parser.noise_purification import strip_retrieval_noise
    from app.services.parser.document_parser import ParsedPdfBundle

    settings = get_settings()
    tmp_path = None
    parse_latency_seconds = 0.0
    node_total_started = 0.0
    page_count = 0
    file_hash = _compute_md5(pdf_bytes)

    async def _emit(stage: str, progress: int, message: str) -> None:
        if progress_callback is not None:
            await progress_callback(stage, progress, message)

    def _sync_idempotency_lookup() -> dict[str, Any] | None:
        if graph_backend is None:
            return None

        composite_id = None
        if user_id:
            composite_id = compute_composite_id(
                user_id=user_id,
                project_id=project_id,
                file_hash=file_hash,
                file_asset_id=file_asset_id,
            )

        with graph_backend.session() as session:
            if composite_id:
                rec = session.run(
                    "MATCH (n:Literature {composite_id: $cid}) "
                    "RETURN elementId(n) AS nid, n.status AS status, n.title AS title, "
                    "n.text_background AS bg, n.text_methodology AS met, "
                    "n.text_gap AS gap, n.text_objective AS obj, "
                    "n.text_futurework AS fut, coalesce(n.edges_generated, false) AS eg LIMIT 1",
                    cid=composite_id,
                ).single()
                # Only treat as idempotent when the node is completed (or legacy nodes without status).
                if rec is not None and (rec["status"] in (None, "COMPLETED")):
                    return {
                        "is_cached": True,
                        "edges_completed": rec["eg"],
                        "node_id": rec["nid"],
                        "title": rec["title"] or "",
                        "background": rec["bg"] or "",
                        "methodology": rec["met"] or "",
                        "gap": rec["gap"] or "",
                        "objective": rec["obj"] or "",
                        "futurework": rec["fut"] or "",
                    }
                return None
            else:
                rec = session.run(
                    "MATCH (n:Literature {hash: $h}) "
                    "RETURN elementId(n) AS nid, n.status AS status, n.title AS title, "
                    "n.text_background AS bg, n.text_methodology AS met, "
                    "n.text_gap AS gap, n.text_objective AS obj, "
                    "n.text_futurework AS fut, coalesce(n.edges_generated, false) AS eg LIMIT 1",
                    h=file_hash,
                ).single()
                if rec is None or (rec["status"] not in (None, "COMPLETED")):
                    return None
                return {
                    "is_cached": True,
                    "edges_completed": rec["eg"],
                    "node_id": rec["nid"],
                    "title": rec["title"] or "",
                    "background": rec["bg"] or "",
                    "methodology": rec["met"] or "",
                    "gap": rec["gap"] or "",
                    "objective": rec["obj"] or "",
                    "futurework": rec["fut"] or "",
                }

    _LOCK_STALE_SECONDS = 30 * 60
    _LOCK_POLL_SECONDS = 2

    def _sync_get_node_state() -> dict[str, Any] | None:
        if graph_backend is None:
            return None

        composite_id = None
        if user_id:
            composite_id = compute_composite_id(
                user_id=user_id,
                project_id=project_id,
                file_hash=file_hash,
                file_asset_id=file_asset_id,
            )

        with graph_backend.session() as session:
            if composite_id:
                rec = session.run(
                    "MATCH (n:Literature {composite_id: $cid}) "
                    "RETURN elementId(n) AS nid, n.status AS status, n.status_updated_at AS ts LIMIT 1",
                    cid=composite_id,
                ).single()
            else:
                rec = session.run(
                    "MATCH (n:Literature {hash: $h}) "
                    "RETURN elementId(n) AS nid, n.status AS status, n.status_updated_at AS ts LIMIT 1",
                    h=file_hash,
                ).single()

        if rec is None:
            return None
        return {"node_id": rec["nid"], "status": rec["status"], "status_updated_at": rec["ts"]}

    def _sync_create_processing_node() -> None:
        if graph_backend is None:
            return

        composite_id = None
        if user_id:
            composite_id = compute_composite_id(
                user_id=user_id,
                project_id=project_id,
                file_hash=file_hash,
                file_asset_id=file_asset_id,
            )

        with graph_backend.session() as session:
            if composite_id:
                session.run(
                    "MERGE (n:Literature {composite_id: $cid}) "
                    "ON CREATE SET n.hash=$h, n.file_asset_id=$file_asset_id, "
                    "n.user_id=$user_id, n.project_id=$project_id, n.filename=$filename "
                    "SET n.status='PROCESSING', n.status_updated_at=timestamp()",
                    cid=composite_id,
                    h=file_hash,
                    user_id=user_id,
                    project_id=project_id,
                    file_asset_id=file_asset_id,
                    filename=filename,
                )
            else:
                session.run(
                    "MERGE (n:Literature {hash: $h}) "
                    "SET n.file_asset_id=$file_asset_id, n.project_id=$project_id, "
                    "n.filename=$filename, n.status='PROCESSING', n.status_updated_at=timestamp()",
                    h=file_hash,
                    file_asset_id=file_asset_id,
                    project_id=project_id,
                    filename=filename,
                )

    def _sync_set_processing_node() -> None:
        if graph_backend is None:
            return

        composite_id = None
        if user_id:
            composite_id = compute_composite_id(
                user_id=user_id,
                project_id=project_id,
                file_hash=file_hash,
                file_asset_id=file_asset_id,
            )

        with graph_backend.session() as session:
            if composite_id:
                session.run(
                    "MATCH (n:Literature {composite_id: $cid}) "
                    "SET n.status='PROCESSING', n.status_updated_at=timestamp()",
                    cid=composite_id,
                )
            else:
                session.run(
                    "MATCH (n:Literature {hash: $h}) "
                    "SET n.status='PROCESSING', n.status_updated_at=timestamp()",
                    h=file_hash,
                )

    async def _acquire_or_wait_processing_lock() -> None:
        if graph_backend is None:
            return

        loop = asyncio.get_event_loop()

        while True:
            state = await loop.run_in_executor(None, _sync_get_node_state)
            if state is None:
                await loop.run_in_executor(None, _sync_create_processing_node)
                return

            status_val = state.get("status")
            # Legacy nodes without status are treated as completed for compatibility.
            if status_val in (None, "COMPLETED"):
                return

            ts = state.get("status_updated_at")
            now_ms = int(time.time() * 1000)
            stale_ms = _LOCK_STALE_SECONDS * 1000
            is_fresh_processing = status_val == "PROCESSING" and isinstance(ts, (int, float)) and (now_ms - int(ts)) < stale_ms

            if is_fresh_processing:
                await _emit("INITIALIZING", 10, "Waiting for existing processing job")
                await asyncio.sleep(_LOCK_POLL_SECONDS)
                continue

            await loop.run_in_executor(None, _sync_set_processing_node)
            return

    def _sync_parse_pdf(path: str) -> ParsedPdfBundle:
        if hasattr(document_parser, "parse_pdf_bundle"):
            return document_parser.parse_pdf_bundle(path)

        raw_text = document_parser.parse_pdf(path)
        return ParsedPdfBundle(
            raw_markdown_full=raw_text,
            retrieval_markdown=strip_retrieval_noise(raw_text),
            source_mode="legacy",
        )

    def _sync_run_pipeline(parsed_bundle: ParsedPdfBundle) -> str:
        metrics = {
            "file_name": filename,
            "file_hash": file_hash,
            "status": "Pending",
            "total_pages": 0,
            "time_parsing": 0.0,
            "time_retrieval": 0.0,
            "time_llm": 0.0,
            "time_edge_gen": 0.0,
            "time_db": 0.0,
            "time_supabase": 0.0,
            "time_total": 0.0,
            "token_embed_in": 0,
            "token_embed_out": 0,
            "token_llm_in": 0,
            "token_llm_out": 0,
            "error_msg": "",
        }
        metrics["total_pages"] = page_count
        metrics["pages"] = page_count
        metrics["time_parsing"] = parse_latency_seconds
        metrics["node_parse_latency"] = parse_latency_seconds

        llm_client = create_gateway_llm_client()
        from app.services.storage.supabase_client import start_uploader_worker
        upload_queue, _ = start_uploader_worker()

        t_start = node_total_started or time.perf_counter()
        node_id, result_metrics = process_io_bound_pdf(
            pdf_path=tmp_path,
            raw_markdown=parsed_bundle.raw_markdown_full,
            metrics=metrics,
            t_start_total=t_start,
            driver=graph_backend,
            llm_client=llm_client,
            upload_queue=upload_queue,
            project_id=project_id,
            user_id=user_id,
            file_asset_id=file_asset_id,
            storage_path=storage_path,
            storage_url=storage_url,
            original_filename=filename,
            retrieval_markdown=parsed_bundle.retrieval_markdown,
            metadata_fields=parsed_bundle.metadata_fields,
            audit_sink=audit_sink,
        )

        if node_id is None:
            error_msg = (result_metrics or {}).get("error_msg", "Unknown error")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Ingestion failed: {error_msg}",
            )

        return node_id

    def _sync_fetch_pillars(node_id: str) -> dict[str, Any]:
        if graph_backend is None:
            return {"title": "", "background": "", "methodology": "", "gap": "", "objective": "", "futurework": ""}

        with graph_backend.session() as session:
            rec = session.run(
                "MATCH (n:Literature) WHERE elementId(n) = $nid "
                "RETURN n.title AS title, n.text_background AS bg, "
                "n.text_methodology AS met, n.text_gap AS gap, "
                "n.text_objective AS obj, n.text_futurework AS fut",
                nid=node_id,
            ).single()

        return {
            "title": (rec["title"] if rec else "") or "",
            "background": (rec["bg"] if rec else "") or "",
            "methodology": (rec["met"] if rec else "") or "",
            "gap": (rec["gap"] if rec else "") or "",
            "objective": (rec["obj"] if rec else "") or "",
            "futurework": (rec["fut"] if rec else "") or "",
        }

    try:
        await _emit("INITIALIZING", 5, "Acquiring processing lock")

        existing = await asyncio.get_event_loop().run_in_executor(None, _sync_idempotency_lookup)
        if existing is not None:
            logger.info(
                "Node already exists, skipping ingestion",
                extra={"file_hash": file_hash, "pdf_filename": filename, "project_id": project_id, "user_id": user_id},
            )
            await _emit("COMPLETED", 100, "Already ingested")
            return existing

        await _acquire_or_wait_processing_lock()
        node_total_started = time.perf_counter()
        await _emit("PARSING_PDF", 30, "Parsing PDF")

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
            tmp_file.write(pdf_bytes)
            tmp_path = tmp_file.name

        parse_started = time.perf_counter()
        try:
            import fitz

            with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
                page_count = len(document)
        except Exception:
            page_count = 0
        parsed_bundle = await asyncio.get_event_loop().run_in_executor(None, _sync_parse_pdf, tmp_path)
        parse_latency_seconds = round(time.perf_counter() - parse_started, 2)
        _emit_audit_event(
            audit_sink,
            "parser_bundle",
            parsed_bundle.to_dict()
            if hasattr(parsed_bundle, "to_dict")
            else {
                "raw_markdown_full": parsed_bundle.raw_markdown_full,
                "retrieval_markdown": parsed_bundle.retrieval_markdown,
            },
        )
        raw_markdown = parsed_bundle.raw_markdown_full
        if not raw_markdown:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Failed to extract text from PDF",
            )

        await _emit("AI_EXTRACTION", 50, "Running extraction pipeline")
        node_id = await asyncio.get_event_loop().run_in_executor(None, _sync_run_pipeline, parsed_bundle)

        await _emit("EMBEDDING_PILLARS", 75, "Embedding and storing pillars")
        pillars = await asyncio.get_event_loop().run_in_executor(None, _sync_fetch_pillars, node_id)
        _emit_audit_event(
            audit_sink,
            "ingestion_result",
            {"node_id": node_id, **pillars},
        )

        logger.info(
            "PDF ingestion completed",
            extra={"pdf_filename": filename, "node_id": node_id, "project_id": project_id, "user_id": user_id},
        )

        return {"node_id": node_id, **pillars}

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


async def delete_from_postgres_file_asset(storage_path: str, owner_user_id: str | None = None) -> None:
    """Soft-delete a PostgreSQL FileAsset after a failed ingestion attempt.

    Args:
        storage_path: Path inside the bucket.

    Raises:
        HTTPException: When deletion fails.
    """

    if not owner_user_id:
        logger.warning("Skipping FileAsset deletion without owner scope", extra={"asset_id": storage_path})
        return
    await asyncio.to_thread(soft_delete_file_asset, storage_path, owner_user_id)


delete_from_supabase_storage = delete_from_postgres_file_asset


async def run_pdf_job_background(
    job_id: str,
    pdf_bytes: bytes,
    filename: str,
    project_id: str,
    user_id: str,
    audit_sink: Any | None = None,
) -> None:
    """Run upload+ingestion in background and publish progress to ProgressManager.

    Args:
        job_id: Progress job id.
        pdf_bytes: Raw PDF bytes.
        filename: Original filename.
        project_id: Project identifier.
        user_id: Supabase user id.
    """

    project_id = normalize_ingestion_project_id(project_id)
    storage_path: str | None = None
    storage_url: str | None = None
    durable_job_id: str | None = None
    completed = False
    file_hash = _compute_md5(pdf_bytes)

    await progress_manager.init_job(job_id, owner_user_id=user_id)

    async def _publish(stage: str, progress: int, message: str | None) -> None:
        await progress_manager.update(job_id, stage=stage, progress=progress, message=message)

    async def _log_progress_db_correlation(phase: str, *, error: str | None = None) -> None:
        from app.services.storage.supabase_client import get_document_chunk_status_summary

        try:
            progress_snapshot = await progress_manager.snapshot(job_id)
        except KeyError:
            progress_snapshot = None

        db_summary = await asyncio.to_thread(
            get_document_chunk_status_summary,
            file_hash,
            user_id,
            project_id,
        )
        logger.info(
            "Progress and document chunk status correlation",
            extra={
                "phase": phase,
                "job_id": job_id,
                "project_id": project_id,
                "user_id": user_id,
                "file_hash": file_hash,
                "progress_snapshot": progress_snapshot.model_dump() if progress_snapshot else None,
                "document_chunk_summary": db_summary,
                "error": error,
            },
        )

    try:
        await _publish("INITIALIZING", 0, "Job accepted")

        await _publish("STORING_BINARY", 10, "Uploading PDF to storage")
        storage_url, storage_path = await upload_to_supabase_storage_with_path(
            pdf_bytes,
            filename,
            user_id=user_id,
            project_id=project_id,
        )
        if storage_path:
            durable_job_id = await asyncio.to_thread(
                create_ingestion_job,
                storage_path,
                file_hash,
                user_id,
                project_id,
            )
            await asyncio.to_thread(
                set_ingestion_job_status,
                durable_job_id,
                "PROCESSING",
                None,
                f"api:{job_id}",
            )
        await _publish("STORING_BINARY", 20, "PDF stored")

        result = await ingest_pdf_to_arcadedb(
            pdf_bytes=pdf_bytes,
            filename=filename,
            project_id=project_id,
            user_id=user_id,
            file_asset_id=storage_path,
            progress_callback=_publish,
            storage_path=storage_path,
            storage_url=storage_url,
            audit_sink=audit_sink,
        )

        node_id = result.get("node_id")
        _emit_audit_event(audit_sink, "job_ingestion_result", dict(result))
        
        # TLM.4: Orchestrator Gate - Cek apakah relasi sudah pernah digenerate di masa lalu
        edges_completed = False
        if node_id:
            try:
                # Perlu mengecek status terbaru ke DB, karena 'existing' hanya didefinisikan 
                # di dalam process_pdf_parallel yang melempar job ini. 
                # Jika dokumen benar-benar baru, otomatis edges_completed = False.
                from app.core.database import get_driver
                graph_backend = get_driver()
                if graph_backend:
                    with graph_backend.session() as session:
                        rec = session.run(
                            "MATCH (n:Literature) WHERE elementId(n) = $nid "
                            "RETURN coalesce(n.edges_generated, false) AS eg LIMIT 1",
                            nid=node_id
                        ).single()
                        if rec:
                            edges_completed = rec["eg"]
            except Exception as e:
                logger.warning(f"Gagal memverifikasi status edges_generated untuk node {node_id}: {e}")
        
        if node_id and not edges_completed:
            await _publish("GENERATING_EDGES", 85, "Mencari koneksi dan reasoning AI")
            
            from app.core.database import get_driver
            graph_backend = get_driver()
            from app.services.ingestion import create_gateway_llm_client, worker_edge_generator

            llm_client = create_gateway_llm_client()

            await asyncio.get_event_loop().run_in_executor(
                None,
                worker_edge_generator,
                node_id,
                graph_backend,
                llm_client,
            )
            with graph_backend.session() as session:
                edge_state = session.run(
                    "MATCH (n:Literature) WHERE elementId(n) = $nid "
                    "RETURN coalesce(n.edges_generated, false) AS generated, "
                    "n.edge_generation_error AS error LIMIT 1",
                    nid=node_id,
                ).single()
            if not edge_state or not edge_state["generated"]:
                raise RuntimeError(
                    "Edge generation did not reach a durable completion state: "
                    f"{edge_state['error'] if edge_state else 'node-not-found'}"
                )
            _emit_audit_event(
                audit_sink,
                "edge_lifecycle",
                {"node_id": node_id, "edges_completed_before": edges_completed, "status": "generated"},
            )
        elif node_id and edges_completed:
            await _publish("GENERATING_EDGES", 85, "Koneksi dan reasoning AI sudah tersedia (Skipped)")
            _emit_audit_event(
                audit_sink,
                "edge_lifecycle",
                {"node_id": node_id, "edges_completed_before": edges_completed, "status": "skipped_cached"},
            )

        await _publish("FINALIZING_GRAPH", 90, "Finalizing")

        from app.services.storage.supabase_client import start_uploader_worker
        upload_queue, _ = start_uploader_worker()
        if upload_queue:
            await asyncio.to_thread(upload_queue.join)

        from app.core.database import get_driver
        graph_backend = get_driver()
        from app.services.pagerank import calculate_visual_pagerank

        try:
            pagerank_result = await asyncio.get_event_loop().run_in_executor(
                None,
                calculate_visual_pagerank,
                graph_backend,
                project_id,
                user_id,
            )
        except Exception as error:
            logger.error(
                "PageRank finalization degraded; continuing PDF ingestion",
                extra={
                    "job_id": job_id,
                    "project_id": project_id,
                    "user_id": user_id,
                    "status": "degraded",
                    "error_type": type(error).__name__,
                },
                exc_info=True,
            )
            pagerank_result = {
                "status": "degraded",
                "nodes_processed": 0,
                "engine": "unavailable",
                "error_type": type(error).__name__,
            }
        logger.info(
            "Visual PageRank integrated into background PDF job",
            extra={
                "job_id": job_id,
                "project_id": project_id,
                "user_id": user_id,
                "pagerank_result": pagerank_result,
            },
        )

        await mark_literature_completed(
            file_hash=file_hash,
            project_id=project_id,
            user_id=user_id,
            file_asset_id=storage_path,
        )

        if durable_job_id:
            await asyncio.to_thread(
                complete_ingestion_job_with_event,
                durable_job_id,
                storage_path or "",
                "DOCUMENT_READY",
                {
                    "file_asset_id": storage_path,
                    "file_hash": file_hash,
                    "node_id": result.get("node_id", ""),
                    "project_id": project_id,
                    "user_id": user_id,
                },
            )

        await _log_progress_db_correlation("FINALIZING_GRAPH_COMPLETE")
        await progress_manager.complete(
            job_id,
            result={
                "node_id": result.get("node_id", ""),
                "storage_url": storage_url or "",
                "title": result.get("title", ""),
            },
        )
        _emit_audit_event(
            audit_sink,
            "job_complete",
            {
                "job_id": job_id,
                "node_id": result.get("node_id", ""),
                "project_id": project_id,
                "user_id": user_id,
                "pagerank": pagerank_result,
            },
        )
        completed = True

    except HTTPException as exc:
        logger.error(
            "Background PDF job failed",
            extra={"job_id": job_id, "pdf_filename": filename, "project_id": project_id, "error": str(exc.detail)},
            exc_info=True,
        )
        try:
            await mark_literature_failed(
                file_hash=file_hash,
                project_id=project_id,
                user_id=user_id,
                filename=filename,
                error=str(exc.detail),
                file_asset_id=storage_path,
            )
        except Exception:
            logger.error(
                "Failed to mark ArcadeDB node as FAILED",
                extra={"job_id": job_id, "project_id": project_id},
                exc_info=True,
            )

        if durable_job_id:
            await asyncio.to_thread(set_ingestion_job_status, durable_job_id, "FAILED", str(exc.detail))
        await _log_progress_db_correlation("FAILED_HTTP_EXCEPTION", error=str(exc.detail))
        await progress_manager.fail(job_id, error=str(exc.detail))

    except Exception as exc:
        logger.error(
            "Background PDF job failed (unexpected)",
            extra={"job_id": job_id, "pdf_filename": filename, "project_id": project_id, "error": type(exc).__name__},
            exc_info=True,
        )
        try:
            await mark_literature_failed(
                file_hash=file_hash,
                project_id=project_id,
                user_id=user_id,
                filename=filename,
                error=str(exc),
                file_asset_id=storage_path,
            )
        except Exception:
            logger.error(
                "Failed to mark ArcadeDB node as FAILED",
                extra={"job_id": job_id, "project_id": project_id},
                exc_info=True,
            )

        if durable_job_id:
            await asyncio.to_thread(set_ingestion_job_status, durable_job_id, "FAILED", str(exc))
        await _log_progress_db_correlation("FAILED_UNEXPECTED", error=str(exc))
        await progress_manager.fail(job_id, error=str(exc))

    finally:
        if not completed and storage_path:
            try:
                await delete_from_postgres_file_asset(storage_path, user_id)
                logger.info(
                    "Rolled back storage file after failure",
                    extra={"job_id": job_id, "storage_path": storage_path},
                )
            except Exception:
                logger.error(
                    "Failed to rollback storage file after failure",
                    extra={"job_id": job_id, "storage_path": storage_path},
                    exc_info=True,
                )


async def mark_literature_failed(
    file_hash: str,
    project_id: str,
    user_id: str | None,
    filename: str,
    error: str,
    file_asset_id: str | None = None,
) -> None:
    """Best-effort update ArcadeDB node status to FAILED.

    This prevents stuck PROCESSING nodes and supports self-healing on retry.
    """

    from app.core.database import get_driver
    graph_backend = get_driver()
    from app.services.ingestion import compute_composite_id

    if graph_backend is None:
        return

    composite_id = None
    if user_id:
        composite_id = compute_composite_id(
            user_id=user_id,
            project_id=project_id,
            file_hash=file_hash,
            file_asset_id=file_asset_id,
        )

    def _sync_mark_failed() -> None:
        with graph_backend.session() as session:
            if composite_id:
                session.run(
                    "MATCH (n:Literature {composite_id: $cid}) "
                    "SET n.status='FAILED', n.status_updated_at=timestamp(), n.error_msg=$error, n.filename=coalesce(n.filename,$filename) "
                    "RETURN 1",
                    cid=composite_id,
                    error=error,
                    filename=filename,
                )
            else:
                session.run(
                    "MATCH (n:Literature {hash: $h}) "
                    "SET n.status='FAILED', n.status_updated_at=timestamp(), n.error_msg=$error, n.filename=coalesce(n.filename,$filename) "
                    "RETURN 1",
                    h=file_hash,
                    error=error,
                    filename=filename,
                )

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _sync_mark_failed)


async def mark_literature_completed(
    file_hash: str,
    project_id: str,
    user_id: str | None,
    file_asset_id: str | None = None,
) -> None:
    """Best-effort update ArcadeDB node status to COMPLETED."""
    from app.core.database import get_driver
    graph_backend = get_driver()
    from app.services.ingestion import compute_composite_id

    if graph_backend is None:
        return

    composite_id = None
    if user_id:
        composite_id = compute_composite_id(
            user_id=user_id,
            project_id=project_id,
            file_hash=file_hash,
            file_asset_id=file_asset_id,
        )

    def _sync_mark_completed() -> None:
        with graph_backend.session() as session:
            if composite_id:
                record = session.run(
                    "MATCH (n:Literature {composite_id: $cid}) "
                    "SET n.status='COMPLETED', n.status_updated_at=timestamp() "
                    "RETURN n.status AS status, elementId(n) AS node_id",
                    cid=composite_id,
                ).single()
            else:
                record = session.run(
                    "MATCH (n:Literature {hash: $h}) "
                    "SET n.status='COMPLETED', n.status_updated_at=timestamp() "
                    "RETURN n.status AS status, elementId(n) AS node_id",
                    h=file_hash,
                ).single()

            if not record or record.get("status") != "COMPLETED":
                raise RuntimeError(
                    "Literature completion readback failed: node was not confirmed as COMPLETED"
                )
            logger.info(
                "Literature node completion verified",
                extra={
                    "node_id": record.get("node_id"),
                    "project_id": project_id,
                    "user_id": user_id,
                    "status": record.get("status"),
                },
            )

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _sync_mark_completed)


def generate_job_id() -> str:
    """Generate a job id for progress tracking."""

    return uuid.uuid4().hex


async def process_pdf_parallel(
    pdf_bytes: bytes,
    filename: str,
    project_id: str,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Orchestrate parallel PDF upload and ingestion.

    Runs Supabase Storage upload and ArcadeDB ingestion concurrently
    using asyncio.gather. Both operations receive the same PDF bytes
    from memory without any redundant network downloads.

    Args:
        pdf_bytes: Raw PDF file content from client upload.
        filename: Original filename.
        project_id: Project identifier for ArcadeDB scoping.

    Returns:
        Combined result with storage URL and pillar data.
    """
    project_id = normalize_ingestion_project_id(project_id)

    # Run storage first to avoid doing expensive ingestion if we cannot persist the PDF.
    # This also prevents "partial success" where ArcadeDB nodes are created even though
    # the API returns 502 to the client.
    storage_url = await upload_to_supabase_storage(
        pdf_bytes,
        filename,
        user_id=user_id,
        project_id=project_id,
    )
    pillar_data = await ingest_pdf_to_arcadedb(
        pdf_bytes,
        filename,
        project_id,
        user_id=user_id,
    )

    return {
        "status": "success",
        "node_id": pillar_data.get("node_id", ""),
        "storage_url": storage_url,
        "title": pillar_data.get("title", ""),
        "pillars": {
            "background": pillar_data.get("background", ""),
            "methodology": pillar_data.get("methodology", ""),
            "gap": pillar_data.get("gap", ""),
            "objective": pillar_data.get("objective", ""),
            "futurework": pillar_data.get("futurework", ""),
        },
    }
