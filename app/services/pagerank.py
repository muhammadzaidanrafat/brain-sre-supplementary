"""PageRank service utilities for ArcadeDB-backed graph visualization sizing.

ArcadeDB's native ``algo.pagerank()`` procedure is used only when the active
database is provably isolated to one project and contains only ``SIMILAR_*``
relationships. The normal shared-database path remains project-scoped in the
application because the native procedure has no project filter and computes
over the complete database graph. This preserves project isolation while
allowing a safe native execution path.
"""

import logging
import threading
import time
from collections.abc import Sequence
from typing import Any

from app.core.database import GraphBackend, GraphSession

logger = logging.getLogger(__name__)

VISUAL_SIZE_MIN = 10.0
VISUAL_SIZE_MAX = 50.0
NODE_LABEL = "Literature"
WEIGHT_PROPERTY = "score"
FINAL_PROPERTY = "visual_pagerank_size"

DAMPING_FACTOR = 0.85
MAX_ITERATIONS = 20
CONVERGENCE_TOLERANCE = 1e-6
PAGERANK_WRITE_MAX_ATTEMPTS = 3
PAGERANK_LOCK_TIMEOUT_SECONDS = 30.0

_PROJECT_LOCKS: dict[str, threading.Lock] = {}
_PROJECT_LOCKS_GUARD = threading.Lock()


def _get_project_lock(project_id: str) -> threading.Lock:
    """Return the process-local serialization lock for one project."""

    with _PROJECT_LOCKS_GUARD:
        return _PROJECT_LOCKS.setdefault(project_id, threading.Lock())


def _is_deadlock_error(error: Exception) -> bool:
    """Identify transient deadlock errors returned through the Bolt client."""

    error_text = f"{type(error).__name__} {error}".lower()
    return "deadlock" in error_text or "transaction.deadlock" in error_text


def _fetch_project_subgraph(
    session: GraphSession,
    project_id: str,
) -> list[tuple[str, str, float]]:
    """Fetch the SIMILAR_* edges scoped to one project.

    Args:
        session: Active ArcadeDB session.
        project_id: Project boundary used to scope the subgraph.

    Returns:
        list[tuple[str, str, float]]: (source_id, target_id, score) triples.
    """

    query = """
    MATCH (source:Literature)-[r]->(target:Literature)
    WHERE source.project_id = $project_id
      AND target.project_id = $project_id
      AND type(r) STARTS WITH 'SIMILAR_'
      AND r.score IS NOT NULL
    RETURN elementId(source) AS src, elementId(target) AS tgt, r.score AS score
    """

    result = session.run(query, project_id=project_id)
    return [
        (record["src"], record["tgt"], float(record["score"]))
        for record in result
    ]


def _build_adjacency(
    edges: Sequence[tuple[str, str, float]],
) -> dict[str, list[tuple[str, float]]]:
    """Build an undirected weighted adjacency list from project edges.

    Each edge is inserted in both directions, mirroring the
    `undirectedRelationshipTypes: ['*']` behavior of the previous
    database-native GDS ephemeral projection.

    Args:
        edges: (source_id, target_id, score) triples.

    Returns:
        dict[str, list[tuple[str, float]]]: node id to list of (neighbor_id, weight).
    """

    adjacency: dict[str, list[tuple[str, float]]] = {}
    for source_id, target_id, weight in edges:
        adjacency.setdefault(source_id, []).append((target_id, weight))
        adjacency.setdefault(target_id, []).append((source_id, weight))
    return adjacency


def _power_iteration_pagerank(
    adjacency: dict[str, list[tuple[str, float]]],
    damping_factor: float = DAMPING_FACTOR,
    max_iterations: int = MAX_ITERATIONS,
    tolerance: float = CONVERGENCE_TOLERANCE,
) -> dict[str, float]:
    """Compute weighted PageRank scores with manual power-iteration.

    Args:
        adjacency: Undirected weighted adjacency list from `_build_adjacency`.
        damping_factor: Probability of following an edge (default 0.85,
            matching the value previously passed to `gds.pageRank.stream`).
        max_iterations: Maximum number of iterations (default 20, matching
            the previous GDS call).
        tolerance: Sum-of-absolute-deltas convergence threshold.

    Returns:
        dict[str, float]: node id to raw (unscaled) PageRank score.
    """

    nodes = list(adjacency.keys())
    n = len(nodes)
    if n == 0:
        return {}

    total_weight_out = {
        node: (sum(weight for _, weight in neighbors) or 1.0)
        for node, neighbors in adjacency.items()
    }

    scores = {node: 1.0 / n for node in nodes}
    base_score = (1.0 - damping_factor) / n

    for _ in range(max_iterations):
        new_scores: dict[str, float] = {}
        for node in nodes:
            incoming = 0.0
            for neighbor_id, weight in adjacency[node]:
                incoming += scores[neighbor_id] * weight / total_weight_out[neighbor_id]
            new_scores[node] = base_score + damping_factor * incoming

        delta = sum(abs(new_scores[node] - scores[node]) for node in nodes)
        scores = new_scores
        if delta < tolerance:
            break

    return scores


def _scale_scores_to_visual_size(
    scores: Sequence[dict[str, float | str]],
) -> tuple[list[dict[str, float | str]], float, float]:
    """Scale raw PageRank scores into frontend node sizes.

    Args:
        scores: Raw element id and score pairs.

    Returns:
        tuple[list[dict[str, float | str]], float, float]: Batch payload for
        ArcadeDB write-back, minimum raw score, and maximum raw score.
    """

    raw_scores = [float(item["score"]) for item in scores]
    min_score = min(raw_scores)
    max_score = max(raw_scores)

    if min_score == max_score:
        midpoint = (VISUAL_SIZE_MIN + VISUAL_SIZE_MAX) / 2.0
        return (
            [
                {"element_id": str(item["element_id"]), "visual_size": midpoint}
                for item in scores
            ],
            min_score,
            max_score,
        )

    scale = VISUAL_SIZE_MAX - VISUAL_SIZE_MIN
    denominator = max_score - min_score
    batch = []
    for item in scores:
        raw_score = float(item["score"])
        visual_size = VISUAL_SIZE_MIN + ((raw_score - min_score) / denominator) * scale
        batch.append(
            {
                "element_id": str(item["element_id"]),
                "visual_size": visual_size,
            }
        )
    return batch, min_score, max_score


def _write_visual_sizes(session: Any, batch: Sequence[dict[str, float | str]]) -> int:
    """Persist scaled PageRank values to ArcadeDB.

    Args:
        session: Active ArcadeDB session.
        batch: Element id to visual size payload.

    Returns:
        int: Number of updated nodes.
    """

    write_query = """
    UNWIND $batch AS data
    MATCH (n:Literature)
    WHERE elementId(n) = data.element_id
    SET n.visual_pagerank_size = data.visual_size
    RETURN count(n) AS updated_count
    """

    record = session.run(write_query, batch=list(batch)).single()
    if record is None:
        return 0
    return int(record["updated_count"])


def _write_visual_sizes_with_retry(
    session: Any,
    batch: Sequence[dict[str, float | str]],
    *,
    driver: GraphBackend | None = None,
    project_id: str,
    user_id: str | None,
) -> tuple[int, int]:
    """Write PageRank sizes and retry only transient deadlock failures."""

    for attempt in range(1, PAGERANK_WRITE_MAX_ATTEMPTS + 1):
        try:
            if driver is None:
                return _write_visual_sizes(session, batch=batch), attempt
            with driver.transaction() as transaction:
                return _write_visual_sizes(transaction, batch=batch), attempt
        except Exception as error:
            if not _is_deadlock_error(error) or attempt >= PAGERANK_WRITE_MAX_ATTEMPTS:
                raise

            backoff_seconds = 0.25 * (2 ** (attempt - 1))
            logger.warning(
                "PageRank write deadlock; retrying",
                extra={
                    "project_id": project_id,
                    "user_id": user_id,
                    "attempt": attempt,
                    "max_attempts": PAGERANK_WRITE_MAX_ATTEMPTS,
                    "backoff_seconds": backoff_seconds,
                },
            )
            time.sleep(backoff_seconds)

    raise RuntimeError("PageRank write retry loop exited unexpectedly")


def _native_pagerank_scope_status(
    session: Any,
    project_id: str,
) -> tuple[bool, str]:
    """Check whether native PageRank can run without crossing project boundaries."""

    project_rows = session.run(
        """
        MATCH (n:Literature)
        RETURN DISTINCT n.project_id AS project_id
        LIMIT 2
        """
    ).data()
    project_values = [row.get("project_id") for row in project_rows]

    if not project_values or any(value is None for value in project_values):
        return False, "project-scope-is-not-provable"
    if len(project_values) != 1 or project_values[0] != project_id:
        return False, "shared-database-projects"

    similar_edge = session.run(
        """
        MATCH (:Literature)-[r]->(:Literature)
        WHERE type(r) STARTS WITH 'SIMILAR_'
        RETURN count(r) AS count
        """
    ).single()
    if not similar_edge or int(similar_edge["count"] or 0) == 0:
        return False, "no-similarity-relationships"

    non_similarity_edge = session.run(
        """
        MATCH (:Literature)-[r]->(:Literature)
        WHERE NOT (type(r) STARTS WITH 'SIMILAR_')
        RETURN count(r) AS count
        """
    ).single()
    if non_similarity_edge and int(non_similarity_edge["count"] or 0) > 0:
        return False, "non-similarity-relationships-present"

    return True, "isolated-project-similarity-graph"


def _calculate_native_pagerank(
    driver: GraphBackend,
    session: Any,
    project_id: str,
    user_id: str | None,
    started_at: float,
) -> dict[str, int | float | str] | None:
    """Run ArcadeDB native PageRank only on a provably isolated graph.

    Returns ``None`` when the shared database cannot safely be processed by
    the native procedure; the caller must then use the project-scoped fallback.
    """

    is_safe, scope_reason = _native_pagerank_scope_status(session, project_id)
    if not is_safe:
        logger.info(
            "Native PageRank skipped; using project-scoped fallback",
            extra={
                "project_id": project_id,
                "user_id": user_id,
                "scope_reason": scope_reason,
            },
        )
        return None

    try:
        rows = session.run(
            """
            CALL algo.pagerank({
                dampingFactor: 0.85,
                maxIterations: 20,
                tolerance: 0.0001,
                weightProperty: 'score'
            })
            YIELD node, score
            RETURN elementId(node) AS element_id,
                   node.project_id AS project_id,
                   score
            """
        ).data()
    except Exception as error:
        logger.warning(
            "Native PageRank unavailable; using project-scoped fallback",
            extra={
                "project_id": project_id,
                "user_id": user_id,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        return None

    project_scores = [
        {
            "element_id": str(row["element_id"]),
            "score": float(row["score"]),
        }
        for row in rows
        if row.get("project_id") == project_id
        and row.get("element_id") is not None
        and row.get("score") is not None
    ]
    if not project_scores:
        elapsed_ms = (time.perf_counter() - started_at) * 1000
        return {
            "status": "skipped_no_nodes",
            "nodes_processed": 0,
            "time_ms": elapsed_ms,
            "engine": "arcadedb_native",
        }

    batch, min_score, max_score = _scale_scores_to_visual_size(project_scores)
    updated_count, write_attempts = _write_visual_sizes_with_retry(
        session,
        batch=batch,
        driver=driver,
        project_id=project_id,
        user_id=user_id,
    )
    elapsed_ms = (time.perf_counter() - started_at) * 1000
    logger.info(
        "Completed native ArcadeDB PageRank",
        extra={
            "project_id": project_id,
            "user_id": user_id,
            "nodes": len(project_scores),
            "updated_nodes": updated_count,
            "write_attempts": write_attempts,
            "min_raw_score": min_score,
            "max_raw_score": max_score,
            "time_ms": elapsed_ms,
        },
    )
    return {
        "status": "completed",
        "nodes_processed": updated_count,
        "time_ms": elapsed_ms,
        "min_raw_score": min_score,
        "max_raw_score": max_score,
        "engine": "arcadedb_native",
    }


def calculate_visual_pagerank(
    driver: GraphBackend,
    project_id: str,
    user_id: str | None = None,
) -> dict[str, int | float | str]:
    """Calculate and store visual PageRank values for one project.

    Args:
        driver: Active ArcadeDB driver provided by the backend runtime.
        project_id: Project boundary used to isolate graph analytics.
        user_id: Optional user id for log context.

    Returns:
        dict[str, int | float | str]: Summary statistics for the execution.

    Raises:
        ValueError: If project_id is empty after normalization.
        Exception: Propagates non-deadlock ArcadeDB execution errors to the
            caller, which decides whether PageRank is best-effort.
    """

    normalized_project_id = (project_id or "").strip()
    if not normalized_project_id:
        raise ValueError("project_id is required for PageRank execution")

    started_at = time.perf_counter()
    project_lock = _get_project_lock(normalized_project_id)
    lock_started_at = time.perf_counter()
    acquired = project_lock.acquire(timeout=PAGERANK_LOCK_TIMEOUT_SECONDS)
    lock_wait_ms = (time.perf_counter() - lock_started_at) * 1000
    if not acquired:
        logger.error(
            "PageRank lock timeout; marking visualization as degraded",
            extra={
                "project_id": normalized_project_id,
                "user_id": user_id,
                "lock_wait_ms": lock_wait_ms,
                "status": "degraded_lock_timeout",
            },
        )
        return {
            "status": "degraded_lock_timeout",
            "nodes_processed": 0,
            "time_ms": (time.perf_counter() - started_at) * 1000,
            "engine": "none",
        }

    try:
        logger.info(
            "Starting visual PageRank calculation",
            extra={
                "project_id": normalized_project_id,
                "user_id": user_id,
                "lock_wait_ms": lock_wait_ms,
            },
        )

        with driver.session() as session:
            native_result = _calculate_native_pagerank(
                driver,
                session,
                normalized_project_id,
                user_id,
                started_at,
            )
            if native_result is not None:
                return native_result

            edges = _fetch_project_subgraph(session, normalized_project_id)

            if not edges:
                elapsed_ms = (time.perf_counter() - started_at) * 1000
                logger.info(
                    "Skipping visual PageRank because no SIMILAR_* edges were found",
                    extra={
                        "project_id": normalized_project_id,
                        "user_id": user_id,
                        "status": "skipped_no_edges",
                        "engine": "scoped_python",
                    },
                )
                return {
                    "status": "skipped_no_edges",
                    "nodes_processed": 0,
                    "time_ms": elapsed_ms,
                    "min_raw_score": 0.0,
                    "max_raw_score": 0.0,
                    "engine": "scoped_python",
                }

            adjacency = _build_adjacency(edges)
            raw_scores = _power_iteration_pagerank(adjacency)

            scores_payload = [
                {"element_id": node_id, "score": score}
                for node_id, score in raw_scores.items()
            ]

            batch, min_score, max_score = _scale_scores_to_visual_size(scores_payload)
            updated_count, write_attempts = _write_visual_sizes_with_retry(
                session,
                batch=batch,
                driver=driver,
                project_id=normalized_project_id,
                user_id=user_id,
            )
            elapsed_ms = (time.perf_counter() - started_at) * 1000

            logger.info(
                "Completed project-scoped PageRank calculation",
                extra={
                    "project_id": normalized_project_id,
                    "user_id": user_id,
                    "nodes": len(adjacency),
                    "edges": len(edges),
                    "updated_nodes": updated_count,
                    "write_attempts": write_attempts,
                    "min_raw_score": min_score,
                    "max_raw_score": max_score,
                    "time_ms": elapsed_ms,
                    "engine": "scoped_python",
                },
            )
            return {
                "status": "completed",
                "nodes_processed": updated_count,
                "time_ms": elapsed_ms,
                "min_raw_score": min_score,
                "max_raw_score": max_score,
                "engine": "scoped_python",
            }
    finally:
        project_lock.release()
