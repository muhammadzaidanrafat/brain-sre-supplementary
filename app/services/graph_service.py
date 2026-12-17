"""Graph read service for retrieving vis-network subgraph data from ArcadeDB."""

import logging
from typing import Any

from app.core.database import GraphSession, GraphUnavailableError, get_driver

logger = logging.getLogger(__name__)

_SUBGRAPH_QUERY = """
CALL () {
    MATCH (n:Literature {project_id: $project_id, user_id: $user_id})
    WHERE coalesce(n.status, 'COMPLETED') = 'COMPLETED'
      AND trim(coalesce(n.title, '')) <> ''
      AND NOT n.title STARTS WITH 'Node #'
    RETURN collect({
        id: elementId(n),
        label: n.title,
        attributes: {
            hash: n.hash,
            background: n.text_background,
            methodology: n.text_methodology,
            gap: n.text_gap,
            objective: n.text_objective,
            futurework: n.text_futurework,
            storage_url: n.storage_url,
            storage_path: n.storage_path
        }
    }) AS nodes
}
CALL () {
    MATCH (source:Literature {project_id: $project_id, user_id: $user_id})-[r]->(target:Literature {project_id: $project_id, user_id: $user_id})
    WHERE coalesce(source.status, 'COMPLETED') = 'COMPLETED'
      AND coalesce(target.status, 'COMPLETED') = 'COMPLETED'
      AND trim(coalesce(source.title, '')) <> ''
      AND trim(coalesce(target.title, '')) <> ''
      AND NOT source.title STARTS WITH 'Node #'
      AND NOT target.title STARTS WITH 'Node #'
    RETURN collect({
        from: elementId(source),
        to: elementId(target),
        relation: type(r),
        label: coalesce(r.reasoning, null),
        fromTitle: source.title,
        toTitle: target.title,
        score: coalesce(r.score, null)
    }) AS edges
}
CALL () {
    MATCH (source:Literature {project_id: $project_id, user_id: $user_id})-[r]->(target:Literature {project_id: $project_id, user_id: $user_id})
    RETURN count(r) AS raw_edge_count
}
RETURN nodes, edges, raw_edge_count
"""


def _run_subgraph_query(
    session: GraphSession,
    project_id: str,
    user_id: str,
) -> Any:
    """Execute the subgraph query and consume the single record immediately.

    Args:
        session: Active ArcadeDB session.
        project_id: The project identifier to scope the graph query.
        user_id: The user identifier to ensure data isolation.

    Returns:
        The single ArcadeDB record or None when the query is empty.
    """

    return session.run(
        _SUBGRAPH_QUERY,
        project_id=project_id,
        user_id=user_id,
    ).single()


def get_subgraph_by_workspace(
    session: GraphSession,
    project_id: str,
    user_id: str,
) -> dict[str, list[dict[str, Any]]]:
    """Retrieve the full subgraph for a project in vis-network format.

    Executes a single-pass Cypher query with map projection to fetch
    all nodes and edges belonging to the specified project and user.

    Args:
        session: Active ArcadeDB session from dependency injection.
        project_id: The project identifier to scope the graph query.
        user_id: The user identifier to ensure data isolation.

    Returns:
        Dictionary with 'nodes' and 'edges' lists ready for vis-network.

    Raises:
        A Bolt-driver graph exception when the Cypher query fails.
    """
    try:
        record = _run_subgraph_query(
            session,
            project_id=project_id,
            user_id=user_id,
        )
    except GraphUnavailableError as exc:
        logger.warning(
            "ArcadeDB connection defunct during subgraph read, opening a new session and retrying once",
            extra={"project_id": project_id, "error": str(exc)},
        )
        try:
            with get_driver().session() as retry_session:
                record = _run_subgraph_query(
                    retry_session,
                    project_id=project_id,
                    user_id=user_id,
                )
        except Exception as retry_exc:
            logger.error(
                "ArcadeDB subgraph read failed after retry with a new session",
                extra={"project_id": project_id, "error": str(retry_exc)},
            )
            raise

    if record is None:
        logger.info(
            "Empty subgraph returned",
            extra={"project_id": project_id},
        )
        return {"nodes": [], "edges": []}

    nodes = record["nodes"] or []
    edges = record["edges"] or []
    raw_edge_count = int(record.get("raw_edge_count", len(edges)) or 0)
    hidden_edge_count = max(raw_edge_count - len(edges), 0)
    node_ids = {str(node.get("id")) for node in nodes if node.get("id") is not None}
    orphan_edges = [
        edge
        for edge in edges
        if str(edge.get("from")) not in node_ids or str(edge.get("to")) not in node_ids
    ]
    if orphan_edges:
        logger.error(
            "Subgraph query returned orphan edges; excluding them from API response",
            extra={
                "project_id": project_id,
                "orphan_edge_count": len(orphan_edges),
            },
        )
        edges = [edge for edge in edges if edge not in orphan_edges]

    storage_url_present_count = 0
    storage_path_present_count = 0

    for node in nodes:
        attributes = node.get("attributes")
        if not isinstance(attributes, dict):
            attributes = {}

        attributes.setdefault("storage_url", None)
        attributes.setdefault("storage_path", None)
        node["attributes"] = attributes

        storage_url = attributes.get("storage_url")
        storage_path = attributes.get("storage_path")

        if storage_url not in (None, ""):
            storage_url_present_count += 1
        if storage_path not in (None, ""):
            storage_path_present_count += 1

    logger.info(
        "Subgraph retrieved (nodes=%d visible_edges=%d raw_edges=%d hidden_edges=%d orphan_edges=%d)",
        len(nodes),
        len(edges),
        raw_edge_count,
        hidden_edge_count,
        len(orphan_edges),
        extra={
            "project_id": project_id,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "raw_edge_count": raw_edge_count,
            "hidden_edge_count": hidden_edge_count,
            "orphan_edge_count": len(orphan_edges),
            "storage_url_present_count": storage_url_present_count,
            "storage_path_present_count": storage_path_present_count,
        },
    )

    return {"nodes": nodes, "edges": edges}


def delete_literature_node_and_assets(
    session: GraphSession,
    node_id: str,
    user_id: str,
) -> bool:
    """Delete a literature node from ArcadeDB and its PostgreSQL-backed assets.

    Removes the graph projection in an ArcadeDB transaction, then removes the
    PostgreSQL FileAsset binary and vector chunks within their existing scoped
    cleanup workflow. The two databases are not a distributed transaction.

    Args:
        session: Active ArcadeDB session.
        node_id: The elementId of the node to delete.
        user_id: The owner of the node (for authorization).

    Returns:
        bool: True if node was found and deleted, False otherwise.
    """
    # 1. Verify ownership and get metadata
    record = session.run(
        "MATCH (n:Literature) "
        "WHERE elementId(n) = $node_id AND n.user_id = $user_id "
        "RETURN n.hash AS file_hash, n.storage_path AS storage_path, "
        "n.composite_id AS composite_id, n.project_id AS project_id",
        node_id=node_id,
        user_id=user_id,
    ).single()

    if not record:
        logger.warning(
            "Delete failed: Node not found or unauthorized",
            extra={"node_id": node_id, "user_id": user_id},
        )
        return False

    file_hash = record["file_hash"]
    storage_path = record["storage_path"]
    project_id = record["project_id"]

    # 2. Commit the graph projection first. The adapter owns the transaction
    # boundary for both Bolt and HTTP so DETACH DELETE cannot partially apply.
    with get_driver().transaction() as transaction:
        transaction.run_write(
            "MATCH (n:Literature) "
            "WHERE n.user_id = $user_id AND n.project_id = $project_id "
            "AND (elementId(n) = $node_id OR "
            "($file_hash IS NOT NULL AND n.hash = $file_hash)) "
            "DETACH DELETE n",
            node_id=node_id,
            user_id=user_id,
            project_id=project_id,
            file_hash=file_hash,
        )

    # 3. Delete PostgreSQL chunks and FileAsset within the owner scope.
    if file_hash or storage_path:
        from app.services.storage.supabase_client import (
            delete_document_chunks_by_scope,
            retire_file_asset_work,
        )

        if file_hash and project_id:
            deleted_count = delete_document_chunks_by_scope(
                file_hash=file_hash,
                user_id=user_id,
                project_id=project_id,
                file_asset_id=storage_path,
            )
            logger.info(
                "Deleted document chunks",
                extra={
                    "file_hash": file_hash,
                    "user_id": user_id,
                    "project_id": project_id,
                    "deleted_count": deleted_count,
                },
            )

        if storage_path:
            retire_file_asset_work(storage_path, user_id)
            from app.services.storage import soft_delete_file_asset

            soft_delete_file_asset(storage_path, user_id)
            logger.info("Soft-deleted PostgreSQL FileAsset", extra={"asset_id": storage_path})

    logger.info(
        "Successfully deleted literature node",
        extra={"node_id": node_id, "user_id": user_id},
    )
    return True


def process_outbox_once(worker_id: str = "graph-outbox-worker") -> dict[str, Any] | None:
    """Verify one claimed graph event and settle it with retryable state."""
    from app.services.storage import claim_outbox_event, retry_outbox_event, set_outbox_event_status

    event = claim_outbox_event(worker_id)
    if event is None:
        return None
    event_id = event["id"]
    try:
        if event["event_type"] != "DOCUMENT_READY":
            raise ValueError(f"Unsupported graph outbox event: {event['event_type']}")
        node_id = (event.get("payload") or {}).get("node_id")
        if not node_id:
            raise ValueError("DOCUMENT_READY event is missing node_id")
        with get_driver().session() as session:
            record = session.run(
                "MATCH (n:Literature) WHERE elementId(n) = $node_id RETURN count(n) AS count",
                node_id=node_id,
            ).single()
        if not record or int(record["count"] or 0) != 1:
            raise RuntimeError("ArcadeDB Literature node is not available for DOCUMENT_READY")
        set_outbox_event_status(event_id, "SUCCEEDED")
        return {"id": event_id, "status": "SUCCEEDED"}
    except Exception as exc:
        retry_outbox_event(event_id, str(exc))
        logger.warning("Graph outbox event deferred", extra={"event_id": event_id, "error": str(exc)})
        return {"id": event_id, "status": "RETRYING", "error": str(exc)}
