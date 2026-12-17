"""graphDB-cli.py
================
Consolidated maintenance CLI for the ArcadeDB knowledge graph.

Replaces 10 previously scattered scripts (setup_indexes.py, drop_indexes.py,
clear_db.py, health_check/neo4j-checks.py, rebuild_edges_existing_nodes.py,
reset_similarity_edges.py, query_similarity.py, update_global_threshold.py,
edge_reasoning_quality_gate_check.py, regression_corpus_check.py) with one
monolithic subcommand-based CLI, per the ArcadeDB migration plan:
  Markdown/[GraphDB-Migration]/Plan/neo4j_to_arcadedb_migration_plan.md

Two pre-existing bugs (independent of the ArcadeDB migration) were fixed
while consolidating:
  1. health-check: the old health_check/neo4j-checks.py read the environment
     variable NEO4J_USER (wrong name -- the real variable was NEO4J_USERNAME,
     now ARCADEDB_USERNAME), so it silently always fell back to the default
     username instead of reading the real configured value.
  2. rebuild-edges: the old rebuild_edges_existing_nodes.py called
     worker_edge_generator(driver, client) via a thread+queue pattern that no
     longer matches the actual current signature
     worker_edge_generator(node_id, driver, client) in app/services/ingestion.py
     (a direct per-node call, not a queue consumer). Fixed to call it directly
     per node id.

Usage:
  python scripts/graphDB-cli.py <subcommand> [options]

Run `python scripts/graphDB-cli.py --help` for the full subcommand list.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.core.database import GraphBackend, _close_driver, _init_driver, get_driver

load_dotenv()

NODE_LABEL = "Literature"
PILLARS = ["background", "methodology", "gap", "objective", "futurework"]

VECTOR_INDEXES: list[tuple[str, str]] = [
    ("background_emb", "embedding_background"),
    ("methodology_emb", "embedding_methodology"),
    ("gap_emb", "embedding_gap"),
    ("objective_emb", "embedding_objective"),
    ("futurework_emb", "embedding_futurework"),
]
VECTOR_DIMENSIONS = 1536
VECTOR_SIMILARITY = "COSINE"

THRESHOLD_SECTION_MULTIPLIERS = {
    "background": 1.0,
    "methodology": 1.0,
    "objective": 1.05,
    "gap": 1.15,
    "futurework": 1.05,
}
THRESHOLD_SAMPLE_SIZE = 500
THRESHOLD_NEW_NODES_MINIMUM = 100
THRESHOLD_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "thresholds.json")

QUALITY_GATE_MAX_REPORT_ROWS = 20
QUALITY_GATE_GENERIC_PATTERNS = [
    r"\bsama[- ]?sama membahas\b",
    r"\bsama[- ]?sama membicarakan\b",
    r"\bkeduanya (membahas|berfokus|menjelaskan)\b",
    r"\bmemiliki kemiripan\b",
    r"\bsecara umum\b",
    r"\btopik (yang )?serupa\b",
    r"\brelevan satu sama lain\b",
    r"\bberkaitan\b",
]
QUALITY_GATE_SPECIFICITY_KEYWORDS = {
    "metode", "metodologi", "pendekatan", "algoritma", "model", "arsitektur",
    "pipeline", "eksperimen", "evaluasi", "metrik", "akurasi", "precision",
    "recall", "f1", "objective", "tujuan", "gap", "keterbatasan",
    "future work", "dataset", "retrieval", "rag", "ragas", "embedding",
    "vector", "knowledge graph", "neo4j", "semantic", "benchmark", "baseline",
}
QUALITY_GATE_EVIDENCE_CONNECTORS = {
    "karena", "sebab", "dengan", "melalui", "menggunakan", "menunjukkan",
    "terlihat", "dibuktikan", "berdasarkan",
}

REGRESSION_FISHERY_KEYWORDS = ["lele", "clarias", "budidaya ikan", "kolam terpal", "perikanan"]
REGRESSION_AI_KEYWORDS = ["ragas", "vector", "embedding", "retrieval augmented", "semantic", "graph"]


def _get_driver() -> GraphBackend:
    """Initialize and return the configured transport-neutral graph backend."""
    try:
        _init_driver()
        return get_driver()
    except Exception as exc:
        print(f"ERROR: ArcadeDB backend initialization failed: {exc}")
        sys.exit(1)


def _run_sql_via_http(sql: str, driver: GraphBackend | None = None) -> dict:
    """Execute a SQL command against ArcadeDB via its HTTP command API.

    CONFIRMED live (2026-08-17): the Bolt session only accepts Cypher --
    sending SQL through session.run() raises neo4j.exceptions.CypherSyntaxError
    ("mismatched input ... expecting FOR/SELECT"). ArcadeDB's Cypher-native
    CREATE INDEX also has no vector-type/metadata parameters, so LSM_VECTOR
    index DDL genuinely has no Cypher path at all. This HTTP channel is the
    only way to run it.
    """
    backend = driver or get_driver()
    result = backend.execute_language(language="sql", command=sql, write=True)
    return {"result": result.data()}


def _run_sql_query_via_http(
    sql: str,
    params: dict | None = None,
    driver: GraphBackend | None = None,
) -> dict:
    """Execute a read-only parameterized SQL query through ArcadeDB HTTP."""
    backend = driver or get_driver()
    result = backend.execute_language(
        language="sql",
        command=sql,
        params=params or {},
        write=False,
    )
    return {"result": result.data()}


# ============================================================
# setup-indexes / drop-indexes
#
# Index DDL goes through the adapter's SQL command path. In Bolt mode the
# adapter uses the explicitly configured HTTP endpoint for SQL/DDL.
# ============================================================

def cmd_setup_indexes(driver: GraphBackend, args: argparse.Namespace) -> int:
    failed = 0

    # ArcadeDB is schema-strict (OrientDB lineage): a vertex TYPE must exist
    # before a property/index can be created on it. Confirmed live (2026-08-17):
    # CREATE INDEX against a not-yet-existing type raises SchemaException
    # "Type with name 'Literature' was not found". Cypher CREATE/MERGE may
    # auto-create the type on first use (openCypher semantics), but the SQL/
    # HTTP DDL path used here does not -- it must be created explicitly first.
    try:
        _run_sql_via_http(f"CREATE VERTEX TYPE {NODE_LABEL} IF NOT EXISTS")
        print(f"Vertex type '{NODE_LABEL}': created or already exists")
    except Exception as exc:
        print(f"Failed to create vertex type '{NODE_LABEL}': {exc}")
        return 1

    for index_name, property_name in VECTOR_INDEXES:
        # LIST OF DOUBLE, not LIST OF FLOAT. Confirmed live (2026-08-17): the
        # Bolt/PackStream wire protocol (used by Cypher MERGE/SET in
        # ingestion.py) can only transmit 64-bit doubles -- there is no
        # float32 type on the wire at all. A property declared LIST OF FLOAT
        # then rejects every write from Cypher with
        # ValidationException("... declared as LIST of 'FLOAT' but a value
        # of type 'DOUBLE' is used"). This is a protocol-level constraint,
        # not something fixable from the Python client side.
        try:
            _run_sql_via_http(
                f"CREATE PROPERTY {NODE_LABEL}.{property_name} IF NOT EXISTS LIST OF DOUBLE"
            )
        except Exception as exc:
            failed += 1
            print(f"Failed to create property '{NODE_LABEL}.{property_name}': {exc}")
            continue

        # buildGraphNow: false -- per ArcadeDB docs, avoids attempting an
        # (unnecessary, and reportedly problematic) empty graph build when
        # the database has no data yet (our case: Neo4j source was empty,
        # see Topic 5 in the migration decision log). The HNSW graph builds
        # lazily on first query once real data exists.
        sql = (
            f"CREATE INDEX {index_name} IF NOT EXISTS "
            f"ON {NODE_LABEL} ({property_name}) LSM_VECTOR "
            f"METADATA {{ dimensions: {VECTOR_DIMENSIONS}, similarity: '{VECTOR_SIMILARITY}', "
            f"buildGraphNow: false }}"
        )
        try:
            _run_sql_via_http(sql)
            print(f"Index '{index_name}' -> ({NODE_LABEL}.{property_name}): created or already exists")
        except Exception as exc:
            failed += 1
            print(f"Failed to create index '{index_name}': {exc}")

    if args.verify and not _verify_indexes():
        failed += 1

    return 1 if failed else 0


def _verify_indexes() -> bool:
    print("Verifying vector indexes (SELECT FROM schema:indexes):")
    try:
        result = _run_sql_via_http("SELECT FROM schema:indexes")
    except Exception as exc:
        print(f"  Failed to verify indexes: {exc}")
        return False
    rows = result.get("result", []) if isinstance(result, dict) else []
    if not rows:
        print(f"  No indexes found (raw response: {result}).")
        return False

    expected = {
        index_name: property_name
        for index_name, property_name in VECTOR_INDEXES
    }
    by_name = {
        str(row.get("name")): row
        for row in rows
        if isinstance(row, dict) and row.get("name")
    }
    valid = True
    for index_name, property_name in VECTOR_INDEXES:
        row = by_name.get(index_name)
        properties = row.get("properties", []) if row else []
        flattened_properties = {
            str(value)
            for item in properties
            for value in (item if isinstance(item, list) else [item])
        }
        row_ok = bool(
            row
            and row.get("indexType") == "LSM_VECTOR"
            and row.get("typeName") == NODE_LABEL
            and property_name in flattened_properties
        )
        if not row_ok:
            print(
                f"  INVALID {index_name}: expected LSM_VECTOR on "
                f"{NODE_LABEL}.{property_name}; actual={row}"
            )
            valid = False
            continue

        try:
            probe = _run_sql_query_via_http(
                "SELECT expand(`vector.neighbors`(:indexName, :queryVector, :topK))",
                {
                    "indexName": f"{NODE_LABEL}[{property_name}]",
                    "queryVector": [0.001] * VECTOR_DIMENSIONS,
                    "topK": 1,
                },
            )
            if not isinstance(probe.get("result"), list):
                raise RuntimeError("vector.neighbors result is not a list")
        except Exception as exc:
            print(f"  INVALID {index_name}: 1536D vector probe failed: {exc}")
            valid = False
            continue

        print(
            f"  OK {index_name}: type=LSM_VECTOR property={property_name} "
            f"dimension_probe={VECTOR_DIMENSIONS}"
        )

    unexpected = sorted(set(by_name) - set(expected))
    if unexpected:
        print(f"  INFO additional ArcadeDB indexes ignored: {unexpected}")
    return valid


def cmd_drop_indexes(driver: GraphBackend, args: argparse.Namespace) -> int:
    failed = 0
    for index_name, _ in VECTOR_INDEXES:
        try:
            _run_sql_via_http(f"DROP INDEX {index_name} IF EXISTS")
            print(f"Dropped {index_name}")
        except Exception as exc:
            failed += 1
            print(f"Failed to drop {index_name}: {exc}")
    return 1 if failed else 0


# ============================================================
# clear-db
# ============================================================

def cmd_clear_db(driver: GraphBackend, args: argparse.Namespace) -> int:
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    print("Database cleared.")
    return 0


# ============================================================
# health-check
#
# Uses the same initialized backend as every other CLI command, so health-check
# cannot report a different transport than the command that follows it.
# ============================================================

def cmd_health_check(driver: GraphBackend, args: argparse.Namespace) -> int:
    try:
        driver.verify_connectivity()
        print(f"Jaringan    : OK (transport={driver.transport})")

        with driver.session() as session:
            result = session.run("RETURN 1 AS ping")
            if result.single()["ping"] == 1:
                print("Database    : OK (merespons query dengan baik)")
        return 0
    except Exception as exc:
        print("Kritis      : terjadi kesalahan tidak terduga")
        print(f"  Detail    : {exc}")
        return 1


# ============================================================
# rebuild-edges
#
# BUG FIX: previous script called worker_edge_generator(driver, client) via
# a thread+queue pattern that no longer matches the current signature
# worker_edge_generator(node_id, driver, client) in app/services/ingestion.py
# (direct per-node call). Fixed to loop and call it directly.
# ============================================================

def cmd_rebuild_edges(driver: GraphBackend, args: argparse.Namespace) -> int:
    from app.services.ingestion import create_gateway_llm_client, worker_edge_generator

    client = create_gateway_llm_client()

    with driver.session() as session:
        rows = list(session.run("MATCH (n:Literature) RETURN elementId(n) AS id ORDER BY n.title"))
    node_ids = [r["id"] for r in rows]

    print(f"Found nodes for edge rebuild: {len(node_ids)}")
    if not node_ids:
        return 0

    for node_id in node_ids:
        worker_edge_generator(node_id, driver, client)

    print("Edge rebuild for existing nodes completed.")
    return 0


# ============================================================
# reset-similarity-edges
# ============================================================

def cmd_reset_similarity_edges(driver: GraphBackend, args: argparse.Namespace) -> int:
    cypher = """
    MATCH ()-[r]->()
    WHERE type(r) STARTS WITH 'SIMILAR_'
    WITH count(r) AS before
    MATCH ()-[r2]->()
    WHERE type(r2) STARTS WITH 'SIMILAR_'
    DELETE r2
    RETURN before
    """
    with driver.session() as session:
        rec = session.run(cypher).single()
        before = rec["before"] if rec else 0

    print(f"Deleted SIMILAR_* edges: {before}")
    return 0


# ============================================================
# query-similarity
# ============================================================

def _get_all_nodes(session) -> list[dict]:
    cypher = """
    MATCH (n:Literature)
    RETURN elementId(n) AS id, n.title AS title
    ORDER BY n.title
    """
    records = list(session.run(cypher))
    return [{"id": r["id"], "title": r["title"]} for r in records]


def _get_similarity_edges(
    session,
    component: str | None = None,
    min_score: float = 0.0,
    node_id_prefix: str | None = None,
) -> list[dict]:
    where_clauses = ["r.score >= $min_score"]

    if component:
        rel_type = f"SIMILAR_{component.upper()}"
        where_clauses.append(f"type(r) = '{rel_type}'")

    if node_id_prefix:
        where_clauses.append(
            "("
            "elementId(a) STARTS WITH $node_prefix OR elementId(b) STARTS WITH $node_prefix OR "
            "coalesce(a.hash, '') STARTS WITH $node_prefix OR coalesce(b.hash, '') STARTS WITH $node_prefix OR "
            "coalesce(a.article_id, '') STARTS WITH $node_prefix OR coalesce(b.article_id, '') STARTS WITH $node_prefix"
            ")"
        )
    else:
        where_clauses.append("elementId(a) < elementId(b)")

    where_str = " AND ".join(where_clauses)

    cypher = f"""
    MATCH (a:Literature)-[r]-(b:Literature)
    WHERE type(r) STARTS WITH 'SIMILAR_' AND {where_str}
    RETURN elementId(a) AS source_id,
           a.title AS source_title,
           type(r) AS rel_type,
           r.score AS score,
           coalesce(r.reasoning, r.summary, '') AS reasoning,
           CASE
             WHEN r.reasoning IS NOT NULL AND trim(r.reasoning) <> '' THEN 'reasoning'
             WHEN r.summary IS NOT NULL AND trim(r.summary) <> '' THEN 'summary_legacy'
             ELSE 'none'
           END AS reasoning_source,
           coalesce(r.matched_pillars, []) AS matched_pillars,
           coalesce(r.gate, 'legacy') AS gate,
           elementId(b) AS target_id,
           b.title AS target_title
    ORDER BY rel_type, r.score DESC
    """

    params = {"min_score": min_score, "node_prefix": node_id_prefix or ""}

    records = list(session.run(cypher, params))
    return [{
        "source_id": r["source_id"],
        "source_title": r["source_title"],
        "rel_type": r["rel_type"],
        "score": r["score"],
        "reasoning": r["reasoning"] or "",
        "reasoning_source": r["reasoning_source"],
        "matched_pillars": r["matched_pillars"] or [],
        "gate": r["gate"],
        "target_id": r["target_id"],
        "target_title": r["target_title"],
    } for r in records]


def _get_graph_stats(session) -> dict:
    stats = {}
    result = session.run("MATCH (n:Literature) RETURN count(n) AS total")
    stats["total_nodes"] = result.single()["total"]

    result = session.run("""
        MATCH ()-[r]->()
        WHERE type(r) STARTS WITH 'SIMILAR_'
        RETURN type(r) AS rel, count(r) AS cnt, avg(r.score) AS avg_score
        ORDER BY rel
    """)
    stats["edges"] = [{
        "type": r["rel"],
        "count": r["cnt"],
        "avg_score": round(r["avg_score"], 4) if r["avg_score"] else 0,
    } for r in result]

    stats["total_edges"] = sum(e["count"] for e in stats["edges"])
    return stats


def _print_header(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def _print_section(title: str) -> None:
    print(f"\n{'-' * 70}")
    print(f"  {title}")
    print(f"{'-' * 70}")


def _display_nodes(nodes: list[dict]) -> None:
    _print_section(f"Node :Literature ({len(nodes)} total)")
    for i, node in enumerate(nodes, 1):
        print(f"  {i:>3}. [{node['id'][:12]}...] {node['title'][:55]}")


def _display_stats(stats: dict) -> None:
    _print_section("Statistik Knowledge Graph")
    print(f"  Total node       : {stats['total_nodes']}")
    print(f"  Total edge       : {stats['total_edges']}")
    print()
    if stats["edges"]:
        print(f"  {'Tipe Relasi':<28} {'Jumlah':>8} {'Avg Score':>10}")
        print(f"  {'-' * 48}")
        for e in stats["edges"]:
            print(f"  {e['type']:<28} {e['count']:>8} {e['avg_score']:>10.4f}")


def _display_edges(edges: list[dict], show_reasoning: bool = True) -> None:
    if not edges:
        print("\n  Tidak ada edge yang sesuai filter.\n")
        return

    grouped: dict[str, list[dict]] = {}
    for e in edges:
        grouped.setdefault(e["rel_type"], []).append(e)

    for rel_type, group in grouped.items():
        _print_section(f"{rel_type} ({len(group)} edge)")
        for i, e in enumerate(group, 1):
            src_short = e["source_id"][:12]
            tgt_short = e["target_id"][:12]
            score_bar = "#" * int(e["score"] * 20) + "." * (20 - int(e["score"] * 20))

            print(f"\n  [{i}] {src_short}... -> {tgt_short}...")
            print(f"      Source: \"{e['source_title'][:50]}...\"")
            print(f"      Target: \"{e['target_title'][:50]}...\"")
            print(f"      Score: {e['score']:.4f}  [{score_bar}]")
            print(
                f"      Evidence: source={e['reasoning_source']} | gate={e['gate']} | "
                f"matched={','.join(e['matched_pillars']) if e['matched_pillars'] else '-'}"
            )

            if show_reasoning and e["reasoning"]:
                reasoning = e["reasoning"]
                if len(reasoning) > 80:
                    print(f"      Reasoning: \"{reasoning[:77]}...\"")
                else:
                    print(f"      Reasoning: \"{reasoning}\"")


def cmd_query_similarity(driver: GraphBackend, args: argparse.Namespace) -> int:
    with driver.session() as session:
        _print_header("Knowledge Graph Explorer")

        nodes = _get_all_nodes(session)
        _display_nodes(nodes)

        stats = _get_graph_stats(session)
        _display_stats(stats)

        if args.stats_only:
            print(f"\n{'=' * 70}\n")
            return 0

        active_filters = []
        if args.component:
            active_filters.append(f"komponen={args.component}")
        if args.min_score > 0:
            active_filters.append(f"min_score={args.min_score}")
        if args.node:
            active_filters.append(f"node={args.node}")
        if active_filters:
            print(f"\n  Filter aktif: {', '.join(active_filters)}")

        edges = _get_similarity_edges(
            session,
            component=args.component,
            min_score=args.min_score,
            node_id_prefix=args.node,
        )
        _display_edges(edges, show_reasoning=not args.no_reasoning)

        print(f"\n{'=' * 70}")
        print(f"  Selesai. {len(nodes)} node, {len(edges)} edge ditampilkan.")
        print(f"{'=' * 70}\n")
    return 0


# ============================================================
# update-threshold
# ============================================================

def _threshold_load_existing_config() -> dict:
    try:
        with open(THRESHOLD_CONFIG_PATH, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _threshold_get_total_node_count(session) -> int:
    result = session.run("MATCH (n:Literature) RETURN count(n) AS total")
    return result.single()["total"]


def _threshold_get_node_count_since_last_update(session) -> int:
    existing_config = _threshold_load_existing_config()
    last_total = existing_config.get("_metadata", {}).get("total_nodes", 0)
    current_total = _threshold_get_total_node_count(session)
    return max(0, current_total - last_total)


def _threshold_cosine_similarity(vec1: list, vec2: list) -> float:
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    a = np.array(vec1)
    b = np.array(vec2)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _threshold_sample_pairs_global(session, pillar: str, sample_size: int) -> list[tuple]:
    embedding_prop = f"embedding_{pillar}"
    cypher = f"""
    MATCH (n1:Literature), (n2:Literature)
    WHERE elementId(n1) < elementId(n2)
      AND n1.{embedding_prop} IS NOT NULL
      AND n2.{embedding_prop} IS NOT NULL
    WITH n1, n2, rand() AS r
    ORDER BY r
    LIMIT $sample_size
    RETURN n1.{embedding_prop} AS vec1, n2.{embedding_prop} AS vec2
    """
    pairs = []
    result = session.run(cypher, sample_size=sample_size)
    for record in result:
        pairs.append((record["vec1"], record["vec2"]))
    return pairs


def _threshold_calculate(session, pillar: str) -> dict | None:
    pairs = _threshold_sample_pairs_global(session, pillar, THRESHOLD_SAMPLE_SIZE)
    if not pairs:
        print(f"WARNING: no valid pairs found for pillar {pillar}")
        return None

    similarities = [_threshold_cosine_similarity(v1, v2) for v1, v2 in pairs]
    mean = float(np.mean(similarities))
    stddev = float(np.std(similarities))
    z_score = mean + (3 * stddev)
    multiplier = THRESHOLD_SECTION_MULTIPLIERS[pillar]
    final_threshold = round(z_score * multiplier, 4)

    return {
        "pillar": pillar,
        "sample_count": len(pairs),
        "mean": round(mean, 4),
        "stddev": round(stddev, 4),
        "z_score": round(z_score, 4),
        "multiplier": multiplier,
        "final_threshold": final_threshold,
    }


def _threshold_write(threshold_results: dict, total_nodes: int) -> None:
    now = datetime.now(tz=timezone(timedelta(hours=7))).isoformat()
    output = {
        pillar: threshold_results[pillar]["final_threshold"]
        for pillar in PILLARS
        if pillar in threshold_results
    }
    output["_metadata"] = {
        "last_updated": now,
        "calibration_source": "Z-Score (Mean + 3*StdDev) x Section_Multiplier",
        "sample_size": THRESHOLD_SAMPLE_SIZE,
        "total_nodes": total_nodes,
        "multipliers": THRESHOLD_SECTION_MULTIPLIERS,
    }
    os.makedirs(os.path.dirname(THRESHOLD_CONFIG_PATH), exist_ok=True)
    with open(THRESHOLD_CONFIG_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Thresholds written to {THRESHOLD_CONFIG_PATH}")


def cmd_update_threshold(driver: GraphBackend, args: argparse.Namespace) -> int:
    with driver.session() as session:
        existing_config = _threshold_load_existing_config()
        last_updated = existing_config.get("_metadata", {}).get("last_updated", "never")

        new_node_count = _threshold_get_node_count_since_last_update(session)
        total_nodes = _threshold_get_total_node_count(session)

        print(
            f"Pre-flight check: total_nodes={total_nodes}, "
            f"new_nodes_since_last_update={new_node_count}, "
            f"required_minimum={THRESHOLD_NEW_NODES_MINIMUM}, last_updated={last_updated}"
        )

        if new_node_count < THRESHOLD_NEW_NODES_MINIMUM:
            print("Condition not met. Maintaining last state.")
            return 0

        print(f"Condition met. Proceeding with recalibration ({new_node_count} new nodes).")

        results = {}
        for pillar in PILLARS:
            result = _threshold_calculate(session, pillar)
            if result:
                results[pillar] = result

        if len(results) < len(PILLARS):
            print("ERROR: incomplete results, aborting write to prevent partial config.")
            return 1

        _threshold_write(results, total_nodes)
        print("Global threshold update completed successfully.")
    return 0


# ============================================================
# quality-gate-check
# ============================================================

def _quality_gate_find_generic_matches(text: str) -> list[str]:
    hits = []
    for pattern in QUALITY_GATE_GENERIC_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            hits.append(pattern)
    return hits


def _quality_gate_count_specific_keywords(text: str) -> int:
    lowered = text.lower()
    return sum(1 for kw in QUALITY_GATE_SPECIFICITY_KEYWORDS if kw in lowered)


def _quality_gate_has_evidence_connector(text: str) -> bool:
    lowered = text.lower()
    return any(conn in lowered for conn in QUALITY_GATE_EVIDENCE_CONNECTORS)


def _quality_gate_evaluate(reasoning: str) -> tuple[bool, list[str], dict]:
    reasons = []
    text = (reasoning or "").strip()
    lowered = text.lower()

    if not text:
        reasons.append("empty-reasoning")
        return False, reasons, {"word_count": 0, "specificity_hits": 0, "generic_hits": 0, "has_connector": False}

    word_count = len(re.findall(r"\w+", text, flags=re.UNICODE))
    specificity_hits = _quality_gate_count_specific_keywords(text)
    generic_hits = _quality_gate_find_generic_matches(text)
    has_connector = _quality_gate_has_evidence_connector(text)

    if "bukti kemiripan substansial tidak cukup kuat" in lowered:
        reasons.append("insufficient-evidence-fallback")
    if word_count < 8:
        reasons.append("too-short")
    if specificity_hits < 1:
        reasons.append("missing-specific-evidence")
    if generic_hits and not has_connector:
        reasons.append("generic-without-evidence")

    passed = len(reasons) == 0
    features = {
        "word_count": word_count,
        "specificity_hits": specificity_hits,
        "generic_hits": len(generic_hits),
        "has_connector": has_connector,
    }
    return passed, reasons, features


def cmd_quality_gate_check(driver: GraphBackend, args: argparse.Namespace) -> int:
    cypher = """
    MATCH (a:Literature)-[r]->(b:Literature)
    WHERE type(r) STARTS WITH 'SIMILAR_'
    RETURN
      elementId(r) AS edge_id,
      type(r) AS rel_type,
      a.title AS source_title,
      b.title AS target_title,
      coalesce(r.reasoning, r.summary, '') AS reasoning,
      coalesce(r.matched_pillars, []) AS matched_pillars,
      coalesce(r.gate, 'legacy') AS gate,
      r.score AS score
    ORDER BY rel_type, score DESC
    """

    with driver.session() as session:
        records = list(session.run(cypher))

    print("=" * 78)
    print("R2-12 Edge Reasoning Quality Gate Check")
    print("=" * 78)
    print(f"Total edge SIMILAR_* diperiksa : {len(records)}")

    if not records:
        print("\nWARNING: tidak ada edge SIMILAR_* untuk dievaluasi.")
        return 0

    passed_count = 0
    failed_rows = []

    for rec in records:
        passed, reasons, features = _quality_gate_evaluate(rec["reasoning"])
        if passed:
            passed_count += 1
            continue
        failed_rows.append({
            "edge_id": rec["edge_id"],
            "rel_type": rec["rel_type"],
            "score": rec["score"] or 0.0,
            "source_title": rec["source_title"] or "",
            "target_title": rec["target_title"] or "",
            "reasons": reasons,
            "features": features,
            "reasoning": (rec["reasoning"] or "").strip(),
        })

    failed_count = len(failed_rows)
    pass_rate = (passed_count / len(records)) * 100.0 if records else 0.0

    print(f"Edge PASS quality gate          : {passed_count}")
    print(f"Edge FAIL quality gate          : {failed_count}")
    print(f"Pass rate                       : {pass_rate:.2f}%")

    if failed_rows:
        print("\nFAIL: ditemukan edge dengan reasoning yang belum memenuhi quality gate.")
        print(f"Menampilkan maksimal {QUALITY_GATE_MAX_REPORT_ROWS} edge gagal:\n")
        for idx, row in enumerate(failed_rows[:QUALITY_GATE_MAX_REPORT_ROWS], 1):
            reason_text = ",".join(row["reasons"])
            feat = row["features"]
            print(
                f"[{idx}] {row['rel_type']} | score={row['score']:.4f} | fail={reason_text} | "
                f"wc={feat['word_count']} | spec={feat['specificity_hits']} | "
                f"generic={feat['generic_hits']} | connector={feat['has_connector']}"
            )
            print(f"    Source: {row['source_title']}")
            print(f"    Target: {row['target_title']}")
            snippet = row["reasoning"]
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            print(f"    Reasoning: {snippet}\n")
        return 2

    print("\nPASS: semua edge reasoning memenuhi quality gate non-generik dan substantif.")
    return 0


# ============================================================
# regression-check
# ============================================================

def cmd_regression_check(driver: GraphBackend, args: argparse.Namespace) -> int:
    params = {}
    for i, kw in enumerate(REGRESSION_FISHERY_KEYWORDS):
        params[f"kw_a_{i}"] = kw
        params[f"kw_b_{i}"] = kw
    for i, kw in enumerate(REGRESSION_AI_KEYWORDS):
        params[f"kw_ai_a_{i}"] = kw
        params[f"kw_ai_b_{i}"] = kw

    fish_a = "(" + " OR ".join(
        [f"toLower(a.title) CONTAINS toLower($kw_a_{i})" for i in range(len(REGRESSION_FISHERY_KEYWORDS))]
    ) + ")"
    fish_b = "(" + " OR ".join(
        [f"toLower(b.title) CONTAINS toLower($kw_b_{i})" for i in range(len(REGRESSION_FISHERY_KEYWORDS))]
    ) + ")"
    ai_a = "(" + " OR ".join(
        [f"toLower(a.title) CONTAINS toLower($kw_ai_a_{i})" for i in range(len(REGRESSION_AI_KEYWORDS))]
    ) + ")"
    ai_b = "(" + " OR ".join(
        [f"toLower(b.title) CONTAINS toLower($kw_ai_b_{i})" for i in range(len(REGRESSION_AI_KEYWORDS))]
    ) + ")"

    corpus_query = f"""
    MATCH (n:Literature)
    RETURN
      sum(CASE WHEN {fish_a.replace('a.', 'n.')} THEN 1 ELSE 0 END) AS fishery_nodes,
      sum(CASE WHEN {ai_a.replace('a.', 'n.')} THEN 1 ELSE 0 END) AS ai_nodes,
      count(n) AS total_nodes
    """

    cross_domain_edge_query = f"""
    MATCH (a:Literature)-[r]-(b:Literature)
    WHERE type(r) STARTS WITH 'SIMILAR_'
      AND (
        ({fish_a} AND {ai_b})
        OR
        ({ai_a} AND {fish_b})
      )
      AND elementId(a) < elementId(b)
    RETURN
      a.title AS source_title,
      b.title AS target_title,
      type(r) AS rel_type,
      r.score AS score,
      coalesce(r.reasoning, r.summary, '') AS reasoning
    ORDER BY score DESC
    """

    with driver.session() as session:
        corpus_info = session.run(corpus_query, params).single()
        records = list(session.run(cross_domain_edge_query, params))

    total_nodes = corpus_info["total_nodes"] if corpus_info else 0
    fishery_nodes = corpus_info["fishery_nodes"] if corpus_info else 0
    ai_nodes = corpus_info["ai_nodes"] if corpus_info else 0

    print("=" * 72)
    print("R2-11 Regression Corpus Check")
    print("=" * 72)
    print(f"Total node corpus            : {total_nodes}")
    print(f"Node domain perikanan        : {fishery_nodes}")
    print(f"Node domain AI/vector        : {ai_nodes}")
    print(f"Cross-domain edge terdeteksi : {len(records)}")

    if records:
        print("\nFAIL: ditemukan edge lintas domain yang seharusnya tidak relevan.")
        for idx, rec in enumerate(records, 1):
            print(
                f"  [{idx}] {rec['rel_type']} | score={rec['score']:.4f}\n"
                f"       {rec['source_title']}\n"
                f"       {rec['target_title']}"
            )
        return 2

    if fishery_nodes == 0 or ai_nodes == 0:
        print("\nWARNING: salah satu domain corpus belum terdeteksi, hasil check kurang kuat.")
        return 0

    print("\nPASS: tidak ada edge lintas domain perikanan vs AI/vector pada graf saat ini.")
    return 0


# ============================================================
# argparse wiring
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Consolidated maintenance CLI for the ArcadeDB knowledge graph.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("setup-indexes", help="Create the 5 vector indexes.").add_argument(
        "--verify", action="store_true", help="Verify indexes after creation."
    )
    subparsers.add_parser("drop-indexes", help="Drop the 5 vector indexes.")
    subparsers.add_parser("clear-db", help="Delete all nodes and edges.")
    subparsers.add_parser("health-check", help="Check ArcadeDB connectivity.")
    subparsers.add_parser("rebuild-edges", help="Rebuild SIMILAR_* edges for existing nodes.")
    subparsers.add_parser("reset-similarity-edges", help="Delete all SIMILAR_* edges only.")

    query_parser = subparsers.add_parser("query-similarity", help="Explore nodes/edges/statistics.")
    query_parser.add_argument("--component", "-c", choices=PILLARS, help="Filter by pillar.")
    query_parser.add_argument("--min-score", "-s", type=float, default=0.0, help="Minimum cosine score.")
    query_parser.add_argument("--node", "-n", type=str, default=None, help="Node id/hash/article_id prefix filter.")
    query_parser.add_argument("--stats-only", action="store_true", help="Show statistics only.")
    query_parser.add_argument("--no-reasoning", "--no-summary", action="store_true", help="Hide reasoning text.")

    subparsers.add_parser("update-threshold", help="Recalibrate config/thresholds.json (Z-score).")
    subparsers.add_parser("quality-gate-check", help="Check edge reasoning quality gate (R2-12).")
    subparsers.add_parser("regression-check", help="Cross-domain false-positive guard (R2-11).")

    return parser


COMMAND_HANDLERS = {
    "setup-indexes": cmd_setup_indexes,
    "drop-indexes": cmd_drop_indexes,
    "clear-db": cmd_clear_db,
    "health-check": cmd_health_check,
    "rebuild-edges": cmd_rebuild_edges,
    "reset-similarity-edges": cmd_reset_similarity_edges,
    "query-similarity": cmd_query_similarity,
    "update-threshold": cmd_update_threshold,
    "quality-gate-check": cmd_quality_gate_check,
    "regression-check": cmd_regression_check,
}


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    driver = _get_driver()
    try:
        handler = COMMAND_HANDLERS[args.command]
        return handler(driver, args)
    finally:
        _close_driver()


if __name__ == "__main__":
    raise SystemExit(main())
