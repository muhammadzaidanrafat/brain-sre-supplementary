"""Render node and edge ablation-evaluation reports from orchestrator JSON results."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch


PILLARS = ("background", "methodology", "gap", "objective", "futurework")
SYSTEMS = ("baseline", "mysre", "old_mysre")
SYSTEM_LABELS = {"baseline": "Baseline", "mysre": "MySRE-v2.0", "old_mysre": "MySRE-v1.0"}
SYSTEM_COLORS = {"baseline": "#6df9d9", "old_mysre": "#4a6cf7", "mysre": "#dd888b"}
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "mysre_red_sequential",
    ["#f9ebec", "#f4d7d8", "#e9afb1", "#dd888b", "#d26064"],
)
NODE_FILES = {system: f"node_{system}_results.json" for system in SYSTEMS}
EDGE_FILES = {system: f"edge_{system}_results.json" for system in SYSTEMS}
EDGE_MATRIX_FILES = {system: f"edge_{system}_matrix.json" for system in SYSTEMS}
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "EVALUATION-OUTPUT" / "RESULTS"
DEFAULT_MATRIX_DIR = Path(__file__).resolve().parents[1] / "EVALUATION-OUTPUT" / "MATRIX"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "EVALUATION-OUTPUT" / "FIGURES"


class ReportInputError(ValueError):
    """Raised when evaluator output cannot be safely used for reporting."""


@dataclass(frozen=True)
class NodeRow:
    system: str
    pillar: str
    correctness: float | None
    faithfulness: float | None
    status: str


@dataclass(frozen=True)
class EdgeRow:
    system: str
    pillar: str
    tp: int
    fp: int
    fn: int
    tn: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("node", "edge", "all"), required=True)
    parser.add_argument("--systems", required=True, help="Comma-separated: baseline,mysre,old_mysre")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--matrix-dir", type=Path, default=DEFAULT_MATRIX_DIR, help="Directory containing edge matrix JSON files")
    parser.add_argument("--edge-source", choices=("matrix", "results"), default="matrix", help="Input format for edge reporting")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    args.systems = parse_systems(args.systems)
    return args


def parse_systems(value: str) -> tuple[str, ...]:
    systems = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    if not systems:
        raise ReportInputError("--systems must contain at least one system")
    if len(systems) > 3:
        raise ReportInputError("at most three systems may be selected")
    unknown = [system for system in systems if system not in SYSTEMS]
    if unknown:
        raise ReportInputError(f"unknown system(s): {', '.join(unknown)}")
    if len(set(systems)) != len(systems):
        raise ReportInputError("duplicate systems are not allowed")
    return systems


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ReportInputError(f"required result file does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReportInputError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReportInputError(f"result payload must be an object: {path}")
    return payload


def load_selected(results_dir: Path, systems: Iterable[str], kind: str) -> dict[str, dict[str, Any]]:
    filenames = {
        "node": NODE_FILES,
        "edge": EDGE_FILES,
        "edge_matrix": EDGE_MATRIX_FILES,
    }.get(kind)
    if filenames is None:
        raise ValueError(f"unknown result kind: {kind}")
    return {system: load_json(results_dir / filenames[system]) for system in systems}


def _canonical_system(value: Any, fallback: str) -> str:
    text = str(value or fallback).strip().lower().replace("-", "_")
    aliases = {"base": "baseline", "oldmysre": "old_mysre", "old_my_sre": "old_mysre", "my_sre": "mysre"}
    return aliases.get(text, text)


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _score(record: dict[str, Any], name: str) -> float | None:
    candidates = [
        record.get(f"judge_{name}_score"),
        record.get(f"{name}_score"),
        record.get(name),
    ]
    for candidate in candidates:
        if isinstance(candidate, dict):
            candidate = candidate.get("score", candidate.get("value"))
        value = _number(candidate)
        if value is not None:
            return value
    return None


def normalize_node_payload(system: str, payload: dict[str, Any]) -> list[NodeRow]:
    payload_system = _canonical_system(payload.get("system") or payload.get("metadata", {}).get("system"), system)
    if payload_system != system:
        raise ReportInputError(f"node payload system mismatch: expected {system}, got {payload_system}")
    records = payload.get("records")
    if records is None:
        records = payload.get("items")
    if not isinstance(records, list):
        raise ReportInputError(f"node payload for {system} has no supported records/items list")
    rows: list[NodeRow] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ReportInputError(f"node record {system}[{index}] is not an object")
        pillar = str(record.get("pillar") or "").strip().lower()
        if pillar not in PILLARS:
            raise ReportInputError(f"node record {system}[{index}] has invalid pillar: {pillar!r}")
        correctness = _score(record, "correctness")
        faithfulness = _score(record, "faithfulness")
        for name, value in (("correctness", correctness), ("faithfulness", faithfulness)):
            if value is not None and not 0 <= value <= 1:
                raise ReportInputError(f"node {name} outside [0,1] at {system}[{index}]")
        status = str(record.get("status") or record.get("judge_label") or "unknown").strip().lower()
        rows.append(NodeRow(system, pillar, correctness, faithfulness, status))
    if not rows:
        raise ReportInputError(f"node payload for {system} contains no records")
    return rows


def _count(record: dict[str, Any], key: str, system: str, index: int) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ReportInputError(f"edge count {key} missing at {system}[{index}]")
    try:
        numeric = int(value)
    except (TypeError, ValueError) as exc:
        raise ReportInputError(f"edge count {key} is not numeric at {system}[{index}]") from exc
    if str(value).strip() != str(numeric) and not isinstance(value, int):
        raise ReportInputError(f"edge count {key} must be integral at {system}[{index}]")
    if numeric < 0:
        raise ReportInputError(f"edge count {key} must be non-negative at {system}[{index}]")
    return numeric


def normalize_edge_payload(system: str, payload: dict[str, Any]) -> list[EdgeRow]:
    payload_system = _canonical_system(payload.get("system") or payload.get("metadata", {}).get("system"), system)
    if payload_system != system:
        raise ReportInputError(f"edge payload system mismatch: expected {system}, got {payload_system}")
    records = payload.get("count_matrix")
    if records is None:
        records = payload.get("items")
    if not isinstance(records, list):
        raise ReportInputError(f"edge payload for {system} has no count_matrix/items list")
    rows: list[EdgeRow] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ReportInputError(f"edge record {system}[{index}] is not an object")
        pillar = str(record.get("pillar") or "").strip().lower()
        if pillar not in PILLARS:
            raise ReportInputError(f"edge record {system}[{index}] has invalid pillar: {pillar!r}")
        rows.append(EdgeRow(system, pillar, *(_count(record, key, system, index) for key in ("TP", "FP", "FN", "TN"))))
    if not rows:
        raise ReportInputError(f"edge payload for {system} contains no count records")
    return rows


def normalize_edge_matrix_payload(system: str, payload: dict[str, Any]) -> list[EdgeRow]:
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ReportInputError(f"edge matrix for {system} has no metadata object")
    payload_system = _canonical_system(metadata.get("system"), system)
    if payload_system != system:
        raise ReportInputError(f"edge matrix system mismatch: expected {system}, got {payload_system}")

    records = payload.get("rows")
    if not isinstance(records, list):
        raise ReportInputError(f"edge matrix for {system} has no rows list")
    if not records:
        raise ReportInputError(f"edge matrix for {system} contains no rows")

    labels = ("TP", "FP", "FN", "TN")
    counts = {pillar: {label: 0 for label in labels} for pillar in PILLARS}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ReportInputError(f"edge matrix row {system}[{index}] is not an object")
        confusion = record.get("confusion")
        if not isinstance(confusion, dict):
            raise ReportInputError(f"edge matrix row {system}[{index}] has no confusion object")
        for pillar in PILLARS:
            label = confusion.get(pillar)
            if not isinstance(label, str) or label not in counts[pillar]:
                raise ReportInputError(
                    f"edge matrix row {system}[{index}] has invalid {pillar} confusion label: {label!r}"
                )
            counts[pillar][label] += 1

    return [
        EdgeRow(system, pillar, *(counts[pillar][key] for key in labels))
        for pillar in PILLARS
    ]


def _mean(values: Iterable[float | None]) -> float | None:
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def aggregate_nodes(rows: list[NodeRow], systems: tuple[str, ...]) -> dict[str, Any]:
    overall: dict[str, dict[str, Any]] = {}
    pillar: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in PILLARS}
    for system in systems:
        system_rows = [row for row in rows if row.system == system]
        overall[system] = {
            "valid_rows": sum(row.correctness is not None or row.faithfulness is not None for row in system_rows),
            "correctness": _mean(row.correctness for row in system_rows),
            "faithfulness": _mean(row.faithfulness for row in system_rows),
        }
        for name in PILLARS:
            selected = [row for row in system_rows if row.pillar == name]
            pillar[name][system] = {
                "valid_rows": sum(row.correctness is not None or row.faithfulness is not None for row in selected),
                "correctness": _mean(row.correctness for row in selected),
                "faithfulness": _mean(row.faithfulness for row in selected),
            }
    return {"overall": overall, "pillar": pillar}


def _edge_metrics(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else None
    return {"precision": precision, "recall": recall, "f1": f1}


def aggregate_edges(rows: list[EdgeRow], systems: tuple[str, ...]) -> dict[str, Any]:
    pillar: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in PILLARS}
    aggregate: dict[str, dict[str, dict[str, Any]]] = {"micro": {}, "macro": {}}
    for system in systems:
        system_rows = [row for row in rows if row.system == system]
        for name in PILLARS:
            selected = [row for row in system_rows if row.pillar == name]
            counts = {key: sum(getattr(row, key.lower()) for row in selected) for key in ("TP", "FP", "FN", "TN")}
            pillar[name][system] = {**counts, **_edge_metrics(counts["TP"], counts["FP"], counts["FN"]), "valid_rows": len(selected)}
        valid = [pillar[name][system] for name in PILLARS if pillar[name][system]["valid_rows"]]
        micro_counts = {key: sum(item[key] for item in valid) for key in ("TP", "FP", "FN", "TN")}
        micro = {**micro_counts, **_edge_metrics(micro_counts["TP"], micro_counts["FP"], micro_counts["FN"]), "valid_pillars": len(valid)}
        macro = {metric: _mean(item[metric] for item in valid) for metric in ("precision", "recall", "f1")}
        macro["valid_pillars"] = len(valid)
        aggregate["micro"][system] = micro
        aggregate["macro"][system] = macro
    return {"pillar": pillar, "aggregate": aggregate}


def _safe_filename_systems(systems: tuple[str, ...]) -> str:
    return "-".join(re.sub(r"[^a-z0-9_-]+", "", system) for system in systems)


def _format(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"


def _setup_figure(title: str, width: float = 10, height: float = 5.5):
    figure, axis = plt.subplots(figsize=(width, height), constrained_layout=True)
    figure.suptitle(title, fontsize=14, fontweight="bold")
    return figure, axis


def render_node_overall(data: dict[str, Any], systems: tuple[str, ...]):
    figure, axis = _setup_figure("Node Evaluation: Overall Correctness and Faithfulness")
    x = list(range(len(systems)))
    width = 0.36
    for offset, metric, hatch in ((-width / 2, "correctness", ""), (width / 2, "faithfulness", "//")):
        values = [data["overall"][system][metric] if data["overall"][system][metric] is not None else 0 for system in systems]
        bars = axis.bar(
            [position + offset for position in x],
            values,
            width,
            label=metric.title(),
            color=[SYSTEM_COLORS[system] for system in systems],
            hatch=hatch,
            edgecolor="#333333",
            linewidth=0.5,
        )
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    axis.set_xticks(x, [SYSTEM_LABELS[system] for system in systems])
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Score")
    axis.grid(axis="y", alpha=0.25)
    system_handles = [Patch(facecolor=SYSTEM_COLORS[system], edgecolor="#333333", label=SYSTEM_LABELS[system]) for system in systems]
    metric_handles = [Patch(facecolor="white", edgecolor="#333333", hatch=hatch, label=metric.title()) for metric, hatch in (("correctness", ""), ("faithfulness", "//"))]
    system_legend = axis.legend(handles=system_handles, title="System", loc="upper right", frameon=False)
    axis.add_artist(system_legend)
    axis.legend(handles=metric_handles, title="Metric", loc="upper left", frameon=False)
    return figure


def render_heatmap(matrix: list[list[float | None]], rows: list[str], title: str, colorbar_label: str):
    single_system = len(rows) == 1
    if single_system:
        plot_matrix = [[value] for value in matrix[0]]
        y_labels = [pillar.title() for pillar in PILLARS]
        x_labels = rows
        figure_height = max(4.8, 0.72 * len(y_labels) + 1.4)
        figure, axis = plt.subplots(figsize=(5.2, figure_height), constrained_layout=True)
    else:
        plot_matrix = matrix
        y_labels = rows
        x_labels = [pillar.title() for pillar in PILLARS]
        figure, axis = plt.subplots(figsize=(10, max(3.8, 0.9 * len(rows) + 2)), constrained_layout=True)
    masked = [[value if value is not None else math.nan for value in row] for row in plot_matrix]
    image = axis.imshow(masked, vmin=0, vmax=1, cmap=HEATMAP_CMAP, aspect="auto")
    axis.set_xticks(range(len(x_labels)), x_labels, rotation=0 if single_system else 25, ha="center" if single_system else "right")
    axis.set_yticks(range(len(y_labels)), y_labels)
    axis.set_title(title, fontweight="bold")
    for row_index, values in enumerate(plot_matrix):
        for column_index, value in enumerate(values):
            if value is None:
                text_color = "#3b0b0b"
            else:
                red, green, blue, _ = HEATMAP_CMAP(value)
                perceived_lightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                text_color = "white" if perceived_lightness < 0.52 else "#3b0b0b"
            axis.text(column_index, row_index, "N/A" if value is None else f"{value:.3f}", ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")
    axis.set_xlabel("System" if single_system else "Pillar")
    axis.set_ylabel("Pillar" if single_system else "System")
    figure.colorbar(image, ax=axis, label=colorbar_label, shrink=0.88, pad=0.04)
    return figure


def render_combined_heatmaps(data: dict[str, Any], systems: tuple[str, ...], metrics: tuple[str, ...], scenario: str):
    figure, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), max(3.8, 0.9 * len(systems) + 2)), constrained_layout=True, squeeze=False)
    figure.suptitle(f"{scenario.title()} Evaluation: Pillar Heatmaps", fontsize=14, fontweight="bold")
    labels = [SYSTEM_LABELS[system] for system in systems]
    for axis, metric in zip(axes[0], metrics):
        matrix = [[data["pillar"][pillar][system][metric] for pillar in PILLARS] for system in systems]
        masked = [[value if value is not None else math.nan for value in row] for row in matrix]
        image = axis.imshow(masked, vmin=0, vmax=1, cmap=HEATMAP_CMAP, aspect="auto")
        axis.set_xticks(range(len(PILLARS)), [pillar.title() for pillar in PILLARS], rotation=25, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        axis.set_title(metric.title(), fontweight="bold")
        axis.set_xlabel("Pillar")
        axis.set_ylabel("System")
        for row_index, values in enumerate(matrix):
            for column_index, value in enumerate(values):
                if value is None:
                    text_color = "#3b0b0b"
                else:
                    red, green, blue, _ = HEATMAP_CMAP(value)
                    text_color = "white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.52 else "#3b0b0b"
                axis.text(column_index, row_index, "N/A" if value is None else f"{value:.3f}", ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")
        figure.colorbar(image, ax=axis, label=metric.title(), shrink=0.88, pad=0.04)
    return figure

def render_node_heatmap(data: dict[str, Any], systems: tuple[str, ...], metric: str):
    matrix = [[data["pillar"][pillar][system][metric] for pillar in PILLARS] for system in systems]
    return render_heatmap(matrix, [SYSTEM_LABELS[system] for system in systems], f"Node Evaluation: Pillar {metric.title()}", metric.title())


def render_edge_heatmap(data: dict[str, Any], systems: tuple[str, ...], metric: str):
    matrix = [[data["pillar"][pillar][system][metric] for pillar in PILLARS] for system in systems]
    return render_heatmap(matrix, [SYSTEM_LABELS[system] for system in systems], f"Edge Evaluation: Pillar {metric.title()}", metric.title())


def render_edge_micro_macro(data: dict[str, Any], systems: tuple[str, ...]):
    figure, axis = _setup_figure("Edge Evaluation: Micro and Macro Averages", 10, 5.8)
    groups = ["Micro Precision", "Micro Recall", "Micro F1", "Macro Precision", "Macro Recall", "Macro F1"]
    x = list(range(len(groups)))
    width = 0.8 / len(systems)
    for index, system in enumerate(systems):
        values = [data["aggregate"][average][system][metric] or 0 for average in ("micro", "macro") for metric in ("precision", "recall", "f1")]
        bars = axis.bar([position - 0.4 + width / 2 + index * width for position in x], values, width, label=SYSTEM_LABELS[system], color=SYSTEM_COLORS[system])
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    axis.set_xticks(x, groups, rotation=25, ha="right")
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Score")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    return figure


def _table_figure(title: str, columns: list[str], rows: list[list[str]], height: float | None = None):
    figure, axis = plt.subplots(figsize=(12, height or max(2.5, 0.38 * len(rows) + 1.8)))
    axis.axis("off")
    axis.set_title(title, loc="left", fontweight="bold", pad=12)
    table = axis.table(cellText=rows, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#B0B0B0")
    return figure


def _metadata_figure(title: str, lines: list[str]):
    figure, axis = plt.subplots(figsize=(12, 3.2), constrained_layout=True)
    axis.axis("off")
    axis.set_title(title, loc="left", fontweight="bold")
    axis.text(0.02, 0.82, "\n".join(lines), va="top", family="monospace", fontsize=10)
    return figure


def node_tables(data: dict[str, Any], systems: tuple[str, ...]) -> tuple[Any, Any]:
    overall_rows = [[SYSTEM_LABELS[system], str(data["overall"][system]["valid_rows"]), _format(data["overall"][system]["correctness"]), _format(data["overall"][system]["faithfulness"])] for system in systems]
    pillar_rows = [[pillar, SYSTEM_LABELS[system], str(data["pillar"][pillar][system]["valid_rows"]), _format(data["pillar"][pillar][system]["correctness"]), _format(data["pillar"][pillar][system]["faithfulness"])] for pillar in PILLARS for system in systems]
    return (_table_figure("Node Overall Summary", ["System", "Valid Rows", "Correctness", "Faithfulness"], overall_rows), _table_figure("Node Pillar Summary", ["Pillar", "System", "Valid Rows", "Correctness", "Faithfulness"], pillar_rows))


def edge_tables(data: dict[str, Any], systems: tuple[str, ...]) -> tuple[Any, Any]:
    pillar_rows = []
    for pillar in PILLARS:
        for system in systems:
            item = data["pillar"][pillar][system]
            pillar_rows.append([pillar, SYSTEM_LABELS[system], *(str(item[key]) for key in ("TP", "FP", "FN", "TN")), *(_format(item[key]) for key in ("precision", "recall", "f1"))])
    aggregate_rows = []
    for average in ("micro", "macro"):
        for system in systems:
            item = data["aggregate"][average][system]
            counts = [str(item[key]) for key in ("TP", "FP", "FN")] if average == "micro" else ["—", "—", "—"]
            aggregate_rows.append([average.title(), SYSTEM_LABELS[system], *counts, *(_format(item.get(key)) for key in ("precision", "recall", "f1"))])
    return (_table_figure("Edge Pillar Classification", ["Pillar", "System", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1"], pillar_rows, 7), _table_figure("Edge Aggregate Summary", ["Average", "System", "TP", "FP", "FN", "Precision", "Recall", "F1"], aggregate_rows, 4))


def _save_png(figure: Any, path: Path) -> None:
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _write_pdf(path: Path, figures: Iterable[Any]) -> None:
    with PdfPages(path) as pdf:
        for figure in figures:
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)


def render_node_report(data: dict[str, Any], systems: tuple[str, ...], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = _safe_filename_systems(systems)
    overall = render_node_overall(data, systems)
    correctness = render_node_heatmap(data, systems, "correctness")
    faithfulness = render_node_heatmap(data, systems, "faithfulness")
    overall_table, pillar_table = node_tables(data, systems)
    combined = render_combined_heatmaps(data, systems, ("correctness", "faithfulness"), "node")
    paths = [output_dir / f"node_overall_{suffix}.png", output_dir / f"node_correctness_{suffix}.png", output_dir / f"node_faithfulness_{suffix}.png", output_dir / f"node_heatmaps_{suffix}.png"]
    for figure, path in zip((overall, correctness, faithfulness, combined), paths):
        _save_png(figure, path)
    pdf_path = output_dir / f"node_evaluation_report_{suffix}.pdf"
    metadata = _metadata_figure("Node Evaluation Report", [
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Systems: {', '.join(SYSTEM_LABELS[system] for system in systems)}",
        "Aggregation: row-weighted mean over valid node scores; missing values are reported as N/A.",
        "Validation: source payloads were normalized before rendering; input JSON files are read-only.",
    ])
    _write_pdf(pdf_path, (metadata, render_node_overall(data, systems), overall_table, render_node_heatmap(data, systems, "correctness"), pillar_table, render_node_heatmap(data, systems, "faithfulness")))
    return [*paths, pdf_path]


def render_edge_report(data: dict[str, Any], systems: tuple[str, ...], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = _safe_filename_systems(systems)
    figures = {metric: render_edge_heatmap(data, systems, metric) for metric in ("precision", "recall", "f1")}
    aggregate = render_edge_micro_macro(data, systems)
    combined = render_combined_heatmaps(data, systems, ("precision", "recall", "f1"), "edge")
    pillar_table, aggregate_table = edge_tables(data, systems)
    paths = [output_dir / f"edge_{metric}_{suffix}.png" for metric in ("precision", "recall", "f1")] + [output_dir / f"edge_micro_macro_{suffix}.png", output_dir / f"edge_heatmaps_{suffix}.png"]
    for figure, path in zip((*figures.values(), aggregate, combined), paths):
        _save_png(figure, path)
    pdf_path = output_dir / f"edge_evaluation_report_{suffix}.pdf"
    metadata = _metadata_figure("Edge Evaluation Report", [
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Systems: {', '.join(SYSTEM_LABELS[system] for system in systems)}",
        "Aggregation: per-pillar counts; micro uses summed TP/FP/FN and macro averages valid pillar metrics.",
        "Validation: zero denominators are represented as N/A; input JSON files are read-only.",
    ])
    _write_pdf(pdf_path, (metadata, render_edge_heatmap(data, systems, "precision"), render_edge_heatmap(data, systems, "recall"), render_edge_heatmap(data, systems, "f1"), pillar_table, render_edge_micro_macro(data, systems), aggregate_table))
    return [*paths, pdf_path]


def run(args: argparse.Namespace) -> list[Path]:
    results: list[Path] = []
    if args.mode in ("node", "all"):
        payloads = load_selected(args.results_dir, args.systems, "node")
        rows = [row for system, payload in payloads.items() for row in normalize_node_payload(system, payload)]
        results.extend(render_node_report(aggregate_nodes(rows, args.systems), args.systems, args.output_dir / "node"))
    if args.mode in ("edge", "all"):
        if args.edge_source == "matrix":
            payloads = load_selected(args.matrix_dir, args.systems, "edge_matrix")
            normalizer = normalize_edge_matrix_payload
        else:
            payloads = load_selected(args.results_dir, args.systems, "edge")
            normalizer = normalize_edge_payload
        rows = [row for system, payload in payloads.items() for row in normalizer(system, payload)]
        results.extend(render_edge_report(aggregate_edges(rows, args.systems), args.systems, args.output_dir / "edge"))
    return results


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        paths = run(args)
    except ReportInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Generated {len(paths)} report asset(s):")
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
