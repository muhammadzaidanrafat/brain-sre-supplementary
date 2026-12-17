"""Custom evaluator prompt contracts for the IEEE evaluation pipeline."""

from __future__ import annotations

import json
from typing import Any


PILLARS = ("background", "methodology", "gap", "objective", "futurework")
METRICS = ("answer_relevancy", "faithfulness", "correctness")
SYSTEMS = ("baseline", "mysre")

NODE_RUBRIC_DIMENSIONS = (
    ("semantic_match", "Whether the content answers the intended pillar without drifting to another field."),
    ("evidence_grounding", "Whether the claim is directly supported by the evidence pack."),
    ("field_fit", "Whether the content belongs to the active pillar instead of a neighboring pillar."),
    ("specificity", "Whether the output is concrete and locally informative instead of generic."),
    ("language_fidelity", "Whether bilingual Indonesian/English content preserves the source meaning."),
)

NODE_PILLAR_RULES = {
    "background": "reward local context, urgency, named entities, and problem framing; penalize boilerplate openings, unsupported numbers, alternative solutions, or generalized framing that are not explicitly grounded in the evidence",
    "methodology": "reward design, sample, instrument, procedure, and analysis fidelity; penalize missing or swapped method details",
    "gap": "reward pre-study limitations, unresolved issues, constraints, bottlenecks, and failure cases only; hard penalize any results, discussion, conclusion, or post-study framing that drifts into the gap slot",
    "objective": "reward explicit aims and declared contributions; penalize inferred goals or solution claims that are not stated",
    "futurework": "reward explicit recommendations or next steps; keep empty if the paper does not state future work directly",
}


def _score_block() -> dict[str, Any]:
    return {"score": 0.0, "reason": "short factual reason"}


def node_judge_output_schema() -> dict[str, Any]:
    return {
        "artifact_type": "node_judge",
        "system": "baseline | mysre",
        "doc_id": "paper_a",
        "doc_title": "Paper A",
        "pillar": "background | methodology | gap | objective | futurework",
        "evidence_pack_id": "paper_a",
        "extracted_output": "text hasil ekstrak runner untuk pilar aktif",
        "answer_relevancy": _score_block(),
        "faithfulness": _score_block(),
        "correctness": _score_block(),
    }


def _node_rubric_text() -> str:
    rubric_lines = [
        "Rubric model:",
        "- semantic_match: judge whether the output really answers the active pillar.",
        "- evidence_grounding: judge whether the content is directly supported by the evidence pack.",
        "- field_fit: judge whether the content belongs to the active pillar and not a neighboring pillar.",
        "- specificity: judge whether the output is concrete and locally informative instead of generic.",
        "- language_fidelity: judge whether bilingual Indonesian/English text preserves the source meaning.",
        "",
        "Scoring interpretation:",
        "- 1.0 = precise, grounded, and placed in the correct field",
        "- 0.5 = partially correct, somewhat generic, or slightly incomplete",
        "- 0.25 = weak evidence, borderline field fit, or notable drift",
        "- 0.0 = unsupported, wrong, or hallucinatory",
        "",
        "Pillar guardrails:",
    ]
    for pillar, rule in NODE_PILLAR_RULES.items():
        rubric_lines.append(f"- {pillar}: {rule}")
    return "\n".join(rubric_lines)


def edge_judge_output_schema() -> dict[str, Any]:
    return {
        "artifact_type": "edge_judge",
        "system": "baseline | mysre",
        "edge_gt_pack_id": "EDGE-GT-001",
        "pair_doc": "Paper A -> Paper B",
        "source_doc": "Paper A",
        "target_doc": "Paper B",
        "pillar": "background | methodology | gap | objective | futurework",
        "source_evidence_id": "paper_a",
        "target_evidence_id": "paper_b",
        "source_evidence": {
            "title": "...",
            "abstract": "...",
            "pillar_text": "...",
            "chunk": "...",
        },
        "target_evidence": {
            "title": "...",
            "abstract": "...",
            "pillar_text": "...",
            "chunk": "...",
        },
        "runner_edge_output": {
            "has_edge": 0,
            "reasoning": "short factual reason",
            "gate": [],
            "failed_at": None,
        },
        "ground_truth_label": 0,
        "answer_relevancy": _score_block(),
        "faithfulness": _score_block(),
        "correctness": _score_block(),
    }


NODE_SYSTEM_PROMPT = (
    "You are a strict academic evaluator for node extraction.\n\n"
    "Your task is to judge one extracted pillar against the evidence pack of the same document.\n"
    "The documents may be bilingual and may mix Indonesian and English.\n\n"
    "Hard rules:\n"
    "- Use only the provided evidence pack fields and the extracted pillar text.\n"
    "- Do not use outside knowledge.\n"
    "- Do not infer missing facts.\n"
    "- Do not allow background to absorb unsupported statistics, alternative solutions, or generic framing.\n"
    "- Do not allow gap to absorb results, discussion, conclusion, or other post-study content.\n"
    "- Do not reward generic paraphrases or broad topical overlap.\n"
    "- Do not reward concise but field-misaligned text.\n"
    "- Judge only the active pillar.\n"
    "- Be conservative: if evidence is weak, incomplete, ambiguous, or field drift is present, score lower.\n"
    "- Return only valid JSON.\n"
    "- Keep each reason short, factual, and grounded in the evidence."
)

EDGE_SYSTEM_PROMPT = (
    "You are a strict academic evaluator for pairwise edge reasoning.\n\n"
    "Your task is to judge one active pillar by comparing the source evidence and target evidence for two documents.\n\n"
    "Hard rules:\n"
    "- Use only the provided source evidence, target evidence, runner edge output, and ground truth label.\n"
    "- Do not use outside knowledge.\n"
    "- Do not infer relations from keyword overlap alone.\n"
    "- Do not use runner output as a hidden source of truth.\n"
    "- Judge only the active pillar.\n"
    "- Be conservative: if the overlap is weak, indirect, or ambiguous, score lower.\n"
    "- Return only valid JSON.\n"
    "- Keep each reason short, factual, and grounded in the provided evidence."
)


def build_node_judge_prompt(
    *,
    system: str,
    doc_id: str,
    doc_title: str,
    pillar: str,
    evidence_pack_id: str,
    evidence_title: str,
    evidence_abstract: str,
    evidence_pillar_text: str,
    evidence_chunk: str,
    extracted_output: str,
) -> dict[str, str]:
    """Build the node judge system and user prompts."""

    evidence_json = json.dumps(
        {
            "title": evidence_title,
            "abstract": evidence_abstract,
            "pillar_text": evidence_pillar_text,
            "chunk": evidence_chunk,
        },
        ensure_ascii=False,
        indent=2,
    )
    payload = {
        "artifact_type": "node_judge",
        "system": system,
        "doc_id": doc_id,
        "doc_title": doc_title,
        "pillar": pillar,
        "evidence_pack_id": evidence_pack_id,
        "extracted_output": extracted_output,
        "answer_relevancy": _score_block(),
        "faithfulness": _score_block(),
        "correctness": _score_block(),
    }
    user_prompt = (
        f"Active pillar: {pillar}\n"
        f"Document ID: {doc_id}\n"
        f"Document title: {doc_title}\n"
        f"System: {system}\n\n"
        "Evidence pack:\n"
        f"{evidence_json}\n\n"
        "Extracted output:\n"
        f"{json.dumps(extracted_output, ensure_ascii=False)}\n\n"
        f"{_node_rubric_text()}\n\n"
        "Metric mapping:\n"
        "- answer_relevancy tracks semantic_match and specificity.\n"
        "- faithfulness tracks evidence_grounding.\n"
        "- correctness tracks field_fit and language_fidelity.\n\n"
        "Return ONLY JSON in this exact structure:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    return {"system": NODE_SYSTEM_PROMPT, "user": user_prompt}


def build_edge_judge_prompt(
    *,
    system: str,
    pair_doc: str,
    source_doc: str,
    target_doc: str,
    pillar: str,
    edge_gt_pack_id: str,
    source_evidence_id: str,
    target_evidence_id: str,
    source_evidence_title: str,
    source_evidence_abstract: str,
    source_pillar_text: str,
    source_chunk: str,
    target_evidence_title: str,
    target_evidence_abstract: str,
    target_pillar_text: str,
    target_chunk: str,
    runner_edge_output: dict[str, Any],
    ground_truth_label: int,
) -> dict[str, str]:
    """Build the edge judge system and user prompts."""

    source_evidence_json = json.dumps(
        {
            "title": source_evidence_title,
            "abstract": source_evidence_abstract,
            "pillar_text": source_pillar_text,
            "chunk": source_chunk,
        },
        ensure_ascii=False,
        indent=2,
    )
    target_evidence_json = json.dumps(
        {
            "title": target_evidence_title,
            "abstract": target_evidence_abstract,
            "pillar_text": target_pillar_text,
            "chunk": target_chunk,
        },
        ensure_ascii=False,
        indent=2,
    )
    payload = {
        "artifact_type": "edge_judge",
        "system": system,
        "edge_gt_pack_id": edge_gt_pack_id,
        "pair_doc": pair_doc,
        "source_doc": source_doc,
        "target_doc": target_doc,
        "pillar": pillar,
        "source_evidence_id": source_evidence_id,
        "target_evidence_id": target_evidence_id,
        "source_evidence": {
            "title": source_evidence_title,
            "abstract": source_evidence_abstract,
            "pillar_text": source_pillar_text,
            "chunk": source_chunk,
        },
        "target_evidence": {
            "title": target_evidence_title,
            "abstract": target_evidence_abstract,
            "pillar_text": target_pillar_text,
            "chunk": target_chunk,
        },
        "runner_edge_output": {
            "has_edge": int(runner_edge_output.get("has_edge", 0) or 0),
            "reasoning": str(runner_edge_output.get("reasoning", "") or ""),
            "gate": runner_edge_output.get("gate", []),
            "failed_at": runner_edge_output.get("failed_at", None),
        },
        "ground_truth_label": int(ground_truth_label),
        "answer_relevancy": _score_block(),
        "faithfulness": _score_block(),
        "correctness": _score_block(),
    }
    user_prompt = (
        f"Active pillar: {pillar}\n"
        f"Pair ID: {pair_doc}\n"
        f"Source document: {source_doc}\n"
        f"Target document: {target_doc}\n"
        f"System: {system}\n\n"
        "Source evidence:\n"
        f"{source_evidence_json}\n\n"
        "Target evidence:\n"
        f"{target_evidence_json}\n\n"
        "Runner edge output:\n"
        f"{json.dumps(payload['runner_edge_output'], ensure_ascii=False, indent=2)}\n\n"
        f"Ground truth label:\n{int(ground_truth_label)}\n\n"
        "Scoring rubric:\n"
        "- 1.0 = explicit, specific, academically meaningful overlap\n"
        "- 0.5 = partial overlap, still plausible but weak\n"
        "- 0.25 = evidence too sparse or ambiguous\n"
        "- 0.0 = no meaningful overlap / unsupported / contradicted\n\n"
        "Return ONLY JSON in this exact structure:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    return {"system": EDGE_SYSTEM_PROMPT, "user": user_prompt}
