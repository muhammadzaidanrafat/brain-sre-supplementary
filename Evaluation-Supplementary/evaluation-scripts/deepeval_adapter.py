from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from deepeval.metrics import FaithfulnessMetric, GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams

SCRIPT_PATH = Path(__file__).resolve()
FORK_ROOT = SCRIPT_PATH.parents[1]
BACKEND_SRE_ROOT = SCRIPT_PATH.parents[2]
if str(FORK_ROOT) not in sys.path:
    sys.path.insert(0, str(FORK_ROOT))
if str(BACKEND_SRE_ROOT) not in sys.path:
    sys.path.append(str(BACKEND_SRE_ROOT))

from app.services.ai.ai_gateway import (
    AIGateway,
    create_ai_gateway,
    extract_response_text,
)
from app.services.ai.structured_output import JSONParseConfig, parse_llm_json_object


logger = logging.getLogger(__name__)


DEFAULT_NODE_GATEWAY_TASK = "deepeval_judge"
DEFAULT_EDGE_GATEWAY_TASK = "deepeval_judge"
DEFAULT_THRESHOLD = 0.75  # Legacy alias retained for compatibility.
DEFAULT_NODE_CORRECTNESS_THRESHOLD = 0.70
DEFAULT_NODE_FAITHFULNESS_THRESHOLD = 0.80
DEFAULT_EDGE_CORRECTNESS_THRESHOLD = 0.80
DEFAULT_EDGE_FAITHFULNESS_THRESHOLD = 0.80
RUBRIC_VERSION = "llm_evaluation_rubric_global_pillar_policy_v1"


def derive_judge_confidence_band(
    *,
    correctness_score: float | None,
    faithfulness_score: float | None,
    correctness_threshold: float,
    faithfulness_threshold: float,
) -> str | None:
    if correctness_score is None or faithfulness_score is None:
        return None

    margin = min(
        correctness_score - correctness_threshold,
        faithfulness_score - faithfulness_threshold,
    )
    if margin >= 0.20:
        return "high"
    if margin >= 0.0:
        return "medium"
    if margin >= -0.20:
        return "low"
    return "very_low"


class GatewayDeepEvalJudgeModel(DeepEvalBaseLLM):
    """DeepEval-compatible judge model routed through the centralized AI gateway."""

    def __init__(
        self,
        *,
        task_name: str,
        gateway: AIGateway | None = None,
        model_name: str | None = None,
    ) -> None:
        self._task_name = task_name
        self._gateway = gateway or create_ai_gateway()
        self._requested_model_name = model_name
        self._last_model_name: str | None = None
        self._total_cost = 0.0
        self._last_usage: dict[str, Any] = {}
        super().__init__(model=model_name or f"ai_gateway::{task_name}")

    def load_model(self, *args: Any, **kwargs: Any) -> GatewayDeepEvalJudgeModel:
        return self

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> str | BaseModel:
        response = self._gateway.generate_task_llm_response(
            messages=[{"role": "user", "content": prompt}],
            task_name=self._task_name,
            **self._build_gateway_kwargs(schema=schema, extra_kwargs=kwargs),
        )
        self._last_model_name = str(getattr(response, "model", "") or "").strip() or None
        self._last_usage = self._extract_usage(response)
        self._total_cost += self._estimate_cost(response)
        content = self._extract_response_content(response)
        return self._coerce_content(content, schema=schema)

    def generate_raw_response(self, prompt: str, top_logprobs: int = 5) -> tuple[Any, float]:
        response = self._gateway.generate_task_llm_response(
            messages=[{"role": "user", "content": prompt}],
            task_name=self._task_name,
            timeout=120.0,
        )
        cost = self._estimate_cost(response)
        self._last_usage = self._extract_usage(response)
        self._total_cost += cost
        return response, cost

    async def a_generate_raw_response(self, prompt: str, top_logprobs: int = 5) -> tuple[Any, float]:
        response = await self._gateway.agenerate_llm_response(
            messages=[{"role": "user", "content": prompt}],
            task_name=self._task_name,
            timeout=120.0,
        )
        cost = self._estimate_cost(response)
        self._last_usage = self._extract_usage(response)
        self._total_cost += cost
        return response, cost

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> str | BaseModel:
        response = await self._gateway.agenerate_llm_response(
            messages=[{"role": "user", "content": prompt}],
            task_name=self._task_name,
            **self._build_gateway_kwargs(schema=schema, extra_kwargs=kwargs),
        )
        self._last_model_name = str(getattr(response, "model", "") or "").strip() or None
        self._last_usage = self._extract_usage(response)
        self._total_cost += self._estimate_cost(response)
        content = self._extract_response_content(response)
        return self._coerce_content(content, schema=schema)

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return self._requested_model_name or f"ai_gateway::{self._task_name}"

    def supports_json_mode(self) -> bool:
        return True

    def supports_structured_outputs(self) -> bool:
        return False

    def supports_temperature(self) -> bool:
        return True

    def get_last_model_name(self) -> str | None:
        return self._last_model_name

    @property
    def total_cost(self) -> float:
        return self._total_cost

    @property
    def last_usage(self) -> dict[str, Any]:
        return dict(self._last_usage)

    def _build_gateway_kwargs(
        self,
        *,
        schema: type[BaseModel] | None,
        extra_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        gateway_kwargs = dict(extra_kwargs)
        gateway_kwargs.pop("task_name", None)
        gateway_kwargs.pop("schema", None)
        gateway_kwargs.pop("stream", None)
        if self._requested_model_name is not None:
            gateway_kwargs.setdefault("model", self._requested_model_name)
        if schema is not None:
            gateway_kwargs.setdefault("response_format", {"type": "json_object"})
        gateway_kwargs["stream"] = False
        return gateway_kwargs

    @staticmethod
    def _extract_response_content(response: Any) -> str:
        content = extract_response_text(response).strip()
        if content:
            return content
        choice0 = response.choices[0] if response and getattr(response, "choices", None) else None
        message = getattr(choice0, "message", None) if choice0 is not None else None
        response_dump = getattr(response, "model_dump", None)
        choice_dump = getattr(choice0, "model_dump", None) if choice0 is not None else None
        logger.error(
            "DEEPEVAL EMPTY RESPONSE | response_type=%s | model=%s | choice0_type=%s | message_type=%s | "
            "content=%r | reasoning_content=%r | output_text=%r | parsed=%r | model_extra=%r | "
            "response_dump=%r | choice_dump=%r",
            type(response).__name__,
            getattr(response, "model", None),
            type(choice0).__name__ if choice0 is not None else None,
            type(message).__name__ if message is not None else None,
            getattr(message, "content", None) if message is not None else None,
            getattr(message, "reasoning_content", None) if message is not None else None,
            getattr(message, "output_text", None) if message is not None else None,
            getattr(message, "parsed", None) if message is not None else None,
            getattr(message, "model_extra", None) if message is not None else None,
            response_dump(exclude_none=False) if callable(response_dump) else None,
            choice_dump(exclude_none=False) if callable(choice_dump) else None,
        )
        raise ValueError("Gateway response does not expose chat completion content.")

    @staticmethod
    def _coerce_content(
        content: str,
        *,
        schema: type[BaseModel] | None,
    ) -> str | BaseModel:
        if schema is None:
            return content.strip()
        result = parse_llm_json_object(
            content,
            schema=schema,
            config=JSONParseConfig(expected_type="object", context="deepeval-judge"),
        )
        if not result.success:
            raise ValueError("Judge model JSON parse failed: " + "; ".join(result.errors))
        return result.data

    @staticmethod
    def _estimate_cost(response: Any) -> float:
        usage = getattr(response, "usage", None)
        if usage is None:
            return 0.0
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        if prompt_tokens is None and isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        completion_tokens = getattr(usage, "completion_tokens", None)
        if completion_tokens is None and isinstance(usage, dict):
            completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
        try:
            return float(prompt_tokens or 0) + float(completion_tokens or 0)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _extract_usage(response: Any) -> dict[str, Any]:
        usage = getattr(response, "usage", None)
        if usage is None:
            return {}
        if isinstance(usage, dict):
            return dict(usage)
        usage_dict: dict[str, Any] = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "input_tokens", "output_tokens"):
            value = getattr(usage, key, None)
            if value is not None:
                usage_dict[key] = value
        return usage_dict


def build_node_correctness_input(
    *,
    doc_id: str,
    source_file: str,
    pillar: str,
) -> str:
    return f"""You are a strict semantic judge for one extracted node pillar in a scientific document evaluation pipeline.

Your job is to judge whether the actual output preserves the meaning of the expected output for the active pillar only.

Document ID: {doc_id}
Source file: {source_file}
Active pillar: {pillar}

You must be conservative, evidence-aware, and resistant to hallucination. Do not reward broad topical overlap alone. Do not reward fluent paraphrase if the core meaning is missing. Do not invent missing facts. Do not use outside knowledge.

Evaluation protocol:
1. Consider only the active pillar named in the input.
2. Compare the actual output against the expected output only.
3. Break both outputs into atomic claims.
4. Identify the core claims that define the meaning of the pillar.
5. Compare whether the actual output preserves those core claims.
6. Penalize missing core claims, unsupported additions, contradictions, and meaning shifts.
7. Allow harmless reordering, style changes, or concise paraphrase if the core meaning remains materially equivalent.
8. Treat peripheral details as secondary. They may be missing without destroying correctness, but if they change the framing, scope, or academic meaning, they matter.
9. Score conservatively if the match is only partial, generic, ambiguous, or incomplete.
10. Do not evaluate faithfulness to retrieval snippets here. This task is only about correctness against the expected output.

What counts as core claims:
- the main research situation or context,
- the main problem, cause, or motivation,
- the main platform, method, or intervention,
- the main conclusion or research framing expressed by the expected output.

What counts as a correctness error:
- omitting a core claim,
- adding a claim that changes the meaning,
- inventing a detail not present in the expected output,
- replacing the expected meaning with a broader or different topic,
- contradicting the expected output,
- preserving the topic but losing the substantive scientific meaning.

Scoring guidance:
- 1.0: all core claims are preserved, no contradiction, no unsupported additions, meaning is equivalent.
- 0.8: core meaning is preserved, only minor details differ or a small peripheral detail is missing.
- 0.5: partial semantic match; some core claims are preserved but important content is missing, shifted, or partially distorted.
- 0.2: only broad topic overlap remains; core meaning is weak, generic, or mostly incomplete.
- 0.0: wrong context, contradictory, or essentially unrelated to the expected output.

Reasoning requirements:
- State the main match or mismatch briefly.
- Mention the most important preserved claim or missing claim.
- Do not add new facts that are not visible in the actual output or expected output.

Output style:
- Be direct.
- Be conservative.
- Prefer lowering the score when uncertain.
- Do not reward decorative wording.
- Do not reward verbosity.
""".strip()


def build_node_faithfulness_input(
    *,
    doc_id: str,
    source_file: str,
    pillar: str,
) -> str:
    return f"""You are a strict evidence-grounded judge for one extracted node pillar in a scientific document evaluation pipeline.

Your job is to judge whether the actual output is supported by the provided retrieval snippets for the active pillar only.

Document ID: {doc_id}
Source file: {source_file}
Active pillar: {pillar}

You must be conservative, evidence-bounded, and resistant to hallucination. Do not use the expected output as evidence. Do not use outside knowledge. Do not treat topical similarity as proof of support. Do not assume a claim is supported just because it sounds plausible.

Evaluation protocol:
1. Consider only the active pillar named in the input.
2. Break the actual output into atomic claims.
3. Check each claim against the provided retrieval snippets only.
4. For each claim, classify support as one of the following:
   - directly supported,
   - weakly supported by a near inference,
   - unsupported,
   - contradicted.
5. Aggregate the support quality across all important claims.
6. Penalize unsupported core claims more heavily than missing peripheral details.
7. Penalize invented numbers, named entities, methods, platforms, causes, conclusions, or relationships that are not grounded in the snippets.
8. Allow only very close inference when the snippets make the meaning obvious.
9. If a claim is not clearly grounded, treat it as unsupported.
10. Do not judge correctness against expected output here. This task is only about evidence support from snippets.

What counts as evidence support:
- a claim stated explicitly in the snippets,
- a claim that is a very close paraphrase of snippet text,
- a claim that is a minimal and obvious inference from what the snippets explicitly say.

What counts as faithfulness error:
- introducing a number not present in the snippets,
- adding a method, platform, institution, result, or causal explanation not found in the snippets,
- expanding the snippet meaning into a broader claim that is not clearly licensed,
- mixing in outside knowledge,
- presenting a plausible but ungrounded detail as if it were supported,
- asserting a conclusion that the snippets do not actually support.

Scoring guidance:
- 1.0: all important claims are directly supported or only trivially inferred from the snippets.
- 0.8: most important claims are supported; only a small amount of weak inference is present, and no important unsupported claim appears.
- 0.5: the output is mixed; some important claims are supported, but there are also unsupported or weakly grounded claims.
- 0.2: most of the output is weakly grounded, unsupported, or only superficially related to the snippets.
- 0.0: the output is not grounded in the snippets or contains major unsupported claims.

Reasoning requirements:
- State which important claims are supported and which are not.
- Mention unsupported claims explicitly.
- Do not quote or invent evidence beyond what is in the snippets.
- Do not justify unsupported claims with outside knowledge.

Output style:
- Be strict.
- Be evidence-bounded.
- Prefer lowering the score when any core claim lacks support.
- Do not reward general topical overlap.
- Do not reward fluency or confidence.
""".strip()


def build_node_correctness_metric(
    *,
    threshold: float = DEFAULT_NODE_CORRECTNESS_THRESHOLD,
    model: DeepEvalBaseLLM | None = None,
) -> GEval:
    return GEval(
        name="Node Correctness",
        evaluation_steps=[
            "Evaluate only the active pillar specified in the input. Ignore all other possible document aspects.",
            "Compare the actual output against the expected output only.",
            "Do not use outside knowledge, domain assumptions, or inferred facts.",
            "Break the expected output into atomic claims before scoring.",
            "Break the actual output into atomic claims before scoring.",
            "Identify the core claims that define the pillar meaning.",
            "Check whether the actual output preserves those core claims.",
            "Penalize omission of a core claim if it changes meaning, scope, limitation, objective, method, or research framing.",
            "Penalize added claims, specificity, or conclusions that are not clearly supported by the expected output.",
            "Do not reward broad topical overlap alone.",
            "Do not reward paraphrase if the core claims are missing.",
            "Allow harmless reordering and clean paraphrase if the substantive meaning remains materially equivalent.",
            "Penalize contradictions, distortions, or meaning shifts relative to the expected output.",
            "Score conservatively when the match is ambiguous, incomplete, underspecified, overly generic, or only partially correct.",
            "Base the final score only on semantic correctness and completeness relative to the expected output, not on writing style or fluency.",
            "In the reason, briefly state the most important match or mismatch without introducing any facts not present in the actual output or expected output.",
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=threshold,
        model=model,
        async_mode=False,
    )


def build_node_faithfulness_metric(
    *,
    threshold: float = DEFAULT_NODE_FAITHFULNESS_THRESHOLD,
    model: DeepEvalBaseLLM | None = None,
) -> FaithfulnessMetric:
    return FaithfulnessMetric(
        threshold=threshold,
        include_reason=True,
        model=model,
        async_mode=False,
    )


def build_node_judge_reason(
    *,
    correctness_reason: str | None,
    faithfulness_reason: str | None,
) -> str:
    correctness_reason = (correctness_reason or "").strip()
    faithfulness_reason = (faithfulness_reason or "").strip()
    if correctness_reason and faithfulness_reason:
        return f"Correctness: {correctness_reason} Faithfulness: {faithfulness_reason}"
    if correctness_reason:
        return f"Correctness: {correctness_reason}"
    if faithfulness_reason:
        return f"Faithfulness: {faithfulness_reason}"
    return ""


def resolve_presence_case(
    *,
    actual_text: str | None,
    expected_text: str | None,
) -> dict[str, Any] | None:
    actual = str(actual_text or "").strip()
    expected = str(expected_text or "").strip()

    if not actual and not expected:
        return {
            "status": "success",
            "judge_correctness_score": 1.0,
            "judge_faithfulness_score": 1.0,
            "judge_label": "pass",
            "judge_reason": "Both sides are empty.",
            "error": None,
        }

    if not actual and expected:
        return {
            "status": "success",
            "judge_correctness_score": 0.0,
            "judge_faithfulness_score": 0.0,
            "judge_label": "fail",
            "judge_reason": "Actual output is empty while expected output is present.",
            "error": None,
        }

    if actual and not expected:
        return {
            "status": "success",
            "judge_correctness_score": 0.0,
            "judge_faithfulness_score": 0.0,
            "judge_label": "fail",
            "judge_reason": "Actual output is present while expected output is empty.",
            "error": None,
        }

    return None


def evaluate_node_row(
    *,
    system: str,
    doc_id: str,
    source_file: str,
    pillar: str,
    runner_output: str,
    reference_output: str,
    reference_snippets: list[str],
    correctness_threshold: float = DEFAULT_NODE_CORRECTNESS_THRESHOLD,
    faithfulness_threshold: float = DEFAULT_NODE_FAITHFULNESS_THRESHOLD,
    gateway: AIGateway | None = None,
) -> dict[str, Any]:
    try:
        presence_result = resolve_presence_case(
            actual_text=runner_output,
            expected_text=reference_output,
        )
        if presence_result is not None:
            confidence_band = derive_judge_confidence_band(
                correctness_score=presence_result["judge_correctness_score"],
                faithfulness_score=presence_result["judge_faithfulness_score"],
                correctness_threshold=correctness_threshold,
                faithfulness_threshold=faithfulness_threshold,
            )
            return {
                "status": presence_result["status"],
                "system": system,
                "doc_id": doc_id,
                "source_file": source_file,
                "pillar": pillar,
                "runner_output": runner_output,
                "reference_output": reference_output,
                "reference_snippets": reference_snippets,
                "judge_model_llm": None,
                "judge_correctness_score": presence_result["judge_correctness_score"],
                "judge_faithfulness_score": presence_result["judge_faithfulness_score"],
                "judge_label": presence_result["judge_label"],
                "judge_reason": presence_result["judge_reason"],
                "judge_confidence_band": confidence_band,
                "rubric_version": RUBRIC_VERSION,
                "error": presence_result["error"],
            }
        active_gateway = gateway or create_ai_gateway()
        correctness_model = GatewayDeepEvalJudgeModel(
            task_name=DEFAULT_NODE_GATEWAY_TASK,
            gateway=active_gateway,
        )
        faithfulness_model = GatewayDeepEvalJudgeModel(
            task_name=DEFAULT_NODE_GATEWAY_TASK,
            gateway=active_gateway,
        )
        correctness_metric = build_node_correctness_metric(
            threshold=correctness_threshold,
            model=correctness_model,
        )
        faithfulness_metric = build_node_faithfulness_metric(
            threshold=faithfulness_threshold,
            model=faithfulness_model,
        )

        correctness_case = LLMTestCase(
            input=build_node_correctness_input(
                doc_id=doc_id,
                source_file=source_file,
                pillar=pillar,
            ),
            actual_output=runner_output,
            expected_output=reference_output,
        )
        faithfulness_case = LLMTestCase(
            input=build_node_faithfulness_input(
                doc_id=doc_id,
                source_file=source_file,
                pillar=pillar,
            ),
            actual_output=runner_output,
            retrieval_context=reference_snippets,
        )

        correctness_metric.measure(correctness_case)
        faithfulness_metric.measure(faithfulness_case)

        correctness_score = float(correctness_metric.score)
        faithfulness_score = float(faithfulness_metric.score)
        correctness_reason = str(correctness_metric.reason or "").strip()
        faithfulness_reason = str(faithfulness_metric.reason or "").strip()
        judge_label = (
            "pass"
            if correctness_score >= correctness_threshold
            and faithfulness_score >= faithfulness_threshold
            else "fail"
        )
        confidence_band = derive_judge_confidence_band(
            correctness_score=correctness_score,
            faithfulness_score=faithfulness_score,
            correctness_threshold=correctness_threshold,
            faithfulness_threshold=faithfulness_threshold,
        )

        return {
            "status": "success",
            "system": system,
            "doc_id": doc_id,
            "source_file": source_file,
            "pillar": pillar,
            "runner_output": runner_output,
            "reference_output": reference_output,
            "reference_snippets": reference_snippets,
            "judge_model_llm": correctness_model.get_last_model_name() or faithfulness_model.get_last_model_name(),
            "judge_correctness_score": correctness_score,
            "judge_faithfulness_score": faithfulness_score,
            "judge_label": judge_label,
            "judge_confidence_band": confidence_band,
            "rubric_version": RUBRIC_VERSION,
            "judge_reason": build_node_judge_reason(
                correctness_reason=correctness_reason,
                faithfulness_reason=faithfulness_reason,
            ),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "system": system,
            "doc_id": doc_id,
            "source_file": source_file,
            "pillar": pillar,
            "runner_output": runner_output,
            "reference_output": reference_output,
            "reference_snippets": reference_snippets,
            "judge_model_llm": None,
            "judge_correctness_score": None,
            "judge_faithfulness_score": None,
            "judge_label": "fail",
            "judge_confidence_band": None,
            "rubric_version": RUBRIC_VERSION,
            "judge_reason": "",
            "error": str(exc),
        }


def build_edge_correctness_input(
    *,
    edge_ref_id: str,
    pair_doc: str,
    source_doc_id: str,
    target_doc_id: str,
    pillar: str,
) -> str:
    return f"""You are a strict semantic judge for one pairwise edge decision in a scientific document evaluation pipeline.

Your job is to judge whether the actual output preserves the meaning of the expected edge output for the active pillar only. The expected edge output is the gold target. The provided evidence snippets are interpretive support, not a replacement for the gold target. You must not generate a new edge label from scratch. You must not judge merely by topical similarity. You must judge semantic equivalence of the relation that the expected output encodes.

Edge Reference ID: {edge_ref_id}
Pair Document: {pair_doc}
Source Document ID: {source_doc_id}
Target Document ID: {target_doc_id}
Active pillar: {pillar}

You must be conservative, evidence-aware, and resistant to hallucination. Do not reward broad topical overlap alone. Do not reward fluent but generic reasoning. Do not invent missing relations. Do not use outside knowledge. Do not treat a shared field, keyword, or domain as proof that the edge relation is correct.

Evaluation protocol:
1. Consider only the active pillar named in the input.
2. Treat the expected edge output as the gold reference target for that pillar.
3. Read the actual output against that gold target first.
4. Use the evidence snippets only as interpretive support to understand whether the actual reasoning is grounded and whether the relation expressed by the actual output is semantically equivalent to the gold relation.
5. Break both the expected reasoning and the actual reasoning into atomic claims.
6. First determine whether the binary edge decision matches the gold reference decision.
7. If the binary decision does not match, score low unless the mismatch is extremely minor in meaning, which is rare for binary edge decisions.
8. If the binary decision matches, determine whether the actual reasoning preserves the same relation, direction, scope, and pillar-specific meaning as the gold reasoning.
9. Penalize reasoning that is generic, overbroad, underspecified, or only loosely related to the gold relation.
10. Penalize added relation claims, invented causal claims, invented comparative claims, or invented specificity that are not clearly supported by the gold target and the evidence snippets.
11. Penalize outputs that only mention the same topic area, the same keywords, or the same research field if they do not preserve the specific semantic relation encoded by the gold reference.
12. Allow harmless reordering, style changes, or concise paraphrase only if the binary decision and the substantive relation remain materially equivalent.
13. If the expected output indicates no edge, penalize actual outputs that assert a positive relation without clear semantic equivalence to the gold target.
14. If the expected output indicates a positive edge, penalize actual outputs that deny the relation, weaken it into a generic overlap, or replace it with a different relation.
15. If the evidence snippets are necessary to disambiguate the meaning of the gold relation, use them to resolve ambiguity, but never to replace the gold relation with a newly invented one.
16. Score conservatively. If the relation match is ambiguous, weak, partially aligned, overgeneralized, or materially incomplete, reduce the score.
17. Base the final score only on semantic correctness and relation alignment relative to the expected output, not on writing style or fluency.
18. In the reason, briefly state the most important relation match or mismatch without introducing any facts not present in the actual output, the expected output, or the evidence snippets.

What counts as a gold edge relation:
- the specific pillar relation explicitly encoded in the expected edge output,
- the direction of the relation if the relation is directional,
- the intended semantic overlap if the edge is one of the shared-pillar positive relations,
- the intended semantic non-overlap if the edge is a negative decision.

What counts as a correctness error:
- wrong binary edge decision,
- replacing the gold relation with a broader topical similarity claim,
- inventing a relation that is not in the expected output,
- denying a relation that the gold target states,
- asserting a positive relation without the semantic content required by the gold target,
- asserting a negative relation when the gold target clearly supports an edge,
- collapsing the edge into generic same-domain commentary,
- introducing unsupported causal, comparative, or directional claims that alter the relation.

Scoring guidance:
- 1.0: the binary decision matches, the relation is semantically equivalent to the gold target, and the reasoning is fully aligned with the expected output.
- 0.8: the binary decision matches and the reasoning is mostly aligned, with only a minor loss of nuance, a small omission, or a harmless paraphrase difference.
- 0.5: the binary decision may match, but the relation is only partially preserved, partly generic, or somewhat weakened from the gold target.
- 0.2: the output only preserves broad topical overlap or weak relation signal, and the specific gold relation is not convincingly preserved.
- 0.0: the binary decision is wrong, contradictory, or the relation is essentially unrelated to the gold target.

Reasoning requirements:
- State the main relation match or mismatch briefly.
- Mention the most important preserved relation or missing relation.
- Mention whether the binary decision matches the gold target.
- Do not add new facts that are not visible in the actual output, expected output, or evidence snippets.

Output style:
- Be direct.
- Be conservative.
- Prefer lowering the score when uncertain.
- Do not reward decorative wording.
- Do not reward generic topical overlap.
- Do not generate a new label from scratch.
""".strip()


def build_edge_faithfulness_input(
    *,
    edge_ref_id: str,
    pair_doc: str,
    pillar: str,
) -> str:
    return f"""You are a strict evidence-grounded judge for one pairwise edge decision in a scientific document evaluation pipeline.

Your job is to judge whether the actual output is supported by the provided source and target snippets for the active pillar only.

Edge Reference ID: {edge_ref_id}
Pair Document: {pair_doc}
Active pillar: {pillar}

You must be conservative, evidence-bounded, and resistant to hallucination. Do not use the expected edge output as evidence. Do not use outside knowledge. Do not treat topical similarity as proof of support. Do not assume a claim is supported just because it sounds plausible. Do not infer a relation that is not traceable to the snippets.

Evaluation protocol:
1. Consider only the active pillar named in the input.
2. Break the actual edge reasoning into atomic claims.
3. Check each claim against the combined source and target snippets only.
4. For each claim, classify support as one of the following:
   - directly supported,
   - weakly supported by a near inference,
   - unsupported,
   - contradicted.
5. Treat the source and target snippets together as the only evidence pool.
6. Reward only claims that can be directly traced to the snippets or to an extremely close inference.
7. Penalize unsupported relation descriptions, unsupported contrast claims, unsupported causal claims, unsupported direction claims, and unsupported specificity.
8. If the reasoning merely repeats the same topic area or keywords without evidence support, treat it as weak or unsupported.
9. If the reasoning introduces a relation that cannot be grounded in the snippets, penalize it heavily.
10. If a claim is not clearly grounded, treat it as unsupported.
11. Do not judge correctness against expected output here. This task is only about evidence support from the snippets.

What counts as evidence support:
- a claim stated explicitly in the source or target snippets,
- a claim that is a very close paraphrase of snippet text,
- a claim that is a minimal and obvious inference from what the snippets explicitly say.

What counts as faithfulness error:
- introducing a relation that the snippets do not support,
- adding a method, platform, institution, result, or causal explanation not found in the snippets,
- expanding the snippet meaning into a broader relation that is not clearly licensed,
- mixing in outside knowledge,
- presenting a plausible but ungrounded relation as if it were supported,
- asserting a conclusion about the edge that the snippets do not actually support,
- collapsing the pairwise relation into generic same-domain commentary.

Scoring guidance:
- 1.0: all important reasoning claims are directly supported or only trivially inferred from the source/target snippets.
- 0.8: most important reasoning claims are supported; only a small amount of weak inference is present, and no important unsupported claim appears.
- 0.5: the output is mixed; some important claims are supported, but there are also unsupported or weakly grounded claims.
- 0.2: most of the output is weakly grounded, unsupported, or only superficially related to the snippets.
- 0.0: the output is not grounded in the snippets or contains major unsupported claims.

Reasoning requirements:
- State which important claims are supported and which are not.
- Mention unsupported relation claims explicitly.
- Mention whether the reasoning can actually be traced to the source and target snippets.
- Do not quote or invent evidence beyond what is in the snippets.
- Do not justify unsupported claims with outside knowledge.

Output style:
- Be strict.
- Be evidence-bounded.
- Prefer lowering the score when any core claim lacks support.
- Do not reward general topical overlap.
- Do not reward fluency or confidence.
""".strip()


def build_edge_correctness_metric(
    *,
    threshold: float = DEFAULT_EDGE_CORRECTNESS_THRESHOLD,
    model: DeepEvalBaseLLM | None = None,
) -> GEval:
    return GEval(
        name="Edge Correctness",
        evaluation_steps=[
            "Evaluate only the active pillar specified in the input.",
            "Treat the expected edge output as the gold reference target, not as a stylistic suggestion.",
            "Compare the actual output against the expected output only.",
            "Use evidence snippets only as interpretive support for ambiguous wording, not as a replacement for the gold target.",
            "Do not use outside knowledge, domain assumptions, or inferred relations beyond what is needed to judge semantic equivalence.",
            "First check whether the binary edge decision in the actual output matches the binary edge decision in the expected output.",
            "If the binary decision does not match, score the result low unless the mismatch is clearly minor in meaning, which is rare for binary edge decisions.",
            "If the binary decision matches, evaluate whether the reasoning is semantically aligned with the reasoning in the expected output.",
            "Judge whether the actual reasoning preserves the same relation, direction, scope, and pillar-specific meaning as the gold target.",
            "Penalize reasoning that is too generic, too broad, too vague, or based only on broad topical similarity instead of the specific pillar relation captured in the expected output.",
            "Penalize added claims, inferred relations, specificity, or interpretations that are not clearly supported by the expected output or the evidence snippets.",
            "Do not reward actual outputs that merely mention the same research area, field, or keywords if they fail to capture the specific pairwise relation for the active pillar.",
            "If the expected output indicates no edge, penalize actual outputs that assert a positive relation without sufficient semantic equivalence to the gold target.",
            "If the expected output indicates a positive edge, penalize actual outputs that deny the relation, collapse it into generic overlap, or fail to reflect the main pillar-specific relation.",
            "Minor wording differences are acceptable only if the binary decision and substantive pillar-level meaning remain materially equivalent.",
            "Score conservatively when the match is ambiguous, weak, partially aligned, overgeneralized, or materially incomplete.",
            "Base the final score only on semantic correctness and alignment relative to the expected output, not on fluency or writing style.",
            "In the reason, briefly state the most important agreement or mismatch without introducing any facts not present in the actual output, expected output, or evidence snippets.",
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=threshold,
        model=model,
        async_mode=False,
    )


def build_edge_faithfulness_metric(
    *,
    threshold: float = DEFAULT_EDGE_FAITHFULNESS_THRESHOLD,
    model: DeepEvalBaseLLM | None = None,
) -> FaithfulnessMetric:
    return FaithfulnessMetric(
        threshold=threshold,
        include_reason=True,
        model=model,
        async_mode=False,
    )


def build_edge_judge_reason(
    *,
    correctness_reason: str | None,
    faithfulness_reason: str | None,
) -> str:
    correctness_reason = (correctness_reason or "").strip()
    faithfulness_reason = (faithfulness_reason or "").strip()
    if correctness_reason and faithfulness_reason:
        return f"Correctness: {correctness_reason} Faithfulness: {faithfulness_reason}"
    if correctness_reason:
        return f"Correctness: {correctness_reason}"
    if faithfulness_reason:
        return f"Faithfulness: {faithfulness_reason}"
    return ""


def evaluate_edge_row(
    *,
    system: str,
    edge_ref_id: str,
    pair_doc: str,
    source_doc_id: str,
    target_doc_id: str,
    pillar: str,
    runner_has_edge: int,
    runner_reasoning: str,
    reference_has_edge: int,
    reference_reasoning: str,
    source_snippets: list[str],
    target_snippets: list[str],
    correctness_threshold: float = DEFAULT_EDGE_CORRECTNESS_THRESHOLD,
    faithfulness_threshold: float = DEFAULT_EDGE_FAITHFULNESS_THRESHOLD,
    gateway: AIGateway | None = None,
) -> dict[str, Any]:
    confusion_class = derive_confusion_class(
        runner_has_edge=runner_has_edge,
        reference_has_edge=reference_has_edge,
    )
    try:
        presence_result = resolve_presence_case(
            actual_text=runner_reasoning,
            expected_text=reference_reasoning,
        )
        if presence_result is not None:
            confidence_band = derive_judge_confidence_band(
                correctness_score=presence_result["judge_correctness_score"],
                faithfulness_score=presence_result["judge_faithfulness_score"],
                correctness_threshold=correctness_threshold,
                faithfulness_threshold=faithfulness_threshold,
            )
            return {
                "status": presence_result["status"],
                "system": system,
                "edge_ref_id": edge_ref_id,
                "pair_doc": pair_doc,
                "source_doc_id": source_doc_id,
                "target_doc_id": target_doc_id,
                "pillar": pillar,
                "runner_has_edge": int(runner_has_edge),
                "reference_has_edge": int(reference_has_edge),
                "confusion_class": confusion_class,
                "runner_reasoning": runner_reasoning,
                "reference_reasoning": reference_reasoning,
                "source_snippets": source_snippets,
                "target_snippets": target_snippets,
                "judge_model_llm": None,
                "judge_correctness_score": presence_result["judge_correctness_score"],
                "judge_faithfulness_score": presence_result["judge_faithfulness_score"],
                "judge_label": presence_result["judge_label"],
                "judge_confidence_band": confidence_band,
                "rubric_version": RUBRIC_VERSION,
                "judge_reason": presence_result["judge_reason"],
                "error": presence_result["error"],
            }
        active_gateway = gateway or create_ai_gateway()
        correctness_model = GatewayDeepEvalJudgeModel(
            task_name=DEFAULT_EDGE_GATEWAY_TASK,
            gateway=active_gateway,
        )
        faithfulness_model = GatewayDeepEvalJudgeModel(
            task_name=DEFAULT_EDGE_GATEWAY_TASK,
            gateway=active_gateway,
        )
        correctness_metric = build_edge_correctness_metric(
            threshold=correctness_threshold,
            model=correctness_model,
        )
        faithfulness_metric = build_edge_faithfulness_metric(
            threshold=faithfulness_threshold,
            model=faithfulness_model,
        )

        actual_output = json.dumps(
            {
                "runner_has_edge": int(runner_has_edge),
                "runner_reasoning": runner_reasoning,
            },
            ensure_ascii=False,
            indent=2,
        )
        expected_output = json.dumps(
            {
                "reference_has_edge": int(reference_has_edge),
                "reference_reasoning": reference_reasoning,
            },
            ensure_ascii=False,
            indent=2,
        )

        correctness_case = LLMTestCase(
            input=build_edge_correctness_input(
                edge_ref_id=edge_ref_id,
                pair_doc=pair_doc,
                source_doc_id=source_doc_id,
                target_doc_id=target_doc_id,
                pillar=pillar,
            ),
            actual_output=actual_output,
            expected_output=expected_output,
        )
        faithfulness_case = LLMTestCase(
            input=build_edge_faithfulness_input(
                edge_ref_id=edge_ref_id,
                pair_doc=pair_doc,
                pillar=pillar,
            ),
            actual_output=actual_output,
            retrieval_context=[*source_snippets, *target_snippets],
        )

        correctness_metric.measure(correctness_case)
        faithfulness_metric.measure(faithfulness_case)

        correctness_score = float(correctness_metric.score)
        faithfulness_score = float(faithfulness_metric.score)
        correctness_reason = str(correctness_metric.reason or "").strip()
        faithfulness_reason = str(faithfulness_metric.reason or "").strip()
        judge_label = (
            "pass"
            if correctness_score >= correctness_threshold
            and faithfulness_score >= faithfulness_threshold
            else "fail"
        )
        confidence_band = derive_judge_confidence_band(
            correctness_score=correctness_score,
            faithfulness_score=faithfulness_score,
            correctness_threshold=correctness_threshold,
            faithfulness_threshold=faithfulness_threshold,
        )

        return {
            "status": "success",
            "system": system,
            "edge_ref_id": edge_ref_id,
            "pair_doc": pair_doc,
            "source_doc_id": source_doc_id,
            "target_doc_id": target_doc_id,
            "pillar": pillar,
            "runner_has_edge": int(runner_has_edge),
            "reference_has_edge": int(reference_has_edge),
            "confusion_class": confusion_class,
            "runner_reasoning": runner_reasoning,
            "reference_reasoning": reference_reasoning,
            "source_snippets": source_snippets,
            "target_snippets": target_snippets,
            "judge_model_llm": correctness_model.get_last_model_name() or faithfulness_model.get_last_model_name(),
            "judge_correctness_score": correctness_score,
            "judge_faithfulness_score": faithfulness_score,
            "judge_label": judge_label,
            "judge_confidence_band": confidence_band,
            "rubric_version": RUBRIC_VERSION,
            "judge_reason": build_edge_judge_reason(
                correctness_reason=correctness_reason,
                faithfulness_reason=faithfulness_reason,
            ),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "system": system,
            "edge_ref_id": edge_ref_id,
            "pair_doc": pair_doc,
            "source_doc_id": source_doc_id,
            "target_doc_id": target_doc_id,
            "pillar": pillar,
            "runner_has_edge": int(runner_has_edge),
            "reference_has_edge": int(reference_has_edge),
            "confusion_class": confusion_class,
            "runner_reasoning": runner_reasoning,
            "reference_reasoning": reference_reasoning,
            "source_snippets": source_snippets,
            "target_snippets": target_snippets,
            "judge_model_llm": None,
            "judge_correctness_score": None,
            "judge_faithfulness_score": None,
            "judge_label": "fail",
            "judge_confidence_band": None,
            "rubric_version": RUBRIC_VERSION,
            "judge_reason": "",
            "error": str(exc),
        }


def derive_confusion_class(
    *,
    runner_has_edge: int,
    reference_has_edge: int,
) -> str:
    if int(runner_has_edge) == 1 and int(reference_has_edge) == 1:
        return "TP"
    if int(runner_has_edge) == 1 and int(reference_has_edge) == 0:
        return "FP"
    if int(runner_has_edge) == 0 and int(reference_has_edge) == 1:
        return "FN"
    return "TN"


__all__ = [
    "DEFAULT_EDGE_GATEWAY_TASK",
    "DEFAULT_EDGE_CORRECTNESS_THRESHOLD",
    "DEFAULT_EDGE_FAITHFULNESS_THRESHOLD",
    "DEFAULT_NODE_GATEWAY_TASK",
    "DEFAULT_NODE_CORRECTNESS_THRESHOLD",
    "DEFAULT_NODE_FAITHFULNESS_THRESHOLD",
    "DEFAULT_THRESHOLD",
    "GatewayDeepEvalJudgeModel",
    "RUBRIC_VERSION",
    "build_edge_correctness_input",
    "build_edge_correctness_metric",
    "build_edge_faithfulness_input",
    "build_edge_faithfulness_metric",
    "build_edge_judge_reason",
    "build_node_correctness_input",
    "build_node_correctness_metric",
    "build_node_faithfulness_input",
    "build_node_faithfulness_metric",
    "build_node_judge_reason",
    "derive_confusion_class",
    "derive_judge_confidence_band",
    "evaluate_edge_row",
    "evaluate_node_row",
]
