"""
llm_extractor.py - Modul ekstraksi akademik via LLM.

Menangani:
- Pembersihan string JSON respons LLM (Lapis 1 - The Sweeper)
- Sanitasi nilai field Pydantic (Lapis 3 - The Pydantic Armor)
- Struktur model validasi Pydantic (LiteratureMetadata, LiteraturePillars, ExtractionResponse)
- Fungsi ekstraksi utama extract_pillars_with_llm dengan dependency injection
"""

import json
import logging
import re
import threading
from typing import Annotated, Any, List

from pydantic import BaseModel, ConfigDict, Field, BeforeValidator

from app.services.ai.ai_gateway import extract_response_model_name, extract_response_text
from app.services.ai.structured_output import (
    JSONParseConfig,
    StructuredLLMJSONParseError,
    build_correction_feedback,
    parse_llm_json_object,
)

logger = logging.getLogger(__name__)


def build_extraction_failure_audit(error: StructuredLLMJSONParseError) -> dict[str, Any]:
    """Serialize provider/parser failure evidence without exposing it as a node pillar."""
    return {
        "schema": "llm-extraction-failure.v1",
        "error_type": error.error_type,
        "message": str(error),
        "raw_excerpt": error.raw_excerpt,
        "cleaned_excerpt": error.cleaned_excerpt,
        "artifact_status": "failed",
    }


LLM_EXTRACTOR_SYSTEM_PROMPT = """
You are a senior academic evidence extractor for MySRE. Extract source-grounded metadata
and five research pillars from the supplied retrieval context only. Do not use external
knowledge, assumptions, or information from other documents.

Read evidence markers as routing guidance, not semantic proof. Verify the actual passage
before using it. Inspect routed evidence, role-support excerpts, parent context, and other
relevant passages. Use the abstract only as supplementary evidence for explicit setting,
aim, method, limitation, or recommendation.

Select each pillar only when its meaning is explicitly supported:
- background: setting, population, problem, need, or consequence;
- objective: explicit aim, target, action, or contribution;
- gap: explicit limitation, omission, unresolved issue, or unmet need;
- methodology: design, data, procedure, model, or analysis;
- futurework: explicit recommendation, extension, validation, or follow-up action.

Abstract Rules

Use the abstract as supplementary high-signal evidence for the study setting, explicit aim,
method, and explicitly stated limitation. Use it to clarify or disambiguate retrieved
evidence, but do not let it override admissible source passages. Do not infer a gap,
futurework, result, or method detail from general abstract wording. The abstract is not
returned in this module's output.

Metadata Rules

Title and keywords must preserve the original source language and meaning.

- Use the valid primary research title.
- If the primary title is missing, noisy, or not representative, use a valid alternate title.
- If neither is reliable, use the source filename.
- Do not translate, invent, expand, or academically rewrite the title.
- Exclude journal names, volume, issue, year, ISSN, DOI, URLs, and template labels.
- Preserve explicit keywords, including their wording, language, and order.
- If equivalent Keyword and Kata Kunci sections exist, use the section that appears first.
- If keywords are MISSING, NONE, or unavailable, generate exactly five distinct,
  source-grounded keywords.
- Do not reproduce the full title as generated keywords.

Writing Rules

All non-empty pillar narratives under `pillars` MUST be written in formal, natural, and
source-grounded academic English, regardless of the language of the source. Preserve
source-specific technical terms, proper nouns, acronyms, and terminology when relevant.

This requirement applies only to pillar narratives. Title and keywords must preserve the
original source language.

For each supported pillar, write one coherent academic paragraph:

1. open with a source-specific context or condition;
2. develop the central pillar claim using concrete source details;
3. close with its relevant need, aim, procedure, limitation, consequence, or forward action.

Use explicit entities, full noun phrases, source terminology, and formal academic rhetoric.
Preserve the original claim strength. Avoid generic openings, label-like definitions,
keyword lists, filler, unsupported causal links, and repeated sentence patterns.

Each non-empty pillar should normally contain 50–80 words. If the source cannot support a
complete paragraph, use the shortest fully grounded version or leave it empty. If a pillar
lacks explicit support, return an empty string.

Return only this JSON schema:

{
  "metadata": {"title": "", "keywords": []},
  "pillars": {
    "background": "",
    "methodology": "",
    "gap": "",
    "objective": "",
    "futurework": ""
  }
}

Do not return markdown, explanations, markers, IDs, audit fields, reasoning, or runtime data.
""".strip()


LLM_EXTRACTOR_USER_PROMPT_TEMPLATE = """
Extract the metadata and five research pillars from the exact retrieval context below.

Use this context as the only source of truth. Verify marker routing against the actual
source meaning and inspect routed evidence, role-support excerpts, parent context, and
other relevant passages.

Use the abstract only to clarify explicit source-supported setting, aim, method, or
limitation. Do not infer unsupported claims.

Every non-empty value under `pillars` MUST be written in formal, natural, source-grounded
academic English. Preserve the original source language for the title and keywords.
Leave any unsupported pillar empty.

Retrieved Context:
{text}

Return exactly one JSON object:

{{
  "metadata": {{"title": "", "keywords": []}},
  "pillars": {{
    "background": "",
    "methodology": "",
    "gap": "",
    "objective": "",
    "futurework": ""
  }}
}}

Return JSON only. Do not include explanations, markers, IDs, audit fields, reasoning, or
runtime metadata.
""".strip()


def sanitize_llm_field(value) -> str:
    """
    LAPIS 3 (The Pydantic Armor):
    Mengoersi berbagai macam respons halusinasi LLM (None, [], int, frasa palsu)
    menjadi string murni yang aman bagi penyimpanan di ArcadeDB.
    
    Penjelasan lebih lanjut tentang fungsi sanitize_llm_field:
    Fungsi ini dirancang untuk menangani berbagai jenis respons yang mungkin diberikan oleh LLM, 
    yang sering kali tidak konsisten dan dapat mencakup nilai-nilai seperti None, list kosong, angka, atau bahkan frasa yang menunjukkan bahwa informasi tidak tersedia. 
    Dengan menerapkan fungsi ini sebagai BeforeValidator di dalam model Pydantic, kita memastikan bahwa setiap nilai yang masuk ke dalam field tersebut akan diproses melalui 
    lapisan sanitasi yang sama, sehingga data yang disimpan di ArcadeDB akan lebih bersih, konsisten, dan dapat diandalkan untuk analisis selanjutnya
    """
    if value is None:
        return ""

    if isinstance(value, list):
        value = " ".join(str(v) for v in value)
    elif not isinstance(value, str):
        value = str(value)

    value = value.strip()

    reject_phrases = [
        "information not available",
        "informasi tidak tersedia",
        "not specified",
        "tidak disebutkan",
        "tidak ada",
        "none"
    ]

    value_lower = value.lower()
    for phrase in reject_phrases:
        if phrase in value_lower and len(value) < 100:
            return ""

    return value


def _has_futurework_signal(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not normalized:
        return False
    explicit = (
        "future research", "future work", "further study", "further studies", "next study",
        "follow-up research", "follow up research", "penelitian selanjutnya", "penelitian lanjutan",
        "studi lanjutan", "perlu penelitian lebih lanjut", "saran penelitian selanjutnya",
    )
    return any(marker in normalized for marker in explicit)


def _has_gap_signal(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not normalized:
        return False
    explicit = (
        "few studies", "little research", "limited evidence", "not yet studied", "rarely investigated",
        "underexplored", "unresolved issue", "hampir tidak pernah diselidiki", "jarang diselidiki",
        "belum banyak diteliti", "hasil tidak meyakinkan", "belum terjawab", "kesenjangan penelitian",
    )
    return any(marker in normalized for marker in explicit)


def _context_supports_pillar(text: str, pillar: str) -> bool:
    """Read the current heading/support contract, not legacy inline provenance."""
    normalized = str(text or "")
    if re.search(
        rf"\[Supports:[^\]]*\b{re.escape(pillar.upper())}\b[^\]]*\]",
        normalized,
        re.IGNORECASE,
    ):
        return True
    if re.search(
        rf"\|SUPPORTS:[^\]]*\b{re.escape(pillar.upper())}\b[^\]]*\]",
        normalized,
        re.IGNORECASE,
    ):
        return True
    heading = rf"##\s+{re.escape(pillar.upper())}\s+EVIDENCE(?P<body>.*?)(?=\n##\s+|\Z)"
    match = re.search(heading, normalized, re.IGNORECASE | re.DOTALL)
    if not match:
        return False
    body = match.group("body")
    if "_Evidence tidak ditemukan._" in body or re.search(
        r"\[STATUS:(?:NO_EVIDENCE|REJECTED|DROPPED_BY_BUDGET)",
        body,
        re.IGNORECASE,
    ):
        return False
    if re.search(rf"\[Supports:[^\]]*\b{re.escape(pillar.upper())}\b[^\]]*\]", body, re.IGNORECASE):
        return True
    return bool(body.strip())


def coerce_keywords(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in re.split(r"[,;\n]", text) if part.strip()]


def coerce_title(value: Any) -> str:
    return "" if value is None else str(value).strip()


class LiteratureMetadata(BaseModel):
    title: Annotated[str, BeforeValidator(coerce_title)] = Field(description="Judul lengkap artikel ilmiah")
    keywords: Annotated[List[str], BeforeValidator(coerce_keywords)] = Field(description="Daftar 3-5 kata kunci utama penelitian")


class LiteraturePillars(BaseModel):
    background: Annotated[str, BeforeValidator(sanitize_llm_field)] = Field(default="", description="Latar Belakang dari jurnal")
    methodology: Annotated[str, BeforeValidator(sanitize_llm_field)] = Field(default="", description="Metodologi yang digunakan di dalam jurnal")
    gap: Annotated[str, BeforeValidator(sanitize_llm_field)] = Field(default="", description="Gap penelitian atau masalah yang belum terselesaikan")
    objective: Annotated[str, BeforeValidator(sanitize_llm_field)] = Field(default="", description="Tujuan dari penelitian") #maksud dari before validator di sini adalah untuk memastikan bahwa setiap field yang diproses melalui model Pydantic ini akan melewati fungsi sanitasi yang sama, menjaga konsistensi data sebelum disimpan ke ArcadeDB
    futurework: Annotated[str, BeforeValidator(sanitize_llm_field)] = Field(default="", description="Pekerjaan di masa depan yang diusulkan oleh penulis") #sanitasi yang dimaksud di sini adalah untuk membersihkan nilai-nilai yang mungkin tidak sesuai atau tidak berguna untuk disimpan di ArcadeDB, seperti nilai None, frasa yang menunjukkan informasi tidak tersedia, atau bahkan angka yang tidak relevan. Dengan menggunakan BeforeValidator, kita memastikan bahwa setiap nilai yang masuk ke dalam field ini sudah melalui proses pembersihan yang konsisten, sehingga data yang disimpan di ArcadeDB lebih bersih dan dapat diandalkan untuk analisis selanjutnya.


class ExtractionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    background: Annotated[str, BeforeValidator(sanitize_llm_field)] = ""
    methodology: Annotated[str, BeforeValidator(sanitize_llm_field)] = ""
    gap: Annotated[str, BeforeValidator(sanitize_llm_field)] = ""
    objective: Annotated[str, BeforeValidator(sanitize_llm_field)] = ""
    futurework: Annotated[str, BeforeValidator(sanitize_llm_field)] = ""
    # Legacy envelope is accepted only as an input adapter for old providers.
    # The normalized return contract remains metadata + five pillar strings.
    metadata: LiteratureMetadata | None = None
    pillars: LiteraturePillars | None = None


def extract_pillars_with_llm(
    text: str,
    client: Any,
    semaphore: threading.BoundedSemaphore,
    *,
    source_file: str = "",
    doc_id: str = "",
) -> tuple[dict, dict]:
    """
    Ekstrak metadata dan 5 pilar akademik dari teks menggunakan LLM.

    Parameter:
        text       : Teks konteks jurnal yang sudah di-retrieve dan di-deduplikasi.
        client     : Gateway-backed OpenAI-compatible client facade.
        semaphore  : BoundedSemaphore untuk rate limiting API calls.

    Return:
        tuple[dict, dict]: (extraction_result, usage_stats)
            - extraction_result: dict dengan key 'metadata' dan 'pillars'
            - usage_stats: dict dengan key 'prompt_tokens' dan 'completion_tokens'
    """
    empty_response = {
        "metadata": {"title": "", "keywords": []},
        "pillars": {"background": "", "methodology": "", "gap": "", "objective": "", "futurework": ""}
    }
    feedback = ""
    last_error: StructuredLLMJSONParseError | None = None
    total_prompt_tokens = 0
    total_completion_tokens = 0
    model_llm = None
    for attempt in range(3):
        prompt = LLM_EXTRACTOR_USER_PROMPT_TEMPLATE.format(
            source_file=source_file or "Unknown",
            doc_id=doc_id or "Unknown",
            text=text,
        )
        if feedback:
            prompt = f"{prompt}\n\n{feedback}"
        response = None
        try:
            with semaphore:
                response = client.chat.completions.create(
                    response_format={"type": "json_object"},
                    task_name="ingestion",
                    messages=[
                        {"role": "system", "content": LLM_EXTRACTOR_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0 if attempt == 0 else 0.2,
                    timeout=60.0,
                )
            raw_json = extract_response_text(response) if response is not None else None
            response_usage = getattr(response, "usage", None)
            total_prompt_tokens += int(getattr(response_usage, "prompt_tokens", 0) or 0)
            total_completion_tokens += int(getattr(response_usage, "completion_tokens", 0) or 0)
            model_llm = extract_response_model_name(response) or model_llm
            parse_result = parse_llm_json_object(
                raw_json,
                schema=ExtractionResponse,
                config=JSONParseConfig(expected_type="object", context="node-extraction"),
            )
            if not parse_result.success:
                feedback = build_correction_feedback(parse_result)
                last_error = StructuredLLMJSONParseError(
                    "schema_validation_failed",
                    feedback,
                    raw_excerpt=parse_result.raw_excerpt,
                    cleaned_excerpt=parse_result.cleaned_text[:200],
                )
                continue
            extraction_data = parse_result.data.model_dump()
            legacy_pillars = extraction_data.get("pillars") or {}
            raw_pillars = {
                pillar: str(
                    (legacy_pillars.get(pillar) if legacy_pillars else extraction_data.get(pillar, ""))
                    or ""
                )
                for pillar in ("background", "methodology", "gap", "objective", "futurework")
            }
            metadata = extraction_data.get("metadata") or {"title": "", "keywords": []}
            normalized_result = {"metadata": metadata, "pillars": raw_pillars}
            pillar_diagnostics = {
                pillar: {
                    "original_text": raw_pillars[pillar],
                    "post_validation_cleared": False,
                    "validator_reason": None,
                }
                for pillar in raw_pillars
            }
            for pillar in ("gap", "futurework"):
                extracted = raw_pillars[pillar].strip()
                supported = _context_supports_pillar(text, pillar)
                pillar_diagnostics[pillar].update({
                    "context_support_present": supported,
                    "semantic_verdict": "SUPPORTED" if supported else "UNSUPPORTED",
                })
                if extracted and not supported:
                    pillar_diagnostics[pillar]["validator_reason"] = "semantic_support_missing"
            usage_stats = {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "model_llm": model_llm,
                "attempts": attempt + 1,
                "correction_attempt": attempt + 1,
                "pillar_diagnostics": pillar_diagnostics,
            }
            return normalized_result, usage_stats
        except (IndexError, AttributeError, TypeError) as exc:
            last_error = StructuredLLMJSONParseError("empty_response", str(exc))
            feedback = "Previous attempt returned no readable response. Return JSON only."
        except Exception as exc:
            logger.warning("Node extraction attempt %d failed: %s", attempt + 1, exc)
            last_error = StructuredLLMJSONParseError("provider_error", str(exc))
            feedback = "Previous attempt failed at provider response handling. Return JSON only."
    if last_error is not None:
        raise last_error
    return empty_response, {"prompt_tokens": 0, "completion_tokens": 0}
