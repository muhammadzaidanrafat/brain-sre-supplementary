#!/usr/bin/env python3
"""Old MySRE legacy-compatible runner for the IEEE evaluation study.

Phase 1 and 2 cover local PDF ingest and preprocessing.
Phase 3 and 4 implement the legacy node and edge generation flow, while
normalizing the final JSON contract and telemetry to the modern runner shape.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import re
import secrets
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import fitz
from dotenv import load_dotenv


SCRIPT_PATH = Path(__file__).resolve()
BACKEND_SRE_ROOT = SCRIPT_PATH.parents[2]
FORK_ROOT = SCRIPT_PATH.parents[1]
load_dotenv(dotenv_path=BACKEND_SRE_ROOT / ".env", override=False)
if str(BACKEND_SRE_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRE_ROOT))

from app.services.ingestion import api_semaphore, create_gateway_llm_client, sanitize_markdown  # noqa: E402
from app.services.ai.structured_output import JSONParseConfig, parse_llm_json_object  # noqa: E402
def normalize_model_name(model_name: Any) -> str | None:
    """Remove provider routing prefixes from a model identifier."""
    if model_name is None:
        return None
    normalized = str(model_name).strip()
    for prefix in ("belo/gl/", "gl/"):
        if normalized.casefold().startswith(prefix):
            normalized = normalized[len(prefix):].strip()
            break
    return normalized or None


def normalize_node_output(payload: dict[str, Any]) -> dict[str, Any]:
    payload["model_llm"] = normalize_model_name(payload.get("model_llm"))
    metrics = payload.get("metrics")
    if isinstance(metrics, dict):
        metrics.pop("total_latency", None)
        metrics.pop("total_cost", None)
        metrics.pop("cost_input", None)
        metrics.pop("cost_output", None)
        metrics.pop("node_embedding_cost", None)
    return payload


def normalize_edge_output(payload: dict[str, Any]) -> dict[str, Any]:
    payload["model_llm"] = normalize_model_name(payload.get("model_llm"))
    payload.pop("total_latency", None)
    payload.pop("total_cost", None)
    # edge_cost duplicates total_cost in the legacy output contract.
    payload.pop("edge_cost", None)
    payload.pop("cost_input", None)
    payload.pop("cost_output", None)
    return payload


def extract_response_model_name(response: Any) -> str | None:
    if not response:
        return None
    try:
        return normalize_model_name(response.model)
    except Exception:
        return None



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
_EDGE_CACHE_APPEND_LOCK = threading.Lock()

PROJECT_ROOT = FORK_ROOT
SAMPLE_DIR = PROJECT_ROOT / "SAMPLE-PDF"
OUTPUT_ROOT = PROJECT_ROOT / "OLD-MYSRE-OUTPUT"
NODE_DIR = OUTPUT_ROOT / "NODE"
EDGE_DIR = OUTPUT_ROOT / "EDGE"
CACHE_DIR = OUTPUT_ROOT / "CACHE"
INGEST_DIR = CACHE_DIR / "INGEST"

INGEST_CACHE_PATH = CACHE_DIR / "old_mysre_ingest_cache.json"
INGEST_SUMMARY_PATH = CACHE_DIR / "old_mysre_ingest_summary.json"
NODE_CACHE_PATH = CACHE_DIR / "old_mysre_node_cache.jsonl"
LEGACY_NODE_CACHE_PATH = CACHE_DIR / "old_mysre_node_cache.json"
EDGE_CACHE_PATH = CACHE_DIR / "old_mysre_edge_cache.jsonl"
LEGACY_EDGE_CACHE_PATH = CACHE_DIR / "old_mysre_edge_cache.json"
RUN_SUMMARY_PATH = CACHE_DIR / "old_mysre_run_summary.json"

RUN_ID = hashlib.sha256(secrets.token_bytes(32)).hexdigest()[:12]
SYSTEM_NAME = "old_mysre"
TZ = ZoneInfo("Asia/Jakarta")

PILLARS = ["background", "methodology", "gap", "objective", "futurework"]
RELATION_TO_PILLAR = {
    "same_background": "background",
    "extended_method": "methodology",
    "shares_goal": "objective",
    "follows_future_work": "futurework",
    "addresses_same_gap": "gap",
}

MODEL_TIMEOUT_SECONDS = 120.0


def new_edge_run_id() -> str:
    return hashlib.sha256(secrets.token_bytes(32)).hexdigest()[:12]


def new_node_run_id() -> str:
    return hashlib.sha256(secrets.token_bytes(32)).hexdigest()[:12]


def now_iso() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")


def ensure_directories() -> None:
    NODE_DIR.mkdir(parents=True, exist_ok=True)
    EDGE_DIR.mkdir(parents=True, exist_ok=True)
    INGEST_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp_path.replace(path)


def safe_artifact_stem(value: str) -> str:
    stem = Path(str(value or "")).stem.strip()
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")
    return cleaned or "document"


def md5_file(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def stable_hash(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def list_pdf_files(limit: int | None) -> list[Path]:
    pdfs = sorted(SAMPLE_DIR.glob("*.pdf"), key=lambda item: item.name.lower())
    if limit is not None:
        pdfs = pdfs[:limit]
    return pdfs


def read_page_count(pdf_path: Path) -> int:
    try:
        with fitz.open(pdf_path) as doc:
            return len(doc)
    except Exception:
        return 0


def extract_pdf_text(pdf_path: Path) -> tuple[str, int, float, str | None]:
    started = time.perf_counter()
    try:
        with fitz.open(pdf_path) as doc:
            pages = len(doc)
            page_texts = [page.get_text("text") or "" for page in doc]
        text = "\n".join(page_texts).strip()
        return text, pages, round(time.perf_counter() - started, 2), None
    except Exception as exc:  # noqa: BLE001
        return "", read_page_count(pdf_path), round(time.perf_counter() - started, 2), f"{type(exc).__name__}: {exc}"


def preprocess_legacy_text(text: str) -> str:
    cleaned = sanitize_markdown(text or "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def build_input_hash(*, file_name: str, preprocessed_text: str) -> str:
    return stable_hash(
        {
            "system": SYSTEM_NAME,
            "file_name": file_name,
            "preprocessed_text": preprocessed_text,
        }
    )


def build_edge_input_hash(source_node: dict[str, Any], target_node: dict[str, Any]) -> str:
    return stable_hash(
        {
            "system": SYSTEM_NAME,
            "source": {
                "file_name": source_node.get("file_name") or source_node.get("doc_id"),
                "data": source_node.get("data"),
            },
            "target": {
                "file_name": target_node.get("file_name") or target_node.get("doc_id"),
                "data": target_node.get("data"),
            },
        }
    )


def cache_status(
    cache: dict[str, Any],
    key: str,
    output_path: Path,
    status: str,
    *,
    input_hash: str | None = None,
    error: str | None = None,
) -> None:
    cache[key] = {
        "cache_key": key,
        "status": status,
        "input_hash": input_hash,
        "output_path": str(output_path.relative_to(PROJECT_ROOT)),
        "updated_at": now_iso(),
        "error": error,
    }


def node_cache_status(
    cache: dict[str, Any],
    *,
    doc_id: str,
    output_path: Path,
    status: str,
    input_hash: str,
    attempts: int,
    error: str | None,
    run_id: str | None = None,
) -> None:
    cache[doc_id] = {
        "run_id": run_id or RUN_ID,
        "doc_id": doc_id,
        "output_path": str(output_path.relative_to(PROJECT_ROOT)),
        "status": status,
        "input_hash": input_hash,
        "attempts": attempts,
        "error": error,
    }


def edge_cache_status(
    cache: dict[str, Any],
    *,
    source_doc: str,
    target_doc: str,
    output_path: Path,
    status: str,
    attempt: int,
    error: str | None,
    run_id: str | None = None,
) -> None:
    pair_key = f"{safe_artifact_stem(source_doc)}__{safe_artifact_stem(target_doc)}"
    cache[pair_key] = {
        "run_id": run_id or RUN_ID,
        "source_doc": source_doc,
        "target_doc": target_doc,
        "output_path": str(output_path.relative_to(PROJECT_ROOT)),
        "status": status,
        "attempt": attempt,
        "error": error,
    }


def load_ingest_cache() -> dict[str, Any]:
    payload = load_json(INGEST_CACHE_PATH, {})
    return payload if isinstance(payload, dict) else {}


def load_node_cache() -> dict[str, Any]:
    latest: dict[str, Any] = {}
    if NODE_CACHE_PATH.exists():
        with NODE_CACHE_PATH.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid node cache JSONL row at {NODE_CACHE_PATH}:{line_number}") from exc
                if not isinstance(payload, dict):
                    raise ValueError(f"Invalid node cache row shape at {NODE_CACHE_PATH}:{line_number}")
                doc_id = str(payload.get("doc_id") or "").strip()
                if doc_id:
                    latest[doc_id] = payload
        return latest

    legacy_payload = load_json(LEGACY_NODE_CACHE_PATH, {})
    return legacy_payload if isinstance(legacy_payload, dict) else {}


def load_edge_cache() -> dict[str, Any]:
    latest: dict[str, Any] = {}
    if EDGE_CACHE_PATH.exists():
        with EDGE_CACHE_PATH.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid edge cache JSONL row at {EDGE_CACHE_PATH}:{line_number}") from exc
                if not isinstance(payload, dict):
                    raise ValueError(f"Invalid edge cache row shape at {EDGE_CACHE_PATH}:{line_number}")
                source_doc = str(payload.get("source_doc") or "").strip()
                target_doc = str(payload.get("target_doc") or "").strip()
                if not source_doc or not target_doc:
                    continue
                pair_key = f"{safe_artifact_stem(source_doc)}__{safe_artifact_stem(target_doc)}"
                latest[pair_key] = payload
        return latest

    legacy_payload = load_json(LEGACY_EDGE_CACHE_PATH, {})
    return legacy_payload if isinstance(legacy_payload, dict) else {}


def append_edge_cache_record(payload: dict[str, Any]) -> None:
    EDGE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False) + "\n"
    with _EDGE_CACHE_APPEND_LOCK:
        with EDGE_CACHE_PATH.open("a", encoding="utf-8") as handle:
            handle.write(serialized)


def append_node_cache_record(payload: dict[str, Any]) -> None:
    NODE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NODE_CACHE_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_cache(path: Path, payload: dict[str, Any]) -> None:
    write_json(path, payload)


def clean_json_payload_text(raw_text: str) -> str:
    if not raw_text:
        return ""

    cleaned = re.sub(r"<thinking>.*?</thinking>", "", raw_text, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"```\s*", "", cleaned)
    cleaned = cleaned.strip()

    start_candidates = [idx for idx in (cleaned.find("{"), cleaned.find("[")) if idx != -1]
    if not start_candidates:
        return ""

    start_idx = min(start_candidates)
    opener = cleaned[start_idx]
    closer = "}" if opener == "{" else "]"
    end_idx = cleaned.rfind(closer)
    if end_idx == -1 or start_idx >= end_idx:
        return ""
    return cleaned[start_idx:end_idx + 1].strip()


def parse_json_payload(raw_text: str, *, expected_type: str = "any") -> Any:
    parse_result = parse_llm_json_object(
        raw_text,
        config=JSONParseConfig(expected_type=expected_type),
    )
    if not parse_result.success:
        raise ValueError("Legacy JSON parse failed: " + "; ".join(parse_result.errors))
    return parse_result.data


def normalize_keywords(keywords: Any) -> list[str]:
    if not keywords:
        return []
    if isinstance(keywords, list):
        return [str(item).strip() for item in keywords if str(item).strip()]
    value = str(keywords).strip()
    return [value] if value else []


def normalize_legacy_node_payload(payload: dict[str, Any], *, file_name: str) -> dict[str, Any]:
    title = str(payload.get("title") or "").strip() or file_name
    content = str(payload.get("content") or "").strip()
    return {
        "label": str(payload.get("label") or "Ringkasan Artikel").strip() or "Ringkasan Artikel",
        "type": str(payload.get("type") or "article").strip() or "article",
        "title": title,
        "content": content,
        "att_goal": str(payload.get("att_goal") or "").strip(),
        "att_method": str(payload.get("att_method") or "").strip(),
        "att_background": str(payload.get("att_background") or "").strip(),
        "att_future": str(payload.get("att_future") or "").strip(),
        "att_gaps": str(payload.get("att_gaps") or "").strip(),
    }


def empty_node_payload(
    file_name: str,
    pages: int,
    error_msg: str,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id or RUN_ID,
        "system": SYSTEM_NAME,
        "doc_id": file_name,
        "model_llm": None,
        "status": "failed",
        "data": {
            "metadata": {"title": file_name, "keywords": []},
            "pillars": {pillar: "" for pillar in PILLARS},
        },
        "metrics": {
            "pages": pages,
            "time_retrieval": 0.0,
            "time_llm": 0.0,
            "time_db": 0.0,
            "node_parse_latency": 0.0,
            "node_extract_latency": 0.0,
            "token_in": 0,
            "token_out": 0,
            "node_embedding_token": 0,
            "status": "failed",
            "error": error_msg,
        },
    }


def build_node_payload(
    *,
    file_name: str,
    pages: int,
    parse_latency: float,
    llm_latency: float,
    extraction_result: dict[str, Any],
    usage: dict[str, Any],
    run_id: str | None = None,
) -> dict[str, Any]:
    metadata = extraction_result.get("metadata") or {}
    pillars = extraction_result.get("pillars") or {}
    normalized_pillars = {pillar: str(pillars.get(pillar, "") or "").strip() for pillar in PILLARS}
    normalized_metadata = {
        "title": str(metadata.get("title", "") or "").strip() or file_name,
        "keywords": normalize_keywords(metadata.get("keywords", [])),
    }

    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)

    return normalize_node_output({
        "run_id": run_id or RUN_ID,
        "system": SYSTEM_NAME,
        "doc_id": file_name,
        "model_llm": normalize_model_name(usage.get("model_llm")),
        "status": "success",
        "data": {
            "metadata": normalized_metadata,
            "pillars": normalized_pillars,
        },
        "metrics": {
            "pages": pages,
            "time_retrieval": 0.0,
            "time_llm": round(llm_latency, 2),
            "time_db": 0.0,
            "node_parse_latency": round(parse_latency, 2),
            "node_extract_latency": round(llm_latency, 2),
            "token_in": prompt_tokens,
            "token_out": completion_tokens,
            "node_embedding_token": 0,
            "status": "success",
            "error": None,
        },
    })


def build_node_prompt(text: str) -> str:
    truncated_text = text[:50000]
    return f"""
Anda adalah agen ekstraksi informasi ahli yang membangun knowledge graph untuk penelitian akademik.

TUGAS UTAMA:
Ekstrak informasi terkstruktur dari artikel ilmiah berikut dalam format JSON. Gunakan urutan prioritas ekstraksi:
1. **Cari frasa eksplisist** dalam teks yang relevan
2. **Inferensi dari konteks** jika tidak ada frasa eksplisit
3. Hanya isi **"Tidak ditemukan"** jika benar-benar tidak ada informasi sama sekali

ARTIKEL ILMIAH:
"{truncated_text}"

ATRIBUT YANG HARUS DIEKSTRAK:
- **title**: Judul artikel (ekstrak dari bagian judul dokumen)
- **content**: Ringkasan komprehensif seluruh artikel (maksimal 1000 kata, Bahasa Indonesia)
- **att_background** (Latar Belakang Penelitian): 
  Cari kata kunci: "latar belakang", "pendahuluan", "konteks penelitian", "motivasi"
  Jika tidak ada, inferensi dari bagian awal/pengantar dokumen
- **att_goal** (Tujuan Penelitian): 
  Cari kata kunci: "tujuan", "sasaran penelitian", "maksud", "aims", "objectives"
  Jika tidak ada, inferensi dari implikasi latar belakang atau hasil yang diharapkan
- **att_method** (Metodologi): 
  Cari kata kunci: "metode", "metodologi", "pendekatan", "prosedur", "teknik penelitian"
  Jika tidak ada, inferensi dari deskripsi proses/langkah-langkah penelitian
- **att_future** (Penelitian Lanjutan): 
  Cari kata kunci: "penelitian lanjutan", "future work", "rekomendasi", "saran penelitian", "studi lebih lanjut"
  Jika tidak ada, inferensi dari kesimpulan atau implikasi hasil
- **att_gaps** (Gap/Keterbatasan Penelitian): 
  Cari kata kunci: "keterbatasan", "kekurangan", "gap penelitian", "limitation", "tantangan"
  Jika tidak ada, inferensi dari pembahasan kelemahan metode/ruang lingkup

FORMAT OUTPUT (JSON MURNI):
{{
  "label": "Ringkasan Artikel",
  "type": "article",
  "title": "Judul Artikel dari Teks",
  "content": "Ringkasan komprehensif artikel dalam Bahasa Indonesia...",
  "att_goal": "Tujuan penelitian yang diekstrak atau diinferensi...",
  "att_method": "Metodologi yang diekstrak atau diinferensi...",
  "att_background": "Latar belakang yang diekstrak atau diinferensi...",
  "att_future": "Arahan penelitian masa depan yang diekstrak atau diinferensi...",
  "att_gaps": "Gap penelitian yang diekstrak atau diinferensi..."
}}

ATURAN PENTING:
✓ Berikan HANYA JSON murni tanpa blok kode markdown (```json)
✓ Semua field HARUS terisi (gunakan inferensi kontekstual sebelum "Tidak ditemukan")
✓ Gunakan Bahasa Indonesia yang natural dan akademis
✓ Fokus pada informasi substantif, bukan filler text
    """.strip()


def build_edge_prompt(all_nodes_data: list[dict[str, Any]]) -> str:
    prompt = """
Anda adalah agen analisis relasi semantik untuk knowledge graph penelitian akademik.

TUGAS UTAMA:
Analisis hubungan semantik antar artikel ilmiah berdasarkan kemiripan KONTEN dan MAKNA (bukan hanya kata).
Semua konten dalam **Bahasa Indonesia**.

JENIS RELASI YANG VALID:
1. **same_background**: Artikel memiliki latar belakang penelitian yang serupa atau terkait
2. **extended_method**: Artikel B mengembangkan/membangun dari metodologi artikel A
3. **shares_goal**: Artikel memiliki tujuan penelitian yang sama atau komplementer
4. **follows_future_work**: Artikel mewujudkan atau mengikuti arahan penelitian masa depan artikel lain
5. **addresses_same_gap**: Kedua artikel mencoba mengatasi gap/keterbatasan yang sama

KRITERIA PEMBUATAN RELASI:
✓ Harus ada **kemiripan semantik yang signifikan** (bukan hanya kesamaan topik umum)
✓ Fokus pada **aspek spesifik** (metode, tujuan, gap) bukan sekadar topik luas
✓ Berikan label deskriptif yang **menyebutkan judul artikel** dan jelaskan kemiripannya

ARTIKEL YANG AKAN DIANALISIS:
    """.strip()

    for idx, node in enumerate(all_nodes_data):
        metadata = (node.get("data") or {}).get("metadata") or {}
        pillars = (node.get("data") or {}).get("pillars") or {}
        prompt += f"""
--- Artikel {idx + 1} ---
ID: {node.get("file_name") or node.get("doc_id")}
Judul: {metadata.get("title", node.get("file_name") or node.get("doc_id") or "Untitled")}
Latar Belakang: {pillars.get("background", "N/A")}
Tujuan: {pillars.get("objective", "N/A")}
Metodologi: {pillars.get("methodology", "N/A")}
Arahan Masa Depan: {pillars.get("futurework", "N/A")}
Gap/Keterbatasan: {pillars.get("gap", "N/A")}

""".rstrip()

    prompt += """
OUTPUT FORMAT:
Kembalikan array JSON dengan relasi yang ditemukan. Format setiap elemen:

```json
[
  {
    "from": "<id_artikel_sumber>",
    "to": "<id_artikel_tujuan>",
    "relation": "<jenis_relasi>",
    "label": "<deskripsi SPESIFIK dalam Bahasa Indonesia yang menyebutkan judul artikel>"
  }
]
```

CONTOH LABEL YANG BAIK:
✓ "Artikel 'Evaluasi Usability Sistem XYZ' menggunakan metode yang disederhanakan dari artikel 'Studi Komprehensif SEM-PLS pada Sistem XYZ'"
✓ "Artikel 'Analisis Faktor Adopsi E-Learning' dan 'Implementasi Platform Digital Learning' sama-sama bertujuan meningkatkan efektivitas pembelajaran online"

CONTOH LABEL YANG BURUK:
✗ "Keduanya membahas topik yang sama"
✗ "Artikel 1 dan Artikel 2 terkait"

ATURAN:
- Jika TIDAK ada relasi semantik yang signifikan, kembalikan array kosong: []
- Jangan buat relasi hanya berdasarkan topik umum yang sama
- Setiap relasi harus memiliki justifikasi yang jelas dan spesifik
- Bungkus output dalam blok ```json ... ```
""".strip()
    return prompt


def extract_response_content(response: Any) -> str:
    try:
        return response.choices[0].message.content or ""
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError("Provider response does not contain chat completion content.") from exc


def request_llm_completion(prompt: str) -> tuple[str, dict[str, Any], str | None]:
    client = create_gateway_llm_client()
    with api_semaphore:
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            timeout=MODEL_TIMEOUT_SECONDS,
            max_tokens=4096,
        )

    raw_text = extract_response_content(response).strip()
    usage = getattr(response, "usage", None)
    usage_payload = {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }
    model_llm = extract_response_model_name(response)
    return raw_text, usage_payload, model_llm


def generate_article_summary_node(
    *,
    file_name: str,
    pages: int,
    preprocessed_text: str,
    parse_latency: float,
    run_id: str | None = None,
) -> dict[str, Any]:
    llm_started = time.perf_counter()
    try:
        raw_text, usage, model_llm = request_llm_completion(build_node_prompt(preprocessed_text))
        payload = parse_json_payload(raw_text, expected_type="object")
        if not isinstance(payload, dict):
            raise ValueError("Node response must be a JSON object.")
        normalized = normalize_legacy_node_payload(payload, file_name=file_name)
        llm_latency = round(time.perf_counter() - llm_started, 2)
        artifact = build_node_payload(
            file_name=file_name,
            pages=pages,
            parse_latency=parse_latency,
            llm_latency=llm_latency,
            extraction_result={
                "metadata": {
                    "title": normalized["title"],
                    "keywords": [],
                },
                "pillars": {
                    "background": normalized["att_background"],
                    "methodology": normalized["att_method"],
                    "gap": normalized["att_gaps"],
                    "objective": normalized["att_goal"],
                    "futurework": normalized["att_future"],
                },
            },
            usage={**usage, "model_llm": model_llm},
            run_id=run_id,
        )
        artifact["metrics"]["time_llm"] = round(llm_latency, 2)
        artifact["metrics"]["node_extract_latency"] = round(llm_latency, 2)
        artifact["model_llm"] = model_llm
        return artifact
    except Exception as exc:  # noqa: BLE001
        llm_latency = round(time.perf_counter() - llm_started, 2)
        failure = empty_node_payload(
            file_name,
            pages,
            f"{type(exc).__name__}: {exc}",
            run_id=run_id,
        )
        failure["metrics"]["time_llm"] = round(llm_latency, 2)
        failure["metrics"]["node_extract_latency"] = round(llm_latency, 2)
        return normalize_node_output(failure)


def build_edge_record(
    *,
    source_node: dict[str, Any],
    target_node: dict[str, Any],
    relations: list[dict[str, Any]],
    edge_latency: float,
    usage: dict[str, Any],
    model_llm: str | None,
    status: str,
    error: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    source_doc = str(source_node.get("file_name") or source_node.get("doc_id") or "").strip()
    target_doc = str(target_node.get("file_name") or target_node.get("doc_id") or "").strip()
    token_in = int(usage.get("prompt_tokens", 0) or 0)
    token_out = int(usage.get("completion_tokens", 0) or 0)

    evaluations = {
        pillar: {
            "has_edge": 0,
            "reasoning": "",
            "gate": [],
            "failed_at": "semantic_relation",
        }
        for pillar in PILLARS
    }

    source_title = str(((source_node.get("data") or {}).get("metadata") or {}).get("title") or source_doc).strip()
    target_title = str(((target_node.get("data") or {}).get("metadata") or {}).get("title") or target_doc).strip()
    grouped_reasoning: dict[str, list[str]] = defaultdict(list)
    grouped_gates: dict[str, list[str]] = defaultdict(list)

    for relation in relations:
        relation_type = str(relation.get("relation") or "").strip()
        pillar = RELATION_TO_PILLAR.get(relation_type)
        if pillar is None:
            continue
        label = str(relation.get("label") or "").strip()
        from_doc = str(relation.get("from") or "").strip()
        to_doc = str(relation.get("to") or "").strip()
        if {from_doc, to_doc} != {source_doc, target_doc}:
            continue
        evaluations[pillar]["has_edge"] = 1
        if label:
            grouped_reasoning[pillar].append(label)
        grouped_gates[pillar].append(relation_type)

    for pillar in PILLARS:
        if evaluations[pillar]["has_edge"]:
            reasoning_text = " ; ".join(dict.fromkeys(grouped_reasoning[pillar]))
            gate_list = list(dict.fromkeys(grouped_gates[pillar]))
            if not reasoning_text:
                reasoning_text = f"Relasi {pillar} terdeteksi antara {source_title} dan {target_title}."
            evaluations[pillar] = {
                "has_edge": 1,
                "reasoning": reasoning_text,
                "gate": gate_list,
                "failed_at": None,
            }
        else:
            evaluations[pillar] = {
                "has_edge": 0,
                "reasoning": "",
                "gate": [],
                "failed_at": "semantic_relation",
            }

    return normalize_edge_output({
        "run_id": run_id or RUN_ID,
        "system": SYSTEM_NAME,
        "source_doc": source_doc,
        "target_doc": target_doc,
        "status": status,
        "model_llm": normalize_model_name(model_llm),
        "edge_generate_latency": round(edge_latency, 2),
        "edge_token_in": token_in,
        "edge_token_out": token_out,
        "error": error,
        "evaluations": evaluations,
    })


def normalize_edge_relations(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        if isinstance(payload.get("edges"), list):
            return [item for item in payload["edges"] if isinstance(item, dict)]
        return [payload]
    return []


def generate_edges_from_all_nodes(all_nodes_data: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    default_token_usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "model_llm": None,
    }
    if len(all_nodes_data) < 2:
        logger.info("Less than 2 nodes for edge generation. Returning empty list.")
        return [], default_token_usage

    pair_relations: list[dict[str, Any]] = []
    aggregated_usage = default_token_usage.copy()

    for source_node, target_node in combinations(all_nodes_data, 2):
        edge_started = time.perf_counter()
        prompt = build_edge_prompt([source_node, target_node])
        try:
            raw_text, usage, model_llm = request_llm_completion(prompt)
            payload = parse_json_payload(raw_text, expected_type="array")
            relations = normalize_edge_relations(payload)
            edge_latency = round(time.perf_counter() - edge_started, 2)
            aggregated_usage["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
            aggregated_usage["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
            aggregated_usage["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
            aggregated_usage["model_llm"] = model_llm

            status = "success"
            record = build_edge_record(
                source_node=source_node,
                target_node=target_node,
                relations=relations,
                edge_latency=edge_latency,
                usage={**usage, "model_llm": model_llm},
                model_llm=model_llm,
                status=status,
                error=None,
            )
            pair_relations.append(record)
        except Exception as exc:  # noqa: BLE001
            edge_latency = round(time.perf_counter() - edge_started, 2)
            failure = build_edge_record(
                source_node=source_node,
                target_node=target_node,
                relations=[],
                edge_latency=edge_latency,
                usage={},
                model_llm=None,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            pair_relations.append(failure)

    return pair_relations, aggregated_usage


def empty_ingest_payload(file_name: str, pages: int, error_msg: str) -> dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "variant": SYSTEM_NAME,
        "file_name": file_name,
        "doc_title": file_name,
        "status": "failed",
        "prompt_version": "old_mysre_ingest_v1",
        "pipeline_version": "old_mysre_ingest_pipeline_v1",
        "data": {
            "raw_text": "",
            "preprocessed_text": "",
        },
        "metrics": {
            "pages": pages,
            "parse_latency": 0.0,
            "preprocess_latency": 0.0,
            "total_latency": 0.0,
            "raw_char_count": 0,
            "preprocessed_char_count": 0,
            "error": error_msg,
        },
    }


def build_ingest_payload(
    *,
    file_name: str,
    pages: int,
    raw_text: str,
    preprocessed_text: str,
    parse_latency: float,
    preprocess_latency: float,
) -> dict[str, Any]:
    total_latency = round(parse_latency + preprocess_latency, 2)
    return {
        "run_id": RUN_ID,
        "variant": SYSTEM_NAME,
        "file_name": file_name,
        "doc_title": file_name,
        "status": "success",
        "prompt_version": "old_mysre_ingest_v1",
        "pipeline_version": "old_mysre_ingest_pipeline_v1",
        "data": {
            "raw_text": raw_text,
            "preprocessed_text": preprocessed_text,
        },
        "metrics": {
            "pages": pages,
            "parse_latency": round(parse_latency, 2),
            "preprocess_latency": round(preprocess_latency, 2),
            "total_latency": total_latency,
            "raw_char_count": len(raw_text),
            "preprocessed_char_count": len(preprocessed_text),
        },
    }


def run_ingest_phase(pdf_files: list[Path], force: bool) -> dict[str, Any]:
    cache = load_ingest_cache()
    records: list[dict[str, Any]] = []

    for pdf_path in pdf_files:
        file_name = pdf_path.name
        artifact_path = INGEST_DIR / f"{safe_artifact_stem(file_name)}_ingest.json"
        file_hash = md5_file(pdf_path)

        parse_text, pages, parse_latency, parse_error = extract_pdf_text(pdf_path)
        if parse_error:
            failed_payload = empty_ingest_payload(file_name, pages, parse_error)
            failed_payload["metrics"]["file_hash"] = file_hash
            write_json(artifact_path, failed_payload)
            cache_status(cache, file_name, artifact_path, "failed", input_hash=file_hash, error=parse_error)
            records.append(failed_payload)
            continue

        preprocess_started = time.perf_counter()
        preprocessed_text = preprocess_legacy_text(parse_text)
        preprocess_latency = round(time.perf_counter() - preprocess_started, 2)
        input_hash = stable_hash(
            {
                "system": SYSTEM_NAME,
                "file_hash": file_hash,
                "preprocessed_text": preprocessed_text,
            }
        )

        cache_entry = cache.get(file_name)
        if (
            not force
            and isinstance(cache_entry, dict)
            and cache_entry.get("status") == "success"
            and artifact_path.exists()
        ):
            cached_payload = load_json(artifact_path, None)
            if isinstance(cached_payload, dict):
                logger.info("Cache hit for ingest artifact: %s", file_name)
                records.append(cached_payload)
                continue

        payload = build_ingest_payload(
            file_name=file_name,
            pages=pages,
            raw_text=parse_text,
            preprocessed_text=preprocessed_text,
            parse_latency=parse_latency,
            preprocess_latency=preprocess_latency,
        )
        payload["metrics"]["file_hash"] = file_hash
        payload["metrics"]["input_hash"] = input_hash
        write_json(artifact_path, payload)
        cache_status(cache, file_name, artifact_path, "success", input_hash=input_hash)
        records.append(payload)
        write_cache(INGEST_CACHE_PATH, cache)

    write_cache(INGEST_CACHE_PATH, cache)
    summary = {
        "run_id": RUN_ID,
        "variant": SYSTEM_NAME,
        "mode": "bootstrap_ingest",
        "generated_at": now_iso(),
        "limit": len(pdf_files),
        "force": force,
        "input_root": str(SAMPLE_DIR.relative_to(PROJECT_ROOT)),
        "output_root": str(OUTPUT_ROOT.relative_to(PROJECT_ROOT)),
        "node_dir": str(NODE_DIR.relative_to(PROJECT_ROOT)),
        "edge_dir": str(EDGE_DIR.relative_to(PROJECT_ROOT)),
        "cache_dir": str(CACHE_DIR.relative_to(PROJECT_ROOT)),
        "documents_processed": len(records),
        "documents": records,
    }
    write_json(INGEST_SUMMARY_PATH, summary)
    return summary


def run_node_phase(ingest_records: list[dict[str, Any]], force: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cache = load_node_cache()
    node_records: list[dict[str, Any]] = []
    artifacts_written: list[dict[str, Any]] = []

    for record in ingest_records:
        file_name = str(record.get("file_name") or "").strip()
        pages = int(record.get("metrics", {}).get("pages", 0) or 0)
        preprocessed_text = str((record.get("data") or {}).get("preprocessed_text") or "").strip()
        parse_latency = float(record.get("metrics", {}).get("parse_latency", 0.0) or 0.0)
        artifact_path = NODE_DIR / f"{safe_artifact_stem(file_name)}.json"
        input_hash = build_input_hash(file_name=file_name, preprocessed_text=preprocessed_text)

        cache_entry = cache.get(file_name)
        if not force and isinstance(cache_entry, dict) and cache_entry.get("status") == "success" and artifact_path.exists():
            cached_payload = load_json(artifact_path, None)
            payload_is_valid = (
                isinstance(cached_payload, dict)
                and cached_payload.get("system") == SYSTEM_NAME
                and cached_payload.get("doc_id") == file_name
                and cached_payload.get("status") == "success"
                and isinstance(cached_payload.get("data"), dict)
                and isinstance(cached_payload["data"].get("metadata"), dict)
                and isinstance(cached_payload["data"].get("pillars"), dict)
                and all(pillar in cached_payload["data"]["pillars"] for pillar in PILLARS)
                and isinstance(cached_payload.get("metrics"), dict)
                and cached_payload.get("run_id") == cache_entry.get("run_id")
                and cache_entry.get("output_path") == str(artifact_path.relative_to(PROJECT_ROOT))
            )
            cached_input_hash = str(cache_entry.get("input_hash") or "").strip()
            hash_matches = cached_input_hash == input_hash
            can_upgrade_legacy_cache = not cached_input_hash and payload_is_valid
            if payload_is_valid and (hash_matches or can_upgrade_legacy_cache):
                cached_payload_before = json.dumps(cached_payload, ensure_ascii=False, sort_keys=True)
                normalize_node_output(cached_payload)
                if json.dumps(cached_payload, ensure_ascii=False, sort_keys=True) != cached_payload_before:
                    write_json(artifact_path, cached_payload)
                if can_upgrade_legacy_cache:
                    node_cache_status(
                        cache,
                        doc_id=file_name,
                        output_path=artifact_path,
                        status="success",
                        input_hash=input_hash,
                        attempts=int(cache_entry.get("attempts") or 1),
                        error=None,
                        run_id=str(cached_payload.get("run_id") or ""),
                    )
                    append_node_cache_record(cache[file_name])
                logger.info("Cache hit for node artifact: %s", file_name)
                node_records.append(cached_payload)
                artifacts_written.append({"path": str(artifact_path.relative_to(PROJECT_ROOT)), "status": "cached"})
                continue

        if record.get("status") != "success" or not preprocessed_text:
            node_payload = empty_node_payload(
                file_name,
                pages,
                "missing-legacy-node-input",
                run_id=new_node_run_id(),
            )
            write_json(artifact_path, node_payload)
            node_cache_status(
                cache,
                doc_id=file_name,
                output_path=artifact_path,
                status="failed",
                input_hash=input_hash,
                attempts=1,
                error="missing-legacy-node-input",
                run_id=node_payload.get("run_id"),
            )
            append_node_cache_record(cache[file_name])
            node_records.append(node_payload)
            artifacts_written.append({"path": str(artifact_path.relative_to(PROJECT_ROOT)), "status": "failed"})
            continue

        node_payload = generate_article_summary_node(
            file_name=file_name,
            pages=pages,
            preprocessed_text=preprocessed_text,
            parse_latency=parse_latency,
            run_id=new_node_run_id(),
        )
        write_json(artifact_path, node_payload)
        node_cache_status(
            cache,
            doc_id=file_name,
            output_path=artifact_path,
            status=str(node_payload.get("status") or "success"),
            input_hash=input_hash,
            attempts=1,
            error=node_payload.get("metrics", {}).get("error"),
            run_id=node_payload.get("run_id"),
        )
        append_node_cache_record(cache[file_name])
        node_records.append(node_payload)
        artifacts_written.append({"path": str(artifact_path.relative_to(PROJECT_ROOT)), "status": str(node_payload.get("status") or "success")})

    return node_records, artifacts_written


def run_edge_phase(node_records: list[dict[str, Any]], force: bool, workers: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if workers < 1:
        raise ValueError("workers must be >= 1")
    cache = load_edge_cache()
    if len(node_records) < 2:
        return [], []

    edge_jobs: list[dict[str, Any]] = []
    for source_node, target_node in combinations(node_records, 2):
        source_doc = str(source_node.get("file_name") or source_node.get("doc_id") or "").strip()
        target_doc = str(target_node.get("file_name") or target_node.get("doc_id") or "").strip()
        pair_key = f"{safe_artifact_stem(source_doc)}__{safe_artifact_stem(target_doc)}"
        artifact_path = EDGE_DIR / f"{pair_key}.json"
        input_hash = build_edge_input_hash(source_node, target_node)

        cache_entry = cache.get(pair_key)
        if (
            not force
            and isinstance(cache_entry, dict)
            and cache_entry.get("status") == "success"
            and artifact_path.exists()
        ):
            cached_payload = load_json(artifact_path, None)
            if (
                isinstance(cached_payload, dict)
                and cached_payload.get("system") == SYSTEM_NAME
                and "edge_generate_latency" in cached_payload
            ):
                cached_payload_before = json.dumps(cached_payload, ensure_ascii=False, sort_keys=True)
                normalize_edge_output(cached_payload)
                if json.dumps(cached_payload, ensure_ascii=False, sort_keys=True) != cached_payload_before:
                    write_json(artifact_path, cached_payload)
                logger.info("Cache hit for edge artifact: %s", pair_key)
                edge_jobs.append({
                    "source_node": source_node,
                    "target_node": target_node,
                    "source_doc": source_doc,
                    "target_doc": target_doc,
                    "pair_key": pair_key,
                    "artifact_path": artifact_path,
                    "cached_payload": cached_payload,
                })
                continue

        edge_jobs.append({
            "source_node": source_node,
            "target_node": target_node,
            "source_doc": source_doc,
            "target_doc": target_doc,
            "pair_key": pair_key,
            "artifact_path": artifact_path,
            "cached_payload": None,
        })

    pending_jobs = [job for job in edge_jobs if job["cached_payload"] is None]
    worker_count = min(workers, len(pending_jobs)) if pending_jobs else 0
    logger.info("old_mysre_edge_workers workers=%s pending=%s total=%s", worker_count, len(pending_jobs), len(edge_jobs))

    def process_edge_job(job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        source_node = job["source_node"]
        target_node = job["target_node"]
        source_doc = job["source_doc"]
        target_doc = job["target_doc"]
        pair_key = job["pair_key"]
        artifact_path = job["artifact_path"]
        edge_started = time.perf_counter()
        edge_usage: dict[str, Any] = {}
        edge_error: str | None = None
        edge_run_id = new_edge_run_id()
        try:
            raw_text, usage, model_llm = request_llm_completion(build_edge_prompt([source_node, target_node]))
            edge_usage = dict(usage or {})
            payload = parse_json_payload(raw_text, expected_type="array")
            relations = normalize_edge_relations(payload)
            edge_latency = round(time.perf_counter() - edge_started, 2)
            edge_payload = build_edge_record(
                source_node=source_node,
                target_node=target_node,
                relations=relations,
                edge_latency=edge_latency,
                usage={**edge_usage, "model_llm": model_llm},
                model_llm=model_llm,
                status="success",
                error=None,
                run_id=edge_run_id,
            )
        except Exception as exc:  # noqa: BLE001
            edge_latency = round(time.perf_counter() - edge_started, 2)
            edge_error = f"{type(exc).__name__}: {exc}"
            edge_payload = build_edge_record(
                source_node=source_node,
                target_node=target_node,
                relations=[],
                edge_latency=edge_latency,
                usage={},
                model_llm=None,
                status="failed",
                error=edge_error,
                run_id=edge_run_id,
            )

        write_json(artifact_path, edge_payload)
        cache_record: dict[str, Any] = {}
        edge_cache_status(
            cache_record,
            source_doc=source_doc,
            target_doc=target_doc,
            output_path=artifact_path,
            status=str(edge_payload.get("status") or "success"),
            attempt=1,
            error=edge_error,
            run_id=edge_run_id,
        )
        append_edge_cache_record(cache_record[pair_key])
        artifact = {
            "path": str(artifact_path.relative_to(PROJECT_ROOT)),
            "status": str(edge_payload.get("status") or "success"),
        }
        return edge_payload, artifact

    if pending_jobs:
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="old-mysre-edge") as executor:
            generated_results = list(executor.map(process_edge_job, pending_jobs))
            generated_by_pair = {
                job["pair_key"]: result
                for job, result in zip(pending_jobs, generated_results)
            }
    else:
        generated_by_pair = {}

    edge_records: list[dict[str, Any]] = []
    artifacts_written: list[dict[str, Any]] = []
    for job in edge_jobs:
        if job["cached_payload"] is not None:
            edge_records.append(job["cached_payload"])
            artifacts_written.append({"path": str(job["artifact_path"].relative_to(PROJECT_ROOT)), "status": "cached"})
        else:
            edge_payload, artifact = generated_by_pair[job["pair_key"]]
            edge_records.append(edge_payload)
            artifacts_written.append(artifact)
    return edge_records, artifacts_written


def run_old_mysre_pipeline(pdf_files: list[Path], *, force: bool, workers: int = 5) -> dict[str, Any]:
    ingest_summary = run_ingest_phase(pdf_files, force=force)
    ingest_records = ingest_summary.get("documents") if isinstance(ingest_summary.get("documents"), list) else []
    node_records, node_artifacts = run_node_phase(ingest_records, force=force)
    edge_records, edge_artifacts = run_edge_phase(node_records, force=force, workers=workers)

    summary = {
        "run_id": RUN_ID,
        "variant": SYSTEM_NAME,
        "mode": "node_edge_legacy",
        "generated_at": now_iso(),
        "limit": len(pdf_files),
        "force": force,
        "input_root": str(SAMPLE_DIR.relative_to(PROJECT_ROOT)),
        "output_root": str(OUTPUT_ROOT.relative_to(PROJECT_ROOT)),
        "node_dir": str(NODE_DIR.relative_to(PROJECT_ROOT)),
        "edge_dir": str(EDGE_DIR.relative_to(PROJECT_ROOT)),
        "cache_dir": str(CACHE_DIR.relative_to(PROJECT_ROOT)),
        "ingest_summary_path": str(INGEST_SUMMARY_PATH.relative_to(PROJECT_ROOT)),
        "node_cache_path": str(NODE_CACHE_PATH.relative_to(PROJECT_ROOT)),
        "edge_cache_path": str(EDGE_CACHE_PATH.relative_to(PROJECT_ROOT)),
        "documents_processed": len(node_records),
        "edges_processed": len(edge_records),
        "node_success_count": sum(1 for item in node_records if str(item.get("status")) == "success"),
        "node_failed_count": sum(1 for item in node_records if str(item.get("status")) != "success"),
        "edge_success_count": sum(1 for item in edge_records if str(item.get("status")) == "success"),
        "edge_failed_count": sum(1 for item in edge_records if str(item.get("status")) != "success"),
        "node_artifacts": node_artifacts,
        "edge_artifacts": edge_artifacts,
        "node_records": node_records,
        "edge_records": edge_records,
        "ingest_summary": ingest_summary,
    }
    write_json(RUN_SUMMARY_PATH, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Old MySRE legacy-compatible runner for the IEEE evaluation study.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of PDF files to process.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate artifacts even if cache indicates success.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Concurrent edge-generation workers (default: 5; gateway semaphore allows up to 6 requests).",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be >= 1.")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1.")
    return args


def main() -> int:
    args = parse_args()
    ensure_directories()
    pdf_files = list_pdf_files(args.limit)
    summary = run_old_mysre_pipeline(pdf_files, force=args.force, workers=args.workers)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
