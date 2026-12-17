from __future__ import annotations

import re
from typing import Any

METADATA_TITLE_PREFIX_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\d+(?:\.\d+)*\s*[.)-]?\s*)?(?:title|judul)\s*[:\-–—]?\s*",
    re.IGNORECASE,
)
METADATA_PREFIX_STRIP_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(?:\d+(?:\.\d+)*\s*[.)-]?\s*)?")
METADATA_MARKUP_STRIP_RE = re.compile(r"[*_`]+")
METADATA_ALLOWED_PUNCT = re.compile(r"[^\w\s\-\.\(\)&,:'/]")

KEYWORD_SECTION_MARKERS = (
    "keyword",
    "keywords",
    "key words",
    "kata kunci",
    "kata-kata kunci",
    "index terms",
)

AFFILIATION_SECTION_MARKERS = (
    "university",
    "institute",
    "school",
    "department",
    "faculty",
    "laboratory",
    "centre",
    "center",
    "college",
    "research article",
    "research center",
    "research centre",
    "laboratoire",
    "lab",
    "science direct",
    "contents lists available",
    "journal",
    "vol.",
    "volume",
)

TITLE_SECTION_MARKERS = (
    "abstract",
    "abstrak",
    "keywords",
    "keyword",
    "kata kunci",
    "introduction",
    "pendahuluan",
)

ABSTRACT_SECTION_MARKERS = ("abstract", "abstrak")

SECTION_BODY_STOP_MARKERS = (
    "keywords",
    "keyword",
    "kata kunci",
    "introduction",
    "pendahuluan",
    "background",
    "latar belakang",
    "methodology",
    "metode",
    "methods",
    "results",
    "hasil",
    "discussion",
    "pembahasan",
    "conclusion",
    "conclusions",
    "simpulan",
    "kesimpulan",
    "future work",
    "futurework",
    "references",
    "bibliography",
    "daftar pustaka",
    "referensi",
    "appendix",
    "lampiran",
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
    "ucapan terima kasih",
)

FRONT_MATTER_STOP_MARKERS = (
    "introduction",
    "pendahuluan",
    "background",
    "latar belakang",
    "methodology",
    "metode",
    "methods",
    "results",
    "hasil",
    "discussion",
    "pembahasan",
    "conclusion",
    "conclusions",
    "simpulan",
    "kesimpulan",
    "future work",
    "futurework",
    "references",
    "bibliography",
    "daftar pustaka",
    "referensi",
    "appendix",
    "lampiran",
)

NOISE_SECTION_MARKERS = (
    "references",
    "bibliography",
    "daftar rujukan",
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
    "appendix",
    "lampiran",
    "daftar pustaka",
    "referensi",
    "ucapan terima kasih",
)

NOISE_SECTION_HEADERS = (
    "article history",
    "references",
    "bibliography",
    "daftar pustaka",
    "daftar rujukan",
    "referensi",
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
    "appendix",
    "lampiran",
    "ucapan terima kasih",
)

KEYWORD_GENERIC_STOPWORDS = {
    "research",
    "study",
    "paper",
    "article",
    "analysis",
    "method",
    "methods",
    "methodology",
    "result",
    "results",
    "conclusion",
    "background",
    "objective",
    "purpose",
    "goal",
    "introduction",
    "abstract",
    "dataset",
    "data",
    "system",
    "systems",
    "model",
    "models",
    "framework",
    "approach",
    "design",
    "implementation",
    "evaluation",
    "study",
}

INDONESIAN_LANGUAGE_MARKERS = (
    "yang",
    "dan",
    "untuk",
    "dengan",
    "pada",
    "dari",
    "dalam",
    "sebagai",
    "adalah",
    "ini",
    "itu",
    "penelitian",
    "metode",
    "hasil",
    "tujuan",
    "terhadap",
    "melalui",
    "bahwa",
    "juga",
    "tidak",
    "dapat",
    "digunakan",
    "berbasis",
    "pengembangan",
    "kinerja",
    "analisis",
)

ENGLISH_LANGUAGE_MARKERS = (
    "the",
    "and",
    "for",
    "with",
    "from",
    "this",
    "that",
    "study",
    "research",
    "method",
    "methods",
    "results",
    "objective",
    "background",
    "framework",
    "model",
    "system",
    "analysis",
    "based",
    "using",
    "evaluation",
    "design",
    "data",
    "paper",
    "contribution",
    "future",
)


def normalize_keywords(keywords: Any) -> list[str]:
    if not keywords:
        return []
    if not isinstance(keywords, list):
        keywords = [keywords]

    normalized: list[str] = []
    seen: set[str] = set()
    reject_phrases = {
        "information not available",
        "informasi tidak tersedia",
        "not specified",
        "tidak disebutkan",
        "tidak ada",
        "none",
    }

    for item in keywords:
        value = re.sub(r"\s+", " ", str(item or "")).strip().strip(" ,;:/|")
        if not value:
            continue
        value_lower = value.casefold()
        if value_lower in reject_phrases:
            continue
        if any(ch in value for ch in ".!?"):
            continue
        if len(value.split()) > 7:
            continue
        if value_lower in seen:
            continue
        normalized.append(value)
        seen.add(value_lower)
        if len(normalized) >= 5:
            break

    return normalized


def _normalized_language_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def _language_marker_score(text: str, markers: tuple[str, ...]) -> int:
    normalized = f" {_normalized_language_text(text)} "
    if normalized.strip() == "":
        return 0
    score = 0
    for marker in markers:
        if f" {marker} " in normalized:
            score += 1
    return score


def detect_text_language_label(text: Any) -> str:
    normalized = _normalized_language_text(text)
    if not normalized:
        return "unknown"

    indonesian_score = _language_marker_score(normalized, INDONESIAN_LANGUAGE_MARKERS)
    english_score = _language_marker_score(normalized, ENGLISH_LANGUAGE_MARKERS)

    if indonesian_score == 0 and english_score == 0:
        return "unknown"
    if abs(indonesian_score - english_score) <= 1:
        return "mixed"
    return "indonesian" if indonesian_score > english_score else "english"


def infer_metadata_language_profile(
    title_anchor: str,
    abstract_head: str,
    explicit_keywords: list[str],
    keyword_candidates: list[str],
) -> dict[str, Any]:
    field_texts = {
        "title": title_anchor,
        "abstract": abstract_head,
        "keywords": " ".join(explicit_keywords or keyword_candidates or []),
    }
    field_languages = {field: detect_text_language_label(text) for field, text in field_texts.items()}
    observed_languages = [lang for lang in field_languages.values() if lang in {"indonesian", "english"}]
    if not observed_languages:
        document_language = "unknown"
    elif len(set(observed_languages)) == 1:
        document_language = observed_languages[0]
    else:
        document_language = "mixed"

    dominant_language = document_language
    if dominant_language == "mixed":
        vote_counts = {
            "indonesian": sum(1 for lang in observed_languages if lang == "indonesian"),
            "english": sum(1 for lang in observed_languages if lang == "english"),
        }
        dominant_language = max(vote_counts, key=vote_counts.get)
        if vote_counts["indonesian"] == vote_counts["english"]:
            dominant_language = "mixed"

    support_count = sum(1 for lang in observed_languages if lang == dominant_language)
    confidence = round(support_count / max(len(observed_languages), 1), 3) if observed_languages else 0.0
    return {
        "document_language": document_language,
        "dominant_language": dominant_language,
        "title_language": field_languages["title"],
        "abstract_language": field_languages["abstract"],
        "keywords_language": field_languages["keywords"],
        "language_confidence": confidence,
    }


def _extract_first_marker_index(lines: list[str], markers: tuple[str, ...]) -> int | None:
    for idx, line in enumerate(lines):
        if _line_matches_markers(line, markers):
            return idx
    return None


def _strip_inline_markup(text: str) -> str:
    cleaned = re.sub(r"[*_`]+", "", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _clean_metadata_text(text: str) -> str:
    cleaned = _strip_inline_markup(str(text or ""))
    cleaned = METADATA_TITLE_PREFIX_RE.sub("", cleaned)
    cleaned = METADATA_PREFIX_STRIP_RE.sub("", cleaned)
    cleaned = cleaned.strip(" \t\r\n-–—:;|>\"'“”")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = METADATA_MARKUP_STRIP_RE.sub("", cleaned)
    cleaned = METADATA_ALLOWED_PUNCT.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _normalize_section_heading(line: str) -> str:
    candidate = _strip_inline_markup(line)
    candidate = re.sub(r"^\s*(?:#{1,6}\s*)?(?:\d+(?:\.\d+)*\s*[.)-]?\s*)?", "", candidate)
    candidate = candidate.strip(" \t\r\n:-–—")
    return re.sub(r"\s+", " ", candidate).casefold()


def _line_matches_markers(line: str, markers: tuple[str, ...]) -> bool:
    normalized = _normalize_section_heading(line)
    if not normalized:
        return False
    return any(re.search(rf"\b{re.escape(marker)}\b", normalized) for marker in markers)


def _line_looks_like_section_heading(line: str) -> bool:
    raw_line = str(line or "").strip()
    if not raw_line:
        return False
    if re.match(r"^\s*(?:#{1,6}\s*|\d+(?:\.\d+)*\s*[.)-]?\s*)", raw_line):
        return True
    candidate = _strip_inline_markup(raw_line)
    if not candidate:
        return False
    if len(candidate.split()) > 8:
        return False
    if re.search(r"[.!?]", candidate):
        return False
    return True


def _line_is_structural_markdown_heading(line: str) -> bool:
    """Return whether a line is an explicit Markdown section heading."""
    return bool(re.match(r"^\s*#{1,6}\s+\S", str(line or "")))


def extract_front_matter_excerpt(source_text: str, *, max_lines: int = 120) -> str:
    """Return the bounded metadata/abstract region used by all ingestion paths."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in str(source_text or "").splitlines()]
    if not lines:
        return ""

    cutoff = len(lines)
    for idx, line in enumerate(lines):
        if _line_is_structural_markdown_heading(line) and _line_matches_markers(
            line, FRONT_MATTER_STOP_MARKERS
        ):
            cutoff = idx
            break

    excerpt_lines = [line for line in lines[:cutoff] if line]
    if not excerpt_lines:
        excerpt_lines = [line for line in lines[:max_lines] if line]
    return "\n".join(excerpt_lines[:max_lines]).strip()


def _extract_section_body_from_markdown(
    source_text: str,
    *,
    start_markers: tuple[str, ...],
    stop_markers: tuple[str, ...] = SECTION_BODY_STOP_MARKERS,
    max_chars: int | None = None,
) -> str:
    lines = str(source_text or "").splitlines()
    start_index: int | None = None
    collected_lines: list[str] = []

    for idx, line in enumerate(lines):
        if not _line_matches_markers(line, start_markers):
            continue
        start_index = idx
        inline_body_match = re.search(
            rf"(?is)\b(?:{'|'.join(re.escape(marker) for marker in start_markers)})\b\s*[:\-–—]?\s*(.*)$",
            _strip_inline_markup(line),
        )
        if inline_body_match:
            inline_body = re.sub(r"\s+", " ", inline_body_match.group(1) or "").strip()
            if inline_body:
                collected_lines.append(inline_body)
        break

    if start_index is None:
        return ""

    for line in lines[start_index + 1 :]:
        stripped = line.strip()
        if stripped and _line_looks_like_section_heading(line) and _line_matches_markers(line, stop_markers):
            break
        collected_lines.append(stripped)

    section_text = "\n".join(collected_lines).strip()
    section_text = re.sub(r"\n{3,}", "\n\n", section_text)
    if max_chars is not None and len(section_text) > max_chars:
        section_text = section_text[:max_chars].rstrip()
    return section_text


def _extract_title_anchor(header_excerpt: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in str(header_excerpt or "").splitlines()]
    if not lines:
        return ""

    boundary_idx = _extract_first_marker_index(lines, TITLE_SECTION_MARKERS)
    search_lines = lines[:boundary_idx] if boundary_idx is not None else lines[:15]
    scored: list[tuple[float, str]] = []
    for line_index, line in enumerate(search_lines):
        candidate = _strip_inline_markup(line.strip(" \t\r\n-–—:;|"))
        if not candidate:
            continue
        normalized = candidate.casefold()
        if len(candidate) < 8:
            continue
        if "@" in candidate or "doi" in normalized or "issn" in normalized:
            continue
        if any(
            marker in normalized
            for marker in (
                "author",
                "affiliation",
                "proceedings",
                "copyright",
                "received",
                "accepted",
                "published",
                "article history",
                "abstract",
                "abstrak",
                "keyword",
                "keywords",
                "kata kunci",
            )
        ):
            continue
        if any(marker in normalized for marker in AFFILIATION_SECTION_MARKERS):
            continue
        if normalized.startswith(("contents lists available", "research article", "review article", "open access", "original article")):
            continue
        word_count = len(candidate.split())
        alpha_count = sum(1 for ch in candidate if ch.isalpha())
        alpha_ratio = alpha_count / max(1, len(candidate))
        if word_count < 4 or word_count > 20:
            continue
        if candidate.count(",") >= 2:
            continue
        if re.search(r"[\[\]{}()†*?]", candidate):
            continue
        score = float(word_count) * 2.0 + alpha_ratio
        score += 0.8
        if "," in candidate:
            score -= 1.5
        if candidate.isupper():
            score += 0.5
        if line_index == 0:
            score += 1.5
        elif line_index <= 2:
            score += 1.0
        if any(token.isupper() and len(token) > 1 for token in candidate.split()):
            score += 0.2
        scored.append((score, candidate))

    if not scored:
        return ""
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def _extract_abstract_head(header_excerpt: str) -> str:
    return _extract_section_body_from_markdown(
        header_excerpt,
        start_markers=ABSTRACT_SECTION_MARKERS,
        stop_markers=SECTION_BODY_STOP_MARKERS + ABSTRACT_SECTION_MARKERS,
        max_chars=None,
    )


def _keyword_phrase_allowed(phrase: str) -> bool:
    normalized = re.sub(r"\s+", " ", str(phrase or "")).strip().casefold()
    if not normalized:
        return False
    if normalized in KEYWORD_GENERIC_STOPWORDS:
        return False
    if any(marker in normalized for marker in ("http", "www", "doi", "vol", "volume", "issue", "copyright")):
        return False
    if any(ch in normalized for ch in ".!?"):
        return False
    tokens = normalized.split()
    if len(tokens) > 5:
        return False
    if len(tokens) == 1 and not re.search(r"[A-Z0-9-]", phrase) and len(normalized) < 4:
        return False
    if all(token in KEYWORD_GENERIC_STOPWORDS for token in tokens):
        return False
    return True


def _split_keyword_fragments(raw_text: str) -> list[str]:
    fragments = re.split(r"[;,/|]+|\s+\bdan\b\s+|\s+\band\b\s+", str(raw_text or ""), flags=re.IGNORECASE)
    cleaned: list[str] = []
    for fragment in fragments:
        candidate = re.sub(r"\s+", " ", fragment or "").strip(" \t\r\n-–—:;,.")
        if candidate:
            cleaned.append(candidate)
    return cleaned


_EXPLICITLY_MISSING_METADATA_VALUES = frozenset(
    {
        "",
        "empty",
        "missing",
        "none",
        "not specified",
        "information not available",
        "informasi tidak tersedia",
        "tidak disebutkan",
        "tidak ada",
    }
)


def _is_explicitly_missing_metadata(value: str) -> bool:
    normalized = re.sub(r"[\s_]+", " ", str(value or "")).strip().casefold()
    normalized = normalized.strip("[](){}")
    return normalized in _EXPLICITLY_MISSING_METADATA_VALUES


def _extract_metadata_fields_from_source_text(source_text: str) -> dict[str, Any]:
    source_text = str(source_text or "")
    lines = [line.rstrip() for line in source_text.splitlines()]
    front_matter_lines = lines[:250] if len(lines) > 250 else lines
    front_matter_text = "\n".join(front_matter_lines)
    abstract_idx = _extract_first_marker_index(front_matter_lines, ABSTRACT_SECTION_MARKERS)
    keyword_search_text = "\n".join(
        front_matter_lines[abstract_idx + 1 : min(len(front_matter_lines), abstract_idx + 80)]
        if abstract_idx is not None
        else front_matter_lines[:80]
    )
    keyword_section_text = _extract_section_body_from_markdown(
        keyword_search_text,
        start_markers=KEYWORD_SECTION_MARKERS,
        stop_markers=SECTION_BODY_STOP_MARKERS + ABSTRACT_SECTION_MARKERS,
        max_chars=1200,
    )
    explicit_candidates = _split_keyword_fragments(keyword_section_text)
    explicit_keywords = normalize_keywords(
        [
            _clean_metadata_text(candidate)
            for candidate in explicit_candidates
            if _keyword_phrase_allowed(candidate)
            and not _is_explicitly_missing_metadata(candidate)
        ]
    )
    title_anchor = _clean_metadata_text(_extract_title_anchor(front_matter_text))
    abstract_head = _clean_metadata_text(_extract_abstract_head(front_matter_text))
    combined_keywords = normalize_keywords(explicit_keywords)
    return {
        "title_anchor": title_anchor,
        "abstract_head": abstract_head,
        "explicit_keywords": explicit_keywords,
        "keyword_candidates": combined_keywords,
    }


def _extract_title_from_global_head(global_head: str) -> str:
    return _clean_metadata_text(_extract_title_anchor(global_head))


def _extract_abstract_from_global_head(global_head: str) -> str:
    abstract_head = _clean_metadata_text(_extract_abstract_head(global_head))
    if abstract_head:
        return abstract_head
    # ponytail: fallback to the first compacted sentences when the document omits
    # an explicit abstract marker; this keeps metadata usable without inventing new content.
    return _clean_metadata_text(compact_context_text(global_head, max_sentences=2, max_chars=900))


def _extract_keywords_from_global_head(global_head: str) -> list[str]:
    bundle = _extract_metadata_fields_from_source_text(global_head)
    keywords = list(bundle.get("explicit_keywords", []) or [])
    return normalize_keywords([_clean_metadata_text(keyword) for keyword in keywords])


def build_keyword_source_bundle(header_excerpt: str, *, global_head: str = "") -> dict[str, Any]:
    header_excerpt = str(header_excerpt or "")
    global_head = str(global_head or "")

    def section_value(
        source: str,
        aliases: set[str],
        *,
        preserve_separators: bool = False,
    ) -> str:
        lines = str(source or "").splitlines()
        for index, line in enumerate(lines):
            heading = re.match(r"^\s*#{1,6}\s*(?P<rest>.*)$", line)
            if not heading:
                continue
            rest = heading.group("rest").strip()
            if re.search(r"[:：]", rest):
                label_text, inline_body = re.split(r"[:：]", rest, maxsplit=1)
            else:
                label_text, inline_body = rest, ""
            label = _normalize_section_heading(label_text)
            if label not in aliases:
                continue
            values = [inline_body.strip()] if inline_body.strip() else []
            for continuation in lines[index + 1 :]:
                if re.match(r"^\s*#{1,6}\s+", continuation):
                    break
                if continuation.strip():
                    values.append(continuation.strip())
            joined = re.sub(r"\s+", " ", "\n".join(values)).strip()
            return joined if preserve_separators else _clean_metadata_text(joined)
        return ""

    def source_bundle(source: str) -> dict[str, Any]:
        title = section_value(source, {"title", "judul", "title alternate", "alternate title"})
        abstract = section_value(source, {"abstract", "abstrak", "abstraksi", "abstrack", "abstraction"})
        keyword_body = section_value(
            source,
            {
                "keyword",
                "keywords",
                "key word",
                "key words",
                "kata kunci",
                "kata kata kunci",
                "kata-kata kunci",
                "index terms",
                "k eywords",
            },
            preserve_separators=True,
        )
        if _is_explicitly_missing_metadata(keyword_body):
            keyword_body = ""
        keyword_anchor_re = re.compile(
            r"(?im)^\s*(?:#{1,6}\s*)?(?:keywords?|key\s*words?|k\s*eywords|"
            r"kata(?:[-\s]+kata)?\s+kunci|index\s+terms?)\s*[:：\-–—]?\s*"
        )
        explicit: list[str] = []
        if keyword_body and keyword_anchor_re.search(source):
            explicit = [
                _clean_metadata_text(item)
                for item in _split_keyword_fragments(keyword_body)
                if _keyword_phrase_allowed(item)
                and not _is_explicitly_missing_metadata(item)
            ]
            explicit = normalize_keywords(explicit)
        if not title:
            title = _extract_title_from_global_head(source)
        if not abstract:
            abstract = _extract_abstract_head(source)
        return {
            "title_anchor": title,
            "abstract_head": abstract,
            "explicit_keywords": explicit,
        }

    primary_bundle = source_bundle(header_excerpt)
    fallback_bundle = source_bundle(global_head) if global_head else {}

    title_anchor = primary_bundle.get("title_anchor", "") if primary_bundle else ""
    title_source = "primary"
    if not title_anchor and fallback_bundle:
        title_anchor = fallback_bundle.get("title_anchor", "")
        title_source = "global_head" if title_anchor else "empty"

    abstract_head = primary_bundle.get("abstract_head", "") if primary_bundle else ""
    abstract_source = "primary"
    if not abstract_head and fallback_bundle:
        abstract_head = fallback_bundle.get("abstract_head", "")
        abstract_source = "global_head_fallback" if abstract_head else "empty"

    explicit_keywords = list(primary_bundle.get("explicit_keywords", []) or []) if primary_bundle else []
    keyword_source = "primary"
    if not explicit_keywords and fallback_bundle:
        explicit_keywords = list(fallback_bundle.get("explicit_keywords", []) or [])
        keyword_source = "global_head" if explicit_keywords else "MISSING"
    if not explicit_keywords:
        keyword_source = "MISSING"

    explicit_keywords = normalize_keywords(explicit_keywords)
    combined_keywords = list(explicit_keywords)
    language_profile = infer_metadata_language_profile(
        title_anchor,
        abstract_head,
        explicit_keywords,
        combined_keywords,
    )

    block_lines = ["--- SOURCE KEYWORD ANCHORS ---"]
    block_lines.append(f"Title anchor: {title_anchor if title_anchor else '_Empty_'} [{title_source}]")
    block_lines.append(f"Abstract head: {abstract_head if abstract_head else '_Empty_'} [{abstract_source}]")
    block_lines.append(
        f"Explicit keywords: {', '.join(explicit_keywords) if explicit_keywords else '_Empty_'} [{keyword_source}]"
    )
    block_lines.append("Parser keyword policy: explicit/recovered source only; absent or ambiguous => MISSING")
    block_lines.append(
        "Metadata language profile: "
        f"{language_profile['document_language']} / {language_profile['dominant_language']} "
        f"(title={language_profile['title_language']}, abstract={language_profile['abstract_language']}, "
        f"keywords={language_profile['keywords_language']}, confidence={language_profile['language_confidence']})"
    )

    return {
        "title_anchor": title_anchor,
        "title_source": title_source,
        "abstract_head": abstract_head,
        "abstract_source": abstract_source,
        "explicit_keywords": explicit_keywords,
        "keyword_source": keyword_source,
        "keyword_candidates": combined_keywords,
        "metadata_language_profile": language_profile,
        "keyword_source_block": "\n".join(block_lines),
    }


def merge_parser_metadata_into_extraction(
    extraction_result: dict[str, Any],
    keyword_source_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Keep parser-owned title and keywords as the deterministic final metadata."""
    normalized = dict(extraction_result or {})
    parser_keywords = list(keyword_source_bundle.get("explicit_keywords", []) or [])
    llm_metadata = dict(normalized.get("metadata") or {})
    llm_keywords = normalize_keywords(llm_metadata.get("keywords", []))
    keywords = normalize_keywords(parser_keywords) if parser_keywords else llm_keywords
    parser_title = str(keyword_source_bundle.get("title_anchor", "") or "").strip()
    llm_title = str(llm_metadata.get("title", "") or "").strip()
    title = parser_title or llm_title
    title_provenance = (
        "PARSER_SOURCE"
        if parser_title
        else ("LLM_INFERRED" if llm_title else "MISSING")
    )
    keyword_provenance = (
        "PARSER_SOURCE"
        if parser_keywords
        else ("LLM_INFERRED" if llm_keywords else "MISSING")
    )
    normalized["metadata"] = {
        "title": title,
        "title_provenance": title_provenance,
        "keywords": keywords,
        "keywords_provenance": keyword_provenance,
    }
    return normalized


def compact_context_text(text: str, *, max_sentences: int = 4, max_chars: int = 2000) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    selected: list[str] = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        selected.append(sentence)
        if len(selected) >= max_sentences:
            break
    compacted = " ".join(selected) if selected else cleaned
    if len(compacted) > max_chars:
        compacted = compacted[: max_chars - 1].rstrip() + "…"
    return compacted


CORE_PILLAR_CONTEXT_LIMITS: dict[str, tuple[int, int]] = {
    "background": (7, 2600),
    "methodology": (8, 3000),
    "objective": (6, 2400),
}


def compact_pillar_context_text(pillar: str, text: str) -> str:
    max_sentences, max_chars = CORE_PILLAR_CONTEXT_LIMITS.get(pillar, (4, 2000))
    return compact_context_text(text, max_sentences=max_sentences, max_chars=max_chars)


def strip_noise_sections(text: str) -> str:
    lines = [line.rstrip() for line in str(text or "").splitlines()]
    kept_lines: list[str] = []
    for line in lines:
        lowered = line.casefold().strip()
        if lowered and any(marker in lowered for marker in NOISE_SECTION_MARKERS):
            break
        kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def markdown_quote_block(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    quoted_lines = []
    for line in cleaned.splitlines():
        stripped = line.rstrip()
        quoted_lines.append(f"> {stripped}" if stripped else ">")
    return "\n".join(quoted_lines)


def metadata_field_value(metadata_fields: dict[str, Any] | None, family: str) -> str:
    fields = (metadata_fields or {}).get("fields", [])
    for field in fields:
        if not isinstance(field, dict) or field.get("family") != family:
            continue
        value = field.get("value")
        if isinstance(value, (list, tuple)):
            value = "; ".join(str(item) for item in value)
        cleaned = _clean_metadata_text(str(value or ""))
        if cleaned and cleaned.casefold() not in {"[missing]", "missing", "_empty_"}:
            return cleaned
    return ""


def render_metadata_context_markdown(
    keyword_source_bundle: dict[str, Any],
    *,
    resolved_title: str = "",
    alternate_title: str | None = None,
) -> str:
    title_anchor = _clean_metadata_text(
        resolved_title
        or keyword_source_bundle.get("title_anchor")
        or keyword_source_bundle.get("title", "")
    )
    abstract_head = _clean_metadata_text(keyword_source_bundle.get("abstract_head") or keyword_source_bundle.get("abstract", ""))
    explicit_keywords = [
        _clean_metadata_text(item)
        for item in (keyword_source_bundle.get("explicit_keywords") or keyword_source_bundle.get("keywords", []) or [])
        if _clean_metadata_text(item)
    ]
    alternate = _clean_metadata_text(alternate_title or "")
    if alternate and alternate.casefold() == title_anchor.casefold():
        alternate = ""
    lines = ["## Metadata"]
    lines.append(f"- Title: {title_anchor if title_anchor else '_Empty_'}")
    if alternate_title is not None:
        lines.append(f"- Alternate Title: {alternate if alternate else '_Empty_'}")
    lines.append(f"- Abstract: {abstract_head if abstract_head else '_Empty_'}")
    lines.append(f"- Keywords: {', '.join(explicit_keywords) if explicit_keywords else '_Empty_'}")
    return "\n".join(lines)


def render_excerpt_context_markdown(title: str, text: str, *, max_chars: int = 2200) -> str:
    cleaned = strip_noise_sections(text)
    if not cleaned:
        return ""
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return f"## {title}\n\n{markdown_quote_block(cleaned)}"


def compose_stuffed_context_sections(
    *,
    metadata_context: str,
    retrieval_output_context: str,
    optional_tail_context: str,
) -> str:
    sections = [metadata_context]
    if str(retrieval_output_context or "").strip():
        sections.append(f"## Retrieval Output\n\n{retrieval_output_context.strip()}")
    if optional_tail_context:
        sections.append(optional_tail_context)
    return "\n\n---\n\n".join(section for section in sections if str(section or "").strip())


def flatten_retrieval_output_context(
    pillar_contexts: list[str],
    selected_parent_texts: list[str],
) -> str:
    source_sections = list(pillar_contexts or [])
    if not source_sections and selected_parent_texts:
        source_sections = [text for text in selected_parent_texts if str(text or "").strip()]
    flattened_sections: list[str] = []
    for section in source_sections:
        cleaned = str(section or "").strip()
        if not cleaned:
            continue
        lines = cleaned.splitlines()
        body_lines: list[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("## ") or stripped.startswith("### "):
                continue
            body_lines.append(line)
        body = "\n".join(body_lines).strip()
        if body:
            flattened_sections.append(body)
    return "\n\n---\n\n".join(flattened_sections)


def build_retrieval_debug_markdown(
    *,
    file_name: str,
    metadata_context: str,
    retrieval_output_context: str,
    global_tail_context: str,
    stuffed_context: str,
) -> str:
    sections = [
        f"# Retrieval Debug — {file_name}",
        "## Metadata Context",
        metadata_context or "_Empty_",
        "## Retrieval Output",
        retrieval_output_context or "_Empty_",
        "## Optional Tail",
        global_tail_context or "_Empty_",
        "## Stuffed Context",
        stuffed_context or "_Empty_",
    ]
    return "\n\n".join(sections).strip() + "\n"
