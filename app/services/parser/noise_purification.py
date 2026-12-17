"""Centralized noise purification for academic retrieval.

This module is intentionally standalone so the parser, ingestion branch, and
benchmark tooling can share one deterministic rule set without copying the
same heuristics into multiple files.

The helper is designed for the retrieval branch first:
- keep clean paragraph-like OCR text that likely belongs to the research body
- reject obvious caption, table, masthead, and layout artifacts
- preserve explainability by returning explicit reasons and a numeric score
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from copy import deepcopy

SHORT_TEXT_LIMIT = 24
TABLE_PIPE_LIMIT = 6
LOW_ALPHA_RATIO_LIMIT = 0.45
LOW_ALPHA_RATIO_WITH_SHORT_LINES_LIMIT = 0.55
LAYOUT_LINE_LIMIT = 2
MAX_LAYOUT_TEXT_LENGTH = 600
MAX_RETRIEVAL_HEADING_LEVEL = 3
CHILD_HEADING_CONFIDENCE = 0.80

CAPTION_PREFIXES = (
    "figure ", "fig. ", "fig ", "table ", "tabel ", "gambar ", "gbr ", "grafik ", "diagram ", "chart ", "caption",
)

NOISE_KEYWORDS = (
    "figure", "fig.", "table", "tabel", "gambar", "gbr", "grafik", "diagram", "chart", "caption", "doi", "email", "e-mail",
    "vol.", "volume", "issue", "issn", "jurnal", "journal",  "sumber", "xdataxdiolahxtahun", "independent samples test",
    "levene's", "t-test for equality of means", "equality of means", "equality of variances", "equal variances assumed",
    "equal variances not assumed", "proceedings", "page ", "halaman", "author", "affiliation", "afiliation",
    "correspondence", "korespondensi",
)

BIBLIOGRAPHY_SECTION_MARKERS = (
    "reference", "references", "bibliography", "daftar pustaka", "daftar rujukan", "referensi", "appendix", "lampiran",
    "acknowledgement", "acknowledgements", "acknowledgment",
)

# Substring-level cleanup (as opposed to RETRIEVAL_NOISE_BLOCK_PATTERNS, which drops
# whole lines). These target noise that is often interleaved mid-paragraph with real
# body text on multi-column PDFs, so a whole-line drop would also delete legitimate
# content sitting on the same line.
INLINE_NOISE_SUBSTRING_PATTERNS = (
    # Submission/review date stamps, e.g. "Received: 21-04-2024"
    re.compile(r"(?i)\b(?:received|revised|accepted|published)\s*:\s*\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"),
    # IEEE/Vancouver-style inline citation brackets, e.g. [1], [1,2], [1-3]
    re.compile(r"\[\d{1,3}(?:\s*[-,]\s*\d{1,3})*\]"),
    # APA-style inline citation, e.g. (Smith, 2020) or (Smith et al., 2020) — best
    # effort only; deliberately requires a capitalized name token + 4-digit year to
    # keep false positives on ordinary parenthetical years low.
    re.compile(r"\([A-Z][A-Za-z\.]+(?:\s+et\s+al\.?)?,\s*(?:19|20)\d{2}[a-z]?\)"),
    re.compile(r"(?i)\bdoi\s*:\s*10\.\d{4,9}/[-._;()/:a-z0-9]+"),
)

RETRIEVAL_NOISE_BLOCK_PATTERNS = (
    re.compile(r"(?is)>\s*\*\*\[Teks Gambar Hasil OCR - .*?\]\*\*(?::)?.*?(?=\n\n|\Z)"),
    re.compile(
        r"(?is)\*{0,2}\s*-+\s*Start of picture text\s*-+\s*\*{0,2}(?:<br>)?.*?"
        r"\*{0,2}\s*-+\s*End of picture text\s*-+\s*\*{0,2}(?:<br>)?"
    ),
    re.compile(r"(?im)^\s*!\[[^\]]*\]\([^)]*\)\s*$"),
    re.compile(r"(?im)^.*\|.*\|.*$"),
    re.compile(r"(?im)^\s*(?:e-?mail\s*[:=]|[^\n]*@|korespondensi\s*[:=]|doi\s*[:=]).*$"),
    re.compile(r"(?im)^.*(?:figure|fig\.|table|tabel|gambar|caption).*$"),
    re.compile(r"(?im)^.*(?:gbr\.?|grafik|diagram|chart).*$"),
    re.compile(r"(?im)^.*\(?\s*sumber\s*:\s*.*?(?:tahun|thn)\s*\d{4}\s*\)?\s*$"),
    re.compile(r"(?im)^.*(?:jurnal|journal|issn|volume|vol\.|copyright|research & learning in education|halm?\s*\d+).*$"),
)

STATISTICAL_TABLE_MARKERS = (
    "mean",
    "sd",
    "t-value",
    "p-value",
    "independent samples test",
    "levene's",
    "t-test for equality of means",
    "equality of means",
    "equality of variances",
    "equal variances assumed",
    "equal variances not assumed",
    "sig.",
    "sig ",
    "df",
    "confidence interval",
    "std.",
)


@dataclass(slots=True)
class OCRTextAssessment:
    """Explainable OCR classification result."""

    keep: bool
    score: float
    reasons: list[str]
    normalized_text: str
    char_count: int
    line_count: int
    alpha_ratio: float
    digit_ratio: float
    symbol_ratio: float
    pipe_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "keep": self.keep,
            "score": self.score,
            "reasons": list(self.reasons),
            "normalized_text": self.normalized_text,
            "char_count": self.char_count,
            "line_count": self.line_count,
            "alpha_ratio": self.alpha_ratio,
            "digit_ratio": self.digit_ratio,
            "symbol_ratio": self.symbol_ratio,
            "pipe_count": self.pipe_count,
        }


def normalize_ocr_text(text: str | None) -> str:
    """Normalize OCR text for scoring and filtering."""
    if not text:
        return ""
    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _character_stats(text: str) -> tuple[int, int, int, int, int, float, float, float]:
    char_count = len(text)
    line_count = len([line for line in text.splitlines() if line.strip()])
    alpha_count = sum(1 for ch in text if ch.isalpha())
    digit_count = sum(1 for ch in text if ch.isdigit())
    pipe_count = text.count("|")
    symbol_count = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    denominator = max(char_count, 1)
    alpha_ratio = alpha_count / denominator
    digit_ratio = digit_count / denominator
    symbol_ratio = symbol_count / denominator
    return (
        char_count,
        line_count,
        alpha_count,
        digit_count,
        pipe_count,
        alpha_ratio,
        digit_ratio,
        symbol_ratio,
    )


def _contains_noise_keyword(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in NOISE_KEYWORDS)


def _starts_with_caption_prefix(line: str) -> bool:
    normalized = line.strip().lower()
    return any(normalized.startswith(prefix) for prefix in CAPTION_PREFIXES)


def _looks_like_statistics_table(normalized_text: str, line_count: int, digit_ratio: float) -> bool:
    lowered = normalized_text.lower()
    marker_hits = sum(1 for marker in STATISTICAL_TABLE_MARKERS if marker in lowered)
    if marker_hits >= 3 and line_count >= 8 and digit_ratio >= 0.08:
        return True
    if "independent samples test" in lowered and "levene's" in lowered and "equal variances" in lowered:
        return True
    return False


def _looks_like_chart_block(normalized_text: str, line_count: int, digit_ratio: float) -> bool:
    lowered = normalized_text.lower()
    chart_markers = ("gbr", "grafik", "diagram", "chart")
    marker_hits = sum(1 for marker in chart_markers if marker in lowered)
    if marker_hits == 0:
        return False
    if digit_ratio >= 0.03 and line_count >= 4:
        return True
    if any(token in lowered for token in ("sumbu x", "sumbu y", "frekuensi", "kategori", "distribusi")):
        return True
    return marker_hits >= 2 and line_count >= 2


def _looks_like_chart_axis_line(line: str) -> bool:
    normalized = line.strip()
    if not normalized:
        return False
    lowered = normalized.lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", normalized):
        return True
    if lowered in {"baik", "cukup", "kurang", "sangat baik"}:
        return True
    if lowered.startswith("gbr") or lowered.startswith("grafik"):
        return True
    return False


def _is_chart_context_line(line: str) -> bool:
    lowered = line.strip().lower()
    return any(
        marker in lowered
        for marker in (
            "gbr",
            "grafik",
            "diagram",
            "chart",
            "distribusi",
            "frekuensi",
            "hasil belajar",
            "tabel",
            "matrix",
        )
    )


def score_ocr_text(text: str | None) -> OCRTextAssessment:
    """Score an OCR candidate and decide whether it should stay in retrieval.

    The score is intentionally simple and explainable. It is not a model score;
    it is a heuristic confidence that the text is likely body content.
    """
    normalized = normalize_ocr_text(text)
    if not normalized:
        return OCRTextAssessment(
            keep=False,
            score=0.0,
            reasons=["empty_text"],
            normalized_text="",
            char_count=0,
            line_count=0,
            alpha_ratio=0.0,
            digit_ratio=0.0,
            symbol_ratio=0.0,
            pipe_count=0,
        )

    (
        char_count,
        line_count,
        _alpha_count,
        _digit_count,
        pipe_count,
        alpha_ratio,
        digit_ratio,
        symbol_ratio,
    ) = _character_stats(normalized)

    reasons: list[str] = []
    score = 1.0

    if char_count < SHORT_TEXT_LIMIT:
        reasons.append("too_short")
        score -= 0.45

    if _looks_like_statistics_table(normalized, line_count, digit_ratio):
        reasons.append("statistics_table")
        score -= 0.6

    if _looks_like_chart_block(normalized, line_count, digit_ratio):
        reasons.append("chart_block")
        score -= 0.55

    if pipe_count >= TABLE_PIPE_LIMIT and char_count < MAX_LAYOUT_TEXT_LENGTH:
        reasons.append("table_or_layout_pipe_pattern")
        score -= 0.35

    if line_count <= LAYOUT_LINE_LIMIT and alpha_ratio < LOW_ALPHA_RATIO_LIMIT:
        reasons.append("low_alpha_ratio_short_lines")
        score -= 0.3

    if line_count <= LAYOUT_LINE_LIMIT and alpha_ratio < LOW_ALPHA_RATIO_WITH_SHORT_LINES_LIMIT:
        reasons.append("short_block_low_alpha")
        score -= 0.2

    if _contains_noise_keyword(normalized):
        reasons.append("caption_or_masthead_keyword")
        score -= 0.3

    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    if any(_starts_with_caption_prefix(line) for line in lines):
        reasons.append("caption_prefix")
        score -= 0.35

    if "@" in normalized or "doi" in normalized.lower():
        reasons.append("contact_or_doi_marker")
        score -= 0.25

    if symbol_ratio > 0.25 and alpha_ratio < 0.5:
        reasons.append("symbol_heavy")
        score -= 0.2

    if digit_ratio > 0.35 and alpha_ratio < 0.45:
        reasons.append("digit_heavy")
        score -= 0.15

    if char_count > 0 and normalized.isupper() and char_count < 120:
        reasons.append("short_all_caps")
        score -= 0.3 if char_count < 40 else 0.2

    score = max(0.0, min(1.0, round(score, 3)))
    keep = score >= 0.65 and "too_short" not in reasons and "caption_prefix" not in reasons
    if not keep and "heuristic_reject" not in reasons:
        reasons.append("heuristic_reject")

    return OCRTextAssessment(
        keep=keep,
        score=score,
        reasons=reasons,
        normalized_text=normalized,
        char_count=char_count,
        line_count=line_count,
        alpha_ratio=round(alpha_ratio, 3),
        digit_ratio=round(digit_ratio, 3),
        symbol_ratio=round(symbol_ratio, 3),
        pipe_count=pipe_count,
    )


def should_keep_ocr_text(text: str | None) -> bool:
    """Return True when OCR text is likely informative enough for retrieval."""
    return score_ocr_text(text).keep


# Semantic Markdown builder. Parser calls this path; legacy chunk cleanup still uses
# strip_retrieval_noise() below for compatibility with existing callers.
DIRECT_FAMILY_ALIASES: dict[str, str] = {
    "abstract": "metadata_abstract",
    "abstrak": "metadata_abstract",
    "abstrack": "metadata_abstract",
    "abstraksi": "metadata_abstract",
    "abstraction": "metadata_abstract",
    "a b s t r a c t": "metadata_abstract",
    "keywords": "metadata_keywords",
    "keyword": "metadata_keywords",
    "key word": "metadata_keywords",
    "key words": "metadata_keywords",
    "k eyword": "metadata_keywords",
    "k eywords": "metadata_keywords",
    "k e y w o r d": "metadata_keywords",
    "k e y w o r d s": "metadata_keywords",
    "kata kunci": "metadata_keywords",
    "kata-kata kunci": "metadata_keywords",
    "introduction": "background",
    "pendahuluan": "background",
    "latar belakang": "background",
    "latar belakang / introduction": "background",
    "background": "background",
    "method": "methodology",
    "methods": "methodology",
    "methodology": "methodology",
    "metode": "methodology",
    "metodologi": "methodology",
    "metodologi penelitian": "methodology",
    "metode penelitian": "methodology",
    "metodologi / methods": "methodology",
    "results": "results",
    "result": "results",
    "hasil": "results",
    "hasil penelitian": "results",
    "hasil / results": "results",
    "discussion": "discussion",
    "discussions": "discussion",
    "pembahasan": "discussion",
    "diskusi": "discussion",
    "analisis dan pembahasan": "discussion",
    "analysis and discussion": "discussion",
    "pembahasan / discussion": "discussion",
    "discussion and implications": "discussion",
    "hasil dan pembahasan": "results_discussion",
    "hasil dan pembahasan penelitian": "results_discussion",
    "hasil penelitian dan pembahasan": "results_discussion",
    "hasil dan pembahasan / results and discussion": "results_discussion",
    "hasil dan diskusi": "results_discussion",
    "pembahasan dan hasil": "results_discussion",
    "results and discussion": "results_discussion",
    "results and discussions": "results_discussion",
    "result and discussion": "results_discussion",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
    "conclusion and future work": "conclusion",
    "conclusions and future work": "conclusion",
    "conclusion & future work": "conclusion",
    "conclusion and recommendation": "conclusion",
    "conclusion and recommendations": "conclusion",
    "conclusions and recommendation": "conclusion",
    "conclusions and recommendations": "conclusion",
    "conclusion & recommendation": "conclusion",
    "conclusion & recommendations": "conclusion",
    "kesimpulan dan pekerjaan masa depan": "conclusion",
    "kesimpulan dan pengembangan": "conclusion",
    "concluding remark": "conclusion",
    "concluding remarks": "conclusion",
    "kesimpulan": "conclusion",
    "simpulan": "conclusion",
    "penutup": "conclusion",
    "kesimpulan dan saran": "conclusion",
    "kesimpulan dan rekomendasi": "conclusion",
    "simpulan dan saran": "conclusion",
    "simpulan dan rekomendasi": "conclusion",
    "kesimpulan / saran": "conclusion",
    "penutup dan saran": "conclusion",
    "penutup dan rekomendasi": "conclusion",
    "conclusion and recommendation": "conclusion",
    "kesimpulan / conclusion": "conclusion",
    "concluding remarks": "conclusion",
    "future work": "futurework",
    "future works": "futurework",
    "future research": "futurework",
    "future directions": "futurework",
    "saran": "futurework",
    "pengembangan": "futurework",
    "recommendation": "futurework",
    "recommendations": "futurework",
    "recommendation and future work": "futurework",
    "recommendations and future work": "futurework",
    "saran dan pengembangan": "futurework",
    "limitations and future work": "futurework",
    "batasan dan pengembangan": "futurework",
    "saran / future work": "futurework",
    "related work": "literature_review",
    "related works": "literature_review",
    "literature review": "literature_review",
    "tinjauan pustaka": "literature_review",
    "kajian pustaka": "literature_review",
    "tinjauan literatur": "literature_review",
    "landasan teori": "literature_review",
    "tinjauan teori": "literature_review",
    "tinjauan pustaka / related work": "literature_review",
    "penelitian yang terkait": "literature_review",
    "penelitian terdahulu": "literature_review",
    "references": "references",
    "reference": "references",
    "bibliography": "references",
    "daftar pustaka": "references",
    "daftar rujukan": "references",
    "daftar referensi": "references",
    "pustaka acuan": "references",
    "daftar pustaka dan referensi": "references",
    "daftar pustaka/referensi": "references",
    "references and bibliography": "references",
    "referensi": "references",
    "endnote": "references",
    "endnotes": "references",
    "catatan kaki": "references",
    "catatan akhir": "references",
    "appendix": "appendix",
    "lampiran": "appendix",
    "acknowledgment": "acknowledgment",
    "acknowledgement": "acknowledgment",
    "acknowledgements": "acknowledgment",
    "acknowledgments": "acknowledgment",
    "ucapan terima kasih": "acknowledgment",
    "ucapan terimakasih": "acknowledgment",
}

TERMINAL_CONTENT_FAMILIES = frozenset({"conclusion", "futurework"})
TERMINAL_FAMILIES = frozenset({"references", "appendix"})
TERMINAL_NOISE_FAMILIES = frozenset({"references", "appendix", "acknowledgment"})
DROP_FAMILIES = frozenset({"acknowledgment"})
DROP_HEADING_ALIASES = frozenset({
    "article history", "riwayat artikel", "author information", "authors",
    "author", "penulis", "corresponding author", "funding", "funding statement",
    "declaration", "declarations", "conflict of interest", "ethical approval",
    "pernyataan kontribusi", "author contributions", "recommended citation",
    "suggested citation", "how to cite", "article info", "artikel info",
})

FRONT_MATTER_LABEL_ALIASES = frozenset({
    "article",
    "paper",
    "contact",
    "article information",
    "article metadata",
})

# Context-sensitive final-section labels. They are not global family aliases:
# ``summary`` can be an ordinary subsection in the middle of an article.
CONTEXTUAL_TERMINAL_CONTENT_ALIASES = frozenset({
    "summary",
    "executive summary",
    "final remarks",
    "concluding remarks",
    "concluding remark",
    "general conclusion",
    "final conclusion",
    "findings and conclusion",
    "kesimpulan dan pengembangan",
})

CANONICAL_SECTION_LABELS = {
    "document_title": "Title",
    "background": "Latar Belakang / Introduction",
    "literature_review": "Tinjauan Pustaka / Related Work",
    "methodology": "Metodologi / Methods",
    "results": "Hasil / Results",
    "discussion": "Pembahasan / Discussion",
    "results_discussion": "Hasil dan Pembahasan / Results and Discussion",
    "conclusion": "Kesimpulan / Conclusion",
    "futurework": "Saran / Future Work",
}

SEMANTIC_FAMILIES = frozenset({
    "metadata_abstract", "metadata_keywords", "background", "literature_review",
    "methodology", "results", "discussion", "results_discussion", "conclusion", "futurework",
})

FRONT_MATTER_NOISE_RE = re.compile(
    r"(?i)\b(?:issn|e-?issn|p-?issn|volume|vol\.?|issue|doi|copyright|publisher|"
    r"jurnal|journal|article\s+info|artikel\s+info|"
    r"corresponding\s+author|email|received|accepted|published|submitted|revised|"
    r"diterima|disetujui|diterbitkan|riwayat\s+artikel|article\s+history|alamat|"
    r"address|halaman|page)\b|https?://|www\."
)

_PICTURE_TEXT_RE = re.compile(
    r"(?is)(?:start|end)\s+of\s+picture\s+text|teks\s+gambar\s+hasil\s+ocr"
)

_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?:\d+[.)]|\d+(?:\.\d+)+)\s+",
    flags=re.IGNORECASE,
)
_ENUMERATOR_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+){0,5})(?:[.)]\s*|\s+)|"
    r"(?:[ivxlcdm]+)\s*(?:[.)]\s*|\s+(?=(?-i:[A-Z])))|"
    r"(?:[a-z])\s*[.)]\s*)",
    flags=re.IGNORECASE,
)
_METADATA_LABEL_PATTERN = (
    r"a\s+b\s+s\s+t\s+r\s+a\s+c\s+t"
    r"|abstract|abstrak|abstrack|abstraksi|abstraction"
    r"|keywords?|key\s+words?"
    r"|k\s*e\s*y\s*w\s*o\s*r\s*d\s*s?"
    r"|kata(?:[-\s]+kata)?\s+kunci"
    r"|article\s+hist(?:ory|osry)|riwayat\s+artikel"
)
_INLINE_METADATA_RE = re.compile(
    rf"^\s*[*_`#]*(?P<label>{_METADATA_LABEL_PATTERN})[*_`#]*"
    r"\s*(?:[:：.\-−‑–—])\s*(?P<body>.+)$",
    flags=re.IGNORECASE,
)
_METADATA_LABEL_RE = re.compile(
    rf"(?m)(?<![A-Za-z])(?P<decor>[*_`#]*)[ \t]*"
    rf"(?P<label>{_METADATA_LABEL_PATTERN})"
    r"[ \t]*[*_`#]*[ \t]*(?P<separator>[:：.\-−‑–—]|(?=\s+(?:[A-Z]|[*_`#])))",
    flags=re.IGNORECASE | re.MULTILINE,
)
_METADATA_SEPARATOR_CHARS = frozenset(":：.-−‑–—")
_METADATA_SECTION_CUTOFF_RE = re.compile(
    r"(?im)(?<!\w)(?P<marker>"
    r"(?:#{1,6}\s+)?(?:(?:\d+(?:\.\d+)*)|[ivxlcdm]+|[a-z])\s*[.)]\s*"
    r"(?:pendahuluan|introduction|latar\s+belakang|background|"
    r"metode(?:\s+penelitian)?|method(?:s|ology)?|methodology|"
    r"hasil(?:\s+dan\s+pembahasan)?|results?|"
    r"pembahasan|discussion|"
    r"kesimpulan(?:\s+dan\s+saran)?|simpulan|conclusion(?:s)?|"
    r"saran|future\s+work|references?|daftar\s+pustaka|appendix|lampiran)\b|"
    r"#{1,6}\s+(?:pendahuluan|introduction|latar\s+belakang|background|"
    r"metode(?:\s+penelitian)?|method(?:s|ology)?|methodology|"
    r"hasil(?:\s+dan\s+pembahasan)?|results?|pembahasan|discussion|"
    r"kesimpulan(?:\s+dan\s+saran)?|simpulan|conclusion(?:s)?|"
    r"saran|future\s+work|references?|daftar\s+pustaka|appendix|lampiran)\b)"
)
_CITATION_METADATA_RE = re.compile(
    r"(?i)^\s*(?:sitasi|citation|suggested\s+citation|how\s+to\s+cite)\s*[:：-]"
)
_LICENSE_BOILERPLATE_RE = re.compile(
    r"(?i)\b(?:open\s+access|creative\s+commons|cc\s+by(?:-[a-z]+)*|"
    r"all\s+rights\s+reserved|personal\s+use\s+permitted|license)\b"
)
_CITATION_METADATA_RE = re.compile(
    r"(?i)^\s*(?:sitasi|citation|suggested\s+citation|how\s+to\s+cite)\s*[:：-]"
)
_LICENSE_BOILERPLATE_RE = re.compile(
    r"(?i)\b(?:open\s+access|creative\s+commons|cc\s+by(?:-[a-z]+)*|all\s+rights\s+reserved|personal\s+use\s+permitted|license)\b"
)
_HTML_TABLE_START_RE = re.compile(r"^\s*<table\b", flags=re.IGNORECASE)
_HTML_TABLE_END_RE = re.compile(r"</table>\s*$", flags=re.IGNORECASE)
_IMAGE_RE = re.compile(r"^\s*!\[[^\]]*\]\([^)]*\)\s*$")
_OCR_IMAGE_RE = re.compile(r"^\s*>\s*\*{0,3}\[Teks Gambar Hasil OCR\b", flags=re.IGNORECASE)
_CAPTION_RE = re.compile(
    r"^\s*(?:figure|fig\.?|table|tabel|gambar|gbr\.?|grafik|diagram|chart)\s*"
    r"(?:\d+|[ivxlcdm]+)[\s.:]",
    flags=re.IGNORECASE,
)
_PAGE_NUMBER_RE = re.compile(r"^(?:\d+|[ivxlcdm]+)$", flags=re.IGNORECASE)
_PAGE_FOOTER_RE = re.compile(r"(?i)^(?:[A-Za-z][A-Za-z.\s-]{2,80}\s*\|\s*)?\d{1,4}$")
_REFERENCE_ENTRY_RE = re.compile(
    r"^(?:(?:\[\d{1,3}\]|\d{1,3}[.)])\s+|[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,5}[,.:])"
    r".+(?:\b(?:19|20)\d{2}[a-z]?\b|\bdoi\b|https?://|www\.|\bvol\.?\b|\bpp\.?\b)",
    flags=re.IGNORECASE,
)


@dataclass(slots=True)
class SemanticBlock:
    page_index: int
    ordinal: int
    kind: str
    source_text: str
    normalized_text: str
    heading_level: int | None = None
    heading_lexeme: str | None = None
    direct_family: str | None = None
    effective_family: str | None = None
    family_source: str | None = None
    role: str = "keep"
    drop_reasons: list[str] = field(default_factory=list)
    page_edge: bool = False
    source_depth: int | None = None
    projected_level: int | None = None
    heading_confidence: float = 0.0
    semantic_roles: tuple[str, ...] = ()
    structural_marker: str | None = None
    terminal_confidence: float = 0.0


@dataclass(slots=True)
class SemanticBuildResult:
    retrieval_markdown: str
    blocks: list[SemanticBlock]
    terminal_reason: str | None = None
    terminal_family: str | None = None
    terminal_marker: str | None = None
    terminal_ordinal: int | None = None
    terminal_recovery_used: bool = False
    terminal_recovery_target: int | None = None
    title_unresolved: bool = False


@dataclass(slots=True)
class _AcceptedHeading:
    level: int
    family: str
    source_depth: int = 1
    ordinal: int = -1
    has_content: bool = False


@dataclass(slots=True)
class _MetadataEntry:
    ordinal: int
    raw_label: str
    family: str
    body: str
    body_signature: str
    language: str = "unknown"
    source_kind: str = "explicit"
    confidence: str = "high"
    recovery_reason: str | None = None

@dataclass(slots=True)
class _RecoveredMetadata:
    # Keep source labels. Family remains lookup-only; it must not collapse
    # Indonesian and English metadata into one rendered section.
    entries_by_ordinal: dict[int, list[_MetadataEntry]] = field(default_factory=dict)
    consumed_ordinals: set[int] = field(default_factory=set)
    families_by_ordinal: dict[int, list[str]] = field(default_factory=dict)
    empty_families: set[str] = field(default_factory=set)
    residual_by_ordinal: dict[int, str] = field(default_factory=dict)


def _strip_outer_markdown(text: str) -> str:
    value = str(text or "").strip()
    value = re.sub(r"^#{1,6}\s+", "", value)
    # PDF-to-Markdown often mixes nested emphasis markers around one heading.
    # Remove markup globally; this helper is used for semantic comparison, not
    # for retention Markdown rendering.
    value = re.sub(r"[*_`]+", "", value)
    return re.sub(r"\s+", " ", value).strip()


def _normalize_retrieval_markup(text: str) -> str:
    lines = []
    for raw_line in str(text or "").replace("<br>", "\n").splitlines():
        line = re.sub(r"[*_`]+", "", raw_line).strip()
        if re.match(r"^\s*\*\s+", line):
            line = re.sub(r"^\s*\*\s+", "- ", line)
        if line:
            lines.append(line)
    return "\n".join(lines).strip()


def _compact_spaced_heading_prefix(value: str) -> str:
    previous = None
    while previous != value:
        previous = value
        value = re.sub(r"(?<![A-Za-z])([A-Za-z])\s+(?=[A-Za-z]{3,}\b)", r"\1", value)
    return value


def _compact_spaced_heading_label(value: str) -> str:
    """Normalize OCR letter-spacing only for short heading-like labels."""
    compacted = _compact_spaced_heading_prefix(value)
    tokens = compacted.split()
    if 4 <= len(tokens) <= 24 and all(
        len(token) == 1 and token.isalpha() and token.isupper()
        for token in tokens
    ):
        return "".join(tokens)
    return compacted


def normalize_semantic_heading(text: str | None) -> str:
    """Normalize a heading only for exact family lookup; renderer keeps source lexeme."""
    value = _strip_outer_markdown(str(text or ""))
    value = _ENUMERATOR_RE.sub("", value).strip()
    # PDF extraction may split the first character of a word in all-caps
    # headings (for example ``R EFERENCES`` or ``C ONCLUSION``). Compact only
    # that generic one-letter prefix; the source label remains unchanged.
    value = _compact_spaced_heading_label(value)
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"[.:：]\s*$", "", value).strip()
    return value.casefold()


def _heading_lexeme(text: str) -> str:
    return _strip_outer_markdown(text).strip()


def _detect_structural_section_marker(text: str | None) -> tuple[str, str] | None:
    """Detect terminal/drop section markers at block start, not lexical mentions."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return None
    first_line = raw.split("\n", 1)[0].strip()
    candidate = re.sub(r"^#{1,6}\s+", "", first_line)
    candidate = _ENUMERATOR_RE.sub("", candidate).strip()
    markup_candidate = candidate
    explicit_heading = bool(re.match(r"^#{1,6}\s+", first_line))
    plain = re.sub(r"[*_`]+", "", candidate).strip()
    plain = re.sub(r"\s+", " ", plain)
    plain = _compact_spaced_heading_label(plain)
    normalized = re.sub(r"[.:：]\s*$", "", plain).casefold()
    if normalized in DROP_HEADING_ALIASES:
        return "acknowledgment", plain
    direct = DIRECT_FAMILY_ALIASES.get(normalized)
    if direct in DROP_FAMILIES:
        return direct, plain
    # Exact terminal marker line or emphasized marker followed by reference content.
    # Do not return ``(None, text)`` for ordinary paragraphs; callers treat any
    # tuple as structural and may drop valid body content.
    if direct in TERMINAL_FAMILIES and (plain == normalized or plain.casefold() == normalized):
        if (
            normalized in {"references", "appendix"}
            and not explicit_heading
            and plain == plain.casefold()
        ):
            # A lone lowercase terminal word without a Markdown heading marker
            # is frequently a bold table-cell label in native layout output.
            return None
        return direct, plain
    for alias, family in sorted(DIRECT_FAMILY_ALIASES.items(), key=lambda item: -len(item[0])):
        if family != "references":
            continue
        if plain.casefold().startswith(f"{alias} "):
            remainder = plain[len(alias):].strip(" \t:：-–—")
            if remainder and _looks_like_reference_entry(remainder):
                return family, alias
    endnote_marker = re.match(
        r"^\s*(?:endnotes?|catatan\s+kaki|catatan\s+akhir)\s*[:：-]",
        plain,
        flags=re.IGNORECASE,
    )
    if endnote_marker:
        return "references", plain[:endnote_marker.end()].rstrip(":：-–— ")
    for alias, family in sorted(DIRECT_FAMILY_ALIASES.items(), key=lambda item: -len(item[0])):
        if family not in TERMINAL_FAMILIES:
            continue
        pattern = re.compile(
            rf"^\s*(?:[*_`]+\s*)?{re.escape(alias)}"
            rf"(?:\s*[*_`]+)?(?:\s*[:：]|\s*$)",
            flags=re.IGNORECASE,
        )
        match = pattern.match(candidate)
        if match:
            remainder = candidate[match.end():].strip()
            emphasized = bool(re.match(r"^\s*[*_`]+", candidate))
            if not remainder or emphasized or remainder.startswith((":", "：", "-", "–", "—")):
                return family, _normalize_retrieval_markup(match.group(0)).rstrip(":：-–— ")

        # Some PDF extractors join an emphasized terminal marker and its first
        # bibliography entry into one paragraph, for example:
        # ``**DAFTAR PUSTAKA** Example Author, A. (2024). ...``.
        # Accept only an emphasized reference marker followed by reference-like
        # content. This keeps lexical text such as ``**Appendix** A`` and
        # ``reference architecture`` out of terminal handling.
        inline_pattern = re.compile(
            rf"^\s*(?P<open>[*_`]+)\s*{re.escape(alias)}\s*"
            rf"(?P<close>[*_`]+)(?P<remainder>.*)$",
            flags=re.IGNORECASE,
        )
        inline_match = inline_pattern.match(markup_candidate)
        if inline_match and family == "references":
            remainder = inline_match.group("remainder").strip(" \t:：-–—")
            if remainder and _looks_like_reference_entry(remainder):
                return family, _normalize_retrieval_markup(alias)
    return None


def _source_depth(text: str, default: int = 1) -> int:
    normalized = _strip_outer_markdown(text)
    enumerator = re.match(r"^(\d+(?:\.\d+)*)(?:\s*[.)]|\s+)", normalized)
    if enumerator:
        return min(MAX_RETRIEVAL_HEADING_LEVEL, len(enumerator.group(1).split(".")))
    roman_or_letter = re.match(
        r"^(?:[ivxlcdm]+\s*(?:[.)]\s+|\s+(?=(?-i:[A-Z])))|[a-z]\s*[.)]\s+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if roman_or_letter:
        return 1
    match = _MARKDOWN_HEADING_RE.match(text.strip())
    if match:
        return min(MAX_RETRIEVAL_HEADING_LEVEL, max(1, len(match.group(1)) - 1))
    return min(MAX_RETRIEVAL_HEADING_LEVEL, max(1, default))


def _has_top_level_section_marker(text: str | None) -> bool:
    """Return True for a source-level Roman/decimal section marker."""
    value = _strip_outer_markdown(str(text or ""))
    return bool(re.match(
        r"^(?:[IVXLCDM]+\s*(?:[.)]\s+\S|\s+(?=(?-i:[A-Z]))\S)|"
        r"\d+\s*(?:[.)]\s+\S|\s+(?=(?-i:[A-Z]))\S))",
        value,
        flags=re.IGNORECASE,
    ))


def _looks_like_ocr_top_level_heading(text: str | None) -> bool:
    """Accept only uppercase-like bare numeric headings from layout OCR."""
    value = _strip_outer_markdown(str(text or ""))
    match = re.match(r"^\s*\d{1,2}\s+(?P<label>.+)$", value)
    if not match:
        return False
    label = match.group("label")
    letters = [character for character in label if character.isalpha()]
    if len(label.split()) > 18 or len(letters) < 4:
        return False
    return sum(character.isupper() for character in letters) / len(letters) >= 0.72


def _has_roman_section_marker(text: str | None) -> bool:
    """Return True for Roman article-level section labels."""
    value = _strip_outer_markdown(str(text or ""))
    return bool(re.match(
        r"^(?:[IVXLCDM]{2,}|[IVX])\s*(?:[.)]\s+\S|\s+(?=(?-i:[A-Z]))\S)",
        value,
        flags=re.IGNORECASE,
    ))


def _has_section_enumerator(text: str | None) -> bool:
    """Recognize numeric, Roman, and letter section prefixes."""
    value = _strip_outer_markdown(str(text or ""))
    return bool(re.match(
        r"^(?:\d+(?:\.\d+)*\s*[.)]\s+\S|"
        r"[IVXLCDM]+\s*(?:[.)]\s+\S|\s+(?=(?-i:[A-Z]))\S)|"
        r"[A-Z]\s*[.)]\s+\S)",
        value,
        flags=re.IGNORECASE,
    ))


def _contextual_terminal_content_family(
    block: SemanticBlock,
    block_index: int,
    blocks: list[SemanticBlock],
) -> str | None:
    """Recognize generic final-section labels only near the article tail."""
    normalized = normalize_semantic_heading(block.source_text)
    if normalized not in CONTEXTUAL_TERMINAL_CONTENT_ALIASES:
        return None
    if block.kind != "heading" and not _looks_like_standalone_heading(block):
        return None
    if block_index < max(1, int(len(blocks) * 0.45)):
        return None
    following = blocks[block_index + 1:block_index + 4]
    if not any(item.kind in {"paragraph", "equation"} for item in following):
        return None
    return "conclusion"


def _resolve_heading_family(
    block: SemanticBlock,
    block_index: int,
    blocks: list[SemanticBlock],
) -> tuple[str | None, str | None]:
    """Resolve direct and context-sensitive section families once.

    A contextual terminal alias such as ``Summary`` is intentionally not a
    global alias.  Both the preview pass and the commit pass must nevertheless
    use the same decision, otherwise the terminal state sees a conclusion while
    the rendered heading falls back to ``unknown``.
    """
    normalized = normalize_semantic_heading(block.source_text)
    direct = DIRECT_FAMILY_ALIASES.get(normalized)
    if direct is not None:
        return direct, "direct"
    contextual = _contextual_terminal_content_family(block, block_index, blocks)
    if contextual is not None:
        return contextual, "contextual_terminal"
    return None, None

def _semantic_roles(family: str | None, combined_conclusion: bool = False) -> tuple[str, ...]:
    if family == "results_discussion":
        return ("results", "discussion")
    if family == "conclusion" and combined_conclusion:
        return ("conclusion", "futurework")
    if family == "conclusion":
        return ("conclusion",)
    if family in SEMANTIC_FAMILIES:
        return (family,)
    return ()

def _heading_confidence(block: SemanticBlock, direct: str | None, active_family: str | None) -> float:
    if direct in SEMANTIC_FAMILIES:
        return 1.0
    text = _strip_outer_markdown(block.source_text)
    if block.kind not in {"heading", "paragraph"} or not active_family:
        return 0.0
    if block.kind == "paragraph" and not _has_section_enumerator(text):
        return 0.0
    if _REFERENCE_ENTRY_RE.match(text) or text.endswith((".", ";", "?", "!")):
        return 0.0
    if len(text) <= 100 and len(text.split()) <= 12:
        return 0.85
    return 0.45

def _projected_heading_level(
    direct: str | None,
    source_depth: int,
    active_family: str | None,
    confidence: float,
    *,
    explicit_peer: bool = False,
) -> int | None:
    if source_depth >= 2:
        return 3
    if explicit_peer:
        return 2
    if direct in SEMANTIC_FAMILIES:
        return 2
    if active_family and confidence >= CHILD_HEADING_CONFIDENCE:
        return 3
    return None


_SECTION_ROOT_GROUPS = {
    "introduction": "introduction",
    "background": "introduction",
    "literature_review": "literature_review",
    "methodology": "methodology",
    "results": "results_discussion",
    "discussion": "results_discussion",
    "results_discussion": "results_discussion",
    "conclusion": "conclusion",
    "futurework": "conclusion",
}


def _same_section_root_family(
    family: str | None,
    rendered_families: set[str],
) -> bool:
    group = _SECTION_ROOT_GROUPS.get(family or "")
    return bool(
        group
        and any(_SECTION_ROOT_GROUPS.get(item) == group for item in rendered_families)
    )


def _looks_like_numeric_or_table_heading(text: str | None) -> bool:
    """Reject metric/table rows before an extractor heading becomes H2/H3."""
    value = _strip_outer_markdown(str(text or ""))
    if not value:
        return False
    normalized = normalize_semantic_heading(value)
    if normalized in DIRECT_FAMILY_ALIASES or normalized in DROP_HEADING_ALIASES:
        return False
    if (
        len(value.split()) <= 2
        and any(char.isalpha() for char in value)
        and any(ord(char) > 127 for char in value)
        and not re.search(r"[A-Za-z]{2,}", value)
    ):
        return True
    if "|" in value or _CAPTION_RE.match(value):
        return True
    if re.fullmatch(r"\([^\n()]{1,40}\)\s*[:：]?", value) and len(value.split()) <= 5:
        # Metric qualifiers extracted from a table (for example ``(hard)``)
        # are not article section headings.
        return True
    if re.match(r"^\s*\d+\.\d+\s+\(", value):
        return True
    if re.match(r"^\s*\d+(?:\.\d+)?\s+", value) and re.search(
        r"(?i)\bcorrectness\s+score\b|\bmean\s+correctness\b",
        value,
    ):
        return True
    tokens = re.findall(r"[\w.+%-]+", value, flags=re.UNICODE)
    alpha_chars = sum(char.isalpha() for char in value)
    digit_chars = sum(char.isdigit() for char in value)
    numeric_tokens = [
        token for token in tokens
        if re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?%?", token)
    ]
    if numeric_tokens and not any(char.isalpha() for char in value):
        return True
    alpha_tokens = [token.casefold() for token in tokens if token[:1].isalpha()]
    repeated_alpha_token = any(alpha_tokens.count(token) >= 2 for token in set(alpha_tokens))
    # OCR often inserts spaces inside an enumerated heading, e.g. ``3.4
    # LLM- BASED A UTOMATED Q&A G ENERATION``.  The repeated one-letter
    # fragments must not turn that genuine section heading into a table row.
    # A real metric row normally contains at least two numeric tokens or a
    # visibly numeric-heavy payload.
    enumerated_section = re.match(
        r"^\s*\d+(?:\.\d+)+[.)]?\s+[A-Za-z]",
        value,
        flags=re.IGNORECASE,
    )
    if (
        enumerated_section
        and len(numeric_tokens) == 1
        and len(tokens) <= 18
        and alpha_chars / max(len(value), 1) >= 0.55
    ):
        return False
    embedded_numeric_token = any(
        re.search(r"[A-Za-z]\d|\d[A-Za-z]", token) for token in tokens
    )
    if embedded_numeric_token and ("/" in value or "-" in value) and len(tokens) <= 8:
        return True
    if numeric_tokens and repeated_alpha_token and len(tokens) >= 5:
        return True
    if len(numeric_tokens) < 2:
        return False
    digit_ratio = digit_chars / max(len(value), 1)
    alpha_ratio = alpha_chars / max(len(value), 1)
    return (
        alpha_ratio < 0.45
        or len(numeric_tokens) >= 3 and digit_ratio >= 0.18
        or len(numeric_tokens) >= 1 and repeated_alpha_token and len(tokens) >= 5
        or digit_ratio >= 0.25 and len(tokens) <= 10
    )


def _heading_level(text: str, default: int = 2) -> int:
    match = _MARKDOWN_HEADING_RE.match(text.strip())
    if match:
        return min(MAX_RETRIEVAL_HEADING_LEVEL, len(match.group(1)))
    normalized = _strip_outer_markdown(text)
    enumerator = re.match(r"^(\d+(?:\.\d+)*)(?:\s*[.)]|\s+)", normalized)
    if enumerator:
        return min(MAX_RETRIEVAL_HEADING_LEVEL, 1 + enumerator.group(1).count("."))
    return min(MAX_RETRIEVAL_HEADING_LEVEL, max(1, default))


def _normalized_line_key(text: str) -> str:
    value = _strip_outer_markdown(text).casefold()
    value = re.sub(r"[^\w\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _normalize_pages(text: str | None, pages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if pages:
        normalized: list[dict[str, Any]] = []
        for index, page in enumerate(pages):
            if not isinstance(page, dict):
                continue
            markdown = str(page.get("markdown", page.get("text", "")) or "")
            if markdown.strip():
                normalized.append({"page_index": int(page.get("page_index", index)), "markdown": markdown})
        if normalized:
            return normalized
    markdown = str(text or "")
    return [{"page_index": 0, "markdown": markdown}] if markdown.strip() else []


def _page_edge_keys(markdown: str) -> set[str]:
    lines = [line.strip() for line in markdown.splitlines() if line.strip()]
    edge_lines = []
    if lines:
        edge_lines.append(lines[0])
        if len(lines) > 1:
            edge_lines.append(lines[-1])
    return {_normalized_line_key(line) for line in edge_lines if _normalized_line_key(line)}


def _repeated_edge_lines(pages: list[dict[str, Any]]) -> tuple[set[str], dict[int, set[str]]]:
    edge_by_page = {page["page_index"]: _page_edge_keys(page["markdown"]) for page in pages}
    counts: dict[str, int] = {}
    for keys in edge_by_page.values():
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count >= 2 and len(key) >= 4}, edge_by_page


def _looks_like_markdown_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.count("|") >= 2 or bool(re.match(r"^\s*\|?\s*:?-{3,}", stripped))


def _is_math_line(line: str) -> bool:
    stripped = line.strip()
    if stripped.startswith("$$") or stripped.endswith("$$"):
        return True
    math_count = sum(ch in "=+-*/^_∑√≤≥" for ch in stripped)
    alpha_ratio = sum(ch.isalpha() for ch in stripped) / max(len(stripped), 1)
    return bool(stripped) and math_count >= 2 and alpha_ratio < 0.45


def _segment_semantic_blocks(pages: list[dict[str, Any]], edge_by_page: dict[int, set[str]]) -> list[SemanticBlock]:
    blocks: list[SemanticBlock] = []
    ordinal = 0
    for page in pages:
        page_index = page["page_index"]
        lines = str(page["markdown"]).replace("\r\n", "\n").replace("\r", "\n").split("\n")
        index = 0
        while index < len(lines):
            if not lines[index].strip():
                index += 1
                continue
            start = index
            line = lines[index]
            kind = "paragraph"
            if _MARKDOWN_HEADING_RE.match(line.strip()):
                kind = "heading"
                index += 1
            elif _HTML_TABLE_START_RE.match(line):
                kind = "html_table"
                index += 1
                while index < len(lines):
                    done = _HTML_TABLE_END_RE.search(lines[index]) is not None
                    index += 1
                    if done:
                        break
            elif _IMAGE_RE.match(line):
                kind = "image"
                index += 1
            elif _OCR_IMAGE_RE.match(line):
                kind = "ocr_image"
                index += 1
                while index < len(lines) and lines[index].strip():
                    index += 1
            elif _looks_like_markdown_table_line(line):
                kind = "table"
                index += 1
                while index < len(lines) and lines[index].strip() and _looks_like_markdown_table_line(lines[index]):
                    index += 1
            elif _is_math_line(line):
                kind = "equation"
                index += 1
                while index < len(lines) and lines[index].strip() and _is_math_line(lines[index]):
                    index += 1
            else:
                index += 1
                while index < len(lines) and lines[index].strip():
                    if (_MARKDOWN_HEADING_RE.match(lines[index].strip()) or _HTML_TABLE_START_RE.match(lines[index])
                            or _IMAGE_RE.match(lines[index]) or _OCR_IMAGE_RE.match(lines[index])
                            or _looks_like_markdown_table_line(lines[index])):
                        break
                    index += 1
            source = "\n".join(lines[start:index]).strip()
            normalized = normalize_ocr_text(source)
            key = _normalized_line_key(source) if "\n" not in source else ""
            blocks.append(SemanticBlock(
                page_index=page_index,
                ordinal=ordinal,
                kind=kind,
                source_text=source,
                normalized_text=normalized,
                page_edge=bool(key and key in edge_by_page.get(page_index, set())),
            ))
            ordinal += 1
    return blocks


def _metadata_match_is_valid(source: str, match: re.Match[str]) -> bool:
    """Keep structural labels; reject ordinary prose mentions."""
    label = match.group("label") or ""

    line_start = source.rfind("\n", 0, match.start()) + 1
    line_prefix = source[line_start:match.start()]
    separator = match.group("separator") or ""
    if (label.isupper() or match.group("decor")) and not line_prefix.strip():
        return True
    if line_prefix.strip() and separator in _METADATA_SEPARATOR_CHARS:
        previous_matches = list(_METADATA_LABEL_RE.finditer(line_prefix))
        if previous_matches and _metadata_match_is_valid(source, previous_matches[-1]):
            return True
    if line_prefix.strip() and re.search(
        rf"(?i)(?:{_METADATA_LABEL_PATTERN})\s*[:：-]\s*[*_`#]*$",
        line_prefix,
    ):
        return False
    if re.search(r"(?i)\barticle\s+info\b", line_prefix):
        normalized_label = normalize_semantic_heading(label)
        if normalized_label in {
            "abstract", "abstrak", "abstraksi", "abstraction",
            "keywords", "keyword", "key word", "key words", "k eyword",
            "k eywords", "kata kunci", "kata-kata kunci",
            "article history", "article histosry", "riwayat artikel",
        }:
            return True
    if match.group("decor") and separator in _METADATA_SEPARATOR_CHARS:
        return True
    if not line_prefix.strip() and separator in _METADATA_SEPARATOR_CHARS:
        return True

    # A few extractors emit the English keyword label as ``K eywords`` after
    # the emphasis markers are removed.  It is still an explicit front-matter
    # marker even when the PDF omitted a colon; restrict this exception to the
    # distinctive split label so ordinary prose mentions remain rejected.
    if not line_prefix.strip() and not separator:
        compact_label = re.sub(r"\s+", " ", label.casefold()).strip()
        if compact_label in {"k eywords", "k e ywords", "key words"}:
            return True

    prefix = source[max(0, match.start() - 180):match.start()].casefold()
    # Keep delimiter colon so `Article History: Abstract:` remains valid after OCR emphasis.
    prefix = re.sub(r"[*_`#\s]+$", "", prefix)
    if re.search(
        r"(?:article\s+info|article\s+history|informasi\s+artikel|riwayat\s+artikel|"
        r"received|revised|accepted|published|submitted|diterima|disetujui|diterbitkan)"
        r"(?:\s*[:：-]|\s*$)",
        prefix,
    ):
        return True
    return bool(re.search(r"[*_`]+$", prefix))


def _metadata_spans(source: str) -> list[re.Match[str]]:
    return [match for match in _METADATA_LABEL_RE.finditer(source) if _metadata_match_is_valid(source, match)]


def _inline_metadata(block: SemanticBlock) -> tuple[str, str, str] | None:
    if block.kind != "paragraph" or "\n" in block.source_text:
        return None
    source = re.sub(r"[*_`]", "", block.source_text).strip()
    match = _INLINE_METADATA_RE.match(source)
    if not match:
        return None
    label = match.group("label")
    family = DIRECT_FAMILY_ALIASES.get(normalize_semantic_heading(label))
    return label, family or "", match.group("body").strip()


def _interleaved_keyword_candidates(source: str, keyword_match: re.Match[str], history_match: re.Match[str]) -> list[str]:
    """Recover short keyword phrases from column-interleaved front matter."""
    region = source[:history_match.start()]
    segments = region.split(";")
    candidates: list[str] = []
    capitalized_run = re.compile(
        r"\b(?:[A-Z][A-Za-z0-9-]*|[A-Z]{2,})(?:\s+(?:[A-Z][A-Za-z0-9-]*|[A-Z]{2,})){1,4}\b"
    )
    for index, segment in enumerate(segments):
        runs = [
            re.sub(r"[-]+", " ", match.group(0)).strip()
            for match in capitalized_run.finditer(segment)
        ]
        runs = [
            run for run in runs
            if normalize_semantic_heading(run) not in DIRECT_FAMILY_ALIASES
            and not re.search(r"(?i)\b(?:article\s+info|article\s+history|received|revised|accepted|published)\b", run)
        ]
        if not runs:
            continue
        candidate = runs[-1] if index < len(segments) - 1 else runs[0]
        if 1 < len(candidate.split()) <= 6 and candidate.casefold() not in {item.casefold() for item in candidates}:
            candidates.append(candidate)

    # Some journal templates interleave keyword cells with prose using commas
    # rather than semicolons.  Recover only capitalized runs immediately before
    # a comma or the lowercase continuation ``through``; this keeps sentence
    # prose out while preserving explicit terms such as ``Innovation`` and
    # ``Literature Review``.
    if len(candidates) < 2:
        keyword_region = source[keyword_match.end():history_match.start()]
        comma_interleaving = re.compile(
            r"\b(?P<term>[A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,4})"
            r"(?=\s*(?:,|through\b))"
        )
        for match in comma_interleaving.finditer(keyword_region):
            candidate = re.sub(r"[-]+", " ", match.group("term")).strip()
            if candidate.casefold() in {
                "article info", "abstract", "keywords", "article history",
                "received", "revised", "accepted", "published",
            }:
                continue
            if candidate.casefold() not in {item.casefold() for item in candidates}:
                candidates.append(candidate)
    return candidates

def _interleaved_embedded_metadata(
    source: str,
    matches: list[re.Match[str]],
) -> list[tuple[str, str, str]]:
    """Split ARTICLE INFO layouts where keyword columns interrupt abstract prose."""
    abstract_match = next(
        (match for match in matches
         if DIRECT_FAMILY_ALIASES.get(normalize_semantic_heading(match.group("label"))) == "metadata_abstract"),
        None,
    )
    keyword_match = next(
        (match for match in matches
         if DIRECT_FAMILY_ALIASES.get(normalize_semantic_heading(match.group("label"))) == "metadata_keywords"),
        None,
    )
    history_match = next(
        (match for match in matches
         if normalize_semantic_heading(match.group("label")) in {"article history", "article histosry", "riwayat artikel"}),
        None,
    )
    if not abstract_match or not keyword_match or not history_match:
        return []
    if not (abstract_match.start() < keyword_match.start() < history_match.start()):
        return []

    # In some two-column front matters the article-history label is emitted
    # before the remaining abstract column. Cutting at ``history_match.start``
    # therefore truncates valid prose. Keep the complete span and let the
    # bounded metadata cleanup remove the administrative history fragment.
    abstract_body = source[abstract_match.end():]
    keyword_candidates = _interleaved_keyword_candidates(source, keyword_match, history_match)
    if len(keyword_candidates) < 2:
        return []
    for candidate in keyword_candidates:
        abstract_body = re.sub(
            rf"\b{re.escape(candidate)}\b\s*(?:;|,)",
            " ",
            abstract_body,
            count=1,
        )
    abstract_body = re.sub(
        rf"[*_`#]*{_METADATA_LABEL_PATTERN}[*_`#]*\s*[:：-]?",
        " ",
        abstract_body,
        flags=re.IGNORECASE,
    )
    abstract_body = abstract_body.strip(" \t\r\n:;-−‑–—")
    if not abstract_body:
        return []
    return [
        (abstract_match.group("label"), "metadata_abstract", abstract_body),
        (keyword_match.group("label"), "metadata_keywords", "; ".join(keyword_candidates)),
    ]

def _embedded_metadata(block: SemanticBlock) -> list[tuple[str, str, str]]:
    """Split extractor-collapsed metadata labels without inventing content."""
    # Layout extractors may split one label across emphasis spans, e.g.
    # ``_**K**_ **eywords**``.  Metadata recognition is structural, so remove
    # markup before matching; the source label is still rendered from the
    # normalized lexeme and Raw Markdown remains untouched.
    source = re.sub(r"[*_`]+", "", block.source_text).strip()
    matches = _metadata_spans(source)
    if not matches:
        return []
    interleaved = _interleaved_embedded_metadata(source, matches)
    if interleaved:
        return interleaved
    parts: list[tuple[str, str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        body = re.sub(r"[*_`]", "", source[start:end]).strip(" \t\r\n:;-−‑–—")
        if len(body) < 3:
            continue
        label = match.group("label")
        family = DIRECT_FAMILY_ALIASES.get(normalize_semantic_heading(label), "")
        if family:
            parts.append((label, family, body))
    return parts

def _metadata_parts_with_prefix(
    source: str,
    leading_family: str,
    leading_label: str,
) -> list[tuple[str, str, str]]:
    """Split one extractor-collapsed block without losing leading prose."""
    normalized = re.sub(r"[*_`]+", "", str(source or "")).strip()
    matches = _metadata_spans(normalized)
    if not matches:
        return [(leading_label, leading_family, normalized)] if normalized else []

    parts: list[tuple[str, str, str]] = []
    prefix = normalized[:matches[0].start()].strip(" \t\r\n:;-−‑–—")
    if prefix:
        parts.append((leading_label, leading_family, prefix))
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(normalized)
        body = normalized[start:end].strip(" \t\r\n:;-−‑–—")
        label = match.group("label")
        family = DIRECT_FAMILY_ALIASES.get(normalize_semantic_heading(label), "")
        if family and body:
            parts.append((label, family, body))
    return parts


def _markdown_table_cells(line: str) -> list[str]:
    """Split one Markdown table row without exposing the table downstream."""
    value = str(line or "").strip()
    if "|" not in value:
        return []
    if value.startswith("|"):
        value = value[1:]
    if value.endswith("|"):
        value = value[:-1]
    return [re.sub(r"[*_`]+", "", cell).strip() for cell in value.split("|")]


def _table_metadata(block: SemanticBlock) -> list[tuple[str, str, str]]:
    """Extract only front-matter metadata cells from a Markdown table.

    Tables remain visual noise for retrieval. This helper exists solely so a
    journal's two-column Article Info table cannot erase its abstract or
    keywords before the metadata projection is built.
    """
    rows = [
        _markdown_table_cells(line)
        for line in str(block.source_text or "").splitlines()
        if "|" in line
    ]
    rows = [row for row in rows if row and not all(
        not cell or re.fullmatch(r":?-{3,}:?", cell)
        for cell in row
    )]
    if len(rows) < 2:
        return []

    header = rows[0]
    family_by_column: dict[int, str] = {}
    label_by_column: dict[int, str] = {}
    keyword_column: int | None = None
    for column, cell in enumerate(header):
        normalized = normalize_semantic_heading(cell)
        family = DIRECT_FAMILY_ALIASES.get(normalized)
        if family in {"metadata_abstract", "metadata_keywords"}:
            family_by_column[column] = family
            label_by_column[column] = cell
            if family == "metadata_keywords":
                keyword_column = column

    keyword_label_re = re.compile(
        r"(?i)(?:keywords?|key\s*words?|kata[-\s]+kunci)\s*[:：-]?"
    )
    if keyword_column is None:
        for row in rows:
            for column, cell in enumerate(row):
                if keyword_label_re.search(cell):
                    keyword_column = column
                    family_by_column[column] = "metadata_keywords"
                    label_by_column[column] = "Keywords"
                    break
            if keyword_column is not None:
                break

    values: dict[str, list[str]] = {
        "metadata_abstract": [],
        "metadata_keywords": [],
    }
    for row in rows[1:]:
        for column, family in family_by_column.items():
            if column >= len(row):
                continue
            cell = re.sub(r"(?i)<br\s*/?>", "\n", row[column]).strip()
            if family == "metadata_keywords":
                match = keyword_label_re.search(cell)
                if match:
                    cell = cell[match.end():].strip(" \t\n:：-–—")
            if not cell or re.search(
                r"(?i)^(?:received|accepted|published|submitted|revised|"
                r"diterima|disetujui|diterbitkan|direvisi)\b",
                cell,
            ):
                continue
            values[family].append(cell)

    result: list[tuple[str, str, str]] = []
    if values["metadata_abstract"]:
        result.append((
            label_by_column.get(
                next((column for column, family in family_by_column.items() if family == "metadata_abstract"), 0),
                "Abstract",
            ),
            "metadata_abstract",
            " ".join(values["metadata_abstract"]),
        ))
    if values["metadata_keywords"]:
        result.append((
            label_by_column.get(keyword_column or 0, "Keywords"),
            "metadata_keywords",
            "; ".join(values["metadata_keywords"]),
        ))
    return result


def _metadata_language(label: str) -> str:
    normalized = normalize_semantic_heading(label)
    if normalized in {"abstrak", "abstraksi", "kata kunci", "kata-kata kunci"}:
        return "id"
    if normalized in {"abstract", "abstrack", "abstraction", "keyword", "keywords", "key word", "key words"}:
        return "en"
    return "unknown"


def _abstract_language(text: str, adjacent_label: str = "") -> tuple[str, float]:
    normalized = _normalize_retrieval_markup(text).casefold()
    id_cues = (
        "penelitian ini", "studi ini", "permasalahan dalam penelitian",
        "bertujuan", "metode", "hasil", "kesimpulan", "dalam penelitian",
        "penelitian", "menggunakan", "analisis", "data",
    )
    en_cues = (
        "this study", "this research", "the purpose", "method",
        "results", "conclusion", "in this research", "this paper",
        "we propose", "we introduce", "experiments", "benchmark",
    )
    id_score = sum(normalized.count(cue) for cue in id_cues)
    en_score = sum(normalized.count(cue) for cue in en_cues)
    marker_language = _metadata_language(adjacent_label)
    if marker_language == "id":
        id_score += 2
    elif marker_language == "en":
        en_score += 2
    total = id_score + en_score
    if total == 0:
        return "unknown", 0.0
    if id_score == en_score:
        return "unknown", 0.0
    language = "id" if id_score > en_score else "en"
    return language, round(max(id_score, en_score) / total, 3)


def _recovered_abstract_label(language: str) -> str:
    return {"id": "Abstrak", "en": "Abstract"}.get(language, "")


def _recover_metadata(blocks: list[SemanticBlock]) -> _RecoveredMetadata:
    """Recover metadata before generic noise and front-matter rejection."""
    recovered = _RecoveredMetadata()

    def add(
        ordinal: int,
        family: str,
        label: str,
        body: str,
        *,
        source_kind: str = "explicit",
        confidence: str = "high",
        recovery_reason: str | None = None,
        language: str | None = None,
    ) -> None:
        # Extractors may collapse ``Abstract ... Keywords: ... A.
        # Pendahuluan`` into one physical block.  Split the explicit keyword
        # marker before applying the body-heading cutoff so the marker cannot
        # contaminate the abstract while the following body remains recoverable.
        if family == "metadata_abstract":
            inline_keyword = re.search(
                r"(?im)(?<!\w)(?P<inline_label>keywords?|key\s+words?|"
                r"kata[-\s]+kunci)\s*[:：-]\s*",
                str(body or ""),
            )
            if inline_keyword:
                prefix = str(body)[:inline_keyword.start()].strip()
                keyword_tail = str(body)[inline_keyword.end():].strip()
                keyword_cutoff = _METADATA_SECTION_CUTOFF_RE.search(keyword_tail)
                keyword_body = (
                    keyword_tail[:keyword_cutoff.start()].strip()
                    if keyword_cutoff
                    else keyword_tail
                )
                if keyword_body:
                    add(
                        ordinal,
                        "metadata_keywords",
                        inline_keyword.group("inline_label"),
                        keyword_body,
                        source_kind=source_kind,
                        confidence=confidence,
                        recovery_reason="inline_keyword_boundary",
                    )
                body_residual = (
                    keyword_tail[keyword_cutoff.start():].strip()
                    if keyword_cutoff
                    else ""
                )
                body = "\n\n".join(
                    part for part in (prefix, body_residual) if part
                )
        cutoff = _METADATA_SECTION_CUTOFF_RE.search(body)
        if cutoff:
            residual = body[cutoff.start():].strip()
            administrative_keyword_residual = (
                family == "metadata_keywords"
                and bool(
                    re.search(
                        r"(?i)\b(?:received|accepted|published|submitted|revised|"
                        r"diterima|disetujui|diterbitkan|direvisi|article\s+history|"
                        r"riwayat\s+artikel)\b",
                        residual,
                    )
                )
            )
            if residual and not administrative_keyword_residual:
                prior = recovered.residual_by_ordinal.get(ordinal)
                recovered.residual_by_ordinal[ordinal] = (
                    f"{prior}\n\n{residual}" if prior else residual
                )
            body = body[:cutoff.start()].rstrip()
        cleaned, _ = _clean_noise_lines(
            body,
            state=family.upper(),
            active_family=family,
        )
        cleaned = _metadata_body_cleanup(cleaned, family)
        cleaned = _safe_inline_cleanup(cleaned)
        if family == "metadata_keywords" and not _looks_like_clean_keyword_body(cleaned):
            recovered.empty_families.add(family)
            return
        signature = _title_signature(cleaned)
        if not signature:
            recovered.empty_families.add(family)
            return
        entries = recovered.entries_by_ordinal.setdefault(ordinal, [])
        entry_key = _metadata_entry_key(label, cleaned)
        if any(_metadata_entry_key(entry.raw_label, entry.body) == entry_key for entry in entries):
            return
        entries.append(
            _MetadataEntry(
                ordinal,
                label,
                family,
                cleaned,
                signature,
                language=language or _metadata_language(label),
                source_kind=source_kind,
                confidence=confidence,
                recovery_reason=recovery_reason,
            )
        )

    for index, block in enumerate(blocks):
        if block.ordinal in recovered.consumed_ordinals:
            continue

        table_metadata = _table_metadata(block) if block.kind in {"table", "html_table"} else []
        if table_metadata:
            recovered.families_by_ordinal[block.ordinal] = []
            for label, family, body in table_metadata:
                add(block.ordinal, family, label, body)
                if family not in recovered.families_by_ordinal[block.ordinal]:
                    recovered.families_by_ordinal[block.ordinal].append(family)
            recovered.consumed_ordinals.add(block.ordinal)
            continue

        embedded = _embedded_metadata(block)
        if embedded:
            recovered.families_by_ordinal[block.ordinal] = []
            for label, family, body in embedded:
                if normalize_semantic_heading(label) in {"article history", "article histosry", "riwayat artikel"}:
                    continue
                if family == "metadata_keywords" and _looks_like_prose_keyword_body(body):
                    if _looks_like_abstract_body(body):
                        family, label = "metadata_abstract", "Abstract"
                    else:
                        continue
                add(block.ordinal, family, label, body)
                if family not in recovered.families_by_ordinal[block.ordinal]:
                    recovered.families_by_ordinal[block.ordinal].append(family)
            recovered.consumed_ordinals.add(block.ordinal)
            continue

        inline = _inline_metadata(block)
        if inline:
            label, family, body = inline
            if normalize_semantic_heading(label) in {"article history", "article histosry", "riwayat artikel"}:
                recovered.families_by_ordinal[block.ordinal] = []
                recovered.consumed_ordinals.add(block.ordinal)
                continue
            if family == "metadata_keywords" and _looks_like_prose_keyword_body(body):
                if _looks_like_abstract_body(body):
                    family, label = "metadata_abstract", "Abstract"
                else:
                    recovered.consumed_ordinals.add(block.ordinal)
                    recovered.families_by_ordinal[block.ordinal] = []
                    continue
            add(block.ordinal, family, label, body)
            recovered.families_by_ordinal[block.ordinal] = [family]
            recovered.consumed_ordinals.add(block.ordinal)
            continue

        normalized = normalize_semantic_heading(block.source_text)
        family = DIRECT_FAMILY_ALIASES.get(normalized)
        if family not in {"metadata_abstract", "metadata_keywords"}:
            continue

        recovered.consumed_ordinals.add(block.ordinal)
        recovered.families_by_ordinal[block.ordinal] = [family]
        next_block = blocks[index + 1] if index + 1 < len(blocks) else None
        if (
            next_block is not None
            and next_block.kind == "paragraph"
            and next_block.ordinal not in recovered.consumed_ordinals
        ):
            is_prompt_fragment = (
                family == "metadata_abstract"
                and bool(
                    re.match(
                        r"(?i)^\s*(?:question|pertanyaan)\s*[:：]",
                        _normalize_retrieval_markup(next_block.source_text),
                    )
                )
            )
            entries = [] if is_prompt_fragment else _metadata_parts_with_prefix(
                next_block.source_text,
                family,
                _heading_lexeme(block.source_text),
            )
            for label, entry_family, body in entries:
                if entry_family == "metadata_keywords" and _looks_like_prose_keyword_body(body):
                    if _looks_like_abstract_body(body):
                        entry_family, label = "metadata_abstract", "Abstract"
                    else:
                        continue
                add(block.ordinal, entry_family, label, body)
                if entry_family not in recovered.families_by_ordinal[block.ordinal]:
                    recovered.families_by_ordinal[block.ordinal].append(entry_family)
            if recovered.entries_by_ordinal.get(block.ordinal):
                recovered.families_by_ordinal[next_block.ordinal] = [family]
                recovered.consumed_ordinals.add(next_block.ordinal)
            elif is_prompt_fragment:
                recovered.families_by_ordinal[next_block.ordinal] = []
                recovered.consumed_ordinals.add(next_block.ordinal)
            else:
                # Keep collapsed/ambiguous prose visible to generic rendering.
                # Do not fabricate a metadata split when keyword and prose share one block.
                recovered.families_by_ordinal[block.ordinal] = []
        else:
            recovered.empty_families.add(family)

    # Recover prose that follows a keyword marker when PDF extraction omitted
    # the abstract header. Explicit markers remain authoritative; recovered
    # entries fill only an unoccupied language slot.
    metadata_markers: list[tuple[int, int, str, str, str]] = []
    for index, block in enumerate(blocks):
        if block.kind != "heading":
            continue
        family = DIRECT_FAMILY_ALIASES.get(normalize_semantic_heading(block.source_text))
        if family in {"metadata_abstract", "metadata_keywords"}:
            label = _heading_lexeme(block.source_text)
            metadata_markers.append((block.ordinal, index, family, label, _metadata_language(label)))

    explicit_languages = {
        entry.language
        for entries in recovered.entries_by_ordinal.values()
        for entry in entries
        if entry.family == "metadata_abstract" and entry.source_kind == "explicit"
        and entry.language != "unknown"
    }
    recovered_languages: set[str] = set()
    semantic_families = SEMANTIC_FAMILIES | TERMINAL_FAMILIES | DROP_FAMILIES

    for marker_ordinal, marker_index, marker_family, marker_label, marker_language in metadata_markers:
        if marker_family not in {"metadata_abstract", "metadata_keywords"}:
            continue
        # An abstract marker is authoritative for its language. A keyword
        # marker, however, may be followed by a headerless abstract in the
        # other language; do not suppress that recovery based on the keyword
        # label language.
        if (
            marker_family == "metadata_abstract"
            and marker_language in explicit_languages | recovered_languages
        ):
            continue
        candidate_blocks: list[SemanticBlock] = []
        for candidate in blocks[marker_index + 1:]:
            normalized = normalize_semantic_heading(candidate.source_text)
            direct = DIRECT_FAMILY_ALIASES.get(normalized)
            # Boundary check precedes consumed-block skipping. A consumed
            # bilingual marker still separates Indonesian and English prose.
            if direct in semantic_families or normalized in {"article history", "riwayat artikel"}:
                break
            if candidate.ordinal in recovered.consumed_ordinals:
                continue
            if _inline_metadata(candidate) or _embedded_metadata(candidate):
                break
            if _is_layout_noise_block(candidate) or _is_front_matter_noise(candidate, "PREAMBLE", False):
                if candidate_blocks:
                    break
                continue
            if candidate.kind != "paragraph":
                if candidate_blocks:
                    break
                continue
            if not _looks_like_abstract_body(candidate.source_text):
                if candidate_blocks:
                    break
                continue
            candidate_blocks.append(candidate)

        if not candidate_blocks:
            continue
        body = "\n\n".join(block.source_text for block in candidate_blocks).strip()
        language, language_confidence = _abstract_language(body, marker_label)
        if marker_family == "metadata_abstract" and marker_language in {"id", "en"}:
            language = marker_language
            language_confidence = max(language_confidence, 0.75)
        if language not in {"id", "en"} or language_confidence < 0.6:
            continue
        if language in explicit_languages or language in recovered_languages:
            continue
        target_ordinal = marker_ordinal if marker_family == "metadata_abstract" else candidate_blocks[0].ordinal
        target_label = marker_label if marker_family == "metadata_abstract" else _recovered_abstract_label(language)
        source_kind = "explicit_recovered" if marker_family == "metadata_abstract" else "recovered"
        add(
            target_ordinal,
            "metadata_abstract",
            target_label,
            body,
            source_kind=source_kind,
            confidence="high",
            recovery_reason="headerless_abstract_after_metadata_marker",
            language=language,
        )
        recovered.consumed_ordinals.update(block.ordinal for block in candidate_blocks)
        recovered.families_by_ordinal.setdefault(target_ordinal, []).append("metadata_abstract")
        recovered_languages.add(language)

    # Last-resort front-matter recovery for papers whose abstract has no
    # extractable heading at all. This is deliberately bounded by the first
    # semantic section and requires multiple abstract cues, so an ordinary
    # introduction paragraph is not promoted into metadata.
    first_semantic_index = len(blocks)
    for index, block in enumerate(blocks):
        normalized = normalize_semantic_heading(block.source_text)
        direct = DIRECT_FAMILY_ALIASES.get(normalized)
        if direct in SEMANTIC_FAMILIES and direct not in {
            "metadata_abstract", "metadata_keywords",
        }:
            first_semantic_index = index
            break

    occupied_languages = set(explicit_languages) | set(recovered_languages)
    for index, block in enumerate(blocks[:first_semantic_index]):
        if block.ordinal in recovered.consumed_ordinals or block.kind != "paragraph":
            continue
        if not _looks_like_unlabeled_abstract_candidate(block.source_text):
            continue
        body = block.source_text.strip()
        language, confidence = _abstract_language(body)
        if language not in {"id", "en"} or confidence < 0.6 or language in occupied_languages:
            continue
        cleaned_body = _metadata_body_cleanup(
            _safe_inline_cleanup(body),
            "metadata_abstract",
        )
        if not cleaned_body:
            continue
        add(
            block.ordinal,
            "metadata_abstract",
            _recovered_abstract_label(language),
            cleaned_body,
            source_kind="recovered",
            confidence="medium",
            recovery_reason="front_matter_abstract_without_label",
            language=language,
        )
        recovered.consumed_ordinals.add(block.ordinal)
        recovered.families_by_ordinal.setdefault(block.ordinal, []).append("metadata_abstract")
        occupied_languages.add(language)

    return recovered

def _looks_like_name_list(text: str) -> bool:
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ.'-]+", text)
    if len(tokens) < 2 or len(tokens) > 12:
        return False
    upper_initial = sum(token[0].isupper() for token in tokens if token)
    return upper_initial >= max(2, len(tokens) - 2) and ("," in text or len(tokens) <= 6)


def _has_strong_author_evidence(text: str) -> bool:
    """Require positive author evidence before rejecting a title-like block."""
    value = _strip_outer_markdown(text)
    if not value:
        return False
    lowered = value.casefold()
    if re.match(r"(?i)^(?:author|authors|penulis|corresponding author)\b", value):
        return True
    if is_author_metadata_block(value) or "@" in value or re.search(r"\b(?:orcid|doi)\b", lowered):
        return True
    if re.search(
        r"\b(?:affiliation|university|universitas|fakultas|faculty|department|departemen|"
        r"program studi|alamat|address|telp|phone|correspondence|korespondensi)\b",
        lowered,
    ):
        return True
    without_markers = re.sub(r"[*_`†‡]+", " ", value)
    if _looks_like_name_list(without_markers) and bool(
        re.search(r",|\s&\s|\[[0-9*]+\]|\([0-9*]+\)", value)
    ):
        return True
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ.'-]+", without_markers)
    capitalized = sum(token[:1].isupper() for token in tokens if token)
    return bool(
        re.search(r"\[[A-Za-z0-9* ]+\]", value)
        and 3 <= capitalized <= 24
        and not value.endswith((".", ";", "!", "?"))
    )


def _looks_like_post_title_author_line(text: str) -> bool:
    """Detect a multiline author line only after a title is already selected."""
    value = _strip_outer_markdown(text)
    if not value or not 2 <= len(value.split()) <= 48:
        return False
    lowered = value.casefold()
    if re.search(
        r"\b(?:abstract|abstrak|keyword|kata kunci|introduction|pendahuluan|"
        r"article history|to cite this article|to link to this article)\b",
        lowered,
    ):
        return False
    if value.endswith((".", ";", "!", "?")):
        return False
    if _has_strong_author_evidence(value):
        return True
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ.'-]+", value)
    capitalized = sum(token[:1].isupper() for token in tokens if token)
    return (
        capitalized >= 3
        and capitalized >= max(3, len(tokens) // 3)
        and bool(re.search(r",|\s&\s|\band\b", value, flags=re.IGNORECASE))
    )


def _looks_like_author_tail(text: str) -> bool:
    """Detect compact author residue emitted after a bilingual abstract."""
    value = _strip_outer_markdown(text)
    if not value or len(value.split()) > 12 or re.search(r"[.!?]", value):
        return False
    return bool(re.search(
        r"(?i)(?:\bdkk\b|\bet\s+al\.?\b|\bauthor\s+information\b)",
        value,
    ))


def _looks_like_front_matter_author_block(text: str) -> bool:
    """Detect author blocks only when the source provides positive evidence."""
    value = _strip_outer_markdown(text)
    if not value or len(value.split()) > 48:
        return False
    normalized = normalize_semantic_heading(value)
    if DIRECT_FAMILY_ALIASES.get(normalized) in SEMANTIC_FAMILIES or normalized in DROP_HEADING_ALIASES:
        return False
    return _has_strong_author_evidence(value)


def _looks_like_author_heading(block: SemanticBlock, state: str, title_seen: bool) -> bool:
    if state not in {"PREAMBLE", "TITLE", "METADATA_ABSTRACT", "METADATA_KEYWORDS"} or block.kind != "heading":
        return False
    text = _strip_outer_markdown(block.source_text)
    lowered = text.casefold()
    normalized = normalize_semantic_heading(text)
    if DIRECT_FAMILY_ALIASES.get(normalized) in SEMANTIC_FAMILIES:
        return False
    if is_author_metadata_block(text) or "@" in text:
        return True
    if title_seen and _looks_like_front_matter_author_block(text):
        return True
    if title_seen and any(marker in lowered for marker in ("universitas", "university", "fakultas", "faculty", "program studi", "department", "departemen")):
        return True
    if title_seen and re.search(r"\[[0-9*]+\]|\([0-9*]+\)", text):
        return True
    return title_seen and _looks_like_name_list(text)


def _is_page_furniture_line(line: str) -> bool:
    value = _strip_outer_markdown(_normalize_retrieval_markup(line))
    value = value.rstrip(" :：-–—")
    lowered = value.casefold()
    if not value:
        return True
    if _PAGE_FOOTER_RE.fullmatch(value) or re.fullmatch(r"(?:page|halaman)\s*\d{1,4}", value, flags=re.IGNORECASE):
        return True
    if re.fullmatch(r"\d{1,4}\s*\|\s*(?:p\s*a\s*g\s*e|halaman)", value, flags=re.IGNORECASE):
        return True
    if re.fullmatch(r"(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}", value):
        return True
    if re.fullmatch(r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", value):
        return True
    if re.fullmatch(r"(?:https?://|www\.)\S+", value, flags=re.IGNORECASE):
        return True
    return any(marker in lowered for marker in (
        "issn", "e-issn", "p-issn", "volume", "vol.", "doi:", "header logo",
        "header text", "publisher name", "copyright", "halaman", "page",
        "riwayat artikel", "article history", "received:", "accepted:",
        "published:", "diterima:", "disetujui:", "diterbitkan:",
    )) and len(value) <= 220


def _is_affiliation_line(line: str) -> bool:
    value = _normalize_retrieval_markup(line)
    lowered = value.casefold()
    if not value:
        return False
    if "@" in value:
        return True
    if re.search(r"\b(?:dosen|mahasiswa|universitas|university|fakultas|faculty|department|departemen|program studi|alamat|address|telp|phone)\b", lowered):
        return True
    return bool(re.match(r"^\s*(?:\[?\d+\]?|[*†‡])\s*", value) and len(value.split()) <= 40)


def _is_repository_boilerplate_line(line: str) -> bool:
    lowered = _normalize_retrieval_markup(line).casefold()
    return bool(lowered and (
        "view metadata, citation and similar papers at core.ac.uk" in lowered
        or "core.ac.uk" in lowered
        or "researchgate" in lowered
        or "download citation" in lowered
        or re.search(r"\bpart\s+of\s+the\b.*\bcommons\b", lowered)
    ))


def _is_license_or_citation_line(line: str) -> bool:
    value = _normalize_retrieval_markup(line)
    return bool(value and (
        _CITATION_METADATA_RE.match(value)
        or _LICENSE_BOILERPLATE_RE.search(value)
        or re.match(r"(?i)^\s*(?:sitasi|citation|how\s+to\s+cite|suggested\s+citation)\b", value)
    ))


def _clean_noise_lines(
    text: str,
    *,
    state: str,
    active_family: str | None,
) -> tuple[str, list[str]]:
    cleaned: list[str] = []
    reasons: list[str] = []
    for raw_line in str(text or "").replace("<br>", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if active_family == "metadata_keywords":
            line = re.split(
                r"(?i)\s*[\(\[]?\s*(?:received|accepted|published|submitted|revised|"
                r"diterima|disetujui|diterbitkan|direvisi|article\s+history|"
                r"riwayat\s+artikel)\b",
                line,
                maxsplit=1,
            )[0].rstrip(" ;,.:)]}")
            if not line:
                reasons.append("keyword_article_history_removed")
                continue
        if _is_repository_boilerplate_line(line):
            reasons.append("repository_boilerplate_line")
            continue
        if _is_license_or_citation_line(line):
            reasons.append("license_or_citation_line")
            continue
        if _is_page_furniture_line(line):
            if active_family == "metadata_abstract":
                metadata_candidate = _metadata_body_cleanup(line, active_family)
                if metadata_candidate:
                    cleaned.append(metadata_candidate)
                    reasons.append("page_furniture_fragment_removed")
                    continue
            reasons.append("page_furniture_line")
            continue
        if (
            _is_affiliation_line(line)
            and state in {"PREAMBLE", "TITLE", "METADATA_ABSTRACT", "METADATA_KEYWORDS"}
            and active_family not in {"metadata_abstract", "metadata_keywords"}
            and not (
                state == "METADATA_ABSTRACT"
                and (
                    _looks_like_abstract_body(line)
                    or _looks_like_abstract_continuation(line)
                )
            )
        ):
            reasons.append("affiliation_line")
            continue
        normalized = _normalize_retrieval_markup(line)
        if not normalized or re.fullmatch(r"[-*_`~. ]+", normalized):
            reasons.append("formatting_residue")
            continue
        cleaned.append(normalized)
    return "\n".join(cleaned).strip(), sorted(set(reasons))


def _is_retrieval_boilerplate(block: SemanticBlock) -> bool:
    text = _normalize_retrieval_markup(block.source_text)
    if not text:
        return False
    lines = [line for line in text.splitlines() if line.strip()]
    return bool(lines and all(
        _is_repository_boilerplate_line(line)
        or _is_license_or_citation_line(line)
        or _is_page_furniture_line(line)
        for line in lines
    ))


def _is_suspicious_heading(
    block: SemanticBlock,
    direct: str | None,
    title_seen: bool,
    state: str,
) -> bool:
    """Demote sentence-like extractor headings, preserving their text as body."""
    if block.kind != "heading" or direct:
        return False
    text = _strip_outer_markdown(block.source_text)
    lowered = text.casefold()
    if _REFERENCE_ENTRY_RE.match(text) or _looks_like_author_heading(block, state, title_seen):
        return True
    if normalize_semantic_heading(text) in {"tahun", "year", "authors", "author", "judul"}:
        return True
    if re.match(
        r"^\s*\d{1,2}[.)]?\s+[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,4}\s*:?\s*$",
        text,
    ):
        name_exclusions = {
            "literature", "review", "method", "methods", "analysis", "data",
            "architecture", "technology", "model", "models", "summary", "results",
            "discussion", "conclusion", "introduction", "background", "related", "work",
        }
        name_words = re.findall(r"[A-Za-z][A-Za-z'-]+", text)
        if not any(word.casefold() in name_exclusions for word in name_words[1:]):
            return True
    if re.match(r"^[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,3}\s*:?\s*$", text):
        name_exclusions = {
            "literature", "review", "method", "methods", "analysis", "data",
            "architecture", "technology", "model", "models", "summary", "results",
            "discussion", "conclusion", "introduction", "background", "related", "work",
            "overview", "prompting", "experiments", "applications", "benchmarks",
            "novel", "section", "subsection",
        }
        name_words = re.findall(r"[A-Za-z][A-Za-z'-]+", text)
        if len(name_words) <= 4 and not any(word.casefold() in name_exclusions for word in name_words):
            return True
    if not title_seen and state == "PREAMBLE":
        return False
    if re.search(r"\bp\s*[<>=]\s*0?\.\d+|\b(?:issn|e-?issn|copyright|open\s+access|cc\s+by)\b", lowered):
        return True
    if re.search(r"\b(?:sig|significance|signifikasi)\b|\bh\s*[01]\b", lowered):
        return True
    if text.endswith((".", ";", "?", "!")):
        return True
    if _NUMBERED_HEADING_RE.match(text) and len(text.split()) <= 16:
        return False
    if re.match(r"^(?:\d+(?:\.\d+){0,5}|[ivxlcdm]+|[a-z])\s*[.)]\s+", text, flags=re.IGNORECASE):
        content = re.sub(r"^(?:\d+(?:\.\d+){0,5}|[ivxlcdm]+|[a-z])\s*[.)]\s+", "", text, flags=re.IGNORECASE)
        if len(content.split()) > 6 and not content.isupper():
            return True
    return len(text) > 90 and not text.isupper()


def _title_signature(text: str) -> str:
    value = _strip_outer_markdown(text).casefold()
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def _title_tokens(text: str) -> set[str]:
    return {token for token in _title_signature(text).split() if len(token) > 1}


def _title_candidate_score(text: str, *, heading: bool = False) -> int:
    value = _strip_outer_markdown(text)
    lowered = value.casefold()
    words = value.split()
    score = 0
    if heading:
        score += 4
    if 4 <= len(words) <= 32:
        score += 2
    if value.isupper() or sum(token[:1].isupper() for token in words if token) >= max(2, len(words) // 2):
        score += 1
    if FRONT_MATTER_NOISE_RE.search(value) or (_REFERENCE_ENTRY_RE.match(value) and not heading):
        score -= 6
    if re.search(r"(?:\[[0-9* ]+\]|\([0-9* ]+\)|\bORCID\b|@)", value, flags=re.IGNORECASE):
        score -= 6
    if not heading and any(marker in lowered for marker in (
        "universitas", "university", "fakultas", "faculty", "department", "departemen",
        "program studi", "dosen", "alamat", "telp", "citation", "sitasi",
    )):
        score -= 6
    if value.endswith((".", ";", "!")):
        score -= 2
    return score


def _recover_interleaved_title(text: str) -> str | None:
    """Recover all-caps title runs from OCR blocks interleaved with author names."""
    if not re.search(r"\[[0-9* ]+\]|\bORCID\b|@", text, flags=re.IGNORECASE):
        return None
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9.'’/-]*|\[[^\]]+\]", text)
    runs: list[str] = []
    current: list[str] = []
    for token in tokens:
        alpha = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ]", "", token)
        is_title_token = bool(alpha) and len(alpha) >= 2 and alpha.upper() == alpha
        if token.isdigit() or is_title_token:
            current.append(token)
            continue
        if current:
            if len(current) >= 2:
                runs.extend(current)
            current = []
    if len(current) >= 2:
        runs.extend(current)
    candidate = " ".join(token for token in runs if not token.startswith("["))
    words = candidate.split()
    if not 4 <= len(words) <= 32:
        return None
    if _title_candidate_score(candidate) < 2:
        return None
    return candidate

def _split_title_author_block(block: SemanticBlock) -> str | None:
    """Return safe title text, including conservative OCR interleave recovery."""
    text = _strip_outer_markdown(block.source_text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    recovered = _recover_interleaved_title(text)
    if recovered:
        return recovered
    if len(lines) > 1:
        candidate = lines[0]
        remainder = " ".join(lines[1:])
        if _title_candidate_score(candidate) >= 3 and (
            _looks_like_name_list(remainder)
            or is_author_metadata_block(remainder)
            or re.search(r"@|\[[0-9* ]+\]", remainder)
        ):
            return candidate
    if re.search(r"@|\bORCID\b|\[[0-9* ]+\]|\([0-9* ]+\)", text, flags=re.IGNORECASE):
        return None
    if block.kind != "heading" and any(marker in text.casefold() for marker in (
        "universitas", "university", "fakultas", "faculty", "department", "departemen",
        "program studi", "alamat", "telp",
    )):
        return None
    words = text.split()
    if len(words) > 32:
        return None
    return text


def _looks_like_mixed_title_author_block(
    block: SemanticBlock,
    *,
    state: str,
    title_seen: bool,
) -> bool:
    if title_seen or state != "PREAMBLE" or block.kind != "paragraph":
        return False
    text = _strip_outer_markdown(block.source_text)
    words = text.split()
    if len(words) < 16:
        return False
    marker = bool(re.search(r"\[[0-9* ]+\]|\([0-9* ]+\)|@|\b(?:ORCID|dosen|mahasiswa|universitas|university)\b", text, flags=re.IGNORECASE))
    uppercase_words = sum(word.isupper() and len(word) > 1 for word in words)
    return marker and uppercase_words >= 3


def _title_candidate_from_block(block: SemanticBlock) -> str | None:
    if block.kind not in {"heading", "paragraph"}:
        return None
    text = _split_title_author_block(block)
    if not text or len(text) > 240:
        return None
    normalized_text = normalize_semantic_heading(text)
    if re.search(
        r"(?i)\b(?:picture\s*\[|intentionally\s+omitted|view\s+metadata|"
        r"provided\s+by|core\.ac\.uk|part\s+of\s+the\s+.+\bcommons\b)\b",
        text,
    ):
        return None
    direct_family = DIRECT_FAMILY_ALIASES.get(normalized_text)
    if direct_family in (SEMANTIC_FAMILIES | TERMINAL_FAMILIES | DROP_FAMILIES) or normalized_text in DROP_HEADING_ALIASES:
        return None
    metadata_spans = _metadata_spans(text)
    if metadata_spans and metadata_spans[0].start() == 0:
        return None
    if (block.kind != "heading" and _REFERENCE_ENTRY_RE.match(text)) or _CAPTION_RE.match(text):
        return None
    if _is_page_furniture_line(text):
        return None
    title_terms = re.compile(
        r"(?i)\b(?:title|judul|research|penelitian|study|studi|analysis|analisis|effect|pengaruh|"
        r"learning|pembelajaran|application|aplikasi|method|metode|design|desain|system|sistem)\b"
    )
    if is_author_metadata_block(text) or (
        _looks_like_name_list(text)
        and block.kind != "heading"
    ) or (
        _looks_like_name_list(text)
        and _has_strong_author_evidence(text)
    ) or (
        block.kind == "heading"
        and len(text.split()) <= 16
        and re.search(r"\[[a-z*]+\]", text, flags=re.IGNORECASE)
        and ("," in text or re.search(r"\band\b|\s&\s", text, flags=re.IGNORECASE))
    ):
        return None
    if FRONT_MATTER_NOISE_RE.search(text):
        return None
    if text.endswith((".", ";", "!")):
        return None
    minimum_words = 3 if block.kind == "heading" else 4
    if not (minimum_words <= len(text.split()) <= 32):
        return None
    return text


def _collect_title_candidates(blocks: list[SemanticBlock]) -> list[tuple[int, int, str]]:
    candidates: list[tuple[int, int, str]] = []
    for block in blocks:
        normalized = normalize_semantic_heading(block.source_text) if block.kind == "heading" else ""
        direct = DIRECT_FAMILY_ALIASES.get(normalized)
        if direct in {"metadata_abstract", "metadata_keywords"}:
            continue
        if direct in {
            "background", "literature_review",
            "methodology", "results", "discussion", "results_discussion", "conclusion",
            "futurework", "references", "appendix", "acknowledgment",
        }:
            break
        if normalized in DROP_HEADING_ALIASES or normalized in {
            "title", "article title", "judul", "filename", "file name",
        }:
            continue
        candidate = _title_candidate_from_block(block)
        if candidate:
            heading_match = _MARKDOWN_HEADING_RE.match(block.source_text.strip())
            heading_bonus = 6 if heading_match and len(heading_match.group(1)) == 1 else 0
            candidates.append((
                block.ordinal,
                _title_candidate_score(candidate, heading=block.kind == "heading") + heading_bonus,
                candidate,
            ))
    return [candidate for candidate in candidates if candidate[1] >= 2]

def _select_title_candidates(blocks: list[SemanticBlock]) -> list[tuple[int, str]]:
    candidates = _collect_title_candidates(blocks)
    if not candidates:
        return []
    blocks_by_ordinal = {block.ordinal: block for block in blocks}
    primary = max(candidates, key=lambda item: (item[1], -item[0]))
    selected = [(primary[0], primary[2])]
    for ordinal, _score, candidate in sorted(candidates, key=lambda item: (-item[1], item[0])):
        if ordinal == primary[0]:
            continue
        candidate_block = blocks_by_ordinal.get(ordinal)
        if candidate_block is None or candidate_block.kind != "heading":
            continue
        if _title_signature(candidate) == _title_signature(primary[2]):
            continue
        if _titles_equivalent(candidate, primary[2]):
            continue
        # A compact name-like heading after the primary title is much more
        # likely to be an author line than a bilingual alternate title. Keep
        # the primary title stable and let the alternate remain absent rather
        # than promoting an unverified author line.
        if _looks_like_name_list(candidate) and not _has_strong_author_evidence(candidate):
            continue
        selected.append((ordinal, candidate))
        break
    return selected

def _select_title_candidate(blocks: list[SemanticBlock]) -> tuple[int, str] | None:
    selected = _select_title_candidates(blocks)
    return selected[0] if selected else None

def _titles_equivalent(left: str, right: str) -> bool:
    left_signature = _title_signature(left)
    right_signature = _title_signature(right)
    if not left_signature or not right_signature:
        return False
    if left_signature == right_signature:
        return True
    left_tokens, right_tokens = _title_tokens(left), _title_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    overlap = len(left_tokens & right_tokens) / max(min(len(left_tokens), len(right_tokens)), 1)
    return overlap >= 0.85 and (left_signature.startswith(right_signature) or right_signature.startswith(left_signature))


def _looks_like_document_title(block: SemanticBlock, state: str, title_seen: bool) -> bool:
    return (
        not title_seen
        and state == "PREAMBLE"
        and block.kind == "paragraph"
        and _title_candidate_from_block(block) is not None
    )


def _looks_like_standalone_heading(
    block: SemanticBlock,
    *,
    strict: bool = False,
) -> bool:
    if block.kind == "heading":
        return not _looks_like_numeric_or_table_heading(block.source_text)
    if block.kind != "paragraph" or "\n" in block.source_text:
        return False
    source = _strip_outer_markdown(block.source_text)
    normalized_source = normalize_semantic_heading(source)
    if (
        normalized_source in {"references", "appendix"}
        and source == source.casefold()
        and len(source.split()) <= 2
    ):
        # A native table cell can be bold and arrive as a one-word paragraph;
        # it is not sufficient evidence for a terminal section boundary.
        return False
    if strict:
        # Native layout has already made the geometry decision. The one safe
        # paragraph exceptions are fully emphasized section markers and short
        # numbered labels emitted as ordinary paragraphs by some PDF layouts.
        source = str(block.source_text or "").strip()
        normalized = normalize_semantic_heading(source)
        if normalized in DIRECT_FAMILY_ALIASES or normalized in DROP_HEADING_ALIASES:
            return not _looks_like_numeric_or_table_heading(source)
        emphasized = bool(
            re.fullmatch(r"[*_`]+\s*.+?\s*[*_`]+", source, flags=re.DOTALL)
        )
        if emphasized and normalized in DIRECT_FAMILY_ALIASES:
            return True
        if _NUMBERED_HEADING_RE.match(source):
            number_match = re.match(r"^\s*(\d+)", source)
            if number_match and int(number_match.group(1)) > 20:
                return False
            return (
                len(source.split()) <= 16
                and not source.endswith((".", ";", ":", "?", "!"))
            )
        if _looks_like_ocr_top_level_heading(source):
            # p4llm sometimes emits a top-level numbered heading without a
            # Markdown marker, while OCR spacing splits its first word
            # (``4 M ODEL F INE...``).  Treat the short, numeric-led line as a
            # structural heading so a preceding table cannot swallow it.
            return len(source.split()) <= 18 and not re.search(r"[%|]", source)
        return False
    source = _strip_outer_markdown(block.source_text)
    if not source or len(source) > 120 or "@" in source or "http" in source.casefold():
        return False
    if _REFERENCE_ENTRY_RE.match(source) or _CAPTION_RE.match(source) or source.endswith((".", ";", "?", "!")):
        return False
    normalized = normalize_semantic_heading(source)
    if normalized in DIRECT_FAMILY_ALIASES or normalized in DROP_HEADING_ALIASES:
        return True
    if re.match(r"^(?:\d+(?:\.\d+){0,5}|[ivxlcdm]+|[a-z])\s*[.)]\s+", source, flags=re.IGNORECASE):
        if block.kind == "paragraph":
            return len(source.split()) <= 16 and not source.endswith((".", ";", ":", "?", "!"))
        return len(source.split()) <= 14
    letters = [char for char in source if char.isalpha()]
    if not letters:
        return False
    alpha_tokens = [word for word in source.split() if word[:1].isalpha()]
    if not alpha_tokens:
        return False
    numeric_tokens = [word for word in source.split() if not any(char.isalpha() for char in word)]
    if len(numeric_tokens) >= max(1, len(source.split()) // 2):
        return False
    if letters and source.isupper() and len(source.split()) <= 16:
        return True
    words = source.split()
    if source[:1].islower():
        return False
    return 1 <= len(words) <= 10 and all(
        word[:1].isupper() or word.isupper()
        for word in words
        if word[:1].isalpha()
    )


def _is_layout_noise_block(block: SemanticBlock) -> bool:
    text = _normalize_retrieval_markup(block.source_text)
    lowered = text.casefold()
    if not text:
        return True
    normalized_heading = normalize_semantic_heading(block.source_text)
    if DIRECT_FAMILY_ALIASES.get(normalized_heading) in SEMANTIC_FAMILIES:
        return False
    if _has_section_enumerator(block.source_text) and _looks_like_standalone_heading(block):
        return False
    if _PICTURE_TEXT_RE.search(text):
        return True
    if _is_page_furniture_line(text):
        return True
    if block.page_edge and block.page_index > 0 and "\n" not in block.source_text and len(text) <= 220:
        return True
    if re.fullmatch(r"(?:https?://|www\.)[^\s]+", text, flags=re.IGNORECASE):
        return True
    if re.fullmatch(r"(?:[A-Z0-9-]+\s+){1,8}[A-Z0-9-]+", text) and len(text) <= 80:
        return True
    noise_hits = len(FRONT_MATTER_NOISE_RE.findall(text))
    if noise_hits and len(text) <= 360 and "\n" not in text:
        return True
    if any(marker in lowered for marker in ("header logo", "publisher name", "corresponding author email")):
        return True
    return False


def _is_front_matter_noise(block: SemanticBlock, state: str, title_seen: bool) -> bool:
    # Heading roles are resolved by alias/terminal logic below; do not let
    # front-matter lexical heuristics drop scientific section headings.
    if block.kind == "heading":
        normalized_heading = normalize_semantic_heading(block.source_text)
        return normalized_heading == "research" or normalized_heading in (
            DROP_HEADING_ALIASES | FRONT_MATTER_LABEL_ALIASES
        )
    text = block.normalized_text
    lowered = text.casefold()
    if _PICTURE_TEXT_RE.search(text):
        return True
    if _looks_like_author_tail(text):
        return True
    if (
        state in {"PREAMBLE", "TITLE", "METADATA_ABSTRACT", "METADATA_KEYWORDS"}
        and _looks_like_front_matter_label_line(text)
    ):
        return True
    if state in {"PREAMBLE", "TITLE"} and normalize_semantic_heading(text) in FRONT_MATTER_LABEL_ALIASES:
        return True
    if state in {"METADATA_ABSTRACT", "METADATA_KEYWORDS"} and _looks_like_author_tail(text):
        return True
    if is_template_metadata(text) or is_author_metadata_block(text):
        return True
    if (
        state in {"PREAMBLE", "TITLE", "METADATA_ABSTRACT", "METADATA_KEYWORDS"}
        and _is_affiliation_line(text)
        and not (
            state == "METADATA_ABSTRACT"
            and (
                _looks_like_abstract_body(text)
                or _looks_like_abstract_continuation(text)
            )
        )
    ):
        return True
    if state in {"PREAMBLE", "TITLE"}:
        if title_seen and block.kind == "paragraph" and _looks_like_post_title_author_line(text):
            return True
        if title_seen and re.search(
            r"(?i)\b(?:citing\s+articles|view\s+citing\s+articles|"
            r"to\s+cite\s+this\s+article|to\s+link\s+to\s+this\s+article)\b|"
            r"https?://(?:doi\.org|www\.)",
            text,
        ):
            return True
        if (
            _looks_like_front_matter_author_block(text)
            and len(text.split()) <= 16
            and not _looks_like_unlabeled_abstract_candidate(text)
        ):
            return True
        marker_hits = len(FRONT_MATTER_NOISE_RE.findall(text))
        if marker_hits >= 1 and not any(alias in lowered for alias in ("abstract", "abstrak", "keyword", "kata kunci")):
            return True
        if "@" in text or any(marker in lowered for marker in ("universitas", "university", "departemen", "department", "fakultas", "faculty", "correspondence", "korespondensi")):
            return True
        if (
            title_seen
            and normalize_semantic_heading(text) not in DIRECT_FAMILY_ALIASES
            and not _has_section_enumerator(text)
            and _looks_like_name_list(_heading_lexeme(text))
        ):
            return True
    return False


def _is_masthead_or_page_noise(block: SemanticBlock, repeated_edges: set[str]) -> bool:
    if "\n" in block.source_text:
        return False
    key = _normalized_line_key(block.source_text)
    lowered = block.normalized_text.casefold()
    if key in repeated_edges and len(key) >= 12:
        return True
    if block.page_edge and _PAGE_NUMBER_RE.fullmatch(block.normalized_text.strip()):
        return True
    if block.page_edge and re.fullmatch(r"\d+\s+[A-Z][A-Za-z.'-]+\s*\|?", block.normalized_text.strip()):
        return True
    if re.search(r"(?i)(?:\|\s*|\s+)\d{1,4}$", block.normalized_text.strip()) and len(block.normalized_text.split()) <= 12:
        return True
    if _PAGE_FOOTER_RE.fullmatch(block.normalized_text.strip()) and block.page_index > 0:
        return True
    masthead_markers = ("issn", "e issn", "vol.", "volume", "copyright", "all rights reserved")
    return block.page_edge and sum(marker in lowered for marker in masthead_markers) >= 2


def _is_substantive_body_block(block: SemanticBlock) -> bool:
    """Identify prose that must not disappear during noise classification."""
    if block.kind not in {"paragraph", "equation"}:
        return False
    text = _normalize_retrieval_markup(block.source_text)
    if not text or _PICTURE_TEXT_RE.search(text):
        return False
    if _is_page_furniture_line(text):
        return False
    words = re.findall(r"\b[\w'-]+\b", text)
    if _looks_like_tabular_fragment(text):
        return False
    # A bibliography entry has a strong numeric/citation prefix.  The broad
    # legacy reference regex also matches ordinary prose that starts with a
    # capitalized word and contains an in-text year, e.g. ``Selain ... (2020)``.
    # Only reject that weak signal for short, single-sentence fragments; long
    # narrative blocks remain body even when a page break removes punctuation.
    explicit_reference_prefix = bool(
        re.match(r"^\s*(?:\[\d{1,3}\]|\d{1,3}[.)])\s+", text)
    )
    sentence_count = len(re.findall(r"[.!?](?:\s|$)", text))
    if _REFERENCE_ENTRY_RE.match(text) and (
        explicit_reference_prefix or (len(words) < 35 and sentence_count < 2)
    ):
        return False
    if len(words) >= 12:
        return True
    return len(words) >= 8 and len(text) >= 70 and bool(re.search(r"[.!?]", text))


def _looks_like_tabular_fragment(text: str) -> bool:
    """Reject title-like table rows without rejecting sentence fragments.

    Layout extraction can flatten a table row into a paragraph.  Those rows
    are commonly title-cased, contain no sentence punctuation, and are short
    enough to be distinguishable from a narrative block.  This signal is
    intentionally conservative: long prose with normal lower-case syntax is
    allowed through even when it contains numbers or citations.
    """
    value = _strip_outer_markdown(text)
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][\w'’-]*", value)
    number_tokens = re.findall(
        r"(?<!\w)\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+)?(?!\w)",
        value,
    )
    sentence_punctuation = bool(
        re.search(r"[!?]|(?<!\d)\.(?:\s|$)", value)
    )
    if not words:
        return len(number_tokens) >= 4
    if len(words) > 80:
        return False
    lowered = value.casefold()
    table_header_hits = sum(
        marker in lowered
        for marker in (
            "mean", "std. deviation", "standard deviation", "most extreme",
            "test statistic", "asymp. sig", "confidence interval",
        )
    )
    strong_table_header = any(
        marker in lowered
        for marker in ("most extreme", "test statistic", "asymp. sig")
    )
    if table_header_hits >= 2 and (not sentence_punctuation or strong_table_header):
        return True
    if not sentence_punctuation and len(value) >= 80:
        digit_ratio = sum(character.isdigit() for character in value) / max(len(value), 1)
        if digit_ratio >= 0.12 or len(number_tokens) >= 12:
            return True
    if len(words) < 8 or len(words) > 36 or sentence_punctuation:
        return False
    capitalized = sum(1 for word in words if word[:1].isupper())
    title_case_ratio = capitalized / max(len(words), 1)
    has_row_index = bool(re.search(r"\s\d{1,3}[.)]?\s+[A-ZÀ-ÖØ-öø-ÿ]", value))
    return title_case_ratio >= 0.55 and has_row_index


def _is_visual_noise(block: SemanticBlock) -> bool:
    if block.kind == "heading":
        normalized = normalize_semantic_heading(block.source_text)
        if normalized in DIRECT_FAMILY_ALIASES or normalized in DROP_HEADING_ALIASES:
            return False
    if block.kind in {"image", "ocr_image", "table", "html_table", "equation"}:
        return True
    caption_text = re.sub(r"[*_`]", "", _strip_outer_markdown(block.source_text)).strip()
    if _CAPTION_RE.match(caption_text) and len(block.source_text) <= 260:
        return True
    return False


def _preserve_body_through_layout_filter(
    block: SemanticBlock,
    *,
    state: str,
    repeated_edges: set[str],
) -> bool:
    """Prevent semantic body loss while retaining explicit layout filtering."""
    if state in {"PREAMBLE", "TITLE"}:
        return False
    if state in {"METADATA_ABSTRACT", "METADATA_KEYWORDS"} and re.search(
        r"(?i)\b(?:received|accepted|published|submitted|revised|diterima|"
        r"disetujui|diterbitkan|direvisi|article\s+history|riwayat\s+artikel)\b",
        block.normalized_text,
    ):
        return False
    if block.page_edge or _normalized_line_key(block.source_text) in repeated_edges:
        return False
    if _is_masthead_or_page_noise(block, repeated_edges):
        return False
    if _is_retrieval_boilerplate(block) or is_author_metadata_block(block.normalized_text):
        return False
    if _is_visual_noise(block) or _looks_like_numeric_or_table_heading(block.source_text):
        return False
    if _is_substantive_body_block(block):
        return True
    # Column extraction can leave a legitimate narrative fragment with fewer
    # than twelve words or without terminal punctuation. Preserve it once the
    # semantic body has started unless it has an explicit table/noise signal.
    return len(re.findall(r"\b[\w'-]+\b", block.normalized_text)) >= 6


def _looks_like_table_spillover_block(block: SemanticBlock) -> bool:
    """Identify row fragments emitted after a visual table ends."""
    if block.kind not in {"paragraph", "heading"}:
        return False
    text = _strip_outer_markdown(block.source_text)
    if not text:
        return True
    # A table/caption tail is a layout hint, not a permission to discard
    # prose.  Once a block has enough narrative evidence, it closes the tail
    # and is handled by the normal body path below.
    if _is_substantive_body_block(block):
        return False
    if _is_page_furniture_line(text) or _looks_like_reference_entry(text):
        return True
    normalized = normalize_semantic_heading(text)
    if DIRECT_FAMILY_ALIASES.get(normalized) in SEMANTIC_FAMILIES:
        return True
    if _has_section_enumerator(text) and not _has_top_level_section_marker(text):
        return True
    if re.search(r"\b(?:19|20)\d{2}\b", text) and not re.search(r"[.!?]", text):
        return True
    words = re.findall(r"\b[\w'-]+\b", text)
    punctuation_free = re.sub(r"(?<!\w)\d{1,4}[.)]?", " ", text)
    if re.search(r"\b\d{1,2}\b", text) and not re.search(r"[.!?]", punctuation_free):
        return True
    return len(words) <= 18 and not re.search(r"[.!?]", punctuation_free)


def _recover_embedded_table_body(
    block: SemanticBlock,
    *,
    state: str,
    active_family: str | None,
) -> str:
    """Recover prose placed in the first cell of a flattened table block.

    Some PDF layouts emit a narrative paragraph and the following literature
    table as one pipe-delimited block.  Treating the whole block as a table
    loses the paragraph.  Recover only the prose before a line-level table
    heading; actual rows remain governed by the normal table-tail filter.
    """
    if block.kind not in {"table", "html_table"}:
        return ""
    source = str(block.source_text or "").replace("<br>", "\n")
    table_heading = re.search(
        r"(?im)^\s*\|?\s*\*{0,2}(?:table|tabel)\s+\d+\b",
        source,
    )
    if not table_heading:
        return ""
    prefix = source[:table_heading.start()].strip(" |\n")
    if not prefix:
        return ""
    candidate = SemanticBlock(
        page_index=block.page_index,
        ordinal=block.ordinal,
        kind="paragraph",
        source_text=prefix,
        normalized_text=normalize_ocr_text(prefix),
    )
    if not _is_substantive_body_block(candidate):
        return ""
    cleaned, _ = _clean_noise_lines(
        prefix,
        state=state,
        active_family=active_family,
    )
    return _safe_inline_cleanup(cleaned)


def _strip_inline_layout_noise(text: str) -> str:
    cleaned = str(text or "")
    patterns = (
        r"(?i)\b(?:p-?issn|e-?issn|issn)\s*[:=]?\s*[0-9x-]+",
        r"(?i)\bdoi\s*[:=]?\s*\S+",
        r"(?i)\b(?:received|accepted|published|submitted|revised|diterima|disetujui|diterbitkan)\s*[:：-]?\s*\d{1,2}\s+[A-Za-z]+\s+\d{4}",
        r"(?i)https?://\S+|www\.\S+",
        r"(?i)\b(?:corresponding\s+author|author\s+email|email|alamat|address)\s*[:：]?\s*\S+@\S+",
    )
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned)
    return cleaned


def _looks_like_abstract_body(text: str) -> bool:
    normalized = _normalize_retrieval_markup(text)
    words = re.findall(r"\b[\w'-]+\b", normalized)
    if len(words) < 35:
        return False
    sentence_count = len(re.findall(r"[.!?](?:\s|$)", normalized))
    if sentence_count < 2:
        return False
    if re.match(
        r"(?i)^(?:this\s+(?:study|research)|the\s+(?:study|research)|researchers?\s+|"
        r"penelitian\s+ini|studi\s+ini|abstrak\s*[:：-])\b",
        normalized,
    ):
        return True
    id_hits = sum(normalized.casefold().count(cue) for cue in (
        "penelitian ini", "studi ini", "permasalahan dalam penelitian",
        "bertujuan", "metode", "hasil", "kesimpulan",
    ))
    en_hits = sum(normalized.casefold().count(cue) for cue in (
        "this study", "this research", "the purpose", "method",
        "results", "conclusion",
    ))
    return max(id_hits, en_hits) >= 3


def _looks_like_abstract_continuation(text: str) -> bool:
    """Keep short abstract fragments split by a PDF page header."""
    normalized = _normalize_retrieval_markup(text)
    lowered = normalized.casefold()
    words = re.findall(r"\b[\w'-]+\b", normalized)
    if len(words) < 8 or any(marker in lowered for marker in (
        "@", "universitas", "university", "department", "departemen",
        "fakultas", "faculty", "program studi", "correspondence",
        "korespondensi", "issn", "doi",
    )):
        return False
    return any(marker in lowered for marker in (
        "hasil", "results", "uji", "test", "regresi", "regression",
        "signifikan", "significant", "kelas kontrol", "control class",
        "kelas eksperimen", "experimental class", "kesimpulan", "conclusion",
    ))

def _looks_like_prose_keyword_body(text: str) -> bool:
    normalized = _normalize_retrieval_markup(text)
    words = re.findall(r"\b[\w'-]+\b", normalized)
    if len(words) < 14:
        return False
    if _looks_like_abstract_body(normalized):
        return True
    sentence_count = len(re.findall(r"[.!?](?:\s|$)", normalized))
    if sentence_count >= 2:
        return True
    # A keyword list normally has clear delimiters. A long undelimited
    # sentence is prose even when PDF extraction leaves only one period.
    return len(words) >= 24 and not re.search(r"[,;|•·]", normalized)


def _looks_like_clean_keyword_body(text: str) -> bool:
    """Accept a bounded keyword list, never a nearby prose paragraph."""
    normalized = _normalize_retrieval_markup(text)
    if not normalized or "|" in normalized:
        return False
    if _looks_like_prose_keyword_body(normalized):
        return False
    terms = [
        term.strip()
        for term in re.split(r"[;,|•·\n]+", normalized)
        if term.strip()
    ]
    if not terms or len(terms) > 32:
        return False
    if any(len(term.split()) > 10 for term in terms):
        return False
    if any(
        len(term.split()) >= 4
        and re.search(
            r"(?i)\b(?:this|that|these|those|the|and|or|is|are|was|were|"
            r"be|been|being|should|would|could|with|from|into|than)\b",
            term,
        )
        for term in terms
    ):
        return False
    if len(re.findall(r"[.!?](?:\s|$)", normalized)) >= 2:
        return False
    return True


def _looks_like_unlabeled_abstract_candidate(text: str) -> bool:
    """Recognize a strong front-matter abstract without trusting a label."""
    normalized = _normalize_retrieval_markup(text)
    lowered = normalized.casefold()
    words = re.findall(r"\b[\w'-]+\b", normalized)
    if len(words) < 45 or len(re.findall(r"[.!?](?:\s|$)", normalized)) < 2:
        return False
    if any(marker in lowered for marker in (
        "article history", "riwayat artikel", "received:", "accepted:",
        "published:", "issn", "doi:", "corresponding author", "@",
        "question:", "pertanyaan:", "answer:", "jawaban:",
    )):
        return False
    id_cues = (
        "penelitian", "studi", "bertujuan", "menggunakan", "analisis",
        "hasil", "kesimpulan", "data", "metode",
    )
    en_cues = (
        "this study", "this research", "this paper", "we propose",
        "we introduce", "method", "results", "conclusion", "experiments",
        "benchmark", "data",
    )
    cue_hits = sum(lowered.count(cue) for cue in id_cues + en_cues)
    return cue_hits >= 3


def _looks_like_front_matter_label_line(text: str) -> bool:
    value = _strip_outer_markdown(text)
    return bool(re.match(
        r"(?i)^\s*(?:name|institution|affiliation|journal\s+homepage|"
        r"corresponding\s+author|date|code|data|contact)\s*[:：]",
        value,
    ))


def _looks_like_method_body(text: str) -> bool:
    """Recognize method prose that a PDF extractor placed before its heading."""
    normalized = _normalize_retrieval_markup(text)
    words = re.findall(r"\b[\w'-]+\b", normalized)
    if len(words) < 12:
        return False
    lowered = normalized.casefold()
    method_markers = (
        "metode penelitian", "research method", "data dikumpulkan", "data collection",
        "sample", "sampel", "questionnaire", "kuesioner", "instrument", "instrumen",
        "respondent", "responden", "likert", "statistical", "statistik", "mean",
        "variabel", "variable", "skala", "scale", "uji", "test",
    )
    marker_hits = sum(marker in lowered for marker in method_markers)
    sentence_count = len(re.findall(r"[.!?](?:\s|$)", normalized))
    return marker_hits >= 1 and (sentence_count >= 1 or len(words) >= 24)

def _metadata_body_cleanup(text: str, family: str) -> str:
    """Remove administrative column text from recovered metadata spans."""
    cleaned = str(text or "")
    if family == "metadata_keywords":
        cleaned = re.split(
            r"(?i)\s*[\(\[]?\s*(?:received|accepted|published|submitted|revised|"
            r"diterima|disetujui|diterbitkan|direvisi|article\s+history|"
            r"riwayat\s+artikel)\b",
            cleaned,
            maxsplit=1,
        )[0]
    cleaned = re.sub(
        r"(?is)\bcorrespondence\s*:\s*email\s*:\s*\S+",
        " ",
        cleaned,
    )
    cleaned = re.sub(
        r"(?i)\b(?:correspondence|affiliation)\s*:\s*",
        " ",
        cleaned,
    )
    cleaned = re.sub(
        r"(?i)\b(?:submission|revision|accepted|published|submitted|received|revised|"
        r"diterima|disetujui|diterbitkan)\s*:\s*"
        r"(?:[A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]+\s+\d{4})",
        " ",
        cleaned,
    )
    affiliation_pattern = re.compile(
        r"(?is)(?:\b\d+(?:\s*,\s*\d+)+\s+)?"
        r"\b(?:institut|universitas|university|college|fakultas|faculty|"
        r"department|departemen|jurusan|school)\b"
        r"(?:\s+[A-Z][\w'-]*){1,8}\s*"
        r"(?=\b(?:penelitian|studi|menggunakan|hasil|this|study|research|using|the|data|"
        r"buku|jurnal|laporan|artikel|books|journals|reports|articles)\b)",
    )
    affiliation_match = affiliation_pattern.search(cleaned)
    if affiliation_match:
        cleaned = affiliation_pattern.sub(" ", cleaned)
        # ponytail: capitalized-run cleanup handles OCR affiliation tails; use page
        # coordinates when extractor exposes them to remove this heuristic ceiling.
        cleaned = re.sub(
            r"\b(?:[A-Z][a-z'-]+\s+){1,4}"
            r"(?=(?:buku|jurnal|laporan|artikel|books|journals|reports|articles)\b)",
            " ",
            cleaned,
        )
    cleaned = re.sub(r"\s*:\s*", " ", cleaned)
    cleaned = re.split(
        r"(?is)\b(?:how\s+to\s+cite|suggested\s+citation|journal\s+homepage|published\s+by|"
        r"this\s+is\s+an\s+open\s+access|creative\s+commons|all\s+rights\s+reserved)\b",
        cleaned,
        maxsplit=1,
    )[0]
    cleaned = re.sub(r"(?i)\b(?:article\s+info|article\s+hist(?:ory|osry)|informasi\s+artikel|riwayat\s+artikel)\b", " ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:received|final\s+revised|revised|accepted|published|submitted|diterima|direvisi|disetujui|diterbitkan)\b", " ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b", " ", cleaned)
    cleaned = re.sub(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b", " ", cleaned)
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" *_`-–—:; ")


def _safe_inline_cleanup(text: str) -> str:
    cleaned = _strip_inline_layout_noise(str(text or ""))
    for pattern in INLINE_NOISE_SUBSTRING_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return _normalize_retrieval_markup(cleaned)



def _looks_like_reference_entry(text: str) -> bool:
    normalized = _normalize_retrieval_markup(text)
    if not normalized:
        return False
    if _REFERENCE_ENTRY_RE.match(normalized):
        return True
    lowered = normalized.casefold()
    cue_count = sum((
        bool(re.search(r"\b(?:19|20)\d{2}[a-z]?\b", normalized)),
        bool(re.search(r"\bdoi\b|https?://|www\.", lowered)),
        bool(re.search(r"\bvol\.?\s*\d|\bpp\.?\s*\d", lowered)),
        "“" in normalized or '"' in normalized,
    ))
    return cue_count >= 3 and len(normalized.split()) >= 8


def _looks_like_standalone_reference_entry(text: str) -> bool:
    """Use a stricter prefix gate for headingless bibliography detection."""
    normalized = _normalize_retrieval_markup(text)
    if not normalized or len(normalized.split()) < 6:
        return False
    author_or_number_prefix = re.match(
        r"(?i)^(?:\[\d{1,3}\]|\d{1,3}[.)]\s+|"
        r"[A-Z][A-Za-z.'-]{0,3}\s+[A-Z][A-Za-z.'-]+(?:,|\s+and\b)|"
        r"(?:[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,3}),\s*[A-Z])",
        normalized,
    )
    if not author_or_number_prefix:
        return False
    return bool(
        re.search(r"\b(?:19|20)\d{2}[a-z]?\b", normalized, flags=re.IGNORECASE)
        or re.search(r"\bdoi\b|https?://|www\.", normalized, flags=re.IGNORECASE)
    )


def _reference_entry_count(text: str) -> int:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return 0
    line_hits = sum(1 for line in lines if _looks_like_reference_entry(line))
    if line_hits:
        return line_hits
    joined = " ".join(lines)
    if not _looks_like_reference_entry(joined):
        return 0
    year_hits = len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", joined, flags=re.IGNORECASE))
    numbered_hits = len(re.findall(r"(?:^|\s)\[\d{1,3}\]", joined))
    return max(1, year_hits, numbered_hits)

def _reference_marker_diversity(texts: list[str]) -> int:
    cluster_text = " ".join(text.casefold() for text in texts)
    return sum((
        bool(re.search(r"\b(?:19|20)\d{2}[a-z]?\b", cluster_text)),
        bool(re.search(r"\bdoi\b|https?://|www\.", cluster_text)),
        bool(re.search(r"\b(?:vol\.?|pp\.?|journal|jurnal|publisher)\b", cluster_text)),
        bool(re.search(r"\[[0-9]{1,3}\]", cluster_text)),
    ))

def _reference_cluster_ordinals_after(
    blocks: list[SemanticBlock],
    start_ordinal: int,
    *,
    minimum_entries: int = 2,
) -> set[int]:
    """Return contiguous reference-like blocks after recovered terminal order."""
    selected: set[int] = set()
    run: list[int] = []
    for block in blocks:
        if block.ordinal <= start_ordinal:
            continue
        is_reference = (
            block.kind in {"paragraph", "equation"}
            and _looks_like_reference_entry(block.normalized_text)
        )
        if is_reference:
            run.append(block.ordinal)
            continue
        if len(run) >= minimum_entries:
            selected.update(run)
        run = []
    if len(run) >= minimum_entries:
        selected.update(run)
    return selected


def _find_headingless_reference_cutoff(blocks: list[SemanticBlock]) -> tuple[int, float] | None:
    """Find one conservative terminal cutoff for unheaded bibliography tails."""
    nonblank = [block for block in blocks if block.normalized_text.strip()]
    if len(nonblank) < 6:
        return None
    minimum_ordinal = int(len(blocks) * 0.70)
    for position, candidate in enumerate(nonblank):
        if candidate.ordinal < minimum_ordinal or candidate.kind not in {"paragraph", "equation"}:
            continue
        tail = nonblank[position:]
        if any(block.kind == "heading" for block in tail):
            continue
        window = tail[:6]
        window_texts = [block.normalized_text for block in window]
        window_units = sum(
            1 for text in window_texts if _looks_like_standalone_reference_entry(text)
        )
        marker_diversity = _reference_marker_diversity(window_texts)
        if window_units < 4 or marker_diversity < 2:
            continue
        substantive = [block for block in tail if block.kind not in {"image", "ocr_image", "table", "html_table"}]
        if not substantive:
            continue
        tail_counts = [
            1 if _looks_like_standalone_reference_entry(block.normalized_text) else 0
            for block in substantive
        ]
        continuity = sum(count > 0 for count in tail_counts) / len(tail_counts)
        if continuity < 0.70 or tail_counts[-1] <= 0:
            continue
        confidence = round(min(1.0, 0.55 + continuity * 0.25 + marker_diversity * 0.05), 3)
        return candidate.ordinal, confidence
    return None

def _tail_reference_starts(blocks: list[SemanticBlock]) -> dict[int, float]:
    cutoff = _find_headingless_reference_cutoff(blocks)
    return {cutoff[0]: cutoff[1]} if cutoff else {}


def _looks_like_terminal_child_candidate(
    block: SemanticBlock,
    terminal_family: str | None,
) -> bool:
    """Keep enumerated children inside a terminal content family.

    Many PDFs emit conclusion, recommendation, and future-work subheadings as
    ordinary paragraphs such as ``1.`` or ``A.``.  They are content belonging
    to the active terminal section, not unrelated top-level sections.
    """
    if terminal_family not in TERMINAL_CONTENT_FAMILIES:
        return False
    text = _strip_outer_markdown(block.source_text)
    if not text or _looks_like_numeric_or_table_heading(text):
        return False
    if not re.match(
        r"^\s*(?:\d+(?:\.\d+){0,5}|[A-Z])\s*[.)]\s+",
        text,
        flags=re.IGNORECASE,
    ):
        return False
    remainder = re.sub(
        r"^\s*(?:\d+(?:\.\d+){0,5}|[A-Z])\s*[.)]\s+",
        "",
        text,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    if not remainder:
        return False
    normalized = normalize_semantic_heading(remainder)
    if normalized in DROP_HEADING_ALIASES:
        return False
    return DIRECT_FAMILY_ALIASES.get(normalized) not in TERMINAL_FAMILIES

def _metadata_render_label(label: str) -> str:
    """Render source metadata lexeme once, without collapsing language aliases."""
    value = _strip_outer_markdown(label)
    value = re.sub(r"\s*[:：.\-]\s*$", "", value)
    return re.sub(r"\s+", " ", value).strip()

def _metadata_entry_key(label: str, body: str) -> tuple[str, str]:
    return normalize_semantic_heading(_metadata_render_label(label)), _title_signature(body)


def _append_deferred_metadata_residual(parts: list[str], residual: str) -> str | None:
    """Return metadata spillover to the semantic body without reattaching it.

    A PDF extractor can emit ``Abstract ... Keywords ... A. Pendahuluan`` as
    one physical block.  The abstract boundary is authoritative for metadata,
    but the text after that boundary is still source body and must remain
    retrievable.  The first structural body marker is promoted to a canonical
    H2; the residual narrative is then appended outside the metadata field.
    """
    value = str(residual or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not value:
        return None
    lines = value.splitlines()
    first_line = lines[0].strip()
    normalized = normalize_semantic_heading(first_line)
    family = DIRECT_FAMILY_ALIASES.get(normalized)
    body = value
    if family in SEMANTIC_FAMILIES and family not in {
        "metadata_abstract",
        "metadata_keywords",
    }:
        heading = _render_heading(first_line, 2, family)
        if heading:
            parts.append(heading)
            body = "\n".join(lines[1:]).strip()
    cleaned, _ = _clean_noise_lines(
        body,
        state="SEMANTIC",
        active_family=family,
    )
    cleaned = _safe_inline_cleanup(cleaned)
    if cleaned:
        parts.append(cleaned)
    return family

def _canonical_heading_label(family: str | None, lexeme: str) -> str:
    if family in {"metadata_abstract", "metadata_keywords"}:
        return _metadata_render_label(lexeme)
    if family in CANONICAL_SECTION_LABELS:
        return CANONICAL_SECTION_LABELS[family]
    return _normalize_retrieval_markup(lexeme)


def _render_heading(text: str, level: int, family: str | None = None) -> str:
    lexeme = _heading_lexeme(text)
    lexeme = _ENUMERATOR_RE.sub("", lexeme).strip()
    label = lexeme if level >= 3 else _canonical_heading_label(family, lexeme)
    if not label:
        return ""
    return f"{'###' if level >= 3 else '##'} {label} :"


def _render_output(parts: list[str]) -> str:
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(part.strip() for part in parts if part.strip())).strip()


def build_retrieval_markdown(
    raw_markdown: str | None,
    *,
    pages: list[dict[str, Any]] | None = None,
    return_result: bool = False,
    strict_headings: bool = False,
) -> str | SemanticBuildResult:
    """Build semantic retrieval Markdown without changing retention Markdown."""
    normalized_pages = _normalize_pages(raw_markdown, pages)
    repeated_edges, edge_by_page = _repeated_edge_lines(normalized_pages)
    blocks = _segment_semantic_blocks(normalized_pages, edge_by_page)
    tail_reference_starts = _tail_reference_starts(blocks)
    stack: list[_AcceptedHeading] = []
    parts: list[str] = []
    state = "PREAMBLE"
    title_seen = False
    title_lexeme = ""
    acknowledgement_depth: int | None = None
    terminal_reason: str | None = None
    terminal_family: str | None = None
    terminal_marker: str | None = None
    terminal_ordinal: int | None = None
    terminal_recovery_used = False
    terminal_recovery_target: int | None = None
    recovered_reference_ordinals: set[int] = set()
    terminal_content_started = False
    terminal_content_closed = False
    terminal_content_last_ordinal: int | None = None
    terminal_content_marker: str | None = None
    terminal_content_family: str | None = None
    semantic_section_started = False
    title_selections = _select_title_candidates(blocks)
    selected_title_ordinal = title_selections[0][0] if title_selections else None
    selected_title_lexeme = title_selections[0][1] if title_selections else ""
    selected_title_ordinals = {ordinal for ordinal, _ in title_selections}
    alternate_title_ordinal = title_selections[1][0] if len(title_selections) > 1 else None
    alternate_title_lexeme = title_selections[1][1] if len(title_selections) > 1 else ""
    title_unresolved = False
    metadata_signatures: dict[str, set[tuple[str, str]]] = {
        "metadata_abstract": set(),
        "metadata_keywords": set(),
    }
    recovered_metadata = _recover_metadata(blocks)
    rendered_metadata: set[tuple[str, str]] = set()
    rendered_body_part_indexes: dict[int, int] = {}
    methodology_heading_rendered = False
    last_heading_signature: str | None = None
    rendered_root_families: set[str] = set()
    table_tail_active = False

    if selected_title_lexeme:
        parts.extend(["## Title :", _safe_inline_cleanup(selected_title_lexeme)])
        title_seen = True
        title_lexeme = selected_title_lexeme
        state = "TITLE"
    if alternate_title_lexeme:
        parts.extend(["## Alternate Title :", _safe_inline_cleanup(alternate_title_lexeme)])

    for block_index, block in enumerate(blocks):
        if terminal_content_closed:
            block.role = "drop"
            block.drop_reasons.append("after_final_terminal_content")
            continue
        if terminal_reason is not None:
            if (
                not terminal_recovery_used
                and (
                    block.kind == "heading"
                    or DIRECT_FAMILY_ALIASES.get(
                        normalize_semantic_heading(block.source_text)
                    ) in TERMINAL_CONTENT_FAMILIES
                )
                and block.ordinal > (terminal_ordinal or -1)
                and DIRECT_FAMILY_ALIASES.get(normalize_semantic_heading(block.source_text))
                in {"discussion", "results", "results_discussion", "conclusion", "futurework"}
            ):
                terminal_recovery_used = True
                terminal_recovery_target = block.ordinal
                recovered_reference_ordinals = _reference_cluster_ordinals_after(
                    blocks, block.ordinal
                )
                terminal_reason = None
                terminal_family = None
                terminal_marker = None
                terminal_ordinal = None
            else:
                block.role = "drop"
                block.drop_reasons.append("after_terminal_cutoff")
                continue
        preview_normalized = normalize_semantic_heading(block.source_text)
        preview_heading = _looks_like_standalone_heading(block, strict=strict_headings)
        preview_is_boundary = (
            block.kind == "heading"
            or bool(_MARKDOWN_HEADING_RE.match(block.source_text.strip()))
            or bool(_NUMBERED_HEADING_RE.match(block.source_text.strip()))
        )
        preview_family, _preview_family_source = (
            _resolve_heading_family(block, block_index, blocks)
            if preview_heading
            else (None, None)
        )
        if terminal_content_started and block.ordinal > (terminal_content_last_ordinal or -1):
            if preview_family in TERMINAL_CONTENT_FAMILIES:
                terminal_content_family = preview_family
                terminal_content_last_ordinal = block.ordinal
                terminal_content_marker = _heading_lexeme(block.source_text)
            elif preview_family in TERMINAL_NOISE_FAMILIES or preview_normalized in DROP_HEADING_ALIASES:
                block.role = "drop"
                block.drop_reasons.append("after_final_terminal_content")
                terminal_content_closed = True
                continue
            elif (
                preview_is_boundary
                and preview_heading
                and _source_depth(block.source_text, default=1) <= 1
                and not _looks_like_terminal_child_candidate(block, terminal_content_family)
            ):
                block.role = "drop"
                block.drop_reasons.append("unrelated_section_after_terminal_content")
                terminal_content_closed = True
                continue
        if block.ordinal in recovered_reference_ordinals:
            block.role = "drop"
            block.drop_reasons.append("recovered_terminal_reference_cluster")
            continue
        if block.ordinal in recovered_metadata.consumed_ordinals:
            block.role = "keep"
            entries = recovered_metadata.entries_by_ordinal.get(block.ordinal, [])
            if not entries:
                block.drop_reasons.append("empty_metadata_suppressed")
                continue
            for entry in entries:
                render_label = (
                    _recovered_abstract_label(entry.language)
                    if entry.source_kind == "recovered"
                    else _metadata_render_label(entry.raw_label)
                )
                if not render_label:
                    block.drop_reasons.append("unknown_recovery_language")
                    continue
                entry_key = _metadata_entry_key(render_label, entry.body)
                if entry_key in rendered_metadata:
                    continue
                parts.append(f"## {render_label} :")
                parts.append(entry.body)
                rendered_metadata.add(entry_key)
                block.effective_family = entry.family
                block.family_source = "source_metadata_label"
            residual = recovered_metadata.residual_by_ordinal.get(block.ordinal)
            if residual:
                residual_family = _append_deferred_metadata_residual(parts, residual)
                if residual_family:
                    block.effective_family = residual_family
                    block.family_source = "deferred_metadata_residual"
            if entries:
                recovered_family = entries[-1].family
                if recovered_family == "metadata_abstract":
                    state = "METADATA_ABSTRACT"
                elif recovered_family == "metadata_keywords":
                    state = "METADATA_KEYWORDS"
            continue
        structural_marker = _detect_structural_section_marker(block.source_text)
        if structural_marker:
            marker_family, marker_label = structural_marker
            block.structural_marker = marker_label
            block.direct_family = marker_family
            block.effective_family = marker_family
            block.family_source = "structural_marker"
            if marker_family in TERMINAL_FAMILIES:
                block.role = "terminal"
                block.terminal_confidence = 1.0
                terminal_reason = f"explicit_{marker_family}_marker"
                terminal_family = marker_family
                terminal_marker = marker_label
                terminal_ordinal = block.ordinal
                continue
            block.role = "drop"
            block.drop_reasons.append("acknowledgment_subtree")
            acknowledgement_depth = _heading_level(block.source_text)
            continue

        if block.kind in {"table", "html_table"}:
            table_tail_active = True
            recovered_body = _recover_embedded_table_body(
                block,
                state=state,
                active_family=stack[-1].family if stack else None,
            )
            if recovered_body:
                block.role = "keep"
                block.effective_family = stack[-1].family if stack else "unknown"
                block.family_source = "embedded_table_body_recovery"
                block.drop_reasons.append("visual_table_noise_after_body_recovery")
                parts.append(recovered_body)
                rendered_body_part_indexes[block.ordinal] = len(parts) - 1
                for accepted_heading in stack:
                    accepted_heading.has_content = True
            else:
                block.role = "drop"
                block.drop_reasons.append("visual_table_noise")
            continue
        if _CAPTION_RE.match(_strip_outer_markdown(block.source_text)):
            table_tail_active = True
            block.role = "drop"
            block.drop_reasons.append("visual_caption_noise")
            continue
        if table_tail_active:
            new_section_boundary = bool(
                (
                    block.kind == "heading"
                    and preview_family not in rendered_root_families
                )
                or (
                    preview_heading
                    and _looks_like_ocr_top_level_heading(block.source_text)
                    and _source_depth(block.source_text, default=1) <= 1
                )
                or (
                    preview_family in SEMANTIC_FAMILIES
                    and preview_family not in {"metadata_abstract", "metadata_keywords"}
                    and _looks_like_ocr_top_level_heading(block.source_text)
                    and preview_family not in rendered_root_families
                )
            )
            if new_section_boundary:
                table_tail_active = False
            elif _looks_like_table_spillover_block(block):
                block.role = "drop"
                block.drop_reasons.append("table_spillover_noise")
                continue

        tail_confidence = tail_reference_starts.get(block.ordinal)
        if tail_confidence is not None:
            block.role = "terminal"
            block.effective_family = "references"
            block.family_source = "tail_fallback"
            block.terminal_confidence = tail_confidence
            terminal_reason = "tail_reference_density"
            terminal_family = "references"
            terminal_marker = None
            terminal_ordinal = block.ordinal
            continue
        if block.ordinal in selected_title_ordinals:
            block.role = "keep"
            block.effective_family = "document_title" if block.ordinal == selected_title_ordinal else "metadata_alternate_title"
            block.family_source = "title_candidate_selection"
            continue
        if (
            block.kind == "heading"
            and title_seen
            and not semantic_section_started
            and block.ordinal not in selected_title_ordinals
            and DIRECT_FAMILY_ALIASES.get(
                normalize_semantic_heading(block.source_text)
            ) not in SEMANTIC_FAMILIES
            and (
                _looks_like_name_list(_heading_lexeme(block.source_text))
                and (
                    len(_heading_lexeme(block.source_text).split()) <= 7
                    or bool(re.search(r"\[[0-9* ]+\]", block.source_text))
                )
            )
        ):
            block.role = "drop"
            block.drop_reasons.append("front_matter_author_heading")
            continue
        if _looks_like_mixed_title_author_block(block, state=state, title_seen=title_seen):
            block.role = "drop"
            block.drop_reasons.append("title_author_unresolved")
            title_unresolved = True
            continue
        title_candidate = _title_candidate_from_block(block)
        if (
            title_seen
            and title_candidate
            and _titles_equivalent(title_candidate, title_lexeme)
        ):
            block.role = "drop"
            block.drop_reasons.append("duplicate_document_title")
            continue

        layout_noise = (
            _is_layout_noise_block(block)
            or _is_masthead_or_page_noise(block, repeated_edges)
            or _is_retrieval_boilerplate(block)
            or _looks_like_author_heading(block, state, title_seen)
        )
        preserve_body = _preserve_body_through_layout_filter(
            block,
            state=state,
            repeated_edges=repeated_edges,
        )
        if (
            not preserve_body
            and preview_heading
            and _looks_like_ocr_top_level_heading(block.source_text)
            and _source_depth(block.source_text, default=1) <= 1
        ):
            # A top-level numbered heading emitted as a paragraph must survive
            # the table/layout filter so it can be projected as H2 below.
            preserve_body = True
        if layout_noise and not preserve_body:
            block.role = "drop"
            block.drop_reasons.append("front_matter_or_layout_noise")
            continue
        if _is_visual_noise(block):
            block.role = "drop"
            block.drop_reasons.append("visual_layout_noise")
            continue
        if _is_front_matter_noise(block, state, title_seen) and not preserve_body:
            block.role = "drop"
            block.drop_reasons.append("front_matter_noise")
            continue

        embedded_metadata = _embedded_metadata(block)
        if embedded_metadata:
            for label, family, body in embedded_metadata:
                cleaned_body, line_noise_reasons = _clean_noise_lines(
                    body, state=state, active_family=family
                )
                block.drop_reasons.extend(line_noise_reasons)
                body_signature = _title_signature(cleaned_body)
                entry_key = _metadata_entry_key(label, cleaned_body)
                if not body_signature or entry_key in metadata_signatures[family]:
                    continue
                metadata_signatures[family].add(entry_key)
                parts.append(f"## {_canonical_heading_label(family, label)} :")
                parts.append(_safe_inline_cleanup(cleaned_body))
                block.effective_family = family
                block.family_source = "embedded_direct"
            block.role = "keep"
            state = "SEMANTIC"
            continue

        inline = _inline_metadata(block)
        if inline:
            label, family, body = inline
            cleaned_body, line_noise_reasons = _clean_noise_lines(
                body, state=state, active_family=family
            )
            block.drop_reasons.extend(line_noise_reasons)
            body_signature = _title_signature(cleaned_body)
            entry_key = _metadata_entry_key(label, cleaned_body)
            block.role = "keep"
            block.effective_family = family
            block.family_source = "direct"
            if body_signature and entry_key not in metadata_signatures[family]:
                metadata_signatures[family].add(entry_key)
                parts.append(f"## {_canonical_heading_label(family, label)} :")
                if cleaned_body:
                    parts.append(_safe_inline_cleanup(cleaned_body))
            state = "METADATA_KEYWORDS" if family == "metadata_keywords" else "METADATA_ABSTRACT"
            continue

        normalized_block = normalize_semantic_heading(block.source_text)
        if (
            block.kind == "heading"
            and normalized_block in {
                "title", "article title", "judul", "filename", "file name",
            }
        ):
            block.role = "drop"
            block.drop_reasons.append("title_or_filename_marker")
            state = "PREAMBLE"
            continue
        if (
            block_index > 0
            and state == "PREAMBLE"
            and block.kind == "paragraph"
            and normalize_semantic_heading(blocks[block_index - 1].source_text)
            in {"filename", "file name"}
            and str(block.source_text).strip().casefold().endswith(".pdf")
        ):
            block.role = "drop"
            block.drop_reasons.append("filename_value")
            continue

        if (
            selected_title_ordinal is not None
            and block.ordinal == selected_title_ordinal
            and title_candidate
            and not title_seen
        ):
            title_lexeme = title_candidate
            block.heading_level = 1
            block.heading_lexeme = title_lexeme
            block.effective_family = "document_title"
            block.family_source = "direct"
            block.role = "keep"
            title_seen = True
            state = "TITLE"
            parts.append("## Title :")
            parts.append(_safe_inline_cleanup(title_lexeme))
            continue

        heading_candidate = _looks_like_standalone_heading(
            block,
            strict=strict_headings,
        )
        if (
            heading_candidate
            and not semantic_section_started
            and state in {"PREAMBLE", "TITLE", "METADATA_ABSTRACT", "METADATA_KEYWORDS"}
            and (
                _looks_like_front_matter_author_block(block.source_text)
                or _looks_like_front_matter_label_line(block.source_text)
            )
            and not _looks_like_unlabeled_abstract_candidate(block.source_text)
        ):
            block.role = "drop"
            block.drop_reasons.append("front_matter_author_line")
            continue
        if (
            (block.kind == "heading" or heading_candidate)
            and _looks_like_numeric_or_table_heading(block.source_text)
        ):
            block.role = "drop"
            block.drop_reasons.append("numeric_or_table_heading")
            continue
        heading_lexeme = _heading_lexeme(block.source_text) if heading_candidate else ""
        normalized_heading = normalize_semantic_heading(heading_lexeme) if heading_candidate else ""
        direct, direct_source = (
            _resolve_heading_family(block, block_index, blocks)
            if heading_candidate
            else (None, None)
        )
        if heading_candidate and _is_suspicious_heading(block, direct, title_seen, state):
            heading_candidate = False

        if heading_candidate:
            lexeme = _heading_lexeme(block.source_text)
            normalized_heading = normalize_semantic_heading(lexeme)
            direct, direct_source = _resolve_heading_family(
                block,
                block_index,
                blocks,
            )
            level = _heading_level(block.source_text)
            source_depth = _source_depth(block.source_text, default=1)
            explicit_source_heading = bool(
                _MARKDOWN_HEADING_RE.match(block.source_text.strip())
                or _NUMBERED_HEADING_RE.match(block.source_text)
            )
            parent_candidate = next(
                (candidate for candidate in reversed(stack) if candidate.level == 2),
                None,
            )
            numbered_direct_child = bool(
                direct
                and parent_candidate
                and block.kind == "paragraph"
                and _has_section_enumerator(block.source_text)
                and not _has_roman_section_marker(block.source_text)
            )
            child_marker = bool(re.search(r"[*_`]", block.source_text))
            has_existing_child = bool(
                parent_candidate
                and any(
                    candidate.level >= 3
                    for candidate in stack
                    if candidate.ordinal > parent_candidate.ordinal
                )
            )
            explicit_peer = bool(
                (
                    (
                        _NUMBERED_HEADING_RE.match(_strip_outer_markdown(block.source_text))
                        and parent_candidate is None
                    )
                    or _has_roman_section_marker(block.source_text)
                    or (
                        block.kind == "paragraph"
                        and _looks_like_ocr_top_level_heading(block.source_text)
                    )
                )
                and source_depth <= 1
                and level <= 2
                and (
                    not has_existing_child
                    or _has_roman_section_marker(block.source_text)
                    or (
                        block.kind == "paragraph"
                        and _looks_like_ocr_top_level_heading(block.source_text)
                    )
                )
            )
            repeated_root_family = bool(
                parent_candidate
                and direct in SEMANTIC_FAMILIES
                and direct not in {"metadata_abstract", "metadata_keywords"}
                and not explicit_peer
                and _same_section_root_family(direct, rendered_root_families)
            )
            inferred_child = bool(
                parent_candidate
                and parent_candidate.family != "document_title"
                and (direct is None or numbered_direct_child)
                and source_depth <= 1
                and not explicit_peer
                and (
                    child_marker
                    or has_existing_child
                    or _has_section_enumerator(block.source_text)
                )
            )
            if repeated_root_family:
                inferred_child = True
            elif (
                parent_candidate
                and direct is None
                and block.kind == "heading"
                and not _MARKDOWN_HEADING_RE.match(block.source_text.strip())
                and source_depth <= 1
                and not explicit_peer
                and not _looks_like_ocr_top_level_heading(block.source_text)
            ):
                # Native layout commonly emits every unnumbered child as an
                # H2-shaped source block. Once a canonical root is active,
                # retain that source heading as a bounded H3 child.
                inferred_child = True
            terminal_child = _looks_like_terminal_child_candidate(
                block,
                terminal_content_family,
            )
            if terminal_child and direct not in TERMINAL_CONTENT_FAMILIES:
                inferred_child = True
            if (direct is not None or explicit_source_heading or explicit_peer) and not inferred_child:
                while stack and stack[-1].source_depth >= source_depth:
                    stack.pop()
            parent_family = stack[-1].family if stack else None
            if acknowledgement_depth is not None and level <= acknowledgement_depth:
                acknowledgement_depth = None
            if normalized_heading in DROP_HEADING_ALIASES:
                block.role = "drop"
                block.drop_reasons.append("front_matter_heading")
                acknowledgement_depth = level
                continue
            if direct in TERMINAL_FAMILIES:
                block.role = "terminal"
                block.direct_family = direct
                block.effective_family = direct
                block.family_source = "direct"
                block.terminal_confidence = 1.0
                terminal_reason = f"explicit_{direct}_heading"
                terminal_family = direct
                terminal_marker = lexeme
                terminal_ordinal = block.ordinal
                continue
            if direct in DROP_FAMILIES:
                block.role = "drop"
                block.direct_family = direct
                block.effective_family = direct
                block.family_source = "direct"
                acknowledgement_depth = level
                continue
            if acknowledgement_depth is not None and level > acknowledgement_depth:
                block.role = "drop"
                block.effective_family = "acknowledgment"
                block.family_source = "inherited"
                block.drop_reasons.append("acknowledgment_subtree")
                continue

            if direct and not numbered_direct_child:
                family, source = direct, direct_source or "direct"
            elif numbered_direct_child:
                inherited_parent = stack[-1] if stack else parent_candidate
                family, source = (
                    inherited_parent.family if inherited_parent else "unknown",
                    "inherited",
                )
            elif title_seen and _titles_equivalent(lexeme, title_lexeme):
                block.role = "drop"
                block.drop_reasons.append("duplicate_document_title")
                continue
            elif not title_seen and state == "PREAMBLE" and block.kind == "heading":
                family, source = "document_title", "direct"
                title_seen = True
                level = 1
            elif explicit_peer:
                # A numbered top-level paragraph such as ``4 MODEL...`` is a
                # real peer section even when p4llm omitted the Markdown marker.
                family, source = "unknown", "unknown"
            elif stack and block.kind == "heading" and level <= 2 and not inferred_child:
                # Keep an explicit noncanonical top-level heading visible as
                # unknown; do not silently attribute it to the preceding
                # canonical family. Its body remains bounded by the next
                # heading and can still participate in parent-child chunks.
                family, source = "unknown", "unknown"
            elif stack:
                family, source = stack[-1].family, "inherited"
            else:
                family, source = "unknown", "unknown"
            active_family = stack[-1].family if stack else parent_family
            confidence = _heading_confidence(block, direct, active_family)
            projected_level = _projected_heading_level(
                None if numbered_direct_child else direct,
                source_depth,
                active_family,
                confidence,
                explicit_peer=explicit_peer,
            )
            if (
                direct_source == "contextual_terminal"
                and not (
                    parent_candidate
                    and parent_candidate.family in TERMINAL_CONTENT_FAMILIES
                )
            ):
                # A late ``### Summary`` without a terminal parent is a source
                # hierarchy artifact. Promote it to the canonical terminal H2
                # while retaining the source lexeme in block metadata.
                inferred_child = False
                projected_level = 2
            if inferred_child:
                projected_level = 3
            if terminal_child and direct not in TERMINAL_CONTENT_FAMILIES:
                family = stack[-1].family if stack else (terminal_content_family or "conclusion")
                source = "terminal_child_inherited"
                projected_level = 3
                confidence = max(confidence, 0.8)
            if family == "document_title":
                projected_level = 2
                confidence = 1.0
            if (
                family == "unknown"
                and source == "unknown"
                and source_depth <= 1
                and not inferred_child
            ):
                projected_level = 2
                confidence = max(confidence, 0.8)
            if direct is None and projected_level is None and block.kind == "heading" and not active_family and confidence >= 0.8:
                family, source = "unknown", "unknown"
                projected_level = 2
            if (
                direct in SEMANTIC_FAMILIES
                and direct not in {
                    "metadata_abstract",
                    "metadata_keywords",
                    *TERMINAL_CONTENT_FAMILIES,
                }
                and projected_level is not None
                and projected_level <= 2
                and direct in rendered_root_families
            ):
                # A repeated direct family is usually a column/table fragment
                # or an extractor duplicate. Suppress only the heading; body
                # blocks after it remain available under the active stack.
                block.role = "drop"
                block.direct_family = direct
                block.effective_family = direct
                block.family_source = "duplicate_root_family"
                block.drop_reasons.append("duplicate_root_family_heading")
                continue
            if direct is None and projected_level is None:
                block.role = "keep"
                block.effective_family = active_family or "unknown"
                block.family_source = "body_demoted_heading"
                parts.append(_safe_inline_cleanup(_heading_lexeme(block.source_text)))
                continue
            block.heading_level = projected_level or level
            block.source_depth = source_depth
            block.projected_level = projected_level or level
            block.heading_confidence = confidence
            block.heading_lexeme = lexeme
            block.direct_family = direct
            block.effective_family = family
            block.family_source = source
            combined_conclusion = family == "conclusion" and any(
                marker in normalized_heading
                for marker in ("dan saran", "/ saran", "recommendation")
            )
            block.semantic_roles = _semantic_roles(family, combined_conclusion)
            block.role = "keep"
            if direct in SEMANTIC_FAMILIES and direct not in {
                "metadata_abstract",
                "metadata_keywords",
            }:
                # Keep bilingual metadata distinct; dedupe adjacent aliases of
                # one semantic section by family and projected level.
                heading_signature = f"{family}:{block.projected_level}"
            else:
                heading_signature = f"{family}:{normalize_semantic_heading(lexeme)}"
            if family != "document_title" and heading_signature == last_heading_signature:
                block.role = "drop"
                block.drop_reasons.append("duplicate_heading")
                continue
            if family == "document_title":
                title_lexeme = lexeme
                parts.append("## Title :")
                parts.append(_safe_inline_cleanup(lexeme))
            else:
                recovered_method_parts: list[tuple[int, str]] = []
                if family == "methodology" and not methodology_heading_rendered:
                    preceding_method_ordinals: list[int] = []
                    for prior_block in reversed(blocks[:block_index]):
                        if prior_block.kind not in {"paragraph", "equation"}:
                            break
                        rendered_index = rendered_body_part_indexes.get(prior_block.ordinal)
                        if rendered_index is None or not _looks_like_method_body(
                            prior_block.source_text
                        ):
                            if preceding_method_ordinals:
                                break
                            continue
                        preceding_method_ordinals.append(prior_block.ordinal)
                    preceding_method_ordinals.reverse()
                    if len(preceding_method_ordinals) >= 2:
                        for ordinal in preceding_method_ordinals:
                            rendered_index = rendered_body_part_indexes.get(ordinal)
                            if rendered_index is None:
                                continue
                            recovered_method_parts.append((ordinal, parts[rendered_index]))
                        for _, rendered_index in sorted(
                            (
                                (ordinal, rendered_body_part_indexes[ordinal])
                                for ordinal in preceding_method_ordinals
                                if ordinal in rendered_body_part_indexes
                            ),
                            key=lambda item: item[1],
                            reverse=True,
                        ):
                            parts.pop(rendered_index)
                        rendered_body_part_indexes.clear()
                        for prior_block in blocks[:block_index]:
                            prior_block_ordinal = prior_block.ordinal
                            if prior_block_ordinal in preceding_method_ordinals:
                                prior_block.effective_family = "methodology"
                                prior_block.family_source = "recovered_preceding_method_body"
                                prior_block.role = "keep"
                parts.append(_render_heading(block.source_text, block.projected_level, family))
                if family == "methodology":
                    methodology_heading_rendered = True
                    for ordinal, recovered_part in recovered_method_parts:
                        parts.append(recovered_part)
                        for prior_block in blocks:
                            if prior_block.ordinal == ordinal:
                                prior_block.effective_family = "methodology"
                                prior_block.family_source = "recovered_preceding_method_body"
                                prior_block.role = "keep"
                                break
            if (
                block.projected_level <= 2
                and family in SEMANTIC_FAMILIES
                and family not in {"metadata_abstract", "metadata_keywords"}
            ):
                rendered_root_families.add(family)
            last_heading_signature = heading_signature
            if family in TERMINAL_CONTENT_FAMILIES:
                terminal_content_started = True
                terminal_content_last_ordinal = block.ordinal
                terminal_content_family = family
                terminal_content_marker = lexeme
            if family != "document_title":
                stack_source_depth = (
                    max(2, source_depth)
                    if block.projected_level >= 3 and source_depth <= 1
                    else source_depth
                )
                stack.append(
                    _AcceptedHeading(
                        block.projected_level,
                        family,
                        stack_source_depth,
                        ordinal=block.ordinal,
                    )
                )
                if family in SEMANTIC_FAMILIES and family not in {
                    "metadata_abstract",
                    "metadata_keywords",
                }:
                    semantic_section_started = True
            if family == "document_title":
                state = "TITLE"
            elif family == "metadata_abstract":
                state = "METADATA_ABSTRACT"
            elif family == "metadata_keywords":
                state = "METADATA_KEYWORDS"
            else:
                state = "SEMANTIC"
            continue

        if acknowledgement_depth is not None:
            block.role = "drop"
            block.drop_reasons.append("acknowledgment_subtree")
            continue

        cleaned_source = _heading_lexeme(block.source_text) if block.kind == "heading" else block.source_text
        cleaned_source, line_noise_reasons = _clean_noise_lines(
            cleaned_source,
            state=state,
            active_family=stack[-1].family if stack else None,
        )
        block.drop_reasons.extend(line_noise_reasons)
        cleaned = _safe_inline_cleanup(cleaned_source)
        if not cleaned:
            block.role = "drop"
            block.drop_reasons.append("empty_after_safe_cleanup")
            continue
        block.role = "keep"
        block.effective_family = stack[-1].family if stack else "unknown"
        block.family_source = "body"
        parts.append(cleaned)
        rendered_body_part_indexes[block.ordinal] = len(parts) - 1
        for accepted_heading in stack:
            accepted_heading.has_content = True


    if terminal_content_closed and terminal_reason is None:
        terminal_reason = "terminal_content_boundary"
        terminal_family = terminal_content_family or "conclusion"
        terminal_marker = terminal_content_marker
        terminal_ordinal = terminal_content_last_ordinal
    if terminal_recovery_used and terminal_reason is None:
        terminal_reason = "terminal_recovery_used"
    title_unresolved = title_unresolved or not title_seen
    result = SemanticBuildResult(
        retrieval_markdown=_render_output(parts),
        blocks=blocks,
        terminal_reason=terminal_reason,
        terminal_family=terminal_family,
        terminal_marker=terminal_marker,
        terminal_ordinal=terminal_ordinal,
        terminal_recovery_used=terminal_recovery_used,
        terminal_recovery_target=terminal_recovery_target,
        title_unresolved=title_unresolved,
    )
    return result if return_result else result.retrieval_markdown

def _line_terminal_cutoff(lines: list[str]) -> int | None:
    """Return first explicit terminal marker line, if any."""
    for index, line in enumerate(lines):
        marker = _detect_structural_section_marker(line)
        if marker and marker[0] in TERMINAL_FAMILIES:
            return index
    blocks = [
        SemanticBlock(
            page_index=0,
            ordinal=index,
            kind="heading" if _MARKDOWN_HEADING_RE.match(line.strip()) else "paragraph",
            source_text=line,
            normalized_text=normalize_ocr_text(line),
        )
        for index, line in enumerate(lines)
        if line.strip()
    ]
    cutoff = _find_headingless_reference_cutoff(blocks)
    return cutoff[0] if cutoff else None


def strip_retrieval_noise(text: str | None) -> str:
    """Remove obvious OCR/layout blocks from a retrieval markdown view.

    This is a defense-in-depth helper and should not be used as the only
    retention policy. The parser branch should still decide keep/reject.
    """
    normalized = normalize_ocr_text(text)
    if not normalized:
        return ""

    cleaned = normalized
    for pattern in INLINE_NOISE_SUBSTRING_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    for pattern in RETRIEVAL_NOISE_BLOCK_PATTERNS:
        cleaned = pattern.sub("", cleaned)

    lines = cleaned.splitlines()
    reference_cutoff = _line_terminal_cutoff(lines)
    if reference_cutoff is not None:
        lines = lines[:reference_cutoff]

    chart_cleaned: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        lowered = line.strip().lower()
        if _is_chart_context_line(line):
            window = lines[i + 1 : i + 12]
            numeric_like_count = sum(1 for candidate in window if _looks_like_chart_axis_line(candidate))
            short_label_count = sum(
                1
                for candidate in window
                if candidate.strip().lower() in {"baik", "cukup", "kurang", "sangat baik"}
            )
            if numeric_like_count >= 3 or short_label_count >= 3:
                i += 1
                while i < len(lines):
                    nxt = lines[i].strip()
                    if not nxt:
                        i += 1
                        break
                    if _looks_like_chart_axis_line(nxt):
                        i += 1
                        continue
                    if len(nxt.split()) <= 5 and not nxt.endswith((".", ":", ";")):
                        i += 1
                        continue
                    if _is_chart_context_line(nxt) and not nxt.endswith((".", ":", ";")):
                        i += 1
                        continue
                    break
                continue
        if any(marker in lowered for marker in ("gbr", "grafik", "diagram", "chart")):
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if not nxt:
                    i += 1
                    break
                if _looks_like_chart_axis_line(nxt):
                    i += 1
                    continue
                if len(nxt.split()) <= 4 and not nxt.endswith((".", ":", ";")):
                    i += 1
                    continue
                break
            continue
        chart_cleaned.append(line)
        i += 1

    cleaned = "\n".join(chart_cleaned)
    cleaned = re.sub(r"(?im)^\s*gbr\.?\s*\d+\.?\s*$", "", cleaned)
    cleaned = re.sub(r"(?im)^\s*(?:\d+(?:\.\d+)?|baik|cukup|kurang|sangat baik)\s*$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


@dataclass(slots=True)
class ChunkPurificationConfig:
    """Configurable quality gates for parent and child retrieval chunks."""

    min_parent_chars: int = 150
    min_child_chars: int = 30
    filter_ocr_noise: bool = True
    filter_academic_boilerplate: bool = True
    filter_statistical_tables: bool = True
    filter_author_metadata: bool = True
    filter_equations: bool = True
    filter_copyright: bool = True
    filter_template_metadata: bool = True
    filter_references: bool = True
    filter_acknowledgments: bool = True
    max_reference_density: float = 0.30
    max_citation_count: int = 4
    max_url_count: int = 1

    def __post_init__(self) -> None:
        if self.min_parent_chars < 0 or self.min_child_chars < 0:
            raise ValueError("chunk length thresholds must be non-negative")
        if not 0 <= self.max_reference_density <= 1:
            raise ValueError("max_reference_density must be between 0 and 1")
        if self.max_citation_count < 0 or self.max_url_count < 0:
            raise ValueError("noise count thresholds must be non-negative")


STRICT_CONFIG = ChunkPurificationConfig()
MODERATE_CONFIG = ChunkPurificationConfig(filter_equations=False)
PERMISSIVE_CONFIG = ChunkPurificationConfig(
    filter_academic_boilerplate=False,
    filter_statistical_tables=False,
    filter_author_metadata=False,
    filter_equations=False,
    filter_copyright=False,
    filter_template_metadata=False,
    filter_references=False,
    filter_acknowledgments=False,
)


@dataclass(slots=True)
class ChunkDebugInfo:
    detected_noise_types: list[str]
    discard_reasons: list[str]
    char_count: int
    noise_density: float
    reference_density: float
    citation_count: int
    text_preview: str


@dataclass(slots=True)
class ChunkQualityAssessment:
    keep: bool
    score: float
    chunk_id: str
    debug_info: ChunkDebugInfo | None = None


def clean_chunk_content(text: str | None) -> str:
    """Apply safe inline cleanup after semantic parser block filtering."""
    return _safe_inline_cleanup(text)


def _count_citations(text: str) -> int:
    return len(re.findall(r"\[\d{1,3}\]|\([A-Z][A-Za-z.]+(?:\s+et\s+al.?)?,\s*(?:19|20)\d{2}[a-z]?\)", text))


def _count_urls(text: str) -> int:
    return len(re.findall(r"https?://|www\.|doi\s*:", text, flags=re.IGNORECASE))


def is_reference_heavy(text: str | None, config: ChunkPurificationConfig = STRICT_CONFIG) -> bool:
    if not text:
        return True
    normalized = normalize_ocr_text(text)
    citation_count = _count_citations(normalized)
    url_count = _count_urls(normalized)
    reference_density = citation_count / max(len(normalized.split()), 1)
    return (
        citation_count > config.max_citation_count
        or url_count > config.max_url_count
        or reference_density > config.max_reference_density
    )


def is_acknowledgment_section(text: str | None) -> bool:
    lowered = normalize_ocr_text(text).lower()
    return any(marker in lowered for marker in (
        "acknowledgment", "acknowledgement", "ucapan terima kasih", "funded by", "funding", "didanai oleh",
    ))


def is_statistical_table(text: str | None) -> bool:
    if not text:
        return False
    normalized = normalize_ocr_text(text)
    return _looks_like_statistics_table(
        normalized,
        len([line for line in normalized.splitlines() if line.strip()]),
        sum(ch.isdigit() for ch in normalized) / max(len(normalized), 1),
    )


def is_author_metadata_block(text: str | None) -> bool:
    lowered = normalize_ocr_text(text).lower()
    lines = [line.strip() for line in lowered.splitlines() if line.strip()]
    marker_hits = sum(any(marker in line for marker in ("affiliation", "author", "correspondence", "korespondensi", "university", "universitas")) for line in lines)
    email_hits = sum("@" in line for line in lines)
    return bool(lines) and ((marker_hits >= 2 and len(lines) <= 8) or email_hits >= 1 and marker_hits >= 1)


def is_equation_fragment(text: str | None) -> bool:
    normalized = normalize_ocr_text(text)
    if not normalized:
        return False
    alpha_count = sum(ch.isalpha() for ch in normalized)
    math_count = sum(ch in "=+-*/^_∑√≤≥" for ch in normalized)
    return math_count >= 3 and alpha_count / max(len(normalized), 1) < 0.45 and len(normalized.splitlines()) <= 4


def is_copyright_text(text: str | None) -> bool:
    lowered = normalize_ocr_text(text).lower()
    return any(marker in lowered for marker in ("copyright", "©", "personal use permitted", "creative commons", "all rights reserved", "license"))


def is_template_metadata(text: str | None) -> bool:
    lowered = normalize_ocr_text(text).lower()
    return bool(re.search(r"\b(?:received|submitted|revised|accepted|published)\s*:\s*\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", lowered))


def is_academic_boilerplate(text: str | None) -> bool:
    normalized = normalize_ocr_text(text)
    lowered = normalized.lower()
    first_line = next((line.strip() for line in normalized.splitlines() if line.strip()), "").lower()
    bibliography_heading = any(
        first_line == marker or first_line.startswith(f"{marker}:")
        for marker in BIBLIOGRAPHY_SECTION_MARKERS
    )
    return any((
        is_acknowledgment_section(normalized),
        is_copyright_text(normalized),
        is_template_metadata(normalized),
        bibliography_heading,
        lowered.startswith(("references ", "bibliography ", "daftar pustaka ", "daftar rujukan ", "referensi ")),
    ))


def assess_chunk_quality(
    chunk: dict[str, Any],
    config: ChunkPurificationConfig = STRICT_CONFIG,
    debug: bool = False,
) -> ChunkQualityAssessment:
    """Assess one chunk; allocate detailed diagnostics only in debug mode."""
    content = clean_chunk_content(str(chunk.get("content", "") or ""))
    chunk_type = str(chunk.get("chunk_type", "") or chunk.get("type", "") or "").lower()
    is_child = chunk_type == "child" or (
        not chunk_type
        and bool(chunk.get("parent_id"))
        and not bool(chunk.get("is_parent"))
    )
    min_chars = config.min_child_chars if is_child else config.min_parent_chars
    noise_types: list[str] = []
    discard_reasons: list[str] = []

    if not content:
        discard_reasons.append("empty_text")
    if len(content) < min_chars:
        discard_reasons.append("below_min_length")
    if config.filter_academic_boilerplate and is_academic_boilerplate(content):
        noise_types.append("academic_boilerplate")
    if config.filter_statistical_tables and is_statistical_table(content):
        noise_types.append("statistical_table")
    if config.filter_author_metadata and is_author_metadata_block(content):
        noise_types.append("author_metadata")
    if config.filter_equations and is_equation_fragment(content):
        noise_types.append("equation_fragment")
    if config.filter_copyright and is_copyright_text(content):
        noise_types.append("copyright")
    if config.filter_template_metadata and is_template_metadata(content):
        noise_types.append("template_metadata")
    if config.filter_references and is_reference_heavy(content, config):
        noise_types.append("reference_heavy")
    if not content or (config.filter_ocr_noise and not score_ocr_text(content).keep):
        noise_types.append("ocr_or_layout_noise")

    if noise_types:
        discard_reasons.append("detected_noise")
    keep = not discard_reasons and not noise_types
    score = 1.0 if keep else 0.0
    debug_info = None
    if debug:
        citation_count = _count_citations(content)
        debug_info = ChunkDebugInfo(
            detected_noise_types=noise_types,
            discard_reasons=discard_reasons,
            char_count=len(content),
            noise_density=len(noise_types) / 8,
            reference_density=citation_count / max(len(content.split()), 1),
            citation_count=citation_count,
            text_preview=content[:100],
        )
    return ChunkQualityAssessment(keep, score, str(chunk.get("chunk_id", chunk.get("parent_id", ""))), debug_info)


def purify_chunks(
    chunks: list[dict[str, Any]],
    config: ChunkPurificationConfig = STRICT_CONFIG,
    debug: bool = False,
) -> list[dict[str, Any]]:
    """Clean and filter parent/child chunks while preserving metadata."""
    purified: list[dict[str, Any]] = []
    valid_parent_ids: set[str] = set()
    for chunk in chunks:
        chunk_type = str(chunk.get("chunk_type", "") or chunk.get("type", "")).lower()
        is_child = chunk_type == "child"
        is_parent = chunk_type == "parent" or bool(chunk.get("is_parent"))
        if not chunk_type and "is_parent" not in chunk and "parent_id" not in chunk:
            is_parent = True
        if is_child and str(chunk.get("parent_id", "")) not in valid_parent_ids:
            continue
        assessment = assess_chunk_quality(chunk, config, debug=debug)
        if not assessment.keep:
            continue
        cleaned = deepcopy(chunk)
        cleaned["content"] = clean_chunk_content(str(cleaned.get("content", "") or ""))
        purified.append(cleaned)
        if is_parent:
            parent_id = str(chunk.get("parent_id", chunk.get("chunk_id", "")))
            if parent_id:
                valid_parent_ids.add(parent_id)
    return purified
