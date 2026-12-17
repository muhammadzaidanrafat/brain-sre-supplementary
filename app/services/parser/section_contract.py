"""Shared canonical section-family contract for isolated parser components."""

from __future__ import annotations

from typing import Final

FAMILY_ALIASES: Final[dict[str, frozenset[str]]] = {
    "title": frozenset({"title", "judul", "alternate title"}),
    "abstract": frozenset({
        "abstract", "abstrak", "abstraksi", "abstrack",
        "a b s t r a c t", "abstract (recovered)", "abstrak (recovered)",
    }),
    "keywords": frozenset({
        "keywords", "keyword", "key word", "key words", "kata kunci",
        "kata kata kunci", "kata-kata kunci", "index terms", "index terms—",
        "index terms -", "k eywords",
    }),
    "background": frozenset({
        "pendahuluan", "latar belakang", "introduction", "background",
        "pengantar", "overview",
    }),
    "related_work": frozenset({
        "tinjauan pustaka", "related work", "literature review",
        "kajian literatur", "landasan kepustakaan",
    }),
    "methodology": frozenset({
        "metode", "metodologi", "metode penelitian", "methods", "methodology",
        "research design", "research methods", "experimental methods",
        "data collection", "pengumpulan data",
    }),
    "results": frozenset({"hasil", "hasil penelitian", "results", "findings", "experimental results"}),
    "results_discussion": frozenset({
        "hasil dan pembahasan", "hasil dan pembahasan penelitian",
        "results and discussion", "results and discussions",
    }),
    "discussion": frozenset({
        "pembahasan", "diskusi", "discussion", "analysis and discussion",
        "discussion and implications",
    }),
    "conclusion": frozenset({
        "kesimpulan", "simpulan", "penutup", "conclusion", "conclusions",
        "concluding remarks", "kesimpulan dan saran", "simpulan dan saran",
        "penutup dan saran", "conclusions and recommendations",
    }),
    "futurework": frozenset({
        "saran", "saran penelitian selanjutnya", "future work", "future research",
        "future studies", "future directions", "recommendations",
    }),
}

ALIAS_TO_FAMILY: Final[dict[str, str]] = {
    alias: family for family, aliases in FAMILY_ALIASES.items() for alias in aliases
}

CANONICAL_SECTION_FAMILIES: Final[frozenset[str]] = frozenset({
    "title", "abstract", "keywords", "background", "related_work", "methodology",
    "results", "results_discussion", "discussion", "conclusion", "futurework",
    "general", "unknown", "fallback_body",
})

RETRIEVAL_ROLES: Final[frozenset[str]] = frozenset({
    "metadata", "primary", "terminal", "fallback",
})

PRIMARY_BODY_FAMILIES: Final[frozenset[str]] = frozenset({
    "background", "related_work", "methodology", "results",
    "results_discussion", "discussion", "futurework",
})


def retrieval_fields(section_family: str) -> tuple[str, str]:
    """Return canonical retrieval family and role for a source family."""
    if section_family in {"title", "keywords", "abstract"}:
        return section_family, "metadata"
    if section_family in PRIMARY_BODY_FAMILIES:
        return section_family, "primary"
    if section_family == "conclusion":
        return section_family, "terminal"
    if section_family in {"general", "unknown", "fallback_body"}:
        return section_family, "fallback" if section_family == "fallback_body" else "metadata"
    raise ValueError(f"unsupported section family: {section_family}")
