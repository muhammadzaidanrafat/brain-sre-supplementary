"""Contract-first parent-child retrieval primitives for the production path.

This module validates isolated chunk records, builds deterministic bilingual
query specifications, handles collapsed-body provenance, and exposes an
injectable embedding boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections import defaultdict
from functools import lru_cache
import hashlib
import math
import re
from typing import Any, Iterable, Mapping, Protocol, Sequence

from .isolated_chunker import (
    CHILD_TOKEN_CAP,
    PARENT_TOKEN_CAP,
    PRIMARY_BODY_FAMILIES,
    normalize_heading_label,
)
from .section_contract import CANONICAL_SECTION_FAMILIES, RETRIEVAL_ROLES

SCHEMA_VERSION = "isolated-retrieval.v1"
ACTIVE_PILLARS = ("background", "methodology", "gap", "objective", "futurework")
MAX_PRIMARY_QUERIES = len(ACTIVE_PILLARS)
MAX_SUPPLEMENTARY_QUERIES = len(ACTIVE_PILLARS)
MAX_TOTAL_QUERIES = MAX_PRIMARY_QUERIES + MAX_SUPPLEMENTARY_QUERIES
SUBSTANTIVE_BODY_FAMILIES = frozenset(PRIMARY_BODY_FAMILIES)
LANGUAGES = frozenset({"id", "en"})
LAYERS = frozenset({"primary", "expansion"})
EVIDENCE_STATUSES = frozenset({"PASS", "WEAK", "FAIL", "UNKNOWN"})
EVIDENCE_DROP_REASONS = frozenset(
    {
        "semantic_fail",
        "invalid_parent",
        "empty_content",
        "missing_child_lineage",
        "duplicate_parent",
        "duplicate_text",
        "budget_exceeded",
        "dropped_by_allocator",
        "supporting_family_not_registered",
        "abstract_relation_missing",
        "supporting_relation_missing",
        "unknown_weak_rhetorical_evidence",
        "abstract_weak_rhetorical_evidence",
        "supporting_evidence_empty",
        "fragment_window_relation_recovered",
    }
)

# Shared marker vocabulary for retrieval-side scoring and post-retrieval
# corroboration. Keeping these markers here leaves one active source of truth
# after removal of the legacy semantic retriever.
FUTUREWORK_UNIFIED_SIGNAL_MARKERS: tuple[str, ...] = (
    "penelitian selanjutnya", "penelitian berikutnya", "studi lanjutan", "kelanjutan penelitian",
    "pengembangan lebih lanjut", "future work", "future research", "future studies", "subsequent research",
    "next study", "next step",
    "disarankan", "perlu diteliti", "perlu dikaji", "perlu penelitian", "perlu studi", "sebaiknya", "hendaknya",
    "dianjurkan", "should be explored", "should investigate", "would be useful to", "need to be studied",
    "need to be explored", "ought to be",
    "needs further adaptation", "can be further improved", "could be further improved", "further refinement",
    "more studies are needed", "requires further adaptation", "longer adaptation period", "perlu tindak lanjut",
    "perlu penelitian lanjutan",
    "diperluas", "dikembangkan", "diterapkan pada", "diuji pada", "ditambah", "diperbanyak", "extend", "expand",
    "broaden", "apply to", "test on", "evaluate in", "explore with",
    "ditingkatkan", "dioptimalkan", "disempurnakan", "diperbaiki", "improve", "enhance", "refine", "optimize",
    "strengthen",
    "divalidasi", "direplikasi", "dibandingkan", "diuji ulang", "validate", "replicate", "compare", "verify",
    "benchmark",
    "di konteks lain", "pada dataset lain", "pada domain lain", "pada populasi lain", "in other settings",
    "other datasets", "other domains", "other populations", "generalize",
    "outlook", "roadmap", "next phase", "future scope", "saran pengembangan", "next research",
    "applicability", "long-term direction", "scale up", "deployment", "generalization to other settings",
    "translation to practice", "further adoption", "operational rollout",
    "further study", "further studies", "further investigation", "further investigation needed",
    "next studies", "next steps", "follow-up study", "follow-up research", "follow up study",
    "follow up research", "follow-up suggestions", "research recommendation", "research recommendations",
    "needs further study", "needs further investigation", "penelitian lanjutan", "saran penelitian selanjutnya",
    "riset lanjutan", "future direction", "research continuation",
)

GAP_UNIFIED_SIGNAL_MARKERS: tuple[str, ...] = (
    "terbatas pada", "hanya", "belum mencakup", "ruang lingkup terbatas", "cakupan terbatas", "limited to",
    "only", "covers only", "does not cover", "scope is limited to", "constrained to",
    "belum diteliti", "belum pernah diteliti", "belum banyak diteliti", "masih jarang", "minim penelitian",
    "not yet studied", "never studied", "under-researched", "underexplored", "little research", "scarce studies",
    "knowledge vacuum", "no prior study", "no prior studies", "never been conducted", "not previously studied",
    "absence of prior work", "unaddressed issue",
    "not covered", "not addressed", "insufficient evidence", "cannot generalize", "not applicable", "single setting only",
    "underexplored area", "belum tercakup", "belum terjangkau", "belum memadai",
    "masih perlu dikaji", "belum terjawab", "masalah yang belum terselesaikan", "unresolved issue",
    "open problem", "remains open",
    "belum pernah dilakukan", "belum ada penelitian", "belum ada kajian",
    "belum mampu", "tidak dapat", "kurang akurat", "kurang representatif", "tidak mencakup", "cannot",
    "unable to", "does not account for", "lacks", "insufficient to", "fails to",
    "hambatan", "kendala", "keterbatasan", "bottleneck", "masalah sumber daya", "kendala data", "kendala waktu",
    "constraint", "constraints", "barrier", "resource constraint", "data constraint", "time constraint",
    "hanya pada", "khusus pada", "satu kasus", "satu lokasi", "satu sampel", "satu domain", "only on",
    "restricted to", "single case", "single site", "single sample", "single domain",
)

GAP_CONTEXT_SIGNAL_MARKERS: tuple[str, ...] = (
    "context", "konteks", "setting", "domain", "population", "populasi", "case", "kasus",
    "study", "study context", "this study", "this research", "penelitian ini", "studi ini",
)

GAP_LIMITATION_SIGNAL_MARKERS: tuple[str, ...] = (
    "limitation", "limitations", "keterbatasan", "limited", "terbatas", "hanya", "kurang",
    "masih", "hambatan", "kendala", "constraint", "constraints", "barrier", "bottleneck",
)

_TITLE_NOISE = {
    "title",
    "judul",
    "abstract",
    "abstrak",
    "abstraksi",
    "keywords",
    "keyword",
    "kata kunci",
}
_METADATA_HEADING_LABELS = {
    "filename",
    "file name",
    "title alternate",
    "title alternative",
    "oleh",
    "author",
    "authors",
    "affiliation",
    "affiliations",
    "pumi",
}
_LANGUAGE_MARKERS = {
    "id": {
        "penelitian", "studi", "dengan", "yang", "dan", "untuk", "pada",
        "hasil", "metode", "tujuan", "masalah", "konteks", "data",
    },
    "en": {
        "study", "research", "with", "that", "and", "for", "the", "results",
        "method", "objective", "problem", "context", "data",
    },
}

QUERY_TEXTS: dict[str, dict[str, dict[str, str]]] = {
    "background": {
        "id": {
            "primary": "Cari bagian yang menjelaskan masalah utama, konteks domain atau lapangan, kondisi yang melatarbelakangi studi, dampak masalah, urgensi, dan alasan penelitian dilakukan.",
            "expansion": "Fokus pada konteks masalah, kondisi nyata, kebutuhan praktis, urgensi, motivasi, dan dampak masalah.",
        },
        "en": {
            "primary": "Find the part explaining the main problem, domain or field context, motivating conditions, problem impact, urgency, and rationale for conducting the study.",
            "expansion": "Focus on problem context, real-world conditions, practical need, urgency, motivation, and problem impact.",
        },
    },
    "methodology": {
        "id": {
            "primary": "Cari cara penelitian dilakukan, termasuk desain, data atau sampel, instrumen, variabel, prosedur, implementasi, eksperimen, validasi, evaluasi, dan analisis.",
            "expansion": "Fokus pada rancangan penelitian, objek atau sampel, data, instrumen, tahapan kerja, implementasi, pengujian, dan analisis.",
        },
        "en": {
            "primary": "Find how the study was conducted, including design, data or samples, instruments, variables, procedures, implementation, experiments, validation, evaluation, and analysis.",
            "expansion": "Focus on research design, objects or samples, data, instruments, workflow, implementation, testing, and analysis.",
        },
    },
    "gap": {
        "id": {
            "primary": "Cari bagian yang menghubungkan keterbatasan atau kekurangan penelitian sebelumnya dengan masalah yang belum terselesaikan dan kebutuhan untuk mengatasinya.",
            "expansion": "Fokus pada keterbatasan studi terdahulu, bukti yang belum memadai, cakupan yang belum terpenuhi, dan masalah yang masih terbuka.",
        },
        "en": {
            "primary": "Find the part connecting limitations or shortcomings of previous research with unresolved problems and the need to address them.",
            "expansion": "Focus on prior-study limitations, insufficient evidence, unmet coverage, and unresolved problems.",
        },
    },
    "objective": {
        "id": {
            "primary": "Cari pernyataan tentang tujuan studi, pertanyaan yang dijawab, target evaluasi, solusi yang dirancang, atau kontribusi yang ditawarkan.",
            "expansion": "Fokus pada apa yang hendak dicapai, diuji, dibandingkan, dirancang, dikembangkan, atau dihasilkan oleh penelitian.",
        },
        "en": {
            "primary": "Find statements describing the study objective, research questions, evaluation target, designed solution, or intended contribution.",
            "expansion": "Focus on what the study intends to achieve, test, compare, design, develop, or produce.",
        },
    },
    "futurework": {
        "id": {
            "primary": "Cari rekomendasi setelah penelitian, termasuk studi lanjutan, perluasan konteks, replikasi, pengembangan, validasi, atau penerapan lebih luas.",
            "expansion": "Fokus pada tindakan lanjutan, perluasan dataset atau domain, replikasi, penyempurnaan, dan adopsi.",
        },
        "en": {
            "primary": "Find recommendations after the study, including further research, broader contexts, replication, development, validation, or wider application.",
            "expansion": "Focus on follow-up actions, dataset or domain expansion, replication, refinement, and adoption.",
        },
    },
}

SUBTYPE_QUERY_EXPANSIONS: dict[str, dict[str, str]] = {
    "PRIOR_LIMITATION": {
        "id": "Cari kelemahan, keterbatasan, atau kekurangan pendekatan penelitian sebelumnya beserta dampaknya.",
        "en": "Find weaknesses, limitations, or shortcomings of prior approaches and their consequences.",
    },
    "COVERAGE_GAP": {
        "id": "Cari konteks, domain, populasi, dataset, lokasi, atau skenario yang belum dicakup atau belum diuji.",
        "en": "Find contexts, domains, populations, datasets, locations, or scenarios not yet covered or tested.",
    },
    "EVIDENCE_GAP": {
        "id": "Fokus pada bukti, validasi, benchmark, atau temuan yang masih terbatas atau belum memadai.",
        "en": "Focus on evidence, validation, benchmarks, or findings that remain limited or insufficient.",
    },
    "EVALUATION_GAP": {
        "id": "Cari pendekatan yang belum diuji, divalidasi, dibandingkan, atau diukur secara memadai.",
        "en": "Find approaches that have not been adequately tested, validated, compared, or measured.",
    },
    "KNOWLEDGE_GAP": {
        "id": "Fokus pada hubungan, mekanisme, faktor, atau fenomena yang belum diketahui atau belum dipahami.",
        "en": "Focus on relationships, mechanisms, factors, or phenomena that remain unknown or unclear.",
    },
    "IMPLEMENTATION_GAP": {
        "id": "Cari solusi, model, atau teknologi yang sudah tersedia tetapi belum diterapkan pada sistem atau praktik nyata.",
        "en": "Find solutions, models, or technologies that exist but have not been implemented in real systems or practice.",
    },
    "METHOD_GAP": {
        "id": "Cari metode yang belum mampu menangani kebutuhan, kondisi, atau masalah tertentu.",
        "en": "Find methods that are unable to address a specific need, condition, or problem.",
    },
    "OPERATIONAL_LIMITATION": {
        "id": "Cari kendala teknis, hambatan perangkat, keterbatasan waktu, sumber daya, atau kesulitan selama penelitian.",
        "en": "Find technical obstacles, device constraints, time limitations, resource limitations, or difficulties encountered during the study.",
    },
    "UNRESOLVED_PROBLEM": {
        "id": "Cari masalah yang masih berlangsung meskipun pendekatan sebelumnya telah digunakan.",
        "en": "Find problems that persist despite the use of previous approaches.",
    },
    "VALIDATION_EXTENSION": {
        "id": "Fokus pada pengujian, verifikasi, atau validasi lanjutan dengan target yang jelas.",
        "en": "Focus on additional testing, verification, or validation with an explicit target.",
    },
    "REPLICATION_STUDY": {
        "id": "Fokus pada replikasi penelitian pada kondisi, lokasi, data, atau konfigurasi berbeda.",
        "en": "Focus on replicating the study under different conditions, locations, data, or configurations.",
    },
    "THEORETICAL_DEVELOPMENT": {
        "id": "Fokus pada pengembangan framework, model, mekanisme, atau penjelasan teoritis.",
        "en": "Focus on developing a framework, model, mechanism, or theoretical explanation.",
    },
    "LIMITATION_REMEDIATION": {
        "id": "Cari rekomendasi untuk memperbaiki keterbatasan atau kelemahan penelitian ini.",
        "en": "Find recommendations for addressing the limitations or weaknesses of this study.",
    },
    "SCOPE_EXPANSION": {
        "id": "Cari saran untuk memperluas penelitian ke domain, populasi, dataset, lokasi, atau kondisi lain.",
        "en": "Find suggestions for extending the study to other domains, populations, datasets, locations, or conditions.",
    },
    "VALIDATION_EXTENSION": {
        "id": "Cari saran untuk melakukan pengujian, validasi, atau evaluasi tambahan.",
        "en": "Find suggestions for additional testing, validation, or evaluation.",
    },
    "REPLICATION_STUDY": {
        "id": "Cari saran untuk mereplikasi atau menguji ulang penelitian pada kondisi berbeda.",
        "en": "Find suggestions for replicating or retesting the study under different conditions.",
    },
    "METHOD_REFINEMENT": {
        "id": "Cari saran untuk mengembangkan, menyempurnakan, atau memperbaiki metode.",
        "en": "Find suggestions for developing, refining, or improving the method.",
    },
    "DATA_RESOURCE_EXPANSION": {
        "id": "Cari saran untuk menggunakan dataset, sampel, atau sumber daya yang lebih besar.",
        "en": "Find suggestions for using larger datasets, samples, or resources.",
    },
    "IMPLEMENTATION_ADOPTION": {
        "id": "Cari saran untuk menerapkan atau mengintegrasikan solusi ke sistem nyata.",
        "en": "Find suggestions for applying or integrating the solution into real systems.",
    },
    "COMPARATIVE_EVALUATION": {
        "id": "Cari saran untuk membandingkan pendekatan dengan baseline atau metode lain.",
        "en": "Find suggestions for comparing the approach with other baselines or methods.",
    },
}

ROUTING_SCOPES: dict[str, dict[str, tuple[str, ...]]] = {
    "background": {
        "allowed": ("background",),
        "fallback": ("related_work", "discussion", "general", "unknown", "abstract", "fallback_body"),
    },
    "methodology": {
        "allowed": ("methodology",),
        "fallback": ("related_work", "discussion", "results", "results_discussion", "general", "unknown", "abstract", "fallback_body"),
    },
    "gap": {
        "allowed": ("background", "related_work", "discussion", "results", "results_discussion", "conclusion"),
        "fallback": ("general", "unknown", "abstract", "fallback_body"),
    },
    "objective": {
        "allowed": ("background",),
        "fallback": ("methodology", "related_work", "general", "unknown", "abstract", "fallback_body"),
    },
    "futurework": {
        "allowed": ("futurework",),
        "fallback": ("conclusion", "discussion", "results", "results_discussion", "general", "unknown", "abstract", "fallback_body"),
    },
}

PILLAR_CANONICAL_FAMILIES: dict[str, frozenset[str]] = {
    "background": frozenset({"background"}),
    "methodology": frozenset({"methodology"}),
    # The section contract has no dedicated gap/objective family. Their
    # ordinary sources are therefore content-gated supporting routes.
    "gap": frozenset(),
    "objective": frozenset(),
    "futurework": frozenset({"futurework"}),
}

PROFILE_ROUTE_PRIORITIES: dict[str, tuple[str, ...]] = {
    "EXPERIMENTAL_PAPER": ("background", "methodology", "results", "discussion", "conclusion"),
    "LITERATURE_REVIEW": ("background", "related_work", "discussion", "conclusion"),
    "CONCEPTUAL_PAPER": ("background", "related_work", "discussion", "conclusion"),
    "SYSTEM_DESIGN_PAPER": ("background", "methodology", "discussion", "results", "conclusion"),
    "QUALITATIVE_STUDY": ("background", "methodology", "discussion", "conclusion"),
    "TECHNICAL_ARTICLE": ("background", "methodology", "results", "conclusion"),
    "ESSAY_OR_DISCUSSION": ("background", "discussion", "conclusion"),
    "PROFILE_AMBIGUOUS": (),
    "PROFILE_UNKNOWN": (),
    "PROFILE_OTHER_UNCLASSIFIED": (),
}


def profile_route_priority(profile: DocumentProfile, family: str) -> int:
    """Return deterministic profile priority without changing pillar availability."""
    order = PROFILE_ROUTE_PRIORITIES.get(profile.profile_label, ())
    return order.index(family) if family in order else len(order) + 1

CUE_VOCABULARY: dict[str, dict[str, tuple[str, ...]]] = {
    "problem_state": {"id": ("masalah utama", "permasalahan", "kondisi saat ini", "fenomena", "tantangan"), "en": ("main problem", "problem addressed", "current condition", "phenomenon", "challenge")},
    "domain_context": {"id": ("konteks penelitian", "kondisi lapangan", "lingkungan", "domain", "situasi"), "en": ("research context", "field condition", "environment", "domain", "setting")},
    "need_urgency": {"id": ("kebutuhan", "diperlukan", "penting", "urgensi", "mendesak"), "en": ("need", "required", "important", "urgency", "pressing")},
    "impact_motivation": {"id": ("berdampak", "menyebabkan", "menghambat", "mendorong penelitian"), "en": ("affects", "causes", "hinders", "motivates the study")},
    "study_subject": {"id": ("penelitian ini", "studi ini", "artikel ini"), "en": ("this study", "this research", "this paper")},
    "intent_action": {"id": ("bertujuan", "dilakukan untuk", "menguji", "menganalisis", "membandingkan", "merancang", "mengembangkan"), "en": ("aims to", "seeks to", "investigates", "analyzes", "compares", "designs", "develops")},
    "contribution_target": {"id": ("kontribusi", "solusi", "pendekatan yang ditawarkan", "target penelitian"), "en": ("contribution", "solution", "proposed approach", "research target")},
    "research_question": {"id": ("pertanyaan penelitian", "rumusan masalah", "ingin mengetahui"), "en": ("research question", "problem formulation", "seeks to determine")},
    "prior_limitation": {"id": ("keterbatasan penelitian sebelumnya", "kelemahan metode terdahulu"), "en": ("limitation of prior research", "weakness of previous methods")},
    "absence_evidence": {"id": ("belum diteliti", "belum ada penelitian", "masih jarang", "kurang diteliti", "hampir tidak pernah diselidiki", "jarang diselidiki"), "en": ("not yet studied", "no prior study", "few studies", "underexplored", "rarely investigated")},
    "unresolved_issue": {"id": ("belum terselesaikan", "belum terjawab", "masih menjadi masalah", "tidak meyakinkan"), "en": ("unresolved", "remains open", "remains a problem", "inconclusive", "not convincing")},
    "context_shortfall": {"id": ("belum diterapkan pada konteks", "belum diterapkan pada populasi", "belum diterapkan pada domain", "belum diterapkan pada kasus"), "en": ("not applied to this context", "not applied to this population", "not applied to this domain", "not applied to this case")},
    "impact_need": {"id": ("sehingga diperlukan", "menyebabkan kebutuhan", "perlu diatasi"), "en": ("therefore requires", "creates a need", "needs to be addressed")},
    "prior_attribution": {"id": ("penelitian terdahulu", "studi sebelumnya", "menurut penelitian"), "en": ("prior research", "previous studies", "according to")},
    "literature_reference": {"id": ("literatur", "teori", "kajian", "pendekatan yang telah ada"), "en": ("literature", "theory", "review", "existing approach")},
    "comparison": {"id": ("dibandingkan", "berbeda dengan", "sejalan dengan", "belum dibandingkan"), "en": ("compared with", "differs from", "consistent with", "not benchmarked", "not compared")},
    "positioning": {"id": ("sedangkan penelitian ini", "berbeda dari studi sebelumnya", "posisi penelitian"), "en": ("whereas this study", "differs from previous work", "research position")},
    "design_chain": {"id": ("desain penelitian", "rancangan", "arsitektur", "alur kerja"), "en": ("research design", "study design", "architecture", "workflow")},
    "data_sample": {"id": ("data", "dataset", "populasi", "sampel", "responden"), "en": ("data", "dataset", "population", "sample", "participants")},
    "procedure_chain": {"id": ("prosedur", "tahapan", "metode", "protokol", "langkah"), "en": ("procedure", "stages", "method", "protocol", "steps")},
    "instrument": {"id": ("instrumen", "variabel", "parameter", "alat ukur", "baseline"), "en": ("instrument", "variable", "parameter", "measurement", "baseline")},
    "implementation": {"id": ("implementasi", "penerapan", "konfigurasi", "pengembangan"), "en": ("implementation", "deployment", "configuration", "development")},
    "evaluation_analysis": {"id": ("pengujian", "evaluasi", "analisis", "benchmark"), "en": ("testing", "evaluation", "analysis", "benchmark")},
    "outcome_statement": {"id": ("hasil menunjukkan", "diperoleh hasil", "temuan utama", "menunjukkan bahwa"), "en": ("results show", "findings indicate", "obtained results", "demonstrates that")},
    "measurement_evidence": {"id": ("nilai", "skor", "akurasi", "presisi", "recall", "metrik"), "en": ("value", "score", "accuracy", "precision", "recall", "metric")},
    "performance_change": {"id": ("meningkat", "menurun", "lebih baik", "lebih rendah", "efektif"), "en": ("improved", "decreased", "better", "lower", "effective")},
    "significance": {"id": ("signifikan", "perbedaan", "pengaruh", "berpengaruh"), "en": ("significant", "difference", "effect", "influence")},
    "interpretation": {"id": ("mengindikasikan", "dapat dijelaskan", "berarti"), "en": ("indicates", "can be explained", "suggests that", "means")},
    "causal_explanation": {"id": ("karena", "disebabkan", "dipengaruhi", "alasan", "faktor"), "en": ("because", "caused by", "influenced by", "reason", "factor")},
    "implication": {"id": ("implikasi", "konsekuensi", "manfaat"), "en": ("implication", "consequence", "benefit", "applicability")},
    "limitation": {"id": ("batasan", "keterbatasan hasil", "tidak dapat digeneralisasi"), "en": ("limitation", "result limitation", "cannot be generalized")},
    "closure_marker": {"id": ("kesimpulan", "dapat disimpulkan", "secara keseluruhan"), "en": ("conclusion", "can be concluded", "overall")},
    "answer_statement": {"id": ("penelitian ini menjawab", "membuktikan", "mencapai tujuan"), "en": ("this study answers", "demonstrates", "achieves the objective")},
    "forward_marker": {"id": ("penelitian selanjutnya", "studi lanjutan", "ke depan"), "en": ("future research", "further study", "going forward")},
    "recommendation": {"id": ("disarankan", "perlu dikembangkan", "perlu diteliti", "dianjurkan"), "en": ("recommended", "should be developed", "should be studied")},
    "extension": {"id": ("diperluas", "diterapkan pada", "diuji pada", "dikembangkan"), "en": ("extended", "applied to", "tested on", "developed")},
    "replication": {"id": ("direplikasi", "diuji ulang", "divalidasi kembali"), "en": ("replicated", "retested")},
    "validation": {"id": ("diuji kembali", "pengujian lanjutan"), "en": ("further testing", "revalidated")},
    "generalization": {"id": ("konteks lain", "domain lain", "dataset lain", "populasi lain"), "en": ("other contexts", "other domains", "other datasets", "other populations")},
    "overall_summary": {"id": ("ringkasnya", "pada akhirnya"), "en": ("in summary", "ultimately")},
    "observed_condition": {"id": ("ditemukan bahwa", "terjadi pada", "menunjukkan kondisi"), "en": ("it was observed", "occurs in", "shows a condition")},
    "operational_barrier": {"id": ("kendala operasional", "hambatan pelaksanaan", "sulit dilakukan"), "en": ("operational barrier", "implementation obstacle", "difficult to implement")},
    "causal_consequence": {"id": ("akibatnya", "berdampak pada", "mengakibatkan"), "en": ("as a consequence", "leads to", "results in")},
    "exigence_signal": {"id": ("hal ini mendorong", "kebutuhan mendesak", "perlu segera"), "en": ("this motivates", "urgent need", "requires immediate")},
    "context_boundary": {"id": ("terbatas pada konteks", "cakupan penelitian", "batasan konteks"), "en": ("limited to the context", "study scope", "context boundary")},
    "method_overview": {"id": ("kerangka kerja penelitian", "metode yang digunakan", "pendekatan penelitian"), "en": ("research framework", "method used", "research approach")},
    "design_justification": {"id": ("dipilih karena", "alasan pemilihan metode", "sesuai untuk"), "en": ("chosen because", "rationale for the method", "appropriate for")},
    "sampling_operation": {"id": ("pengambilan sampel", "unit analisis", "responden dipilih"), "en": ("sampling procedure", "unit of analysis", "participants were selected")},
    "measurement_operation": {"id": ("pengukuran dilakukan", "parameter diukur", "instrumen digunakan"), "en": ("measurement was performed", "parameters were measured", "instrument was used")},
    "procedure_execution": {"id": ("alur penelitian", "tahapan penelitian", "langkah penelitian"), "en": ("research workflow", "research stages", "study steps")},
    "analysis_protocol": {"id": ("analisis dilakukan", "prosedur analisis", "teknik analisis"), "en": ("analysis was conducted", "analysis procedure", "analysis technique")},
    "experimental_condition": {"id": ("kondisi eksperimen", "perlakuan penelitian", "skenario pengujian", "pengaturan eksperimen"), "en": ("experimental condition", "research treatment", "testing scenario", "experimental setup", "experiment setting", "experiment", "setup")},
    "counterclaim_transition": {"id": ("namun penelitian sebelumnya", "meskipun demikian", "berbeda dari temuan sebelumnya"), "en": ("however prior research", "nevertheless", "unlike previous findings")},
    "coverage_exclusion": {"id": ("belum mencakup", "tidak mencakup", "di luar cakupan"), "en": ("does not cover", "not covered", "outside the scope")},
    "knowledge_absence": {"id": ("pengetahuan mengenai hal ini masih terbatas", "belum diketahui", "belum tersedia bukti"), "en": ("knowledge remains limited", "is not yet known", "evidence is not available")},
    "question_unresolved": {"id": ("pertanyaan ini belum terjawab", "masih belum jelas", "belum dapat dijelaskan"), "en": ("this question remains unanswered", "remains unclear", "cannot yet be explained")},
    "research_barrier": {"id": ("hambatan dalam penelitian", "kendala penelitian", "kesulitan penelitian"), "en": ("research barrier", "research obstacle", "research difficulty")},
    "gap_consequence": {"id": ("kondisi ini membatasi", "hal tersebut menghambat", "akibat keterbatasan"), "en": ("this limits", "this hinders", "as a result of the limitation")},
    "gap_justification": {"id": ("oleh karena itu penelitian ini diperlukan", "kebutuhan untuk mengatasi", "perlu ditangani"), "en": ("therefore this study is needed", "need to address", "requires attention")},
    "problem_response": {"id": ("untuk mengatasi masalah", "sebagai solusi", "menjawab permasalahan"), "en": ("to address the problem", "as a solution", "respond to the problem")},
    "question_target": {"id": ("untuk mengetahui", "untuk menjawab pertanyaan", "menguji apakah"), "en": ("to determine", "to answer the question", "to test whether")},
    "hypothesis_target": {"id": ("hipotesis penelitian", "dugaan penelitian", "diasumsikan bahwa"), "en": ("research hypothesis", "study hypothesis", "it is hypothesized")},
    "framework_contribution": {"id": ("kerangka kerja yang diusulkan", "kontribusi penelitian", "model yang dikembangkan"), "en": ("proposed framework", "research contribution", "developed model")},
    "comparison_target": {"id": ("membandingkan kinerja", "perbandingan metode", "dibandingkan dengan"), "en": ("compare performance", "method comparison", "compared against")},
    "niche_occupation": {"id": ("penelitian ini mengisi", "penelitian ini berfokus pada celah", "memperluas kajian"), "en": ("this study addresses", "this study occupies the gap", "extends the research")},
    "limitation_action_link": {"id": ("keterbatasan ini perlu diteliti", "untuk mengatasi keterbatasan", "sebagai penelitian lanjutan"), "en": ("this limitation should be studied", "to address this limitation", "as future research")},
    "forward_modality": {"id": ("perlu dilakukan selanjutnya", "dapat dilakukan pada penelitian berikutnya", "disarankan untuk"), "en": ("should be pursued", "can be done in future studies", "it is recommended to")},
    "scope_expansion": {"id": ("pada konteks yang lebih luas", "dataset yang lebih beragam"), "en": ("broader contexts", "more diverse datasets")},
    "external_validation": {"id": ("validasi eksternal", "diuji pada lingkungan lain", "pengujian tambahan"), "en": ("external validation", "tested in another setting", "additional testing")},
    "replication_setting": {"id": ("replikasi pada", "diuji ulang pada konteks", "studi serupa"), "en": ("replication in", "retested in another context", "similar studies")},
    "implementation_transfer": {"id": ("diterapkan pada bidang lain", "implementasi lebih luas", "adopsi di lapangan"), "en": ("transferred to other domains", "broader implementation", "field adoption")},
    "future_target_specification": {"id": ("penelitian selanjutnya dapat menguji", "pengembangan berikutnya mencakup", "target penelitian lanjutan"), "en": ("future studies can test", "next development should include", "future research target")},
}

# Additional bilingual aliases are normalized into existing semantic families.
CUE_VOCABULARY["context_shortfall"] = {
    "id": tuple(dict.fromkeys((*CUE_VOCABULARY["context_shortfall"]["id"], "belum diuji pada", "belum dievaluasi pada"))),
    "en": tuple(dict.fromkeys((*CUE_VOCABULARY["context_shortfall"]["en"], "has not been tested on", "has not been evaluated in", "does not include"))),
}
CUE_VOCABULARY["validation_absence"] = {
    "id": ("belum divalidasi", "belum diverifikasi", "belum diuji lebih lanjut", "validasi tambahan diperlukan"),
    "en": ("has not been validated", "remains unverified", "has not been further tested", "additional validation is needed"),
}

# Appendix cue families are mapped to canonical families when their rhetorical
# function is already represented. This prevents synonym-only duplication while
# retaining the explicit subtype vocabulary in query specs and audit records.
CUE_FAMILY_ALIASES: dict[str, str] = {
    "research_limitation": "prior_limitation",
    "research_constraint": "research_barrier",
    "coverage_absence": "coverage_exclusion",
    "operational_difficulty": "operational_barrier",
    "insufficient_result": "validation_absence",
    "unresolved_condition": "unresolved_issue",
    "missing_comparison": "comparison",
    "unmet_requirement": "gap_justification",
    "forward_direction": "forward_marker",
    "recommendation_action": "recommendation",
    "limitation_remediation": "limitation_action_link",
    "validation_extension": "validation",
    "replication_action": "replication",
}


def _extend_cue_family(family: str, *, id: tuple[str, ...] = (), en: tuple[str, ...] = ()) -> None:
    existing = CUE_VOCABULARY.get(family, {"id": (), "en": ()})
    CUE_VOCABULARY[family] = {
        "id": tuple(dict.fromkeys((*existing.get("id", ()), *id))),
        "en": tuple(dict.fromkeys((*existing.get("en", ()), *en))),
    }


_extend_cue_family(
    "prior_limitation",
    id=("hal yang membatasi penelitian", "keterbatasan studi ini", "kekurangan penelitian terdahulu"),
    en=("research limitation", "study limitation", "shortcoming of prior research"),
)
_extend_cue_family(
    "research_barrier",
    id=("kendala penelitian", "hambatan penelitian", "kesulitan penelitian"),
    en=("research constraint", "research obstacle", "research difficulty"),
)
_extend_cue_family(
    "coverage_exclusion",
    id=("belum diterapkan pada",),
    en=("not yet covered", "not tested on", "not applied to"),
)
_extend_cue_family(
    "operational_barrier",
    id=("kesulitan yang dihadapi", "kendala teknis", "masalah operasional"),
    en=("operational difficulty", "technical obstacle", "practical problem"),
)
_extend_cue_family(
    "validation_absence",
    id=("hasil belum memadai", "bukti masih terbatas", "belum divalidasi"),
    en=("insufficient evidence", "evidence is insufficient", "limited result", "not validated"),
)
_extend_cue_family(
    "unresolved_issue",
    id=("masih belum terselesaikan", "masih menjadi masalah"),
    en=("remains unresolved", "remains a problem"),
)
_extend_cue_family(
    "comparison",
    id=("belum dibandingkan",),
    en=("not compared", "not benchmarked"),
)
_extend_cue_family(
    "gap_justification",
    id=("kebutuhan belum terpenuhi", "belum mampu memenuhi", "kebutuhan untuk mengatasi"),
    en=("unmet requirement", "unable to satisfy", "need to address"),
)
_extend_cue_family(
    "implementation_absence",
    id=("belum diimplementasikan", "belum digunakan", "belum diintegrasikan"),
    en=("not implemented", "not deployed", "not applied", "not integrated"),
)
_extend_cue_family(
    "forward_marker",
    id=("penelitian mendatang", "penelitian berikutnya", "setelah penelitian ini"),
    en=("subsequent studies", "in future studies", "future research"),
)
_extend_cue_family(
    "recommendation",
    id=("dianjurkan untuk",),
    en=("recommended", "should be conducted"),
)
_extend_cue_family(
    "limitation_action_link",
    id=("mengatasi keterbatasan", "memperbaiki kekurangan"),
    en=("address the limitation", "overcome the limitation"),
)
_extend_cue_family(
    "sample_expansion",
    id=("melibatkan sampel lebih besar", "menggunakan populasi lebih besar"),
    en=("use a larger sample", "use a larger population"),
)
_extend_cue_family(
    "method_refinement",
    id=("menyempurnakan metode", "memperbaiki metode"),
    en=("refine the method", "improve the method"),
)
_extend_cue_family(
    "comparison_extension",
    id=("dibandingkan dengan baseline lain", "dibandingkan dengan metode lain"),
    en=("compare with another baseline", "compare with another method"),
)
_extend_cue_family(
    "forward_marker",
    id=("studi selanjutnya", "penelitian mendatang", "arah penelitian berikutnya"),
    en=("future studies", "further studies", "future directions", "subsequent research"),
)
_extend_cue_family(
    "forward_modality",
    id=("sebaiknya", "dapat dilakukan pada penelitian berikutnya", "akan diperlukan", "potensial untuk"),
    en=("should be pursued", "could be pursued", "can be done in future studies", "it is recommended to", "potentially"),
)
_extend_cue_family(
    "validation",
    id=("memvalidasi", "validasi", "menguji", "dievaluasi"),
    en=("validate", "validated", "test", "tested", "evaluate", "evaluated"),
)
_extend_cue_family(
    "extension",
    id=("memperluas", "mengembangkan", "menyempurnakan"),
    en=("extend", "expanding", "generalize", "refine", "improve"),
)

# Retrieval Markdown contains many contextual or operational gap statements
# that do not use the compact academic phrase "research gap". Keep these
# aliases content-oriented; the relation gate still decides admission.
_extend_cue_family(
    "problem_state",
    id=("rendah", "kurang", "sulit", "kesulitan", "minim", "tidak menarik", "membosankan"),
    en=("low", "lack", "difficult", "difficulty", "limited", "not attractive", "boring"),
)
_extend_cue_family(
    "domain_context",
    id=("mata kuliah", "sekolah", "kelas", "pembelajaran"),
    en=("course", "school", "classroom", "learning"),
)
_extend_cue_family(
    "observed_condition",
    id=("ditemui", "ditemukan", "pengamatan", "observasi", "terdapat", "hingga saat ini"),
    en=("observed", "found", "observation", "there is", "there are", "to date"),
)
_extend_cue_family(
    "impact_motivation",
    id=("rendah", "kurang", "lemah", "pasif", "bosan", "belum maksimal", "belum optimal"),
    en=("low", "insufficient", "weak", "passive", "bored", "not optimal", "not effective"),
)
_extend_cue_family(
    "operational_barrier",
    id=("sinyal", "baterai", "spesifikasi", "satu arah", "pasif", "waktu pengerjaan", "alokasi waktu"),
    en=("signal", "battery", "device specification", "one-way", "passive", "time constraint", "time allocation"),
)
_extend_cue_family(
    "absence_evidence",
    id=(
        "belum terdapat penelitian", "belum pernah dilakukan", "belum banyak yang membahas",
        "belum menggunakan", "belum dimanfaatkan", "belum masuk", "tidak memiliki",
        "tidak tersedia", "kurangnya", "minimnya",
    ),
    en=(
        "no study has", "has not been studied", "have not been studied", "has not been used",
        "not integrated", "not available", "does not have", "lack of", "not widely studied",
    ),
)
_extend_cue_family(
    "prior_attribution",
    id=("penelitian sebelumnya", "penelitian yang dilakukan sejauh ini", "studi terdahulu"),
    en=("previous research", "prior studies", "studies to date"),
)
_extend_cue_family(
    "context_shortfall",
    id=("belum pernah dilakukan di", "belum menjadi subjek", "belum banyak membahas"),
    en=("has not been conducted in", "has not been studied in", "has not been applied in"),
)
_extend_cue_family(
    "unresolved_issue",
    id=("belum maksimal", "belum optimal", "kurang optimal", "masih rendah", "belum memadai"),
    en=("remains limited", "remains insufficient", "not yet adequate", "still low"),
)
_extend_cue_family(
    "limitation",
    id=("kurangnya responden", "keterbatasan waktu", "keterbatasan sarana"),
    en=("limited participants", "limited time", "limited resources"),
)
_extend_cue_family(
    "implementation_absence",
    id=("belum diintegrasikan", "belum terintegrasi", "belum diterapkan", "belum digunakan"),
    en=("not integrated", "not implemented", "not adopted", "not used"),
)
_extend_cue_family(
    "forward_marker",
    id=(
        "penelitian kedepan", "penelitian ke depan", "untuk penelitian selanjutnya",
        "untuk penelitian berikutnya", "peneliti selanjutnya", "masa mendatang", "di masa mendatang",
    ),
    en=("for future research", "for future studies", "in future work", "in the future"),
)
_extend_cue_family(
    "forward_modality",
    id=("sebaiknya", "dapat dilakukan pada penelitian berikutnya", "akan diperlukan", "potensial untuk"),
    en=("should be pursued", "could be pursued", "can be done in future studies", "it is recommended to", "potentially"),
)
_extend_cue_family(
    "sample_expansion",
    id=("lebih banyak populasi", "lebih banyak sampel", "jumlah tantangan yang lebih banyak", "jumlah yang lebih besar", "mengumpulkan lebih banyak"),
    en=("more participants", "more samples", "larger populations", "larger samples", "collecting more"),
)
_extend_cue_family(
    "method_refinement",
    id=(
        "diteliti lebih lanjut", "dikaji lebih lanjut", "meningkatkan akurasi",
        "meningkatkan kualitas", "memperhatikan waktu", "butir tes",
        "kategori bervariasi", "tingkat kesukaran", "tingkat kesulitan",
    ),
    en=("studied further", "examined further", "improve accuracy", "improve data quality", "varying item difficulty"),
)
_extend_cue_family(
    "implementation_transfer",
    id=("menggunakan media", "menerapkan program", "pelatihan bagi guru", "digunakan untuk pembelajaran", "mempersiapkan generasi"),
    en=("use the method", "apply the method", "teacher training", "used for learning", "prepare future generations"),
)
_extend_cue_family(
    "extension",
    id=("dikembangkan lebih lanjut", "lebih lanjut", "menggunakan media pembelajaran", "menerapkan"),
    en=("developed further", "further development", "use the method in learning", "apply"),
)

QUERY_VARIANTS: dict[str, tuple[tuple[str, str], ...]] = {
    "background": (("condition_consequence", "Cari kondisi yang diamati dan konsekuensi praktis atau teoretis yang membuat penelitian diperlukan."), ("exigence", "Cari sinyal urgensi, hambatan operasional, dan batas konteks yang mendorong studi ini.")),
    "methodology": (("framework_sequence", "Cari kerangka kerja, urutan tahapan, dan alur pelaksanaan penelitian."), ("design_justification", "Cari alasan pemilihan desain, data, instrumen, dan prosedur penelitian.")),
    "gap": (("counterclaim_coverage", "Cari peralihan yang membandingkan penelitian terdahulu dengan cakupan atau bukti yang masih kurang."), ("barrier_justification", "Cari hambatan penelitian dan alasan kebutuhan untuk mengatasinya."), ("unresolved_question", "Cari pertanyaan atau persoalan penelitian yang masih belum terjawab.")),
    "objective": (("problem_response", "Cari tindakan penelitian sebagai respons terhadap masalah atau kebutuhan yang telah dijelaskan."), ("hypothesis_question", "Cari target pengujian hipotesis atau jawaban atas pertanyaan penelitian."), ("niche_occupation", "Cari kontribusi yang mengisi celah dan posisi khusus penelitian ini.")),
    "futurework": (("limitation_action", "Cari hubungan antara keterbatasan saat ini dan tindakan penelitian lanjutan."), ("validation_expansion", "Cari rencana validasi, replikasi, atau perluasan konteks penelitian."), ("implementation_transfer", "Cari rencana penerapan, adopsi, atau transfer metode ke domain lain.")),
}

NOISE_CUES: dict[str, tuple[str, ...]] = {
    "metadata_only": ("article history", "received", "accepted", "revised", "submitted", "author", "affiliation"),
    "bibliography": ("references", "bibliography", "daftar pustaka", "referensi"),
    "layout_only": ("copyright", "page ", "halaman "),
    "prompt_template": ("write an answer", "question answer"),
    "result_only": ("results show", "hasil menunjukkan", "obtained results", "diperoleh hasil", "accuracy", "akurasi"),
    "conclusion_only": ("in conclusion", "kesimpulannya", "overall conclusion", "secara keseluruhan"),
}


class EmbeddingBackend(Protocol):
    model_id: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

    def embed_queries(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


@dataclass(frozen=True)
class ChunkRecord:
    schema_version: str
    document_id: str
    chunk_id: str
    chunk_role: str
    parent_id: str | None
    sequence: int
    section_scope: str
    source_heading_label: str | None
    source_heading_level: int | None
    section_path: tuple[str, ...]
    section_family: str
    retrieval_family: str
    retrieval_role: str
    content: str
    token_count: int
    source_line_start: int
    source_line_end: int
    source_block_ids: tuple[str, ...]
    source_char_start: int
    source_char_end: int
    content_hash: str
    semantic_roles: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "chunk_role": self.chunk_role,
            "parent_id": self.parent_id,
            "sequence": self.sequence,
            "section_scope": self.section_scope,
            "source_heading_label": self.source_heading_label,
            "source_heading_level": self.source_heading_level,
            "section_path": list(self.section_path),
            "section_family": self.section_family,
            "retrieval_family": self.retrieval_family,
            "retrieval_role": self.retrieval_role,
            "content": self.content,
            "token_count": self.token_count,
            "source_line_start": self.source_line_start,
            "source_line_end": self.source_line_end,
            "source_block_ids": list(self.source_block_ids),
            "source_char_start": self.source_char_start,
            "source_char_end": self.source_char_end,
            "content_hash": self.content_hash,
            "semantic_roles": list(self.semantic_roles),
        }


@dataclass(frozen=True)
class DocumentProfile:
    document_id: str
    dominant_language: str
    available_section_families: tuple[str, ...]
    substantive_body_families: tuple[str, ...]
    has_abstract_body: bool
    has_conclusion_body: bool
    primary_body_available: bool
    fallback_required: bool
    fallback_mode: str
    fallback_source_family: str | None
    fallback_reason: str | None
    section_family_source: str = "parser_contract"
    title_text: str = ""
    profile_label: str = "PROFILE_UNKNOWN"
    profile_confidence: float = 0.0
    route_mode: str = "UNIVERSAL"

    def as_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "dominant_language": self.dominant_language,
            "available_section_families": list(self.available_section_families),
            "substantive_body_families": list(self.substantive_body_families),
            "has_abstract_body": self.has_abstract_body,
            "has_conclusion_body": self.has_conclusion_body,
            "primary_body_available": self.primary_body_available,
            "fallback_required": self.fallback_required,
            "fallback_mode": self.fallback_mode,
            "fallback_source_family": self.fallback_source_family,
            "fallback_reason": self.fallback_reason,
            "section_family_source": self.section_family_source,
            "title_text": self.title_text,
            "profile_label": self.profile_label,
            "profile_confidence": self.profile_confidence,
            "route_mode": self.route_mode,
        }


@dataclass(frozen=True)
class QuerySpec:
    query_id: str
    pillar: str
    retrieval_role: str
    family: str
    language: str
    layer: str
    variant: str
    text: str
    title_anchor_used: bool
    allowed_families: tuple[str, ...]
    fallback_families: tuple[str, ...]
    fallback_allowed: bool
    active: bool
    subtype: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "pillar": self.pillar,
            "retrieval_role": self.retrieval_role,
            "family": self.family,
            "language": self.language,
            "layer": self.layer,
            "variant": self.variant,
            "text": self.text,
            "title_anchor_used": self.title_anchor_used,
            "allowed_families": list(self.allowed_families),
            "fallback_families": list(self.fallback_families),
            "fallback_allowed": self.fallback_allowed,
            "active": self.active,
            "subtype": self.subtype,
        }


@dataclass(frozen=True)
class EvidencePolicy:
    """Internal admission policy for a pillar evidence route."""

    supporting_families: tuple[str, ...]
    strict_unknown: bool = True
    strict_abstract: bool = True
    require_relation: bool = True


@dataclass(frozen=True)
class EvidenceDecision:
    """Internal decision; deliberately not part of the public retrieval schema."""

    admissible: bool
    reason_code: str
    relation_ok: bool
    rhetorical_strength: str
    cue_hits: dict[str, tuple[str, ...]]
    anti_cue_hits: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class ValidationReport:
    document_id: str
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class EmbeddingBatch:
    model_id: str
    dimension: int
    vectors_by_id: dict[str, tuple[float, ...]]
    call_count: int


class RetrievalContractError(ValueError):
    """Raised when isolated retrieval input violates its contract."""


def _value(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def _tuple(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def normalize_chunk(record: Any) -> ChunkRecord:
    """Normalize isolated chunk dataclass/dict without dropping audit fields."""
    chunk_id = str(_value(record, "chunk_id", "") or "").strip()
    document_id = str(_value(record, "document_id", "") or "").strip()
    role = str(_value(record, "chunk_role", "") or "").strip()
    if not document_id or not chunk_id or role not in {"parent", "child"}:
        raise RetrievalContractError("chunk requires document_id, chunk_id, and parent/child chunk_role")
    raw_path = tuple(str(item) for item in _tuple(_value(record, "section_path", ())))
    family = str(_value(record, "section_family", "unknown") or "unknown").strip().casefold()
    if family not in CANONICAL_SECTION_FAMILIES:
        raise RetrievalContractError(f"unsupported section_family: {family}")
    retrieval_family = str(_value(record, "retrieval_family", family) or family).strip().casefold()
    retrieval_role = str(_value(record, "retrieval_role", "") or "").strip().casefold()
    if retrieval_role not in RETRIEVAL_ROLES:
        raise RetrievalContractError(f"unsupported retrieval_role: {retrieval_role}")
    content = str(_value(record, "content", "") or "")
    parent_id = _value(record, "parent_id", None)
    parent_id = str(parent_id).strip() if parent_id is not None else None
    return ChunkRecord(
        schema_version=str(_value(record, "schema_version", "isolated-chunk.v2")),
        document_id=document_id,
        chunk_id=chunk_id,
        chunk_role=role,
        parent_id=parent_id,
        sequence=int(_value(record, "sequence", 0) or 0),
        section_scope=str(_value(record, "section_scope", "document") or "document"),
        source_heading_label=_value(record, "source_heading_label", None),
        source_heading_level=_value(record, "source_heading_level", None),
        section_path=raw_path,
        section_family=family,
        retrieval_family=retrieval_family,
        retrieval_role=retrieval_role,
        content=content,
        token_count=int(_value(record, "token_count", 0) or 0),
        source_line_start=int(_value(record, "source_line_start", 0) or 0),
        source_line_end=int(_value(record, "source_line_end", 0) or 0),
        source_block_ids=tuple(str(item) for item in _tuple(_value(record, "source_block_ids", ()))),
        source_char_start=int(_value(record, "source_char_start", 0) or 0),
        source_char_end=int(_value(record, "source_char_end", 0) or 0),
        content_hash=str(_value(record, "content_hash", "") or ""),
        semantic_roles=tuple(str(item) for item in _tuple(_value(record, "semantic_roles", ()))),
    )


def normalize_chunks(records: Iterable[Any]) -> list[ChunkRecord]:
    return [normalize_chunk(record) for record in records]


def validate_chunk_contract(parents: Iterable[Any], children: Iterable[Any]) -> ValidationReport:
    parent_list = normalize_chunks(parents)
    child_list = normalize_chunks(children)
    all_chunks = [*parent_list, *child_list]
    document_ids = {chunk.document_id for chunk in all_chunks}
    document_id = next(iter(document_ids), "")
    errors: list[str] = []
    warnings: list[str] = []
    if len(document_ids) > 1:
        errors.append("mixed_document_ids")
    parent_ids = [chunk.chunk_id for chunk in parent_list]
    if len(parent_ids) != len(set(parent_ids)):
        errors.append("duplicate_parent_ids")
    child_ids = [chunk.chunk_id for chunk in child_list]
    if len(child_ids) != len(set(child_ids)):
        errors.append("duplicate_child_ids")
    parent_map = {chunk.chunk_id: chunk for chunk in parent_list}
    for parent in parent_list:
        if parent.parent_id is not None:
            errors.append(f"parent_has_parent_id:{parent.chunk_id}")
        if not parent.content.strip():
            warnings.append(f"empty_parent_content:{parent.chunk_id}")
        if parent.token_count > PARENT_TOKEN_CAP:
            errors.append(f"parent_token_cap:{parent.chunk_id}")
    for child in child_list:
        if not child.parent_id or child.parent_id not in parent_map:
            errors.append(f"orphan_child:{child.chunk_id}")
            continue
        parent = parent_map[child.parent_id]
        if child.section_family != parent.section_family:
            errors.append(f"child_family_mismatch:{child.chunk_id}")
        if child.section_path[: len(parent.section_path)] != parent.section_path:
            errors.append(f"child_path_mismatch:{child.chunk_id}")
        if not (
            parent.source_char_start <= child.source_char_start <= child.source_char_end <= parent.source_char_end
        ):
            errors.append(f"child_span_outside_parent:{child.chunk_id}")
        if child.token_count > CHILD_TOKEN_CAP:
            errors.append(f"child_token_cap:{child.chunk_id}")
    for chunk in all_chunks:
        expected_role = _expected_retrieval_role(chunk.section_family, chunk.retrieval_family)
        if expected_role and chunk.retrieval_role != expected_role:
            errors.append(f"retrieval_role_mismatch:{chunk.chunk_id}")
        if chunk.section_family == "abstract" and chunk.retrieval_family == "fallback_body" and chunk.retrieval_role != "fallback":
            errors.append(f"fallback_role_mismatch:{chunk.chunk_id}")
    return ValidationReport(document_id=document_id, errors=tuple(errors), warnings=tuple(warnings))


def _expected_retrieval_role(section_family: str, retrieval_family: str) -> str | None:
    if retrieval_family == "fallback_body":
        return "fallback"
    if section_family in {"title", "abstract", "keywords"}:
        return "metadata"
    if section_family in SUBSTANTIVE_BODY_FAMILIES:
        return "primary"
    if section_family == "conclusion":
        return "terminal"
    return None


def _language_counts(text: str) -> dict[str, int]:
    tokens = set(re.findall(r"[a-zA-ZÀ-ÿ]+", text.casefold()))
    return {language: len(tokens & markers) for language, markers in _LANGUAGE_MARKERS.items()}


def detect_language(text: str) -> str:
    counts = _language_counts(text)
    indonesian = counts["id"]
    english = counts["en"]
    if indonesian == 0 and english == 0:
        return "unknown"
    if indonesian >= 2 and english >= 2 and abs(indonesian - english) <= 1:
        return "mixed"
    return "id" if indonesian >= english else "en"


def choose_primary_language(language: str) -> str:
    if language not in {"id", "en", "mixed", "unknown"}:
        raise RetrievalContractError(f"unsupported language state: {language}")
    if language == "en":
        return "en"
    return "id"


def _clean_title_anchor(title: str, max_words: int = 18) -> str:
    value = re.sub(r"\s+", " ", str(title or "").strip())
    value = re.sub(r"^[#*_\s]+|[#*_\s]+$", "", value)
    value = value.rstrip(":;,. ")
    if not value or normalize_heading_label(value) in _TITLE_NOISE:
        return ""
    words = value.split()
    if len(words) < 2:
        return ""
    return " ".join(words[:max_words])


def extract_title_anchor(parents: Iterable[Any]) -> str:
    for parent in normalize_chunks(parents):
        if parent.section_family == "title" and parent.content.strip():
            anchor = _clean_title_anchor(parent.content)
            if anchor:
                return anchor
    return ""


def build_document_profile(
    parents: Iterable[Any],
    children: Iterable[Any],
    supplied_profile: Mapping[str, Any] | DocumentProfile | None = None,
) -> DocumentProfile:
    parent_list = normalize_chunks(parents)
    child_list = normalize_chunks(children)
    all_chunks = [*parent_list, *child_list]
    document_id = next((chunk.document_id for chunk in all_chunks), "")
    available = tuple(sorted({chunk.section_family for chunk in parent_list}))
    substantive = tuple(sorted({chunk.section_family for chunk in parent_list if chunk.section_family in SUBSTANTIVE_BODY_FAMILIES and chunk.content.strip()}))
    has_abstract = any(chunk.section_family == "abstract" and chunk.content.strip() for chunk in parent_list)
    has_conclusion = any(chunk.section_family == "conclusion" and chunk.content.strip() for chunk in parent_list)
    fallback_required = bool(has_abstract and not substantive)
    fallback_mode = "collapsed_body" if fallback_required else "none"
    if supplied_profile:
        source = supplied_profile.as_dict() if isinstance(supplied_profile, DocumentProfile) else dict(supplied_profile)
        supplied_source = str(source.get("section_family_source", "parser_contract"))
    else:
        supplied_source = "parser_contract"
    body_text = " ".join(chunk.content for chunk in parent_list if chunk.content.strip())
    title = extract_title_anchor(parent_list)
    profile_label, profile_confidence = classify_document_profile(
        family_counts=set(substantive),
        body_text=body_text,
    )
    return DocumentProfile(
        document_id=document_id,
        dominant_language=detect_language(body_text),
        available_section_families=available,
        substantive_body_families=substantive,
        has_abstract_body=has_abstract,
        has_conclusion_body=has_conclusion,
        primary_body_available=bool(substantive),
        fallback_required=fallback_required,
        fallback_mode=fallback_mode,
        fallback_source_family="abstract" if fallback_required else None,
        fallback_reason=("no_primary_body_with_substantive_abstract" if fallback_required else None),
        section_family_source=supplied_source,
        title_text=title,
        profile_label=profile_label,
        profile_confidence=profile_confidence,
        route_mode="PROFILE" if profile_label == "PROFILE_CONFIDENT" else "UNIVERSAL",
    )


def classify_document_profile(
    *,
    family_counts: set[str] | Iterable[str],
    body_text: str = "",
) -> tuple[str, float]:
    """Classify only when structural signals are sufficiently decisive.

    This lightweight classifier is a routing hint, not a semantic pillar gate.
    Ambiguous and unknown documents intentionally fall back to universal routing.
    """
    families = set(family_counts)
    text = str(body_text or "").casefold()
    experimental = int("methodology" in families) + int("results" in families or "results_discussion" in families)
    review = int("related_work" in families) + int("discussion" in families)
    design = int(any(marker in text for marker in ("architecture", "system design", "implementation", "deployment", "arsitektur")))
    if experimental >= 2:
        return "PROFILE_CONFIDENT", 0.85
    if design and "methodology" in families:
        return "PROFILE_CONFIDENT", 0.80
    if review >= 2 and "methodology" not in families:
        return "PROFILE_CONFIDENT", 0.78
    if experimental or review or design:
        return "PROFILE_AMBIGUOUS", 0.55
    return "PROFILE_UNKNOWN", 0.0


def should_retrieve_abstract(
    *,
    pillar: str,
    fallback_required: bool,
    body_candidate_exists: bool,
    abstract_has_explicit_cue: bool,
) -> bool:
    """Allow abstract evidence only for an explicit fallback route."""
    if not abstract_has_explicit_cue:
        return False
    return bool(fallback_required or not body_candidate_exists)


def build_query_specs(
    profile: DocumentProfile | Mapping[str, Any],
    *,
    title: str | None = None,
    include_expansion: bool = False,
    use_title_anchor: bool = True,
    include_rhetorical_variants: bool = False,
) -> list[QuerySpec]:
    if isinstance(profile, DocumentProfile):
        active_profile = profile
    else:
        active_profile = DocumentProfile(
            document_id=str(profile.get("document_id", "")),
            dominant_language=str(profile.get("dominant_language", "unknown")),
            available_section_families=tuple(profile.get("available_section_families", ())),
            substantive_body_families=tuple(profile.get("substantive_body_families", ())),
            has_abstract_body=bool(profile.get("has_abstract_body", False)),
            has_conclusion_body=bool(profile.get("has_conclusion_body", False)),
            primary_body_available=bool(profile.get("primary_body_available", False)),
            fallback_required=bool(profile.get("fallback_required", False)),
            fallback_mode=str(profile.get("fallback_mode", "none")),
            fallback_source_family=profile.get("fallback_source_family"),
            fallback_reason=profile.get("fallback_reason"),
            section_family_source=str(profile.get("section_family_source", "parser_contract")),
            title_text=str(profile.get("title_text", "")),
            profile_label=str(profile.get("profile_label", "PROFILE_UNKNOWN")),
            profile_confidence=float(profile.get("profile_confidence", 0.0) or 0.0),
            route_mode=str(profile.get("route_mode", "UNIVERSAL")),
        )
    language = choose_primary_language(active_profile.dominant_language)
    anchor = _clean_title_anchor(title if title is not None else active_profile.title_text) if use_title_anchor else ""
    specs: list[QuerySpec] = []
    for pillar in ACTIVE_PILLARS:
        route = ROUTING_SCOPES[pillar]
        layers = ("primary", "expansion") if include_expansion else ("primary",)
        for layer in layers:
            query_text = QUERY_TEXTS[pillar][language][layer]
            text = f"{anchor}. {query_text}" if anchor else query_text
            query_id = f"{pillar}:{language}:{layer}:rhetorical-v1"
            specs.append(
                QuerySpec(
                    query_id=query_id,
                    pillar=pillar,
                    retrieval_role=pillar,
                    family=pillar,
                    language=language,
                    layer=layer,
                    variant="rhetorical-v1",
                    text=text,
                    title_anchor_used=bool(anchor),
                    allowed_families=route["allowed"],
                    fallback_families=route["fallback"],
                    fallback_allowed=bool(active_profile.fallback_required or layer == "expansion"),
                    active=layer == "primary",
                )
            )
            if include_rhetorical_variants and layer == "expansion":
                for variant, variant_text in QUERY_VARIANTS.get(pillar, ()):
                    variant_query_text = f"{anchor}. {variant_text}" if anchor else variant_text
                    specs.append(
                        QuerySpec(
                            query_id=f"{pillar}:{language}:expansion:{variant}",
                            pillar=pillar,
                            retrieval_role=pillar,
                            family=pillar,
                            language=language,
                            layer="expansion",
                            variant=variant,
                            text=variant_query_text,
                            title_anchor_used=bool(anchor),
                            allowed_families=route["allowed"],
                            fallback_families=route["fallback"],
                            fallback_allowed=True,
                            active=False,
                        )
                    )
            if layer == "expansion" and pillar in {"gap", "futurework"}:
                gap_subtypes = {
                    "PRIOR_LIMITATION", "COVERAGE_GAP", "EVIDENCE_GAP", "METHOD_GAP",
                    "KNOWLEDGE_GAP", "IMPLEMENTATION_GAP", "EVALUATION_GAP",
                    "OPERATIONAL_LIMITATION", "UNRESOLVED_PROBLEM",
                }
                futurework_subtypes = {
                    "LIMITATION_REMEDIATION", "SCOPE_EXPANSION", "VALIDATION_EXTENSION",
                    "REPLICATION_STUDY", "METHOD_REFINEMENT", "DATA_RESOURCE_EXPANSION",
                    "IMPLEMENTATION_ADOPTION", "COMPARATIVE_EVALUATION", "THEORETICAL_DEVELOPMENT",
                }
                allowed_subtypes = gap_subtypes if pillar == "gap" else futurework_subtypes
                for subtype, subtype_texts in SUBTYPE_QUERY_EXPANSIONS.items():
                    if subtype not in allowed_subtypes:
                        continue
                    subtype_query = f"{anchor}. {subtype_texts[language]}" if anchor else subtype_texts[language]
                    specs.append(
                        QuerySpec(
                            query_id=f"{pillar}:{language}:expansion:subtype:{subtype}",
                            pillar=pillar,
                            retrieval_role=pillar,
                            family=pillar,
                            language=language,
                            layer="expansion",
                            variant=f"subtype:{subtype}",
                            text=subtype_query,
                            title_anchor_used=bool(anchor),
                            allowed_families=route["allowed"],
                            fallback_families=route["fallback"],
                            fallback_allowed=True,
                            active=False,
                            subtype=subtype,
                        )
                    )
    return specs


def deduplicate_query_specs(query_specs: Iterable[QuerySpec]) -> list[QuerySpec]:
    """Remove equivalent query texts while preserving deterministic priority."""
    seen: set[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = set()
    deduplicated: list[QuerySpec] = []
    for spec in query_specs:
        key = (
            spec.pillar,
            normalize_cue_text(spec.text),
            tuple(spec.allowed_families),
            tuple(spec.fallback_families),
        )
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(spec)
    return deduplicated


def plan_bounded_query_specs(
    query_specs: Iterable[QuerySpec],
    *,
    max_primary: int = MAX_PRIMARY_QUERIES,
    max_supplementary: int = MAX_SUPPLEMENTARY_QUERIES,
    max_total: int = MAX_TOTAL_QUERIES,
) -> list[QuerySpec]:
    """Plan one bounded query batch without changing the query catalog."""
    if min(max_primary, max_supplementary, max_total) < 1:
        raise RetrievalContractError("query bounds must be positive")
    deduplicated = deduplicate_query_specs(query_specs)
    primary = [spec for spec in deduplicated if spec.layer == "primary"][:max_primary]
    supplementary = [spec for spec in deduplicated if spec.layer == "expansion"]
    # Keep one generic expansion per pillar first; subtype variants are only
    # admitted when capacity remains, so the batch stays coverage-oriented.
    supplementary.sort(
        key=lambda spec: (
            0 if spec.variant == "rhetorical-v1" else 1,
            ACTIVE_PILLARS.index(spec.pillar) if spec.pillar in ACTIVE_PILLARS else len(ACTIVE_PILLARS),
            spec.query_id,
        )
    )
    selected_supplementary: list[QuerySpec] = []
    seen_pillars: set[str] = set()
    for spec in supplementary:
        if spec.pillar in seen_pillars:
            continue
        selected_supplementary.append(spec)
        seen_pillars.add(spec.pillar)
        if len(selected_supplementary) >= max_supplementary:
            break
    if len(selected_supplementary) < max_supplementary:
        for spec in supplementary:
            if spec in selected_supplementary:
                continue
            selected_supplementary.append(spec)
            if len(selected_supplementary) >= max_supplementary:
                break
    selected = [*primary, *selected_supplementary][:max_total]
    return [replace(spec, active=True) for spec in selected]


def normalize_cue_text(text: str) -> str:
    """Normalize bilingual cue text without changing source content."""
    normalized = str(text or "").casefold()
    normalized = normalized.replace("–", "-").replace("—", "-")
    normalized = re.sub(r"[\u200b\ufeff]", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


_COMPILED_CUE_PATTERNS = {
    family: {
        language: tuple(
            (phrase, re.compile(
                r"(?<!\w)" + re.escape(phrase.casefold()).replace(r"\ ", r"\s+") + r"(?!\w)"
            ))
            for phrase in vocabulary[language]
        )
        for language in LANGUAGES
    }
    for family, vocabulary in CUE_VOCABULARY.items()
}


@lru_cache(maxsize=4096)
def _cached_cue_hits(normalized: str, language_key: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    # A document may be predominantly Indonesian while its technical body is
    # English (or the reverse). Query language remains deterministic, but
    # evidence cues must stay bilingual so language detection cannot erase a
    # valid pillar relation.
    languages = ("id", "en")
    hits: list[tuple[str, tuple[str, ...]]] = []
    for family, patterns_by_language in _COMPILED_CUE_PATTERNS.items():
        matched: list[str] = []
        for selected_language in languages:
            for phrase, pattern in patterns_by_language[selected_language]:
                if pattern.search(normalized):
                    matched.append(phrase)
        if matched:
            hits.append((family, tuple(dict.fromkeys(matched))))
    return tuple(hits)


def cue_hits(text: str, language: str | None = None) -> dict[str, list[str]]:
    normalized = normalize_cue_text(text)
    return {
        family: list(phrases)
        for family, phrases in _cached_cue_hits(normalized, language or "")
    }


@lru_cache(maxsize=4096)
def _cached_anti_cue_hits(normalized: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return tuple(
        (family, tuple(phrase for phrase in phrases if phrase in normalized))
        for family, phrases in NOISE_CUES.items()
        if any(phrase in normalized for phrase in phrases)
    )


def anti_cue_hits(text: str) -> dict[str, list[str]]:
    normalized = str(text or "").casefold()
    return {
        family: list(phrases)
        for family, phrases in _cached_anti_cue_hits(normalized)
    }


def cue_strength(pillar: str, text: str, *, section_family: str = "unknown") -> str:
    """Classify rhetorical evidence without making a single cue decisive."""
    hits = cue_hits(text)
    relevant = set(PILLAR_CUE_FAMILIES.get(pillar, ())) & hits.keys()
    relation = _relation_gate(pillar, hits)
    if section_family == pillar or (pillar == "futurework" and section_family in {"conclusion", "futurework"}):
        return "strong" if relation else "medium"
    if relation and len(relevant) >= 2:
        return "strong"
    if len(relevant) >= 2:
        return "medium"
    if relevant:
        return "weak"
    return "none"


def should_expand_query(
    pillar: str,
    *,
    selected_count: int,
    best_score: float | None = None,
    evidence_threshold: float | None = None,
    cue_strengths: Iterable[str] = (),
    explicit_signal: bool = False,
    role_features: Iterable[str] = (),
    relation_features: Iterable[str] = (),
    semantic_aspects: Iterable[str] = (),
    query_budget_remaining: int = 1,
) -> bool:
    """Trigger expansion only when admitted evidence lacks coverage diversity."""
    if query_budget_remaining <= 0:
        return False
    strengths = set(cue_strengths)
    roles = {str(value) for value in role_features if str(value)}
    relations = {str(value) for value in relation_features if str(value)}
    aspects = {str(value) for value in semantic_aspects if str(value)}
    threshold = MIN_EVIDENCE_SCORE if evidence_threshold is None else float(evidence_threshold)
    if selected_count <= 0:
        return True
    if best_score is not None and best_score < threshold:
        return True
    has_role_diversity = len(roles) >= 2
    has_relation_diversity = len(relations) >= 2
    has_aspect_diversity = len(aspects) >= 2
    if pillar == "gap":
        return not (has_role_diversity or has_relation_diversity or has_aspect_diversity)
    if pillar == "futurework" and explicit_signal and "strong" in strengths:
        return not (has_role_diversity or has_relation_diversity)
    return not (has_role_diversity or has_relation_diversity)


_BACKGROUND_RELATION_ALTERNATIVES = (
    (frozenset({"problem_state", "domain_context"}), frozenset()),
    (frozenset({"impact_motivation", "need_urgency"}), frozenset()),
    (frozenset({"observed_condition", "causal_consequence"}), frozenset()),
    (frozenset({"exigence_signal", "context_boundary"}), frozenset()),
)
_METHOD_DESIGN_GROUP = frozenset({
    "design_chain", "method_overview", "design_justification", "implementation", "experimental_condition",
})
_METHOD_OPERATION_GROUP = frozenset({
    "data_sample", "procedure_chain", "procedure_execution", "measurement_operation",
    "analysis_protocol", "evaluation_analysis", "measurement_evidence", "sampling_operation",
    "experimental_condition", "implementation",
})
_METHODOLOGY_RELATION_ALTERNATIVES = (
    (frozenset({"data_sample", "measurement_evidence"}), frozenset()),
    (frozenset({"data_sample", "procedure_chain"}), frozenset()),
    (frozenset({"data_sample", "evaluation_analysis"}), frozenset()),
)
_GAP_PRIOR_GROUP = frozenset({
    "prior_limitation", "limitation", "absence_evidence", "prior_attribution",
    "counterclaim_transition", "coverage_exclusion", "knowledge_absence",
})
_GAP_UNRESOLVED_GROUP = frozenset({
    "unresolved_issue", "context_shortfall", "impact_need", "question_unresolved",
    "research_barrier", "gap_consequence", "gap_justification", "unmet_requirement",
})
_GAP_ALTERNATE_RELATION = (
    frozenset({"research_barrier", "operational_barrier", "implementation_absence", "validation_absence", "comparison"}),
    frozenset({"problem_state", "domain_context", "observed_condition", "data_sample", "implementation", "literature_reference", "prior_attribution"}),
    frozenset({"gap_consequence", "impact_need", "gap_justification", "unmet_requirement", "context_shortfall", "unresolved_issue"}),
)
_GAP_CONTEXT_GROUP = frozenset({
    "problem_state", "domain_context", "observed_condition", "operational_barrier",
    "research_barrier", "implementation_absence", "context_shortfall", "coverage_exclusion",
    "knowledge_absence", "absence_evidence", "prior_attribution",
})
_GAP_DEFICIENCY_GROUP = frozenset({
    "impact_motivation", "need_urgency", "causal_consequence", "gap_consequence",
    "gap_justification", "unresolved_issue", "question_unresolved", "limitation",
    "absence_evidence", "context_shortfall", "implementation_absence",
})
_GAP_LIMITATION_CONTEXT_GROUP = frozenset({
    "data_sample", "domain_context", "observed_condition", "problem_state",
    "implementation", "prior_attribution", "context_shortfall",
})
_OBJECTIVE_ACTOR_GROUP = frozenset({
    "study_subject", "research_question", "question_target", "hypothesis_target",
})
_OBJECTIVE_ACTION_GROUP = frozenset({
    "intent_action", "contribution_target", "problem_response", "framework_contribution",
    "comparison_target", "niche_occupation",
})
_FUTURE_DIRECTION_GROUP = frozenset({
    "forward_marker", "recommendation", "forward_modality", "limitation_action_link",
    "future_target_specification",
})
_FUTURE_ACTION_GROUP = frozenset({
    "extension", "replication", "validation", "generalization", "scope_expansion",
    "external_validation", "replication_setting", "implementation_transfer",
    "sample_expansion", "method_refinement", "comparison_extension",
})
_FUTURE_EXPLICIT_DIRECTION_GROUP = frozenset({
    "forward_marker", "recommendation", "limitation_action_link", "future_target_specification",
})
_FUTURE_STRONG_MARKER_PHRASES = frozenset({
    "studi lanjutan", "penelitian mendatang", "penelitian berikutnya", "penelitian kedepan",
    "penelitian ke depan", "untuk penelitian selanjutnya", "untuk penelitian berikutnya",
    "peneliti selanjutnya", "masa mendatang", "di masa mendatang", "future research",
    "further study", "further studies", "future studies", "future directions",
    "subsequent research", "in future studies", "in future work", "for future research",
    "for future studies", "in the future", "going forward",
})
_FUTURE_FORWARD_MODALITY_PHRASES = frozenset({
    "potensial untuk", "dapat dilakukan pada penelitian berikutnya", "akan diperlukan",
    "sebaiknya", "should be pursued", "could be pursued", "can be done in future studies",
    "it is recommended to", "potentially",
})


def _matches_relation_alternative(
    keys: set[str],
    alternatives: Iterable[tuple[frozenset[str], frozenset[str]]],
) -> bool:
    return any(
        required <= keys and (not companion or bool(companion & keys))
        for required, companion in alternatives
    )


def _relation_gate(pillar: str, hits: Mapping[str, Any]) -> bool:
    keys = set(hits)
    if pillar == "background":
        return _matches_relation_alternative(keys, _BACKGROUND_RELATION_ALTERNATIVES)
    if pillar == "methodology":
        return bool(
            (_METHOD_DESIGN_GROUP & keys) and (_METHOD_OPERATION_GROUP & keys)
        ) or _matches_relation_alternative(keys, _METHODOLOGY_RELATION_ALTERNATIVES)
    if pillar == "gap":
        if (_GAP_PRIOR_GROUP & keys) and (_GAP_UNRESOLVED_GROUP & keys):
            return True
        if all(group & keys for group in _GAP_ALTERNATE_RELATION):
            return True
        if (_GAP_CONTEXT_GROUP & keys) and (_GAP_DEFICIENCY_GROUP & keys):
            return True
        return bool(
            ("limitation" in keys or "absence_evidence" in keys)
            and (_GAP_LIMITATION_CONTEXT_GROUP & keys)
        )
    if pillar == "objective":
        return bool((_OBJECTIVE_ACTOR_GROUP & keys) and (_OBJECTIVE_ACTION_GROUP & keys))
    if pillar == "futurework":
        explicit_direction = bool(
            set(hits.get("forward_marker", ())) & _FUTURE_STRONG_MARKER_PHRASES
        ) or bool(
            _FUTURE_EXPLICIT_DIRECTION_GROUP.intersection(
                {"recommendation", "limitation_action_link", "future_target_specification"}
            ) & keys
        )
        modality_direction = bool(
            set(hits.get("forward_modality", ())) & _FUTURE_FORWARD_MODALITY_PHRASES
        )
        return bool(
            (explicit_direction or modality_direction)
            and (_FUTURE_ACTION_GROUP & keys)
        )
    return False


def evaluate_pillar_evidence(
    chunk: ChunkRecord,
    query: QuerySpec,
    route_stage: str,
    *,
    evidence_text: str | None = None,
) -> EvidenceDecision:
    """Apply reusable rhetorical admission rules after family routing."""
    cue_source = evidence_text if evidence_text is not None else chunk.content
    cues = cue_hits(cue_source, query.language)
    anti_cues = anti_cue_hits(chunk.content)
    relation_ok = _relation_gate(query.pillar, cues)
    strength = cue_strength(query.pillar, cue_source, section_family=chunk.section_family)
    policy = PILLAR_EVIDENCE_POLICIES.get(query.pillar, EvidencePolicy(()))
    family = chunk.retrieval_family
    fragment_recovered = bool(
        evidence_text is not None
        and evidence_text.strip() != chunk.content.strip()
        and relation_ok
        and not _relation_gate(query.pillar, cue_hits(chunk.content, query.language))
    )

    if route_stage == "canonical":
        return EvidenceDecision(
            admissible=True,
            reason_code="canonical_family_admitted",
            relation_ok=relation_ok,
            rhetorical_strength=strength,
            cue_hits={key: tuple(value) for key, value in cues.items()},
            anti_cue_hits={key: tuple(value) for key, value in anti_cues.items()},
        )
    if family not in policy.supporting_families:
        return EvidenceDecision(
            admissible=False,
            reason_code="supporting_family_not_registered",
            relation_ok=relation_ok,
            rhetorical_strength=strength,
            cue_hits={key: tuple(value) for key, value in cues.items()},
            anti_cue_hits={key: tuple(value) for key, value in anti_cues.items()},
        )
    if policy.require_relation and not relation_ok:
        return EvidenceDecision(
            admissible=False,
            reason_code=(
                "abstract_relation_missing" if family == "abstract"
                else "supporting_relation_missing"
            ),
            relation_ok=False,
            rhetorical_strength=strength,
            cue_hits={key: tuple(value) for key, value in cues.items()},
            anti_cue_hits={key: tuple(value) for key, value in anti_cues.items()},
        )
    if family in {"unknown", "general", "abstract"}:
        if policy.strict_unknown and family in {"unknown", "general"} and strength not in {"medium", "strong"}:
            reason = "unknown_weak_rhetorical_evidence"
        elif policy.strict_abstract and family == "abstract" and strength not in {"medium", "strong"}:
            reason = "abstract_weak_rhetorical_evidence"
        else:
            reason = "abstract_fallback_admitted" if family == "abstract" else "supporting_evidence_admitted"
        if reason in {"unknown_weak_rhetorical_evidence", "abstract_weak_rhetorical_evidence"}:
            return EvidenceDecision(
                admissible=False,
                reason_code=reason,
                relation_ok=relation_ok,
                rhetorical_strength=strength,
                cue_hits={key: tuple(value) for key, value in cues.items()},
                anti_cue_hits={key: tuple(value) for key, value in anti_cues.items()},
            )
    if strength == "none":
        return EvidenceDecision(
            admissible=False,
            reason_code="supporting_evidence_empty",
            relation_ok=relation_ok,
            rhetorical_strength=strength,
            cue_hits={key: tuple(value) for key, value in cues.items()},
            anti_cue_hits={key: tuple(value) for key, value in anti_cues.items()},
        )
    return EvidenceDecision(
        admissible=True,
        reason_code=(
            "fragment_window_relation_recovered"
            if fragment_recovered else "supporting_evidence_admitted"
        ),
        relation_ok=relation_ok,
        rhetorical_strength=strength,
        cue_hits={key: tuple(value) for key, value in cues.items()},
        anti_cue_hits={key: tuple(value) for key, value in anti_cues.items()},
    )


def _semantic_role_is_compatible(chunk: ChunkRecord, pillar: str) -> bool:
    """Reject an explicit contradictory semantic role without inventing one."""
    roles = {str(role).strip().casefold() for role in chunk.semantic_roles if str(role).strip()}
    if not roles:
        return True
    if pillar == "futurework":
        return "futurework" in roles
    return pillar in roles or not roles.intersection(ACTIVE_PILLARS)


def route_for_query(
    chunk: ChunkRecord,
    query: QuerySpec,
    profile: DocumentProfile,
    *,
    admission_mode: str = "all",
) -> str | None:
    """Return route stage without changing source provenance.

    ``canonical`` and ``supporting`` modes let retrieval open fallback routes
    only after the canonical pass is known to be empty or weak.  ``all`` keeps
    the standalone helper backward-compatible for callers and tests.
    """
    if admission_mode not in {"all", "canonical", "supporting"}:
        raise RetrievalContractError(f"unsupported admission mode: {admission_mode}")
    family = chunk.retrieval_family
    canonical_families = PILLAR_CANONICAL_FAMILIES.get(query.pillar, frozenset())
    if family in canonical_families:
        if admission_mode == "supporting":
            return None
        return "canonical"
    if query.pillar == "futurework" and "futurework" in chunk.semantic_roles:
        # A combined heading (e.g. "Kesimpulan dan Saran") is chunked under
        # family="conclusion" and remains a first-class futurework route.
        if admission_mode == "supporting":
            return None
        return "canonical"
    if admission_mode == "canonical":
        return None
    if family == "abstract":
        # Abstract is metadata-retained and can only be admitted as strict
        # fallback evidence when no valid body candidate exists. The caller
        # controls that ordering; this route only evaluates its own content.
        return "supporting_family"
    policy = PILLAR_EVIDENCE_POLICIES.get(query.pillar, EvidencePolicy(()))
    supporting_families = set(policy.supporting_families)
    if family in supporting_families and family != "fallback_body":
        if family == "conclusion" and query.pillar not in {"futurework", "gap"}:
            return None
        return "supporting_family"
    if family == "fallback_body" and query.fallback_allowed:
        return "fallback_body"
    if family in {"unknown", "general"}:
        return "supporting_family"
    return None


def serialize_passage(chunk: Any) -> str:
    normalized = normalize_chunk(chunk)
    path = " > ".join(normalized.section_path) or "Main Content"
    return f"family={normalized.section_family}; path={path}\n\n{normalized.content}".strip()


def _validate_vector(vector: Sequence[float], dimension: int) -> tuple[float, ...]:
    values = tuple(float(value) for value in vector)
    if len(values) != dimension:
        raise RetrievalContractError(f"embedding dimension mismatch: expected {dimension}, got {len(values)}")
    if not values or not all(math.isfinite(value) for value in values):
        raise RetrievalContractError("embedding contains non-finite or empty values")
    if math.sqrt(sum(value * value for value in values)) == 0:
        raise RetrievalContractError("embedding has zero norm")
    return values


def embed_children(children: Iterable[Any], backend: EmbeddingBackend) -> EmbeddingBatch:
    normalized = normalize_chunks(children)
    texts = [serialize_passage(child) for child in normalized]
    vectors = list(backend.embed_documents(texts)) if texts else []
    if len(vectors) != len(normalized):
        raise RetrievalContractError("embedding backend returned wrong child vector count")
    mapped = {
        chunk.chunk_id: _validate_vector(vector, int(backend.dimension))
        for chunk, vector in zip(normalized, vectors)
    }
    return EmbeddingBatch(
        model_id=str(backend.model_id),
        dimension=int(backend.dimension),
        vectors_by_id=mapped,
        call_count=1 if texts else 0,
    )


def embed_queries(query_specs: Iterable[QuerySpec], backend: EmbeddingBackend) -> EmbeddingBatch:
    specs = [spec for spec in query_specs if spec.active]
    vectors = list(backend.embed_queries([spec.text for spec in specs])) if specs else []
    if len(vectors) != len(specs):
        raise RetrievalContractError("embedding backend returned wrong query vector count")
    mapped = {
        spec.query_id: _validate_vector(vector, int(backend.dimension))
        for spec, vector in zip(specs, vectors)
    }
    return EmbeddingBatch(
        model_id=str(backend.model_id),
        dimension=int(backend.dimension),
        vectors_by_id=mapped,
        call_count=1 if specs else 0,
    )


CUE_SCORE_WEIGHT = 0.02
CUE_SCORE_CAP = 0.10
MIN_EVIDENCE_SCORE = 0.15
ROUTE_PRIORITY = {"canonical": 0, "supporting_family": 1, "fallback_body": 2}
MAX_SELECTED_CHILD_IDS = 3
FRAGMENT_WINDOW_RADIUS = 2
FRAGMENT_WINDOW_TOKEN_CAP = 512
PILLAR_CUE_FAMILIES = {
    "background": ("problem_state", "domain_context", "need_urgency", "impact_motivation", "observed_condition", "operational_barrier", "causal_consequence", "exigence_signal", "context_boundary", "implementation_absence"),
    "methodology": ("design_chain", "data_sample", "procedure_chain", "instrument", "implementation", "evaluation_analysis", "measurement_evidence", "method_overview", "design_justification", "sampling_operation", "measurement_operation", "procedure_execution", "analysis_protocol", "experimental_condition"),
    "gap": ("prior_limitation", "limitation", "absence_evidence", "unresolved_issue", "context_shortfall", "impact_need", "counterclaim_transition", "coverage_exclusion", "knowledge_absence", "question_unresolved", "research_barrier", "gap_consequence", "gap_justification", "implementation_absence", "validation_absence", "comparison", "problem_state", "domain_context", "observed_condition", "impact_motivation", "need_urgency", "causal_consequence", "operational_barrier", "prior_attribution", "literature_reference", "data_sample"),
    "objective": ("study_subject", "intent_action", "contribution_target", "research_question", "problem_response", "question_target", "hypothesis_target", "framework_contribution", "comparison_target", "niche_occupation"),
    "futurework": ("forward_marker", "recommendation", "extension", "replication", "validation", "generalization", "limitation_action_link", "forward_modality", "scope_expansion", "external_validation", "replication_setting", "implementation_transfer", "future_target_specification", "sample_expansion", "method_refinement", "comparison_extension"),
}

PILLAR_EVIDENCE_POLICIES: dict[str, EvidencePolicy] = {
    "background": EvidencePolicy(
        supporting_families=("related_work", "discussion", "general", "abstract", "fallback_body", "unknown"),
    ),
    "methodology": EvidencePolicy(
        supporting_families=("related_work", "discussion", "results", "results_discussion", "general", "abstract", "fallback_body", "unknown"),
    ),
    "gap": EvidencePolicy(
        supporting_families=(
            "background", "related_work", "discussion", "results_discussion",
            "results", "conclusion", "general", "abstract", "fallback_body", "unknown",
        ),
    ),
    "objective": EvidencePolicy(
        supporting_families=("background", "abstract", "methodology", "related_work", "general", "fallback_body", "unknown"),
    ),
    "futurework": EvidencePolicy(
        supporting_families=("conclusion", "discussion", "results", "results_discussion", "general", "abstract", "fallback_body", "unknown"),
    ),
}


@dataclass(frozen=True)
class ChildHit:
    query_id: str
    child_id: str
    parent_id: str
    score: float
    semantic_score: float
    cue_score: float
    rank: int
    route_stage: str
    section_family: str
    retrieval_family: str
    retrieval_role: str
    section_path: tuple[str, ...]
    source_heading_label: str | None
    token_count: int
    cue_hits: dict[str, tuple[str, ...]]
    anti_cue_hits: dict[str, tuple[str, ...]]
    rhetorical_strength: str = "none"
    final_score: float = 0.0
    score_status: str = "UNSUPPORTED"
    admission_reason: str = "supporting_evidence_admitted"

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "child_id": self.child_id,
            "parent_id": self.parent_id,
            "score": self.score,
            "semantic_score": self.semantic_score,
            "cue_score": self.cue_score,
            "rhetorical_strength": self.rhetorical_strength,
            "rank": self.rank,
            "route_stage": self.route_stage,
            "section_family": self.section_family,
            "retrieval_family": self.retrieval_family,
            "retrieval_role": self.retrieval_role,
            "section_path": list(self.section_path),
            "source_heading_label": self.source_heading_label,
            "token_count": self.token_count,
            "cue_hits": {key: list(value) for key, value in self.cue_hits.items()},
            "anti_cue_hits": {key: list(value) for key, value in self.anti_cue_hits.items()},
            "final_score": self.final_score,
            "score_status": self.score_status,
        }


@dataclass(frozen=True)
class ParentSelection:
    query_id: str
    pillar: str
    parent_id: str
    parent_score: float
    selected_child_ids: tuple[str, ...]
    best_child_id: str
    section_family: str
    retrieval_family: str
    retrieval_role: str
    section_path: tuple[str, ...]
    source_heading_label: str | None
    content: str
    sequence: int
    fallback_mode: str
    route_stage: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "pillar": self.pillar,
            "parent_id": self.parent_id,
            "parent_score": self.parent_score,
            "selected_child_ids": list(self.selected_child_ids),
            "best_child_id": self.best_child_id,
            "section_family": self.section_family,
            "retrieval_family": self.retrieval_family,
            "retrieval_role": self.retrieval_role,
            "section_path": list(self.section_path),
            "source_heading_label": self.source_heading_label,
            "content": self.content,
            "sequence": self.sequence,
            "fallback_mode": self.fallback_mode,
            "route_stage": self.route_stage,
        }


@dataclass(frozen=True)
class RetrievalTrace:
    document_id: str
    query_id: str
    pillar: str
    language: str
    layer: str
    route_stage: str
    fallback_mode: str
    candidate_child_count: int
    candidate_parent_count: int
    selected_parent_ids: tuple[str, ...]
    selected_child_ids: tuple[str, ...]
    selected_child_ids_by_parent: dict[str, tuple[str, ...]]
    dropped_parent_reasons: dict[str, tuple[str, ...]]
    cue_hits_by_parent: dict[str, dict[str, tuple[str, ...]]]
    anti_cue_hits_by_parent: dict[str, dict[str, tuple[str, ...]]]
    title_anchor_used: bool
    threshold_status: str
    diagnostic_reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "query_id": self.query_id,
            "pillar": self.pillar,
            "language": self.language,
            "layer": self.layer,
            "route_stage": self.route_stage,
            "fallback_mode": self.fallback_mode,
            "candidate_child_count": self.candidate_child_count,
            "candidate_parent_count": self.candidate_parent_count,
            "selected_parent_ids": list(self.selected_parent_ids),
            "selected_child_ids": list(self.selected_child_ids),
            "selected_child_ids_by_parent": {
                key: list(value) for key, value in self.selected_child_ids_by_parent.items()
            },
            "dropped_parent_reasons": {
                key: list(value) for key, value in self.dropped_parent_reasons.items()
            },
            "cue_hits_by_parent": {
                parent_id: {key: list(value) for key, value in cues.items()}
                for parent_id, cues in self.cue_hits_by_parent.items()
            },
            "anti_cue_hits_by_parent": {
                parent_id: {key: list(value) for key, value in cues.items()}
                for parent_id, cues in self.anti_cue_hits_by_parent.items()
            },
            "title_anchor_used": self.title_anchor_used,
            "threshold_status": self.threshold_status,
            "diagnostic_reason": self.diagnostic_reason,
        }


@dataclass(frozen=True)
class AuditRow:
    document_id: str
    query_id: str
    pillar: str
    query_language: str
    query_layer: str
    query_variant: str
    query_text: str
    title_anchor_used: bool
    allowed_families: tuple[str, ...]
    fallback_families: tuple[str, ...]
    fallback_allowed: bool
    fallback_mode: str
    route_stage: str
    candidate_child_count: int
    candidate_parent_count: int
    selected_parent_count: int
    selected_parent_ids: tuple[str, ...]
    selected_child_ids: tuple[str, ...]
    selected_section_families: tuple[str, ...]
    selected_retrieval_families: tuple[str, ...]
    selected_retrieval_roles: tuple[str, ...]
    selected_section_paths: tuple[tuple[str, ...], ...]
    source_heading_labels: tuple[str, ...]
    child_without_parent_count: int
    parent_without_child_trace_count: int
    duplicate_parent_count: int
    section_family_overwrite_count: int
    fallback_provenance_loss_count: int
    cue_hits_by_parent: dict[str, dict[str, tuple[str, ...]]]
    anti_cue_hits_by_parent: dict[str, dict[str, tuple[str, ...]]]
    dropped_parent_reasons: dict[str, tuple[str, ...]]
    threshold_status: str
    diagnostic_reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "query_id": self.query_id,
            "pillar": self.pillar,
            "query_language": self.query_language,
            "query_layer": self.query_layer,
            "query_variant": self.query_variant,
            "query_text": self.query_text,
            "title_anchor_used": self.title_anchor_used,
            "allowed_families": list(self.allowed_families),
            "fallback_families": list(self.fallback_families),
            "fallback_allowed": self.fallback_allowed,
            "fallback_mode": self.fallback_mode,
            "route_stage": self.route_stage,
            "candidate_child_count": self.candidate_child_count,
            "candidate_parent_count": self.candidate_parent_count,
            "selected_parent_count": self.selected_parent_count,
            "selected_parent_ids": list(self.selected_parent_ids),
            "selected_child_ids": list(self.selected_child_ids),
            "selected_section_families": list(self.selected_section_families),
            "selected_retrieval_families": list(self.selected_retrieval_families),
            "selected_retrieval_roles": list(self.selected_retrieval_roles),
            "selected_section_paths": [list(path) for path in self.selected_section_paths],
            "source_heading_labels": list(self.source_heading_labels),
            "child_without_parent_count": self.child_without_parent_count,
            "parent_without_child_trace_count": self.parent_without_child_trace_count,
            "duplicate_parent_count": self.duplicate_parent_count,
            "section_family_overwrite_count": self.section_family_overwrite_count,
            "fallback_provenance_loss_count": self.fallback_provenance_loss_count,
            "cue_hits_by_parent": {
                parent_id: {key: list(value) for key, value in cues.items()}
                for parent_id, cues in self.cue_hits_by_parent.items()
            },
            "anti_cue_hits_by_parent": {
                parent_id: {key: list(value) for key, value in cues.items()}
                for parent_id, cues in self.anti_cue_hits_by_parent.items()
            },
            "dropped_parent_reasons": {
                key: list(value) for key, value in self.dropped_parent_reasons.items()
            },
            "threshold_status": self.threshold_status,
            "diagnostic_reason": self.diagnostic_reason,
        }


@dataclass(frozen=True)
class RetrievalResult:
    document_id: str
    query_specs: tuple[QuerySpec, ...]
    child_hits: tuple[ChildHit, ...]
    parent_selections: tuple[ParentSelection, ...]
    traces: tuple[RetrievalTrace, ...]
    audit_rows: tuple[AuditRow, ...]
    validation_report: ValidationReport
    embedding_model_id: str
    embedding_dimension: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "document_id": self.document_id,
            "query_specs": [item.as_dict() for item in self.query_specs],
            "child_hits": [item.as_dict() for item in self.child_hits],
            "parent_selections": [item.as_dict() for item in self.parent_selections],
            "traces": [item.as_dict() for item in self.traces],
            "audit_rows": [item.as_dict() for item in self.audit_rows],
            "validation_report": self.validation_report.as_dict(),
            "embedding_model_id": self.embedding_model_id,
            "embedding_dimension": self.embedding_dimension,
        }

@dataclass(frozen=True)
class EvidenceRecord:
    """Stable handoff record between retrieval and allocation."""

    schema_version: str
    evidence_id: str
    document_id: str
    parent_id: str
    text: str
    evidence_roles: tuple[str, ...]
    primary_pillar: str
    semantic_status: str
    semantic_status_by_pillar: dict[str, str]
    section_family: str
    retrieval_family: str
    retrieval_role: str
    section_path: tuple[str, ...]
    source_heading_label: str | None
    parent_sequence: int
    child_ids: tuple[str, ...]
    best_child_id: str
    parent_score: float
    valid: bool = True
    drop_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "evidence_id": self.evidence_id,
            "document_id": self.document_id,
            "parent_id": self.parent_id,
            "text": self.text,
            "evidence_roles": list(self.evidence_roles),
            "primary_pillar": self.primary_pillar,
            "semantic_status": self.semantic_status,
            "semantic_status_by_pillar": dict(self.semantic_status_by_pillar),
            "section_family": self.section_family,
            "retrieval_family": self.retrieval_family,
            "retrieval_role": self.retrieval_role,
            "section_path": list(self.section_path),
            "source_heading_label": self.source_heading_label,
            "parent_sequence": self.parent_sequence,
            "child_ids": list(self.child_ids),
            "best_child_id": self.best_child_id,
            "parent_score": self.parent_score,
            "valid": self.valid,
            "drop_reason": self.drop_reason,
        }


def _evidence_id(document_id: str, parent_id: str) -> str:
    digest = hashlib.sha256(f"{document_id}:{parent_id}".encode("utf-8")).hexdigest()[:20]
    return f"evidence:{digest}"


def _validate_evidence_status(status: str) -> str:
    normalized = str(status or "UNKNOWN").upper()
    if normalized not in EVIDENCE_STATUSES:
        raise RetrievalContractError(f"invalid semantic evidence status: {status}")
    return normalized

def _resolve_evidence_validity(
    semantic_status: str,
    valid: bool | None,
    drop_reason: str | None,
) -> tuple[bool, str | None]:
    status = _validate_evidence_status(semantic_status)
    reason = str(drop_reason).strip() if drop_reason is not None else None
    if reason is not None and reason not in EVIDENCE_DROP_REASONS:
        raise RetrievalContractError(f"invalid evidence drop reason: {drop_reason}")
    if status == "FAIL" and reason is None:
        reason = "semantic_fail"
    if valid is None:
        valid = reason is None
    if valid and reason is not None:
        raise RetrievalContractError("valid evidence cannot have drop_reason")
    if not valid and reason is None:
        raise RetrievalContractError("invalid evidence requires drop_reason")
    return bool(valid), reason

def filter_valid_evidence(
    records: Iterable[EvidenceRecord],
) -> tuple[EvidenceRecord, ...]:
    """Keep only contract-valid records and reject inconsistent metadata."""
    filtered: list[EvidenceRecord] = []
    for record in records:
        if record.valid and record.drop_reason is not None:
            raise RetrievalContractError("valid evidence cannot have drop_reason")
        if not record.valid and record.drop_reason not in EVIDENCE_DROP_REASONS:
            raise RetrievalContractError("invalid evidence requires canonical drop_reason")
        if record.valid:
            filtered.append(record)
    return tuple(filtered)


def normalize_parent_selection(
    selection: ParentSelection,
    document_id: str,
    *,
    semantic_status: str = "UNKNOWN",
    valid: bool | None = None,
    drop_reason: str | None = None,
) -> EvidenceRecord:
    """Normalize one selected parent without inventing semantic validity."""
    if selection.pillar not in ACTIVE_PILLARS:
        raise RetrievalContractError(f"invalid evidence pillar: {selection.pillar}")
    if not selection.parent_id or not selection.content.strip():
        raise RetrievalContractError("selected parent must have ID and non-empty content")
    status = _validate_evidence_status(semantic_status)
    evidence_valid, evidence_drop_reason = _resolve_evidence_validity(
        status,
        valid,
        drop_reason,
    )
    return EvidenceRecord(
        schema_version="retrieval-evidence.v1",
        evidence_id=_evidence_id(document_id, selection.parent_id),
        document_id=document_id,
        parent_id=selection.parent_id,
        text=selection.content,
        evidence_roles=(selection.pillar,),
        primary_pillar=selection.pillar,
        semantic_status=status,
        semantic_status_by_pillar={selection.pillar: status},
        section_family=selection.section_family,
        retrieval_family=selection.retrieval_family,
        retrieval_role=selection.retrieval_role,
        section_path=selection.section_path,
        source_heading_label=selection.source_heading_label,
        parent_sequence=selection.sequence,
        child_ids=selection.selected_child_ids,
        best_child_id=selection.best_child_id,
        parent_score=selection.parent_score,
        valid=evidence_valid,
        drop_reason=evidence_drop_reason,
    )


def normalize_parent_selections(
    selections: Iterable[ParentSelection],
    document_id: str,
    *,
    semantic_status_by_pillar: Mapping[str, str] | None = None,
    valid: bool | None = None,
    drop_reason: str | None = None,
) -> tuple[EvidenceRecord, ...]:
    """Merge repeated parent selections into one multi-role evidence record."""
    grouped: dict[str, list[ParentSelection]] = defaultdict(list)
    for selection in selections:
        if selection.pillar not in ACTIVE_PILLARS:
            raise RetrievalContractError(f"invalid evidence pillar: {selection.pillar}")
        grouped[selection.parent_id].append(selection)

    statuses = {
        pillar: _validate_evidence_status(status)
        for pillar, status in (semantic_status_by_pillar or {}).items()
    }
    records: list[EvidenceRecord] = []
    pillar_order = {pillar: index for index, pillar in enumerate(ACTIVE_PILLARS)}
    for parent_id, parent_selections in grouped.items():
        winner = min(
            parent_selections,
            key=lambda item: (-item.parent_score, pillar_order[item.pillar], item.query_id),
        )
        roles = tuple(sorted({item.pillar for item in parent_selections}, key=pillar_order.get))
        role_statuses = {pillar: statuses.get(pillar, "UNKNOWN") for pillar in roles}
        evidence_valid, evidence_drop_reason = _resolve_evidence_validity(
            role_statuses[winner.pillar],
            valid,
            drop_reason,
        )
        records.append(
            EvidenceRecord(
                schema_version="retrieval-evidence.v1",
                evidence_id=_evidence_id(document_id, parent_id),
                document_id=document_id,
                parent_id=parent_id,
                text=winner.content,
                evidence_roles=roles,
                primary_pillar=winner.pillar,
                semantic_status=role_statuses[winner.pillar],
                semantic_status_by_pillar=role_statuses,
                section_family=winner.section_family,
                retrieval_family=winner.retrieval_family,
                retrieval_role=winner.retrieval_role,
                section_path=winner.section_path,
                source_heading_label=winner.source_heading_label,
                parent_sequence=winner.sequence,
                child_ids=tuple(dict.fromkeys(
                    child_id
                    for item in parent_selections
                    for child_id in item.selected_child_ids
                )),
                best_child_id=winner.best_child_id,
                parent_score=max(item.parent_score for item in parent_selections),
                valid=evidence_valid,
                drop_reason=evidence_drop_reason,
            )
        )
    return tuple(sorted(records, key=lambda item: (item.primary_pillar, item.parent_sequence, item.parent_id)))


def pure_noise_reason(chunk: Any) -> str | None:
    """Return a drop reason only when the entire chunk is pure noise."""
    normalized = normalize_chunk(chunk)
    text = re.sub(r"\s+", " ", normalized.content.strip().casefold())
    if not text:
        return "empty_content"
    heading_candidates = [*normalized.section_path[:1], normalized.source_heading_label or ""]
    heading = next(
        (normalize_heading_label(value) for value in heading_candidates if value.strip()),
        "",
    )
    if heading in _METADATA_HEADING_LABELS:
        return "metadata_heading"
    if not re.search(r"[a-zà-ÿ]", text):
        return "pure_layout"
    noise = anti_cue_hits(text)
    if not noise:
        return None
    remaining = re.sub(r"\b(?:page|halaman)\s*\d+\b", " ", text)
    remaining = re.sub(r"\b(?:copyright|article history|received|accepted|revised|submitted)\b", " ", remaining)
    remaining = re.sub(r"\b(?:write an answer|question answer)\b", " ", remaining)
    remaining = re.sub(r"[^a-zà-ÿ]+", " ", remaining).strip()
    if not remaining:
        return next(iter(noise))
    if set(noise) == {"prompt_template"} and len(remaining.split()) <= 3:
        return "prompt_template"
    return None


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise RetrievalContractError("cannot score vectors with different dimensions")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        raise RetrievalContractError("cannot score zero-norm vector")
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _cue_score(pillar: str, hits: dict[str, list[str]]) -> float:
    relevant = set(PILLAR_CUE_FAMILIES[pillar]) & hits.keys()
    return min(CUE_SCORE_CAP, len(relevant) * CUE_SCORE_WEIGHT)


def _section_relevance(pillar: str, family: str) -> float:
    if family == pillar:
        return 1.0
    supporting = {
        "background": {"related_work", "discussion", "general", "unknown"},
        "methodology": {"related_work", "discussion", "results", "results_discussion", "general", "unknown"},
        "gap": {"related_work", "background", "discussion", "results", "results_discussion", "conclusion", "general", "unknown"},
        "objective": {"background", "methodology", "related_work", "general", "unknown"},
        "futurework": {"conclusion", "discussion", "results", "results_discussion", "general", "unknown"},
    }
    if family in supporting.get(pillar, set()):
        if family == "unknown":
            return 0.45
        if family == "general":
            return 0.35
        return 0.75
    if family == "abstract":
        return 0.35
    return 0.0


def _relation_completeness(pillar: str, hits: Mapping[str, Any]) -> float:
    if _relation_gate(pillar, hits):
        return 1.0
    relevant = set(PILLAR_CUE_FAMILIES.get(pillar, ())) & set(hits)
    if not relevant:
        return 0.0
    return min(0.7, len(relevant) / 3.0)


def _profile_priority(pillar: str, family: str, profile: DocumentProfile) -> float:
    route_order = PROFILE_ROUTE_PRIORITIES.get(profile.profile_label, ())
    if family in route_order:
        return max(0.5, 1.0 - (route_order.index(family) / max(1, len(route_order))))
    if family in profile.substantive_body_families:
        return 1.0
    if family == "unknown":
        return 0.45
    if family == "general":
        return 0.35
    return 0.6


def _score_status(score: float) -> str:
    if score >= 75.0:
        return "STRONG"
    if score >= 60.0:
        return "SUPPORTED"
    if score >= 45.0:
        return "WEAK"
    return "UNSUPPORTED"


def calculate_candidate_contract_score(
    *,
    pillar: str,
    semantic_similarity: float,
    section_relevance: float,
    cue_strength: float,
    relation_completeness: float,
    profile_priority: float,
    anti_cue_strength: float,
) -> tuple[float, str]:
    """Calculate the locked 0-100 candidate contract score."""
    values = (
        semantic_similarity, section_relevance, cue_strength,
        relation_completeness, profile_priority, anti_cue_strength,
    )
    if not all(0.0 <= float(value) <= 1.0 for value in values):
        raise RetrievalContractError("candidate score components must be between 0 and 1")
    final = (
        30.0 * semantic_similarity
        + 18.0 * section_relevance
        + 12.0 * cue_strength
        + 30.0 * relation_completeness
        + 10.0 * profile_priority
        - 18.0 * anti_cue_strength
    )
    return final, _score_status(final)


def build_fragment_evidence_windows(
    children: Iterable[Any],
    *,
    radius: int = FRAGMENT_WINDOW_RADIUS,
    token_cap: int = FRAGMENT_WINDOW_TOKEN_CAP,
    normalized_children: Sequence[ChunkRecord] | None = None,
) -> dict[str, str]:
    """Build bounded same-parent evidence windows for split child fragments."""
    if radius < 0 or token_cap < 1:
        raise RetrievalContractError("fragment window bounds must be non-negative and positive")
    normalized_children = list(normalized_children) if normalized_children is not None else normalize_chunks(children)
    grouped: dict[tuple[str, tuple[str, ...]], list[ChunkRecord]] = defaultdict(list)
    for child in normalized_children:
        # Keep the window inside the same top-level section.  Nested H3/H4
        # fragments remain recoverable, while a neighboring H2 cannot lend
        # rhetorical cues to an unrelated section.
        section_anchor = child.section_path[:1] or (child.parent_id or child.chunk_id,)
        grouped[(child.document_id, section_anchor)].append(child)
    windows: dict[str, str] = {}
    for siblings in grouped.values():
        ordered = sorted(
            siblings,
            key=lambda item: (
                item.source_char_start if item.source_char_start >= 0 else item.sequence,
                item.sequence,
                item.chunk_id,
            ),
        )
        for index, target in enumerate(ordered):
            target_tokens = target.content.split()
            if len(target_tokens) >= token_cap or radius == 0:
                windows[target.chunk_id] = " ".join(target_tokens[:token_cap])
                continue
            start = max(0, index - radius)
            end = min(len(ordered), index + radius + 1)
            remaining = token_cap - len(target_tokens)
            bounded_neighbors: list[str] = []
            neighbor_positions = [
                position
                for distance in range(1, radius + 1)
                for position in (index - distance, index + distance)
                if start <= position < end
            ]
            active_positions = list(neighbor_positions)
            while remaining > 0 and active_positions:
                next_positions: list[int] = []
                share = max(1, math.ceil(remaining / len(active_positions)))
                for position in active_positions:
                    part = ordered[position].content.split()
                    if not part:
                        continue
                    # Use the nearest tail for a preceding fragment and the
                    # nearest head for a following fragment so relation cues
                    # at a split boundary survive the bounded window.
                    selected = part[-share:] if position < index else part[:share]
                    bounded_neighbors.extend(selected)
                    remaining -= len(selected)
                    if len(selected) < len(part) and remaining > 0:
                        next_positions.append(position)
                active_positions = next_positions
            windows[target.chunk_id] = " ".join(target_tokens + bounded_neighbors)
    return windows


def score_child_candidates(
    children: Iterable[Any],
    child_embeddings: EmbeddingBatch,
    query: QuerySpec,
    query_vector: Sequence[float],
    profile: DocumentProfile,
    *,
    admission_mode: str = "all",
    normalized_children: Sequence[ChunkRecord] | None = None,
    fragment_windows: Mapping[str, str] | None = None,
    evidence_cache: dict[tuple[str, str, str, str], EvidenceDecision] | None = None,
    noise_cache: dict[str, str | None] | None = None,
    score_component_cache: dict[tuple[str, str, str], tuple[float, float]] | None = None,
    allow_abstract: bool = False,
    abstract_only: bool = False,
) -> tuple[list[ChildHit], dict[str, tuple[str, ...]]]:
    """Score eligible child units without mutating source content or metadata."""
    normalized_children = list(normalized_children) if normalized_children is not None else normalize_chunks(children)
    fragment_windows = (
        dict(fragment_windows)
        if fragment_windows is not None
        else build_fragment_evidence_windows(normalized_children, normalized_children=normalized_children)
    )
    evidence_cache = evidence_cache if evidence_cache is not None else {}
    noise_cache = noise_cache if noise_cache is not None else {}
    score_component_cache = score_component_cache if score_component_cache is not None else {}
    hits: list[ChildHit] = []
    dropped: dict[str, list[str]] = defaultdict(list)
    for child in normalized_children:
        if abstract_only and child.retrieval_family != "abstract":
            continue
        if child.retrieval_family == "abstract" and not allow_abstract:
            dropped[child.parent_id or child.chunk_id].append("abstract_deferred")
            continue
        if child.chunk_id not in noise_cache:
            noise_cache[child.chunk_id] = pure_noise_reason(child)
        noise_reason = noise_cache[child.chunk_id]
        if noise_reason:
            dropped[child.parent_id or child.chunk_id].append(noise_reason)
            continue
        route = route_for_query(child, query, profile, admission_mode=admission_mode)
        if route is None:
            if child.section_family in {"unknown", "general"}:
                dropped[child.parent_id or child.chunk_id].append("relation_gate_failed")
            else:
                dropped[child.parent_id or child.chunk_id].append("route_not_allowed")
            continue
        if not _semantic_role_is_compatible(child, query.pillar):
            dropped[child.parent_id or child.chunk_id].append("role_gate_failed")
            continue
        decision_key = (child.chunk_id, query.pillar, query.language, route)
        decision = evidence_cache.get(decision_key)
        if decision is None:
            decision = evaluate_pillar_evidence(
                child,
                query,
                route,
                evidence_text=fragment_windows.get(child.chunk_id, child.content),
            )
            evidence_cache[decision_key] = decision
        if not decision.admissible:
            if child.section_family in {"unknown", "general"} and not decision.relation_ok:
                # Preserve the established diagnostic while adding the more
                # precise reusable policy reason.
                dropped[child.parent_id or child.chunk_id].append("relation_gate_failed")
            dropped[child.parent_id or child.chunk_id].append(decision.reason_code)
            continue
        vector = child_embeddings.vectors_by_id.get(child.chunk_id)
        if vector is None:
            dropped[child.parent_id or child.chunk_id].append("missing_child_embedding")
            continue
        semantic_score = _cosine_similarity(query_vector, vector)
        cues = decision.cue_hits
        anti_cues = decision.anti_cue_hits
        strength = decision.rhetorical_strength
        cue_score = _cue_score(query.pillar, cues)
        rhetorical_penalty = 0.0
        if query.pillar == "futurework":
            result_families = {"outcome_statement", "measurement_evidence", "performance_change", "significance", "closure_marker", "answer_statement"}
            rhetorical_penalty = min(0.15, 0.04 * len(result_families.intersection(cues)))
        relation_score = _relation_completeness(query.pillar, cues)
        score_key = (query.pillar, child.section_family, profile.profile_label)
        section_score, profile_score = score_component_cache.get(score_key, (None, None))
        if section_score is None or profile_score is None:
            section_score = _section_relevance(query.pillar, child.section_family)
            profile_score = _profile_priority(query.pillar, child.section_family, profile)
            score_component_cache[score_key] = (section_score, profile_score)
        anti_score = min(1.0, len(anti_cues) / 3.0)
        final_score, score_status = calculate_candidate_contract_score(
            pillar=query.pillar,
            semantic_similarity=max(0.0, min(1.0, semantic_score)),
            section_relevance=section_score,
            cue_strength=min(1.0, len(set(PILLAR_CUE_FAMILIES[query.pillar]) & cues.keys()) / 3.0),
            relation_completeness=relation_score,
            profile_priority=profile_score,
            anti_cue_strength=anti_score,
        )
        if rhetorical_penalty:
            final_score = max(0.0, final_score - (rhetorical_penalty * 100.0))
            score_status = _score_status(final_score)
        hits.append(
            ChildHit(
                query_id=query.query_id,
                child_id=child.chunk_id,
                parent_id=child.parent_id or "",
                score=final_score / 100.0,
                semantic_score=semantic_score,
                cue_score=cue_score,
                rank=0,
                route_stage=route,
                section_family=child.section_family,
                retrieval_family=child.retrieval_family,
                retrieval_role=child.retrieval_role,
                section_path=child.section_path,
                source_heading_label=child.source_heading_label,
                token_count=child.token_count,
                cue_hits={key: tuple(value) for key, value in cues.items()},
                anti_cue_hits={key: tuple(value) for key, value in anti_cues.items()},
                rhetorical_strength=strength,
                final_score=final_score,
                score_status=score_status,
                admission_reason=decision.reason_code,
            )
        )
    hits.sort(key=lambda item: (ROUTE_PRIORITY[item.route_stage], -item.score, item.rank, item.child_id))
    hits = [replace(item, rank=index + 1) for index, item in enumerate(hits)]
    return hits, {key: tuple(dict.fromkeys(value)) for key, value in dropped.items()}


def aggregate_parent_hits(
    parents: Iterable[Any],
    hits: Iterable[ChildHit],
    query: QuerySpec,
    profile: DocumentProfile,
    parent_top_k: int = 3,
    *,
    normalized_parents: Sequence[ChunkRecord] | None = None,
) -> tuple[list[ParentSelection], dict[str, tuple[str, ...]], int]:
    """Aggregate child hits by parent_id, then select unique parents."""
    if parent_top_k < 1:
        raise RetrievalContractError("parent_top_k must be positive")
    parent_list = list(normalized_parents) if normalized_parents is not None else normalize_chunks(parents)
    parent_map = {parent.chunk_id: parent for parent in parent_list}
    grouped: dict[str, list[ChildHit]] = defaultdict(list)
    dropped: dict[str, list[str]] = defaultdict(list)
    for hit in hits:
        if hit.parent_id not in parent_map:
            dropped[hit.parent_id].append("orphan_parent")
            continue
        grouped[hit.parent_id].append(hit)
    selections: list[ParentSelection] = []
    for parent_id, parent_hits in grouped.items():
        parent = parent_map[parent_id]
        ordered_hits = sorted(parent_hits, key=lambda item: (item.rank, item.child_id))
        best = min(
            parent_hits,
            key=lambda item: (
                ROUTE_PRIORITY[item.route_stage],
                -item.score,
                item.rank,
                item.child_id,
            ),
        )
        selections.append(
            ParentSelection(
                query_id=query.query_id,
                pillar=query.pillar,
                parent_id=parent_id,
                parent_score=best.score,
                selected_child_ids=tuple(
                    dict.fromkeys(item.child_id for item in ordered_hits[:MAX_SELECTED_CHILD_IDS])
                ),
                best_child_id=best.child_id,
                section_family=parent.section_family,
                retrieval_family=parent.retrieval_family,
                retrieval_role=parent.retrieval_role,
                section_path=parent.section_path,
                source_heading_label=parent.source_heading_label,
                content=parent.content,
                sequence=parent.sequence,
                fallback_mode=profile.fallback_mode,
                route_stage=best.route_stage,
            )
        )
    selections.sort(
        key=lambda item: (
            ROUTE_PRIORITY[item.route_stage],
            -item.parent_score,
            -len(item.selected_child_ids),
            item.sequence,
            item.parent_id,
        )
    )
    selected = selections[:parent_top_k]
    selected_ids = {item.parent_id for item in selected}
    for selection in selections[parent_top_k:]:
        dropped[selection.parent_id].append("below_parent_top_k")
    for parent in parent_list:
        if parent.chunk_id not in grouped:
            dropped[parent.chunk_id].append("no_eligible_child")
    return selected, {key: tuple(dict.fromkeys(value)) for key, value in dropped.items()}, len(grouped)


def _parent_coverage_features(
    selection: ParentSelection,
    hits: Iterable[ChildHit],
) -> set[str]:
    """Return stable rhetorical features used only for internal reranking."""
    features = {
        f"family:{selection.section_family}",
        f"route:{selection.route_stage}",
    }
    for hit in hits:
        if hit.parent_id != selection.parent_id:
            continue
        features.update(f"cue:{key}" for key in hit.cue_hits)
        if hit.rhetorical_strength != "none":
            features.add(f"strength:{hit.rhetorical_strength}")
    return features


def select_coverage_aware_parents(
    candidates: Iterable[ParentSelection],
    hits: Iterable[ChildHit],
    *,
    parent_top_k: int,
) -> list[ParentSelection]:
    """Select unique parents while rewarding source-supported aspect coverage."""
    if parent_top_k < 1:
        raise RetrievalContractError("parent_top_k must be positive")
    candidate_list = list(candidates)
    hit_list = list(hits)
    features_by_parent = {
        item.parent_id: _parent_coverage_features(item, hit_list)
        for item in candidate_list
    }
    remaining = {item.parent_id: item for item in candidate_list}
    selected: list[ParentSelection] = []
    covered: set[str] = set()
    while remaining and len(selected) < parent_top_k:
        def rank_key(item: ParentSelection) -> tuple[float, int, float, int, str]:
            features = features_by_parent[item.parent_id]
            gain = len(features - covered)
            # Route stage remains the primary gate; coverage only breaks ties
            # among admissible candidates so a fallback cannot displace body evidence.
            adjusted = item.parent_score + min(0.12, gain * 0.02)
            return (
                adjusted,
                -ROUTE_PRIORITY[item.route_stage],
                item.parent_score,
                -item.sequence,
                item.parent_id,
            )

        winner = max(remaining.values(), key=rank_key)
        selected.append(winner)
        covered.update(features_by_parent[winner.parent_id])
        remaining.pop(winner.parent_id, None)
    return sorted(
        selected,
        key=lambda item: (
            ROUTE_PRIORITY[item.route_stage],
            -item.parent_score,
            item.sequence,
            item.parent_id,
        ),
    )


def canonical_evidence_is_adequate(
    selections: Iterable[ParentSelection],
    hits: Iterable[ChildHit],
    *,
    evidence_threshold: float = MIN_EVIDENCE_SCORE,
) -> bool:
    """Close fallback admission only when canonical evidence is not weak."""
    selected = tuple(selections)
    if not selected:
        return False
    selected_parent_ids = {item.parent_id for item in selected}
    for hit in hits:
        if hit.parent_id not in selected_parent_ids or hit.route_stage != "canonical":
            continue
        if hit.score < evidence_threshold:
            continue
        pillar = hit.query_id.split(":", 1)[0]
        relevant_cues = set(PILLAR_CUE_FAMILIES.get(pillar, ())) & set(hit.cue_hits)
        if hit.rhetorical_strength == "strong" or (
            hit.rhetorical_strength == "medium" and len(relevant_cues) >= 2
        ):
            return True
        if _relation_gate(pillar, hit.cue_hits):
            return True
    return False


def _coerce_profile(profile: DocumentProfile | Mapping[str, Any]) -> DocumentProfile:
    if isinstance(profile, DocumentProfile):
        return profile
    return DocumentProfile(
        document_id=str(profile.get("document_id", "")),
        dominant_language=str(profile.get("dominant_language", "unknown")),
        available_section_families=tuple(profile.get("available_section_families", ())),
        substantive_body_families=tuple(profile.get("substantive_body_families", ())),
        has_abstract_body=bool(profile.get("has_abstract_body", False)),
        has_conclusion_body=bool(profile.get("has_conclusion_body", False)),
        primary_body_available=bool(profile.get("primary_body_available", False)),
        fallback_required=bool(profile.get("fallback_required", False)),
        fallback_mode=str(profile.get("fallback_mode", "none")),
        fallback_source_family=profile.get("fallback_source_family"),
        fallback_reason=profile.get("fallback_reason"),
        section_family_source=str(profile.get("section_family_source", "parser_contract")),
        title_text=str(profile.get("title_text", "")),
        profile_label=str(profile.get("profile_label", "PROFILE_UNKNOWN")),
        profile_confidence=float(profile.get("profile_confidence", 0.0) or 0.0),
        route_mode=str(profile.get("route_mode", "UNIVERSAL")),
    )


def _trace_for_query(
    query: QuerySpec,
    profile: DocumentProfile,
    hits: Sequence[ChildHit],
    selections: Sequence[ParentSelection],
    dropped: Mapping[str, tuple[str, ...]],
    candidate_parent_count: int,
) -> RetrievalTrace:
    selected_parent_ids = tuple(item.parent_id for item in selections)
    selected_child_ids_by_parent = {
        item.parent_id: item.selected_child_ids for item in selections
    }
    selected_child_ids = tuple(
        child_id for item in selections for child_id in item.selected_child_ids
    )
    cue_by_parent: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
    anti_by_parent: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
    for hit in hits:
        if hit.parent_id not in selected_parent_ids:
            continue
        cue_by_parent[hit.parent_id].update(hit.cue_hits)
        anti_by_parent[hit.parent_id].update(hit.anti_cue_hits)
    best_score = max((item.parent_score for item in selections), default=0.0)
    enough = bool(selections) and best_score >= MIN_EVIDENCE_SCORE
    route_stage = selections[0].route_stage if selections else "none"
    fragment_recovered = any(
        hit.parent_id in selected_parent_ids
        and hit.admission_reason == "fragment_window_relation_recovered"
        for hit in hits
    )
    diagnostic = (
        "fragment_window_relation_recovered"
        if fragment_recovered
        else (
            "selected_parent_evidence"
            if selections
            else "no_admissible_canonical_supporting_or_fallback_evidence"
        )
    )
    return RetrievalTrace(
        document_id=profile.document_id,
        query_id=query.query_id,
        pillar=query.pillar,
        language=query.language,
        layer=query.layer,
        route_stage=route_stage,
        fallback_mode=profile.fallback_mode,
        candidate_child_count=len(hits),
        candidate_parent_count=candidate_parent_count,
        selected_parent_ids=selected_parent_ids,
        selected_child_ids=selected_child_ids,
        selected_child_ids_by_parent=selected_child_ids_by_parent,
        dropped_parent_reasons=dict(dropped),
        cue_hits_by_parent=dict(cue_by_parent),
        anti_cue_hits_by_parent=dict(anti_by_parent),
        title_anchor_used=query.title_anchor_used,
        threshold_status="sufficient" if enough else "below_threshold",
        diagnostic_reason=diagnostic,
    )


def _merge_parent_selection(left: ParentSelection, right: ParentSelection) -> ParentSelection:
    winner = right if right.parent_score > left.parent_score else left
    child_ids = tuple(dict.fromkeys((*left.selected_child_ids, *right.selected_child_ids)))
    if winner.best_child_id not in child_ids:
        child_ids = (winner.best_child_id, *child_ids)
    child_ids = child_ids[:MAX_SELECTED_CHILD_IDS]
    return replace(winner, selected_child_ids=child_ids)


def build_audit_rows(
    result: RetrievalResult,
    profile: DocumentProfile | Mapping[str, Any],
) -> tuple[AuditRow, ...]:
    active_profile = _coerce_profile(profile)
    selection_map = {
        (item.pillar, item.parent_id): item for item in result.parent_selections
    }
    rows: list[AuditRow] = []
    for trace in result.traces:
        query = next(item for item in result.query_specs if item.query_id == trace.query_id)
        selections = [
            selection_map[(trace.pillar, parent_id)]
            for parent_id in trace.selected_parent_ids
            if (trace.pillar, parent_id) in selection_map
        ]
        rows.append(
            AuditRow(
                document_id=trace.document_id,
                query_id=trace.query_id,
                pillar=trace.pillar,
                query_language=query.language,
                query_layer=query.layer,
                query_variant=query.variant,
                query_text=query.text,
                title_anchor_used=query.title_anchor_used,
                allowed_families=query.allowed_families,
                fallback_families=query.fallback_families,
                fallback_allowed=query.fallback_allowed,
                fallback_mode=trace.fallback_mode,
                route_stage=trace.route_stage,
                candidate_child_count=trace.candidate_child_count,
                candidate_parent_count=trace.candidate_parent_count,
                selected_parent_count=len(trace.selected_parent_ids),
                selected_parent_ids=trace.selected_parent_ids,
                selected_child_ids=trace.selected_child_ids,
                selected_section_families=tuple(item.section_family for item in selections),
                selected_retrieval_families=tuple(item.retrieval_family for item in selections),
                selected_retrieval_roles=tuple(item.retrieval_role for item in selections),
                selected_section_paths=tuple(item.section_path for item in selections),
                source_heading_labels=tuple(
                    item.source_heading_label or "" for item in selections
                ),
                child_without_parent_count=sum(
                    error.startswith("orphan_child:")
                    for error in result.validation_report.errors
                ),
                parent_without_child_trace_count=sum(
                    not item.selected_child_ids for item in selections
                ),
                duplicate_parent_count=len(trace.selected_parent_ids) - len(set(trace.selected_parent_ids)),
                section_family_overwrite_count=0,
                fallback_provenance_loss_count=sum(
                    item.section_family != "abstract"
                    or item.retrieval_family != "fallback_body"
                    or item.retrieval_role != "fallback"
                    for item in selections
                    if item.route_stage == "fallback_body"
                ),
                cue_hits_by_parent=trace.cue_hits_by_parent,
                anti_cue_hits_by_parent=trace.anti_cue_hits_by_parent,
                dropped_parent_reasons=trace.dropped_parent_reasons,
                threshold_status=trace.threshold_status,
                diagnostic_reason=trace.diagnostic_reason,
            )
        )
    return tuple(rows)


def bounded_selection_context(
    selection: ParentSelection,
    parents: Iterable[Any],
    children: Iterable[Any],
    *,
    token_cap: int = PARENT_TOKEN_CAP,
) -> str:
    """Return best-child plus bounded selected siblings without changing provenance."""
    parent_map = {chunk.chunk_id: chunk for chunk in normalize_chunks(parents)}
    child_map = {chunk.chunk_id: chunk for chunk in normalize_chunks(children)}
    parent = parent_map.get(selection.parent_id)
    if parent is None:
        raise RetrievalContractError(f"unknown parent selection: {selection.parent_id}")
    selected = [
        child_map[child_id]
        for child_id in selection.selected_child_ids
        if child_id in child_map and child_map[child_id].parent_id == selection.parent_id
    ]
    selected.sort(key=lambda item: (item.sequence, item.chunk_id))
    if selection.best_child_id in child_map:
        best = child_map[selection.best_child_id]
        selected = [best, *[item for item in selected if item.chunk_id != best.chunk_id]]
    fragment_windows = build_fragment_evidence_windows(
        child_map.values(),
        normalized_children=list(child_map.values()),
    )
    passages: list[str] = []
    normalized_passages: set[str] = set()
    token_count = 0
    for child in selected:
        passage = fragment_windows.get(child.chunk_id, child.content).strip()
        normalized_passage = re.sub(r"\s+", " ", passage.casefold())
        if not passage or normalized_passage in normalized_passages:
            continue
        normalized_passages.add(normalized_passage)
        child_tokens = len(re.findall(r"\S+", passage))
        if passages and token_count + child_tokens > token_cap:
            continue
        if not passages and child_tokens > token_cap:
            return parent.content
        passages.append(passage)
        token_count += child_tokens
    return "\n\n".join(passages) if passages else parent.content


def selected_parent_texts(
    result: RetrievalResult,
    parents: Iterable[Any] | None = None,
    children: Iterable[Any] | None = None,
) -> list[str]:
    """Return unique selected context, bounded when source chunks are supplied."""
    seen: set[str] = set()
    texts: list[str] = []
    for selection in result.parent_selections:
        if selection.parent_id in seen:
            continue
        seen.add(selection.parent_id)
        if parents is not None and children is not None:
            texts.append(bounded_selection_context(selection, parents, children))
        else:
            texts.append(selection.content)
    return texts


def retrieve_parent_context(
    parents: Iterable[Any],
    children: Iterable[Any],
    profile: DocumentProfile | Mapping[str, Any],
    backend: EmbeddingBackend,
    *,
    parent_top_k: int = 3,
    include_expansion: bool = True,
    evidence_threshold: float = MIN_EVIDENCE_SCORE,
    use_title_anchor: bool = True,
) -> RetrievalResult:
    """Run isolated child scoring and parent selection for five active pillars."""
    parent_list = normalize_chunks(parents)
    child_list = normalize_chunks(children)
    validation = validate_chunk_contract(parent_list, child_list)
    if not validation.valid:
        raise RetrievalContractError("invalid isolated chunk contract: " + "; ".join(validation.errors))
    active_profile = _coerce_profile(profile)
    if active_profile.document_id != validation.document_id:
        raise RetrievalContractError("document profile ID does not match chunk document ID")
    child_batch = embed_children(child_list, backend)
    planned_specs = plan_bounded_query_specs(
        build_query_specs(
            active_profile,
            include_expansion=include_expansion,
            use_title_anchor=use_title_anchor,
            # Keep the existing generic and subtype catalog intact; the
            # planner only bounds which specs enter the single embedding call.
            include_rhetorical_variants=False,
        )
    )
    primary_specs = [spec for spec in planned_specs if spec.layer == "primary"]
    primary_batch = embed_queries(planned_specs, backend)
    used_specs: list[QuerySpec] = list(primary_specs)
    all_hits: list[ChildHit] = []
    traces: list[RetrievalTrace] = []
    selection_by_key: dict[tuple[str, str], ParentSelection] = {}
    fragment_windows = build_fragment_evidence_windows(
        child_list,
        normalized_children=child_list,
    )
    evidence_cache: dict[tuple[str, str, str, str], EvidenceDecision] = {}
    noise_cache: dict[str, str | None] = {}
    score_component_cache: dict[tuple[str, str, str], tuple[float, float]] = {}
    expansion_specs_by_pillar: dict[str, list[QuerySpec]] = defaultdict(list)
    for spec in planned_specs:
        if spec.layer == "expansion":
            expansion_specs_by_pillar[spec.pillar].append(spec)
    primary_results: list[dict[str, Any]] = []
    triggered_expansions: list[QuerySpec] = []
    for query in primary_specs:
        query_vector = primary_batch.vectors_by_id[query.query_id]
        canonical_hits, canonical_dropped = score_child_candidates(
            child_list,
            child_batch,
            query,
            query_vector,
            active_profile,
            admission_mode="canonical",
            normalized_children=child_list,
            fragment_windows=fragment_windows,
            evidence_cache=evidence_cache,
            noise_cache=noise_cache,
            score_component_cache=score_component_cache,
        )
        canonical_selections, canonical_parent_dropped, canonical_count = aggregate_parent_hits(
            parent_list,
            canonical_hits,
            query,
            active_profile,
            parent_top_k,
            normalized_parents=parent_list,
        )
        hits = list(canonical_hits)
        dropped: dict[str, tuple[str, ...]] = dict(canonical_dropped)
        selections = canonical_selections
        candidate_parent_count = canonical_count
        canonical_adequate = canonical_evidence_is_adequate(
            canonical_selections,
            canonical_hits,
            evidence_threshold=evidence_threshold,
        )
        supporting_open = not canonical_adequate
        supporting_selections: list[ParentSelection] = []
        supporting_parent_dropped: dict[str, tuple[str, ...]] = {}
        abstract_parent_dropped: dict[str, tuple[str, ...]] = {}
        if supporting_open:
            supporting_hits, supporting_dropped = score_child_candidates(
                child_list,
                child_batch,
                query,
                query_vector,
                active_profile,
                admission_mode="supporting",
                normalized_children=child_list,
                fragment_windows=fragment_windows,
                evidence_cache=evidence_cache,
                noise_cache=noise_cache,
                score_component_cache=score_component_cache,
                allow_abstract=False,
            )
            supporting_selections, supporting_parent_dropped, supporting_count = aggregate_parent_hits(
                parent_list,
                supporting_hits,
                query,
                active_profile,
                parent_top_k,
                normalized_parents=parent_list,
            )
            hits.extend(supporting_hits)
            dropped = {
                key: tuple(dict.fromkeys((*canonical_dropped.get(key, ()), *supporting_dropped.get(key, ()))))
                for key in set(canonical_dropped) | set(supporting_dropped)
            }
            if supporting_selections:
                selections = supporting_selections
            elif not canonical_adequate:
                # A structurally canonical but semantically weak section must
                # not block a strict abstract fallback or become generic
                # pillar context by default.
                selections = []
            candidate_parent_count = len({hit.parent_id for hit in hits})
            canonical_parent_dropped = {
                key: tuple(dict.fromkeys((*canonical_parent_dropped.get(key, ()), *supporting_parent_dropped.get(key, ()))))
                for key in set(canonical_parent_dropped) | set(supporting_parent_dropped)
            }
            if not supporting_selections and not canonical_adequate:
                abstract_hits, abstract_dropped = score_child_candidates(
                    child_list,
                    child_batch,
                    query,
                    query_vector,
                    active_profile,
                    admission_mode="supporting",
                    normalized_children=child_list,
                    fragment_windows=fragment_windows,
                    evidence_cache=evidence_cache,
                    noise_cache=noise_cache,
                    score_component_cache=score_component_cache,
                    allow_abstract=True,
                    abstract_only=True,
                )
                abstract_selections, abstract_parent_dropped, abstract_count = aggregate_parent_hits(
                    parent_list,
                    abstract_hits,
                    query,
                    active_profile,
                    parent_top_k,
                    normalized_parents=parent_list,
                )
                hits.extend(abstract_hits)
                dropped = {
                    key: tuple(
                        dict.fromkeys(
                            (
                                *canonical_dropped.get(key, ()),
                                *supporting_dropped.get(key, ()),
                                *abstract_dropped.get(key, ()),
                            )
                        )
                    )
                    for key in set(canonical_dropped) | set(supporting_dropped) | set(abstract_dropped)
                }
                if abstract_selections:
                    selections = abstract_selections
                candidate_parent_count = len({hit.parent_id for hit in hits})
        dropped_parents = canonical_parent_dropped
        dropped_parents = {
            key: tuple(
                dict.fromkeys(
                    (
                        *canonical_parent_dropped.get(key, ()),
                        *supporting_parent_dropped.get(key, ()),
                        *abstract_parent_dropped.get(key, ()),
                    )
                )
            )
            for key in set(canonical_parent_dropped) | set(supporting_parent_dropped) | set(abstract_parent_dropped)
        }
        merged_dropped: dict[str, tuple[str, ...]] = {
            key: tuple(dict.fromkeys((*dropped.get(key, ()), *dropped_parents.get(key, ()))))
            for key in set(dropped) | set(dropped_parents)
        }
        for selection in selections:
            selection_by_key[(selection.pillar, selection.parent_id)] = selection
        selected_hits = {
            hit.parent_id: hit
            for hit in hits
            if hit.parent_id in {item.parent_id for item in selections}
        }
        expansions_for_query: list[QuerySpec] = []
        if include_expansion and should_expand_query(
            query.pillar,
            selected_count=len(selections),
            best_score=max((item.parent_score for item in selections), default=None),
            evidence_threshold=evidence_threshold,
            cue_strengths=(hit.rhetorical_strength for hit in selected_hits.values()),
            explicit_signal=any(hit.rhetorical_strength == "strong" for hit in selected_hits.values()),
            role_features=(hit.section_family for hit in selected_hits.values()),
            relation_features=(
                cue_key
                for hit in selected_hits.values()
                for cue_key in hit.cue_hits
            ),
            query_budget_remaining=len(expansion_specs_by_pillar.get(query.pillar, ())),
        ):
            for expansion in expansion_specs_by_pillar.get(query.pillar, ()):
                expansions_for_query.append(expansion)
                triggered_expansions.append(expansion)
        primary_results.append(
            {
                "query": query,
                "hits": hits,
                "selections": selections,
                "dropped": merged_dropped,
                "candidate_parent_count": candidate_parent_count,
                "expansions": expansions_for_query,
                "supporting_open": supporting_open,
            }
        )

    # Expansion vectors were embedded in the same bounded batch as primary
    # vectors. Triggering an expansion only controls scoring/admission, never
    # a second provider call.
    expansion_batch = primary_batch if triggered_expansions else None
    for primary_result in primary_results:
        query = primary_result["query"]
        hits = primary_result["hits"]
        selections = primary_result["selections"]
        traces.append(
            _trace_for_query(
                query,
                active_profile,
                hits,
                selections,
                primary_result["dropped"],
                primary_result["candidate_parent_count"],
            )
        )
        all_hits.extend(hits)
        for expansion in primary_result["expansions"]:
            if expansion_batch is None:
                raise RetrievalContractError("triggered expansion batch is missing")
            expansion_hits, expansion_dropped = score_child_candidates(
                child_list,
                child_batch,
                expansion,
                expansion_batch.vectors_by_id[expansion.query_id],
                active_profile,
                admission_mode=(
                    "supporting" if primary_result["supporting_open"] else "canonical"
                ),
                normalized_children=child_list,
                fragment_windows=fragment_windows,
                evidence_cache=evidence_cache,
                noise_cache=noise_cache,
                score_component_cache=score_component_cache,
            )
            expansion_selections, expansion_parent_dropped, expansion_count = aggregate_parent_hits(
                parent_list,
                expansion_hits,
                expansion,
                active_profile,
                parent_top_k,
                normalized_parents=parent_list,
            )
            expansion_dropped = {
                key: tuple(
                    dict.fromkeys(
                        (*expansion_dropped.get(key, ()), *expansion_parent_dropped.get(key, ()))
                    )
                )
                for key in set(expansion_dropped) | set(expansion_parent_dropped)
            }
            traces.append(
                _trace_for_query(
                    expansion,
                    active_profile,
                    expansion_hits,
                    expansion_selections,
                    expansion_dropped,
                    expansion_count,
                )
            )
            used_specs.append(expansion)
            all_hits.extend(expansion_hits)
            for selection in expansion_selections:
                key = (selection.pillar, selection.parent_id)
                selection_by_key[key] = (
                    _merge_parent_selection(selection_by_key[key], selection)
                    if key in selection_by_key
                    else selection
                )
    # Abstract is a last-resort source. If a later expansion discovers valid
    # body evidence for the same pillar, remove abstract-only selections so
    # metadata cannot remain as a competing replacement for body context.
    for pillar in ACTIVE_PILLARS:
        pillar_items = [
            (key, selection)
            for key, selection in selection_by_key.items()
            if key[0] == pillar
        ]
        if any(selection.section_family != "abstract" for _, selection in pillar_items):
            for key, selection in pillar_items:
                if selection.section_family == "abstract":
                    selection_by_key.pop(key, None)
    selected_by_pillar: dict[str, list[ParentSelection]] = defaultdict(list)
    for selection in selection_by_key.values():
        selected_by_pillar[selection.pillar].append(selection)
    selections = tuple(
        selection
        for pillar in ACTIVE_PILLARS
        for selection in select_coverage_aware_parents(
            selected_by_pillar[pillar],
            [hit for hit in all_hits if hit.query_id.split(":", 1)[0] == pillar],
            parent_top_k=parent_top_k,
        )
    )
    provisional = RetrievalResult(
        document_id=validation.document_id,
        query_specs=tuple(used_specs),
        child_hits=tuple(all_hits),
        parent_selections=selections,
        traces=tuple(traces),
        audit_rows=(),
        validation_report=validation,
        embedding_model_id=str(backend.model_id),
        embedding_dimension=int(backend.dimension),
    )
    return replace(provisional, audit_rows=build_audit_rows(provisional, active_profile))
