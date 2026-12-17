# 053.pdf

## Metadata
- Title: Enhancing Domain-Specific Retrieval-Augmented Generation: Synthetic Data Generation and Evaluation using Reasoning Models
- Alternate Title: _Empty_
- Abstract: Retrieval-Augmented Generation (RAG) systems face signiﬁcant performance gaps when applied to technical domains requiring precise information extraction from com plex documents. Current evaluation methodologies relying on document-level metrics inadequately capture token-resolution retrieval accuracy that is critical for domain-related documents. We propose a framework combining granular evaluation metrics with synthetic data generation to optimize domain-speciﬁc RAG performance. First, we introduce token-aware metrics Precision Ω and Intersection-over-Union (IoU) that quantify context preservation versus information density trade offs inherent in technical texts. Second, we develop a reasoning model driven pipeline using instruction-tuned LLMs (DeepSeek-R1, DeepSeek-R1 distilled variants and Phi-4) to generate context-anchored QA pairs with discontinuous reference spans across three specialized corpora SEC 10-K ﬁlings (ﬁnance), biomedical abstracts (PubMed), and APT threat reports (cybersecurity). Our empirical analysis reveals critical insights: smaller chunks (less than 10 tokens) improve precision by 3142 (IoU0.071 vs. baseline 0.053) at recall costs (18), while domain-speciﬁc embedding strategies yield 22 variance in optimal chunk sizing (520 tokens). The DeepSeek-R1-Distill-Qwen-32B model demonstrates superior concept alignment (14 mean IoU over alternatives), though no conﬁguration universally dominates ﬁnancial texts favor larger chunks for risk factor coverage (Recall0.81size20), whereas cybersecurity content beneﬁts from atomic segmentation (Precision Ω 0.28size5). We open-source this toolkit enabling reproducible optimization of chunking strategies through automated synthetic dataset generation and multi-metric analysis pipelines. This work bridges critical gaps between generic RAG architectures and enterprise requirements for precision-sensitive domains. Our code is avail able on GitHub.
- Keywords: Chunk Optimization, Domain-Speciﬁc NLP, Evaluation Metrics, Reasoning Models, Retrieval-Augmented Generation

## Retrieval Context

### BACKGROUND
[053_background_1,053_gap_1,053_objective_1|E:E001|P:P053-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP,OBJECTIVE]
Recent advancements in large language models (LLMs) have revolutionized information retrieval systems through RAG architectures . By combining retrieval with generative capabilities, these systems demonstrate remarkable proficiency in knowledge-intensive tasks across technical domains such as finance, healthcare, and cybersecurity. However, current

approaches face critical limitations in evaluating domainspecific performance due to inadequate metrics alignment with real-world requirements.

Traditional RAG evaluations focus primarily on documentlevel retrieval accuracy using metrics such as MRR@k or nDCG . This methodology proves insufficient for specialized applications where precise extraction of technical concepts like financial risk factors in 10-K filings, biomedical entities in research abstracts, or attack patterns in threat reports which require granular analysis at sub-document resolution.

Three fundamental challenges constrain current RAG optimization:

- 1) Mismatch between chunk boundaries and semantic concept spans introduces irrelevant content contamination.

- 2) Existing metrics fail to quantify information density versus retrieval precision tradeoffs inherent in technical documents,

- 3) Domain-specific QA datasets lack coverage of long-tail concepts critical for enterprise applications.

Previous work attempted partial solutions through heuristic fragmentation strategies or supervised metric learning, but none addressed these issues through adaptive evaluation frameworks grounded in linguistic structure analysis .

This paper introduces a novel paradigm combining synthetic data generation with multigranular evaluation metrics to optimize RAG systems for domain-specific deployments. Our work include

- 1) Token-Level Performance Metrics

- 2) Reasoning Model-Driven Synthesis: Leveraging instruction-tuned LLMs (DeepSeek-R1 family and Phi-4) to generate:

- Context-anchored QA pairs preserving document structure dependencies,

- Multi-hop references spanning discontinuous text segments.

- 3) Domain-Aware Chunk Optimization: Empirical framework balancing:

- Information density vs. context preservation tradeoffs,

• Vocabulary distribution characteristics per domain.

Our comprehensive evaluation across three complex domains reveals significant findings: Financial documents require larger chunks (+18% recall at size=20 vs. 5 tokens) despite precision penalties (-12% P@5), while cybersecurity content benefits from atomic segmentation (+31% IoU at size=5).

The DeepSeek-R1-Distill-Qwen-32B model demonstrates superior concept alignment across domains (mean IoU=0.071 vs. 0.063 baseline), though no single configuration dominates all metrics emphasizing our framework’s value in identifying optimal deployment parameters.

The remainder of this paper is organized as follows: Section II details our methodology including metric formulations. Section III presents details experiments results analyzing embedding/reasoning model interactions. We conclude with practical implementation guidelines derived from our findings in Section IV alongside future research directions for evolving corpora.
----

### METHODOLOGY
[053_methodology_1,053_methodology_2|E:E002|P:P053-H3-06-01|F:METHODOLOGY|SUPPORTS:METHODOLOGY]
Traditional information retrieval (IR) metrics often operate at the document level. However, for our purposes in testing chunking and retrieval for RAG systems, we focus on tokenlevel performance. Specifically, for any given query related to a specific corpus, only a subset of tokens within that corpus will be relevant. We want our system to retrieve exactly (and only) those relevant tokens, thus maximizing efficiency and accuracy . By operating at the token level, we aim to reduce irrelevant or redundant text and provide an LLM with precisely the information it needs.

Variables and

- q: A specific query.

- C: The chunked corpus (the entire document split into chunks).

- te: The set of tokens in the relevant excerpts or “highlights” (ground truth for query q).

- tr: The set of tokens in the retrieved chunks (what our system returns for q).

- Highlight: A segment of text in the original document containing the relevant information needed to answer a specific query. In other words, highlights serve as the ground-truth against which we measure chunking and retrieval performance.

Recall measures what fraction of the important/relevant text (the highlight) was captured by the retrieved chunks. It is calculated by the length (i.e., number of tokens) of the overlap between the retrieved chunks and the highlight divided by the total length of the highlight . Recall ranges from 0 to 1, where 1 means all relevant text was captured.

Example: If the highlight is 100 tokens and our retrieved chunks only capture 70 of those tokens, then Recall = 70/100 = 0.7.

Precision measures how much of the retrieved text is actually relevant. It is calculated by the length of the overlap between retrieved chunks and highlights divided by the total length of the retrieved chunks . Precision also ranges from 0 to 1, where 1 means all retrieved text is relevant (i.e., there is no extraneous text).

Example: If we retrieve 200 tokens of text but only 70 of those tokens overlap with the highlights, then Precision = 70/200 = 0.35.

3) Precision Ω:

This formula can vary slightly in usage, but conceptually PrecisionΩ measures precision in an ideal scenario where all relevant text is captured. It shows the theoretical best precision possible for a chunking strategy, assuming all highlights are indeed retrieved. A lower PrecisionΩ indicates that chunks are inherently too large or misaligned with natural text boundaries, forcing retrieval to include more non-relevant text than ideal.

Example: If a chunking strategy always creates chunks that are twice as large as necessary, one might see PrecisionΩ ≈ 0.5.

The IoU is the ratio of the overlap of highlight tokens and retrieved tokens to the union of both sets. This metric balances both recall and precision in a single number, ranging from 0 to 1 (where 1 indicates perfect overlap with no missing or extraneous text) .

Example: If we retrieve 200 tokens, the highlight is 100 tokens, and the overlap is 70 tokens, then

These metrics often work best together, rather than in isolation:

- High recall + low precision → We are retrieving too much text (lots of extraneous/irrelevant tokens).

- Low recall + high precision → We are missing important content (not capturing all relevant tokens).

- High IoU → We have a good balance of both recall and precision.

- Precision Ω → Helps evaluate the chunking strategy independent of the retrieval step itself (i.e., how well chunk boundaries align with relevant segments).

These token-level metrics are more appropriate for evaluating chunking and retrieval within RAG systems, where the goal is to retrieve precisely the relevant tokens for a given query .
----

### GAP
[STATUS:REDIRECTED|READ:E001]

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[STATUS:EMPTY]
