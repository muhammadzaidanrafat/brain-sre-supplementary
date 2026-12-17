# 046.pdf

## Metadata
- Title: Scientific Paper Retrieval with LLM-Guided Semantic-Based Ranking
- Alternate Title: _Empty_
- Abstract: Scientific paper retrieval is essential for supporting literature discovery and research. While dense retrieval methods demonstrate effectiveness in general-purpose tasks, they often fail to capture fine-grained scientific concepts that are essential for accurate understanding of scientific queries. Recent studies also use large language models (LLMs) for query understanding however, these methods often lack grounding in corpus-specific knowledge and may generate unreliable or unfaithful content. To overcome these limitations, we propose SemRank, an effective and efficient paper retrieval framework that combines LLM-guided query understanding with a concept-based semantic index. Each paper is indexed offline using multigranular scientific concepts, including general research topics and detailed key phrases. At query time, an LLM identifies core concepts derived from the corpus to explicitly capture the querys information need. These identified concepts enable precise semantic matching, significantly enhancing retrieval accuracy. Experiments show that SemRank consistently improves the performance of various base retrievers, surpasses strong LLM-based baselines, and remains highly efficient.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[046-background-1,046-gap-1,046-objective-1,046-background-2,046-gap-2,046-objective-2|E:E001|P:P046-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP,OBJECTIVE]
Scientific paper retrieval is a crucial task to facilitate literature discovery and accelerate scientific progress . Unlike generalpurpose information retrieval, scientific paper retrieval is more challenging because queries often involve theme-specific intent and specialized terminology. In addition, acquiring labeled querypassage pairs for supervised fine-tuning is costly and requires domain expertise, making it impractical to continuously annotate more data to adapt the fast-evolving scientific domains.

1 Code can be found at: yzhan238/SemRank.

Recently, dense passage retrieval methods have been widely studied in various ad-hoc searches (Karpukhin et al., 2020; Izacard et al., 2021). These methods encode the overall semantics of queries and passages into the same vector space and measure relevance using vector similarity. Although being effective in different general domain applications, they still face challenges in scientific paper retrieval.

Specifically, general-purpose semantic representations learned by dense retrievers often fail to capture fine-grained scientific concepts that are crucial for accurately understanding and satisfying a scientific query (Chen et al., 2022; Shavarani and Sarkar, 2025). For example, the query “ Can you point me to studies discussing methods for evaluating text generation models on various dimensions? ” involves not only general topics like “natural language generation” and “automatic evaluation” that need to be inferred from the text, but also specific details like “multidimensional evaluation”. A dense retriever, however, only encodes the text in a holistic view, while it lacks the ability and controllability to focus on the scientific concepts which are the core need of the query.

With the advancements of large language models (LLM) such as GPT and Claude , recent studies also explore how to utilize LLMs in query understanding to help retrieval tasks. For example, HyDE uses an LLM to generate a hypothetical passage for encoding, and CSQE prompts an LLM to select a set of relevant sentences to expand the original query. However, these methods still rely on a pre-trained dense retriever to encode overall semantics on the document or sentence levels, lacking the ability to explicitly capture what the query is asking for. In addition, LLMs are not inherently retrieval models. They do not have the vast and dynamic knowledge in the scientific literature necessary to understand scientific queries.

Therefore, when used in a zero-shot manner, LLMs cannot identify domain-specific terminology and may generate hallucinated content. Thus, how to effectively augment LLMs with corpus-based knowledge while capturing specific query information remains a challenge.

To overcome these limitations, we propose to utilize LLMs’ text understanding ability in the scientific retrieval task with the help of a scientific concept-based semantic index. Unlike earlier studies which construct domain-specific semantic index at topic level , we build concept-based semantic index at various granularities: from broad research topics such as “natural language generation” to specific terms such as “multidimensional evaluation metrics”. These multi-granular concepts capture the essential content of the paper. Then, we use the semantic index to improve any existing retrievers with the help of LLMs. Specifically, we prompt an LLM to identify a set of core concepts to explicitly represent what the scientific query is asking for. We augment the prompt with candidate concepts derived from the corpus, which helps the LLM to reduce hallucination and ensure the generated content align with the semantic index of corpus. Figure 1 shows an example that, by accurately capturing the multi-granular concepts of the corpus and query, we can improve the scientific paper retrieval results by focusing on the core need of the query.

We propose the SemRank, LLM-Guided Sem antic-Based Rank ing, a plug-and-play framework for scientific paper retrieval. First, during the indexing time, we build scientific concept-based semantic index for the corpus by identifying a set of research topics and key phrases for each paper. To ensure the topic labels in their canonical forms, we train an auxiliary topic classifier model to identify

a set of candidate topics from a large label space . Then, we prompt an LLM to select the core topic labels and extract key phrases to build the semantic index. Then given a query during retrieval, we first construct a set of candidate concepts from the corpus using a base retriever, from which an LLM can be augmented with corpus-based knowledge and identify a set of core concepts for the query. These concepts, serving as an explicit guidance on what the query is asking for, will be used for conceptlevel semantic matching to improve the retrieval results.
----

### METHODOLOGY
[046-methodology-1,046-methodology-2|E:E002|P:P046-H2-06-01|F:METHODOLOGY|SUPPORTS:METHODOLOGY]
In this section, we will present our SemRank framework. We first introduce the offline semantic index construction module (Sect. 3.1), then we introduce the LLM-guided semantic-based ranking for scientific paper retrieval (Sect. 3.2). Figure 2 shows an overview of SemRank.

To capture the core research concepts at various granularities for scientific papers, we propose to build a semantic index of the corpus that contains general research topics and specific key phrases. The broad topics aim to cover the overall themes of the papers that are not explicitly mentioned such as “natural language generation” and “automatic evaluation,” while the key phrases aim to capture the detailed information specific to the paper such as “multidimensional valuation metrics”. Such a wellstructured corpus foster flexible query matching at different granularities.

While directly prompting LLMs could be a viable solution to assign each document a set of topics and key phrases, it is hard to ensure the faithfulness of the LLM-generated content. Besides, the research topics are often not explicitly mentioned in the text and LLMs can generate topics at random granularity, which is less controllable and hard to match during retrieval. Therefore, we propose to first fine-tune a multi-label topic classifier for scientific papers with a domain-specific topic label space, from which we can obtain a set of candidate topics for each scientific paper.

Candidate Topic Prediction We first fine-tune a multi-label text classifier to estimate the likelihood of a paper belonging to a research topic. We use a simple log-bilinear text matching network as our model architecture . We initialize the paper encoder with a pre-trained scientific domain language model (e.g., SPECTER-v2 ). We also get the topic embeddings using the same pre-trained model and detach them from the encoder. This ensures only the embeddings are updated without back-propagating to the backbone for saving cost. Then, the classifier predicts the probability of document di belonging to topic tj ∈T with log-bilinear matching:

where σ is the sigmoid function, W is a learnable interaction matrix, and t j and d i are the encoded topic and document.

We fine-tune the multi-label topic classifier using the binary cross entropy loss. Given the positive topics of paper di ∈D in the label space Ti ⊂T , we train the classifier with:

Core Concepts Identification

With the finetuned scientific topic classifier, we first predict a set of candidate topics likely relevant to each paper in the retrieval corpus. Then, we prompt an LLM to perform two tasks: (1) select a set of topics from the candidate list that are not too broad or irrelevant, and (2) extract a set of key phrases from the paper. By providing a candidate topic list, we turn a generation task (of zero-shot prompting) to a selection and extraction task for LLMs, which reduces the chance of hallucination and also ensures the selected topics following a label space. Figure 4 shows our prompt. By first predicting candidate topic labels with a text classifier, not only can we resolve the issue of LLMs’ poor performance on a large structured label space ( U et al. , 2023 ; Zhang et al. , 2025 ), but also reduce the cost of prompting LLMs by 98%. A more detailed cost analysis is in Section 4.4 . Also note that we only need to train one topic classifier for a domain and use it for all corpora in the same domain (e.g., Computer Science). In summary, for each scientific paper d i ∈D ,

we identify a set of research topics belonging to a label space, denoted as T i ∈T , and a set of key

phrases extracted from it, denoted as P i .

With the constructed semantic index capturing the core concepts discussed in the corpus, we now present how SemRank leverages it to enhance retrieval by explicitly modeling a query’s information need. Given a base retriever, SemRank first identifies a set of candidate concepts relevant to the query and prompts an LLM to analyze the retrieval context and select the most salient core concepts. These core concepts are then used to refine the initial retrieval results, yielding a concept-aware ranking that better aligns with the query intent.

Candidate Concepts Construction for Query Directly prompting an LLM to assign a set of scientific concepts to a query is not optimal, because the generated content may not align with the semantic index structure of the corpus and thus make it difficult to match between the query and the papers. Therefore, we propose to first construct a set of

Inspired by the idea of pseudo relevance feed-
----

### GAP
[STATUS:REDIRECTED|READ:E001]

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[STATUS:EMPTY]
