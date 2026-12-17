# 037.pdf

## Metadata
- Title: Generating Q&A Benchmarks for RAG Evaluation in Enterprise Settings
- Alternate Title: _Empty_
- Abstract: We introduce DataMorgana, a tool for generating synthetic Q&A benchmarks tailored to RAG applications in enterprise settings. DataMorgana enables customization of the generated benchmark according to the expected diverse traffic of the RAG application. It allows for specifying question types and their associated distribution via a lightweight configuration mechanism. We demonstrate via a series of quantitative and qualitative experiments that DataMorgana surpasses existing tools in terms of lexical, syntactic, and semantic diversity of the generated benchmark while maintaining high quality. We run our experiments over domain-specific and general-knowledge public datasets, as well as two private datasets from governmental RAG applications one for citizens and the other for government employees. The private datasets have been shared with us by AI71, an AI company, which has integrated DataMorgana into its offerings. In addition, DataMorgana has been offered to about 150 researchers worldwide as part of the SIGIR2025 LiveRAG Challenge held in Spring 2025.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[037-background-1,037-gap-1,037-objective-1,037-background-2,037-gap-2,037-objective-2|E:E001|P:P037-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP,OBJECTIVE]
Retrieval-Augmented Generation (RAG) (Lewis et al., 2020; Gao et al., 2023) has recently gained a great deal of popularity, especially in specialized domains. However, before adopting a RAG solution, it is critical to evaluate its effectiveness in the target environment, accounting not only for the environment’s specific content (the RAG corpus) but also for its diverse types of users’ needs.

Consider a corporate scenario where a company wishes to release a RAG-based question-answering experience over a private specialized corpus. In order to evaluate it, one requires a solid benchmark. In the absence of question or query logs, a common practice is to use an LLM to generate Q&A pairs from randomly selected documents within the corpus. The major risk in this approach is that the

generated questions often have different properties than those that the experience owners envision. In particular, generated questions may not be realistic (e.g., contain too many technical terms), or diverse enough (e.g., not covering the many types of questions that could be asked by real users).

We propose a new approach to generate synthetic benchmarks with two key properties.

Lightweight and flexible customization : Configuring DataMorgana so that Q&A pairs are generated according to the expected traffic is done via free-text/natural language descriptions organized in categories, making customization accessible to non-AI specialists. This property is crucial because the system’s user, typically a domain expert, should have control over the generation process as the one who truly understands the expected traffic.

Diverse generation : Our default setting offers a rich collection of orthogonal question category sets, which we denote as categorizations; these can be combined to create a combinatorial amount of question types, ensuring a diverse output. This results in an excellent starting point for the user, who can edit these categorizations, as modifying or removing question categories is far easier than creating them from scratch.

This approach is implemented in a tool called DataMorgana , which we describe in detail here. DataMorgana is fully deployed with AI71 , an applied AI company focused on building intelligent agents that bring the benefits of AI to enterprise users in a responsible way. DataMorgana was made available to close to 150 researchers in the context of the SIGIR’2025 LiveRAG Challenge . DataMorgana was used by competitors over March-May 2025 to train and test their RAG engine. It was also used by the Challenge organizers to generate the unseen synthetic test bench-

> 1This paper expands the work introduced by Filice et al. (2025).

marks on which the competitors were evaluated during a two-hour time window on May 20, 2025 . In this work, we focus on DataMorgana question generation capabilities, demonstrating through quantitative experiments that it achieves higher diversity than related tools or approaches without compromising quality. To keep our work focused, we leave for future work the analysis of the generated answers since this requires a completely different set of metrics, baselines, and ablations. Our key contributions are as follows.

1. We present DataMorgana, a synthetic benchmark generation tool with lightweight and flexible customization capabilities;

2. We propose a novel technique based on multiquestion categorizations to support the generation of highly diverse benchmarks.

3. We conduct extensive experiments on both public and real-world proprietary datasets to assess how DataMorgana compares to existing benchmark generation methods in producing high-quality and more diverse questions across lexical, syntactic, and semantic dimensions.
----

### METHODOLOGY
[037-methodology-1,037-methodology-2|E:E002|P:P037-H2-06-01|F:RELATED_WORK|SUPPORTS:METHODOLOGY]
Recent advances in LLMs, with their tremendous zero-shot and few-shot generation capabilities, have led to many research efforts in creating synthetic test benchmarks for question answering (Fei et al., 2022; Dong et al., 2023; Yoon and Bak, 2023; Chen et al., 2024; Shakeri et al., 2020) and conversational dialog systems (Ling et al., 2020; Do et al., 2022). Ideally, an optimal test set would comprise a large set of real user questions from a query log, paired with “golden answers” provided by experts. In the absence of a perfect test set, we seek to generate questions similar to those asked by real users, along with answers inferred from a data source. A comprehensive taxonomy of generation approaches can be found in (Zhang et al., 2021; Long et al., 2024).

Generate then Filter: The common methodology for (question, answer) pair generation is to follow the generate then filter paradigm. Given a corpus of documents, select at first a subset of documents; then, for each document, leverage an LLM

> 3More details about the Challenge can be found at https: //liverag.tii.ae.

to generate some questions that can be answered by the given content. Next, ask the LLM to generate, for each of the questions, an answer or a set of answers based on the corresponding document. Finally, filter the generated (question, answer, document) tuples according to several criteria, such as semantic similarity with golden questions, diversity, and more (Yoon and Bak, 2023).

InPars , Prompagator , and more recently ARES (Saad-Falcon et al., 2024), follow this paradigm. Via few-shot examples, an LLM is induced to generate relevant questions for a given document. Then, each (question, document) pair is scored and filtered according to their inner similarity, or if the associated document appears on top of the result list when the question is submitted as a query to a given IR system. Yuan et al. (2023) proposed a prompt-based approach to selecting high-quality questions while Shakeri et al. (2020) filtered the questions based on the generator’s perplexity score. Rackauckas et al. (2024) used real user queries as few-shot examples for synthetic query generation, to increase similarity with real traffic, and an LLMas-a-judge approach for Q&A filtering.

Diversity: Uncontrolled generated content often tends to be monotonous and biased, hence limiting its applicability in downstream tasks . The diversity of generated data is crucial for generating synthetic samples that mimic the diversified nature of real-world data, thereby preventing over-fitting and bias during model training or evaluation. Yoon and Bak (2023) improve question diversity by training the model to generate a new question that differs from previously generated questions. Eo et al. (2023) enhance diversity by training the generator to cover various types of questions per document, based on interrogative question words ({Who, When, What, Where, Why, How}).

Control: Recent studies have suggested enhancing administrative control over the types of generated questions. Know Your RAG (de Lima et al., 2024) is a system designed to generate questions from a predefined taxonomy of question types. The generator decomposes the document into statements, and then, depending on the question type, a single statement or an aggregation of multiple statements is used as a basis for question generation.

RAGAs is a popular evaluation

tool for RAG systems that supports the generation of a synthetic Q&A benchmark. Similarly to Know Your RAG , RAGAs considers a predefined set of different question types (single-hop vs multi-hop, specific vs abstract), as well as the user persona (senior, junior, etc.). This enriches the type of generated questions and improves diversity. DeepEval generates a synthetic Q&A benchmark, while encouraging diversity by an evolutionary process where new questions are generated according to pre-defined evolution rules.

In contrast, DataMorgana, which we describe next, controls the diversity level with finer granularity via a configuration mechanism. We then discuss how DataMorgana compares to some of the approaches discussed above in terms of diversity.

DataMorgana is designed to generate synthetic benchmarks for training and testing primarily RAG (and possibly other) systems that offer questionanswering capabilities. It operates in two stages: a configuration stage, during which the DataMorgana admin user specifies their needs, and a generation stage, during which DataMorgana leverages the input configuration to generate, with the assistance of an LLM, the desired benchmark.

In the configuration stage, the user defines question categorizations. Each categorization consists of one or more mutually exclusive categories; thus, a generated question can belong to only one category from each categorization.
----

### GAP
[STATUS:REDIRECTED|READ:E001]

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[037-futurework-1,037-futurework-2|E:E003|P:P037-H2-08-01|F:CONCLUSION|SUPPORTS:FUTUREWORK]
We presented DataMorgana, a benchmark generation tool that offers simple, yet rich configuration capabilities, to tailor synthetic benchmarks to the expected traffic of a RAG application. Through both qualitative and quantitative analyses, we showed that DataMorgana generates questions that are at the same level of quality, yet are significantly more diverse than those produced by other question generation tools. These tools typically either leave the choice of question type to the LLM, or use internal mechanisms to control question diversity. While DataMorgana was originally designed for RAG systems evaluation, it is generic enough to be used to evaluate any Q&A system. We intend to introduce soon additional capabilities for generating other types of benchmarks, such as conversations.

Additionally, we plan to extend our study of diversity, for example, to make sure that for long documents containing multiple topics, we generate questions covering all contained topics. DataMorgana has been deployed at AI71 and has been extensively used by close to 150 researchers as part of the SIGIR’2025 LiveRAG Challenge over March-May 2025.
----
