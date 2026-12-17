# 050.pdf

## Metadata
- Title: ARAGOG: Advanced RAG Output Grading
- Alternate Title: _Empty_
- Abstract: Retrieval-Augmented Generation (RAG) is essential for integrating external knowledge into Large Language Model (LLM) outputs. While the literature on RAG is growing, it primarily focuses on systematic reviews and comparisons of new state-of-the-art (SoTA) techniques against their predecessors, with a gap in extensive experimental comparisons. This study begins to address this gap by assessing various RAG methods impacts on retrieval precision and answer similarity. We found that Hypothetical Document Embedding (HyDE) and LLM reranking significantly en hance retrieval precision. However, Maximal Marginal Relevance (MMR) and Cohere rerank did not exhibit notable advantages over a baseline Naive RAG system, and Multi-query approaches underperformed. Sentence Window Retrieval emerged as the most effective for retrieval precision, despite its variable performance on answer similarity. The study confirms the potential of the Document Summary Index as a competent retrieval approach. All resources related to this re search are publicly accessible for further investigation through our GitHub repository ARAGOG. We welcome the community to further this exploratory study in RAG systems.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[050-background-1,050-gap-1,050-objective-1,050-background-2,050-objective-2|E:E001|P:P050-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP,OBJECTIVE]
Large Language Models (LLMs) have significantly advanced the field of natural language processing, enabling a wide range of applications from text generation to question answering. However, integrating dynamic, external information remains a challenge for these models. Retrieval Augmented Generation (RAG) techniques address this limitation by incorporating external knowledge sources into the generation process, thus enhancing the models’ ability to produce contextually relevant and informed outputs. This integration of retrieval mechanisms with generative models is a key development in improving the performance and versatility of LLMs, facilitating more accurate and context-aware responses. See Figure 1 for an overview of the standard RAG workflow. Despite the growing interest in RAG techniques within the domain of LLMs, the existing body of literature primarily consists of systematic reviews and direct comparisons between successive state-of-the-art (SoTA) models (Gao et al., 2022; Jiang et al., 2023). This pattern reveals a notable gap: a comprehensive experimental comparison across a broad spectrum of advanced RAG techniques is missing. Such a comparison is crucial for understanding the relative strengths and weaknesses of these techniques in enhancing LLMs’ performance across various tasks. This study seeks to contribute to bridging this gap by providing an extensive evaluation of multiple RAG techniques and their combinations, thereby offering insights into their efficacy and applicability in real-world scenarios.

The focus of this investigation is a spectrum of advanced RAG techniques aimed at optimizing the retrieval process. These techniques can be categorized into several areas:

To evaluate the RAG techniques, this study leverages two metrics: Retrieval Precision and Answer Similarity (Tonic AI, 2023). Retrieval Precision measures the relevance of the retrieved context to the question asked, while Answer Similarity assesses how closely the system’s answers align with reference responses, on a scale from 0 to 5.

The Sentence-window Retrieval technique is grounded in the principle of optimizing both retrieval and generation processes by tailoring the text chunk size to the specific needs of each stage . For retrieval, this technique emphasizes single sentences to take advantage of small data chunks for potentially better retrieving capabilities. On the generation side, it adds more sentences around the initial one to offer the LLM extended context, aiming for richer, more detailed outputs. This decoupling is supposed to increase the performance of both retrieval and generation, ultimately leading to better performance of the whole RAG system.

The Document Summary Index method enhances RAG systems by indexing document summaries for efficient retrieval, while providing LLMs with full text documents for response generation . This decoupling strategy optimizes retrieval speed and accuracy through summary-based indexing and supports comprehensive response synthesis by utilizing the original text.

The Hypothetical Document Embedding technique enhances the document retrieval by leveraging LLMs to generate a hypothetical answer to a query. HyDE capitalizes on the ability of LLMs to produce context-rich answers, which, once embedded, serve as a powerful tool to refine and focus document retrieval efforts. See Figure 2 for overview of HyDE RAG system workflow.

The Multi-query technique enhances document retrieval by expanding a single user query into multiple similar queries with the assistance of an LLM. This process involves generating N alternative questions that echo the intent of the original query but from different angles, thereby capturing a broader spectrum of potential answers. Each query, including the original, is then vectorized and subjected to its own retrieval process, which increases the chances of fetching a higher volume of relevant information from the document repository. To manage the resultant expanded dataset, a re-ranker is often employed, utilizing machine learning models to sift through the retrieved chunks and prioritize those most relevant in regards to the initial query. See Figure 3 for an overview of how Multi-query RAG system workflow.

The Maximal Marginal Relevance (MMR) technique (Carbonell and Goldstein, 1998) aims to refine the retrieval process by striking a balance between relevance and diversity in the documents retrieved. By employing MMR, the retrieval system evaluates potential documents not only for their closeness

to the query’s intent but also for their uniqueness compared to documents already selected. This approach mitigates the issue of redundancy, ensuring that the set of retrieved documents covers a broader range of information.
----

### METHODOLOGY
[050-methodology-1,050-methodology-2|E:E002|P:P050-H3-07-01|F:METHODOLOGY|SUPPORTS:METHODOLOGY]
This study utilizes a tailored dataset derived from the AI ArXiv collection, accessible via Hugging Face (James Calam, 2023). The dataset consists of 423 selected research papers centered around the themes of AI and LLMs, sourced from arXiv. This selection offers a comprehensive foundation for constructing a database to test the RAG techniques and creating a set of evaluation data to assess their effectiveness.

For the study, a subset of 13 key research papers was selected for their potential to generate specific, technical questions suitable for evaluating Retrieval-Augmented Generation (RAG) systems. Among the selected papers were significant contributions such as RoBERTa: A Robustly Optimized BERT Pretraining Approach and BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding . To better simulate a real-world vector database environment, where noise and irrelevant documents are present, the database was expanded to include the full dataset of 423 papers available.

The additional 410 papers act as noise, enhancing the complexity and diversity of the retrieval challenges faced by the RAG system.

Multiple chunking strategies were utilized to create vector databases for different retrieval methods. For the classic vector database, a TokenTextSplitter was employed with a chunk size of 512 tokens and an overlap of 50 tokens. This approach split the documents into smaller chunks while maintaining context by allowing for overlapping text between chunks. For the sentence window method, a SentenceWindowNodeParser was used with a window size of 3 sentences, effectively creating overlapping chunks consisting of three consecutive sentences. Lastly, for the document summary index, a TokenTextSplitter was employed with a larger chunk size of 3072 tokens and an overlap of 100 tokens, generating larger chunks to be summarized by the language model.

The evaluation dataset comprises 107 question-answer (QA) pairs generated with the assistance of GPT-4. The generation process was guided by specific criteria to ensure that the questions were challenging, technically precise, and reflective of potential user inquiries sent to a RAG system. Each QA pair was then reviewed by humans to validate its relevance and accuracy, ensuring that the evaluation data accurately measures the RAG techniques’ performance in real-world applications. The QA dataset is available in this paper’s associated Github repository ARAGOG. See Figure 5 for an overview of the data preparation process.

To address the inherent variability of LLM outputs, the methodology included conducting 10 runs for each RAG technique. This strategy was chosen to balance the need for statistical reliability against the limitations of computational resources and time. While more runs could increase statistical reliability, they would also complicate the need to distinguish between statistical and practical significance.

To evaluate the performance of various RAG techniques within this study, two primary metrics were employed from the Tonic Validate package/platform: Retrieval Precision and Answer Similarity (Tonic AI, 2023).

These metrics were selected to evaluate both the retrieval process and the generative capabilities of the LLMs used, with a primary focus on the precision of information retrieval.

This metric serves as the cornerstone of the evaluation, directly measuring the efficacy of the retrieval techniques implemented in the RAG system. Retrieval Precision quantifies the percentage of context retrieved by the system that is relevant to answering a given question, with scores ranging from 0 to 1. A higher score indicates a greater proportion of the retrieved content is pertinent to the query. The evaluation is conducted by asking an LLM evaluator to determine the relevance of each piece of retrieved context, ensuring that the assessment focuses on the accuracy of information retrieval, rather than the subsequent generation quality. See Figure 6 for visual explanation of retrieval precision grading workflow.

As a complementary metric, Answer Similarity assesses how well the answers generated by the RAG system align with reference answers, scored on a scale from 0 to 5. While this end-to-end test provides valuable insights into the system’s overall performance, it was considered secondary to the primary objective of evaluating retrieval techniques. This is because Answer Similarity could be influenced by the generative capabilities of the LLM, potentially confounding the assessment of retrieval effectiveness alone.
----

### GAP
[050-futurework-1,050-gap-2,050-futurework-2|E:E003|P:P050-H3-08-02|F:RESULTS|SUPPORTS:GAP,FUTUREWORK]
Comparison HyDE + LLM Rerank Sentence Window + Cohere Rerank

Mean Diff. P-adj Reject Null 0.1021

0.0000

True

worst Sentence Window retrieval technique.

Next is a comparison of individual Sentence Window retrieval variants.

Base Technique Compared Technique Sentence Window Sentence Window + Cohere Rerank Sentence Window Sentence Window + HyDE Sentence Window Sentence Window + HyDE + Cohere Rerank Sentence Window Sentence Window + LLM Rerank

Mean Diff. P-adj Reject Null 0.0090

The Tukey’s HSD test delineates Sentence Window retrieval with LLM Rerank as the only variant to offer a statistically significant improvement over the base Sentence Window technique.

The Document Summary Index technique was analyzed, focusing on two variations: one augmented with Cohere Rerank and another with HyDE plus Cohere Rerank. The choice to limit the study to these two is due to computational constraints and the need for comparability across experiments. The table below shows that there is no significant difference between the two techniques.

Comparison Doc Sum + Cohere Re Doc Summ + HyDE + Cohere Re

Mean Diff. P-adj Reject Null 0.0109

To finish off the analysis, a basic version of every vector database set up were compared with another, i.e. Sentence Window, Naive RAG and Document Summary with Cohere rerank. Utilizing plain Document Summary without enhancements was not feasible for this analysis, as it aggregates multiple chunks into one summary, leading to results not directly comparable to other techniques that

operate on different chunk quantities.

Comparison Doc Summ Index + Cohere Rerank Classic VDB + Naive RAG Doc Summ Index + Cohere Rerank Sentence Window Retrieval Classic VDB + Naive RAG

Mean Diff. P-adj Reject Null 0.0545

The Tukey’s HSD test results establish the Sentence Window retrieval as the leading technique, surpassing the Document Summary Index in precision. Document Summary Index with Cohere Rerank trails behind as a viable second, whereas the Classic VDB, in its standard form, demonstrates the

• Model selection: We used GPT-3.5-turbo for evaluating responses due to the constraints of Tonic Validate, which requires the use of OpenAI models. The choice of GPT-3.5-turbo, while cost-effective, may not offer the same depth of analysis as more advanced models like GPT-4.

• Data and question scope: The study was conducted using a singular dataset and a set of 107 questions, which may affect the generalizability of the findings across different LLM applications. Expanding the variety of datasets and questions could potentially yield more comprehensive

insights.

• Chunking variability: While the use of multiple chunking strategies allowed for a comprehensive evaluation of different retrieval methods, it also highlighted the inherent challenges in directly comparing their performance against the same metrics. Each retrieval method required a distinct chunking approach tailored to its specific needs. For instance, the sentence window retrieval method necessitated overlapping chunks of consecutive sentences, while the document summary index used larger chunks to leverage the language model’s summarization capabilities effectively. Consequently, the retrieval methods were evaluated on chunk types with varying degrees of context and information density, making it difficult to draw definitive conclusions about their relative strengths and weaknesses. This limitation stems from the fundamental differences in how these retrieval methods operate and the distinct chunking requirements they impose.

• Evaluation metrics: The lack of a clear consensus on the optimal metrics for evaluating RAG systems means our chosen metrics—Retrieval Precision and Answer Similarity—are based on conceptual alignment rather than empirical evidence of their efficacy. This highlights an area

for future research to solidify the evaluation framework for RAG systems.

• Technique Selection: The subset of RAG techniques evaluated, while selected based on current relevance and potential, is not exhaustive. Excluded techniques such as Step back prompting , Auto-merging retrieval , and Hybrid search reflect the study’s scope limitation and the subjective nature of selection. Future research should consider these and other emerging methods to broaden the understanding of RAG system

enhancements.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[STATUS:REDIRECTED|READ:E003]
