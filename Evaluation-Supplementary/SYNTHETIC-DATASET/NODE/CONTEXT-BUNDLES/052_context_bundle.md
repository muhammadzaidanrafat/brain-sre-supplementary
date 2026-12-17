# 052.pdf

## Metadata
- Title: Dense X Retrieval: What Retrieval Granularity Should We Use
- Alternate Title: _Empty_
- Abstract: Dense retrieval has become a prominent method to obtain relevant context or world knowledge in open-domain NLP tasks. When we use a learned dense retriever on a retrieval corpus at inference time, an often-overlooked design choice is the retrieval unit in which the corpus is indexed, e.g. document, passage, or sentence. We discover that the retrieval unit choice significantly impacts the performance of both retrieval and downstream tasks. Distinct from the typical approach of using passages or sentences, we introduce a novel retrieval unit, proposition , for dense retrieval. Propositions are defined as atomic expressions within text, each encapsulating a distinct factoid and presented in a concise, self-contained natural language format. We conduct an empirical comparison of different retrieval granularity. Our experiments reveal that indexing a corpus by fine-grained units such as propositions significantly outperforms passage-level units in retrieval tasks. Moreover, constructing prompts with fine-grained retrieved units for retrievalaugmented language models improves the performance of downstream QA tasks given a specific computation budget.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[052-background-1|E:E002|P:P052-H3-06-04|F:BACKGROUND|SUPPORTS:BACKGROUND]
Intuitively, compared to sentences or passages as retrieval units, the advantage of propositions is that the retrieved propositions have a higher density of relevant information to the query. With finergrained retrieval units, the correct answer to the query would more likely appear in the top- l retrieved words by a dense retriever. We illustrate this phenomenon by an analysis shown in Figure 4 . Here, we investigate the position at which the ground truth answer appears in the top- l retrieved words. Specifically, we calculate the recall of the gold answer within the initial l retrieved words with GTR working with Wikipedia indexed in three different granularities. We show the results in Figure 4 and 7 with l ranging from 0 to 500 across all five datasets. For a fixed word retrieval budget, proposition retrieval shows a higher success rate than sentence and passage retrieval methods. The largest improvement of proposition retrieval over passage retrieval occurs within the range of 100-200 words, which corresponds to roughly 10 propositions, 5 sentences, or 2 passages. As word count increases, the recall rate of the three granularities converges, encompassing all relevant information.
----

### METHODOLOGY
[052-methodology-1,052-methodology-2|E:E001|P:P052-H3-06-02|F:BACKGROUND|SUPPORTS:METHODOLOGY]
• DPR ( Karpukhin et al. , 2020 ) is a dual-encoder BERT-base model fine-tuned on passage retrieval tasks directly using the question-passage pair labels from NQ, TQA, WebQ and SQuAD.

• GTR ( Ni et al. , 2022 ) is a T5-base encoder ( Raffel et al. , 2020 ) pretrained on online forum QA data, and fine-tuned with question-passage pair labels on MS MARCO ( Nguyen et al. , 2016 ) and NQ datasets.

We evaluate the retrieval performance at the passage level when the corpus is indexed at the passage, sentence, or proposition level respectively. For sentence and proposition level retrieval, we follow the setting introduced in Lee et al. ( 2021b ), where the score of the passage is based on the maximum similarity score between the query and all sentences or propositions in a passage. In practice, we first retrieve a slightly larger number of text units, then map each unit to the source passage, and eventually return the top- k unique passages. We use Passage Recall@ k as our evaluation metric, which is defined as the percentage of questions for which the correct answer is found within the top- k retrieved passages. To further understand how different retrieved passages affect the downstream QA. We use Fusionin-Decoder (FiD, Izacard and Grave , 2021 ) model to extract answers from retrieved passages. We use a T5-large sized FiD model trained on NQ dataset in our experiments. The exact match (EM) score computes the percentage of questions for which the predicted answer exactly matches the ground truth.

Retrieval-Augmented Language Models

Another aspect of the choice of granularity lies in what units should be used in the prompt for retrieval-augmented language models. For large language models, retrieval-augmented generation is achieved by prepending retrieved units to user instruction and taking them as the input for language models. We aim to understand the implications of using retrieved units of different granularity within the same computational budget at inference time.

TQA

Retriever Granularity

R@5 R@20 R@5 R@20

Unsupervised Dense Retrievers

SimCSE Passage

28.8 44.3 44.9 59.4 Sentence

35.5 53.1 50.5 64.3 Proposition 41.1 58.9 52.4 66.5

Contriever Passage

42.5 63.8 58.1 73.7 Sentence

46.4 66.8 60.6 75.7 Proposition 50.1 70.0 65.1 77.9

Supervised Dense Retrievers

66.0 78.0

DPR

Passage

71.6 80.2 66.0 78.0 71.8 80.5

Sentence Proposition

65.4 77.7 70.7 79.6

GTR

Passage

66.3 78.4 70.1 79.4 80.9

Sentence

66.4 79.4 71.6 Proposition 66.5 79.6 72.2 80.9

WebQ

SQuAD

EQ

Avg. R@5 R@20 R@5 R@20 R@5 R@20 R@5 R@20

39.8 56.0 29.5 45.5 28.4 40.3 34.3 49.1 45.3 64.1 37.1 52.3 36.3 50.1 40.9 56.8 50.0 66.8 38.7 53.9 49.5 62.2 46.3 61.7

37.1 60.6 40.8 59.8 36.3 56.3 43.0 62.8 41.7 63.1 45.1 63.5 42.7 61.3 47.3 66.1 45.9 66.8 50.7 67.7 51.7 70.1 52.7 70.5

62.9 74.9 38.3 53.9 47.5 60.4 57.3 69.5 64.1

74.4 40.3 55.9 53.7 66.0 59.2 71.0 75.1 41.4 57.2 59.4 71.3 59.9 72.2

62.8

63.3

76.5 54.4 68.1 71.7 80.5 65.2 76.6 62.2 76.8 60.9 73.4 72.5 81.3 66.7 78.4 77.4 63.3 75.0 74.9 83.0 68.0 79.2

63.2

prompts under the same computation budget, we set a token length limit for retrieved units. For this reason, we follow an evaluation setup where the maximum number of retrieved tokens is capped at l = 100 or 500 , i.e. only the top l tokens from passage, sentence, or proposition level retrieval are fed into the language model as input. We evaluate the percentage of questions for which the predicted answer exactly matches (EM) the ground truth. We denote our metric as EM @ l tokens. We use LLaMA-2-7B ( Touvron et al. , 2023 ) in our evaluation. To ensure the model’s output aligns with the format of each dataset, we employ in-context learning, incorporating four-shot demonstrations as illustrated in Figure 9 .

5 How Does Granularity Influence Passage Retrieval?

In this section, we report and discuss how indexing the corpus at various granularity influences the passage retrieval performance. Surprisingly, despite all of the dense retrieval models being trained on only passage-level documents, all the models demonstrate on-par or superior performance when the corpus is indexed at the proposition level. Our results suggest that indexing the corpus at the finergrained units improves the cross-task generalization on passage retrieval.

We report our evaluation results in Table 3 . We
----

### GAP
[052-gap-1,052-objective-1,052-futurework-1,052-gap-2,052-futurework-2|E:E003|P:P052-H2-08-01|F:CONCLUSION|SUPPORTS:GAP,OBJECTIVE,FUTUREWORK]
This paper studies how the choice of granularity for indexing a corpus, as well as the granularity used in the prompts, influences retrieval and downstream QA performance. Our results show that retrieval by propositions outperforms passage-level and sentence-level retrieval on passage retrieval and downstream QA across five open-domain QA datasets. Our analysis shows that indexing a corpus with finer-grained units enhances the cross-task generalization of dense retrievers and increases the density of question-related information in the prompts. We hope that F ACTOID W IKI and our findings will facilitate future research on information retrieval and retrieval-augmented generation.

Limitations

The scope of our current study on the granularity of retrieval corpus has the following limitations. (1) Retrieval Corpus – Our study only focuses on Wikipedia as the retrieval corpus, due to the fact that most open-domain QA datasets adopt Wikipedia as the retrieval corpus. (2) Types of dense retrievers evaluated – In the current version of the paper, we evaluate 6 types of popular dense retrievers, most of which follow the bi- or dualencoder architecture. In future versions, we will include and discuss results on a broader range of dense retrievers. (3) Language – Our current study is limited to English Wikipedia only. We leave the exploration on other languages to future work.

Ethical Considerations

This article follows the ACL Code of Ethics. Our work is a foundational research on information retrieval. To the best of our knowledge, we do

effects, environmental impact, fairness considerations, or privacy considerations.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E003]

### FUTUREWORK
[STATUS:REDIRECTED|READ:E003]
