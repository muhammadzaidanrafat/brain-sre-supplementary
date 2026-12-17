# 043.pdf

## Metadata
- Title: Precise Zero-Shot Dense Retrieval without Relevance Labels
- Alternate Title: _Empty_
- Abstract: While dense retrieval has been shown effective and efficient across tasks and languages, it remains difficult to create effective fully zero-shot dense retrieval systems when no relevance label is available. In this paper, we recognize the difficulty of zero-shot learning and encoding relevance. Instead, we propose to pivot through Hypothetical Document Embeddings (HyDE). Given a query, HyDE first zero-shot instructs an instruction-following language model (e.g. InstructGPT) to generate a hypothetical document. The document captures relevance patterns but is unreal and may contain false details. Then, an unsupervised contrastively learned encoder (e.g. Contriever) encodes the document into an embedding vector. This vector identifies a neighborhood in the corpus embedding space, where similar real documents are retrieved based on vector similarity. This second step ground the generated document to the actual corpus, with the encoders dense bottleneck filtering out the incorrect details. Our experiments show that HyDE significantly outperforms the state-of-the-art unsupervised dense retriever Contriever and shows strong performance comparable to fine-tuned retrievers, across various tasks (e.g. web search, QA, fact verification) and languages (e.g. sw, ko, ja).
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[043_background_1,043_objective_1,043_background_2,043_objective_2|E:E001|P:P043-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,OBJECTIVE]
Dense retrieval (Lee et al., 2019; Karpukhin et al., 2020), the method of retrieving documents using semantic embedding similarities, has been shown successful across tasks like web search, question answering, and fact verification. A variety of methods such as negative mining (Xiong et al., 2021; Qu et al., 2021), distillation (Qu et al., 2021; Lin et al., 2021b; Hofstätter et al., 2021) and task-specific

> ∗ Equal contribution.

> 1No models were trained or fine-tuned in making this preprint. Our open source code is available at com/texttron/hyde.

pre-training (Izacard et al., 2021; Gao and Callan, 2021; Lu et al., 2021; Gao and Callan, 2022; Liu and Shao, 2022) have been proposed to improve the effectiveness of supervised dense retrieval models.

On the other hand, zero-shot dense retrieval still remains difficult. Many recent works consider the alternative transfer learning setup, where the dense retrievers are trained on a high-resource dataset and then evaluated on queries from new tasks. The MSMARCO collection , a massive judged dataset with a large number of judged querydocument pairs, is arguably the most commonly used. As argued by Izacard et al. (2021), in practice, however, the existence of such a large dataset cannot always be assumed. Even MS-MARCO restricts commercial use and cannot be adopted in a variety of real-world search scenarios.

In this paper, we aim to build effective fully zero-shot dense retrieval systems that require no relevance supervision, work out-of-box and generalize across tasks. As supervision is not available, we start by examining self-supervised representation learning methods. Modern deep learning enables two distinct learning algorithms. At the token level, generative large language models (LLM) pretrained on large corpus have demonstrated strong natural language understanding (NLU) and generation (NLG) capabilities (Brown et al., 2020; Chen et al., 2021; Rae et al., 2021; Hoffmann et al., 2022; Thoppilan et al., 2022; Chowdhery et al., 2022). At the document level, text (chunk) encoders pre-trained with contrastive objectives learn to encode document-document similarity into inner-product (Izacard et al., 2021; Gao and Callan, 2022). On top of these, one extra insight into LLM is borrowed: the LLMs further trained to follow instructions can zero-shot generalize to diverse unseen instructions (Ouyang et al., 2022; Sanh et al., 2022; Min et al., 2022; Wei et al., 2022). Ouyang et al. (2022) show that with a small amount of data, GPT-3 models can be aligned

to human intent to follow instructions.

With these ingredients, we propose to pivot through Hypothetical Document Embeddings (HyDE), and decompose dense retrieval into two tasks, a generative task performed by an instruction-following language model and a document-document similarity task performed by a contrastive encoder (Figure 1). First, we feed the query to the generative model and instruct it to "write a document that answers the question", i.e. a hypothetical document. We expect the generative process to capture "relevance" by giving an example; the generated document is not real, can contain factual errors but is like a relevant document. In the second step, we use an unsupervised contrastive encoder to encode this document into an embedding vector. Here, we expect the encoder’s dense bottleneck to serve a lossy compressor, where the extra (hallucinated) details are filtered out from the embedding. We use this vector to search against the corpus embeddings. The most similar real documents are retrieved and returned. The retrieval leverages document-document similarity encoded in the inner-product during contrastive training. Note that, interestingly, with HyDE factorization, the query-document similarity score is no longer explicitly modeled nor computed. Instead, the retrieval task is cast into two NLU and NLG tasks.

HyDE appears unsupervised. No model is trained in HyDE: both the generative model and the contrastive encoder remain intact. Supervision signals were only involved in instruction learning of our backbone LLM.

sets, covering tasks like Web Search, Question Answering, Fact Verification and languages like Swahili, Korean, Japanese.
----

### METHODOLOGY
[043_methodology_1,043_gap_1,043_futurework_1,043_methodology_2|E:E003|P:P043-H3-07-01|F:METHODOLOGY|SUPPORTS:METHODOLOGY,GAP,FUTUREWORK]
Dense retrieval models similarity between query and document with inner product similarity. Given a query q and document d , it uses two encoder function enc q and enc d to map them into d dimension vectors vq , vd , whose inner product is used as similarity measurement.

For zero-shot retrieval, we consider L query sets Q 1 , Q 2 , ..., QL and their corresponding search corpus, document sets D 1 , D 2 , ..., DL . Denote the j -th query from i -th set query set Qi as q ij . We need to fully define mapping functions enc q and enc d without access to any query set Qi , document set Di , or any relevance judgment rij .

The difficulty of zero-shot dense retrieval lies precisely in Equation 1: it requires learning of two embedding functions (for query and document respectively) into the same embedding space where inner product captures relevance . Without relevance judgments/scores to fit, learning becomes intractable.

> HyDE circumvents the aforementioned learning problem by performing search in documentonly embedding space that captures documentdocument similarity. This can be easily learned using unsupervised contrastive learning (Izacard et al., 2021; Gao et al., 2021; Gao and Callan, 2022). We set document encoder enc d directly as a contrastive encoder enccon.

This function is also denoted as f for simplicity. This unsupervised contrastive encoder will be shared by all incoming document corpus.

To build the query vector, we consider in addition an instruction following LM, InstructLM. It takes a query q and a textual instruction INST and follows them to perform the task specified by INST. For simplicity, denote,

In this section, we first formally define the problem of (zero-shot) dense retrieval. Then we will introduce how HyDE is designed to solve it.

Now we can use g to map queries to "hypothetical" documents by sampling from g , setting INST

to be “write a paragraph that answers the question” . The generated document is not real, can and is likely to be ungrounded factually ( Brown et al. , 2020 ; Thoppilan et al. , 2022 ). We only require it to capture relevance pattern. This is done by generating documents, i.e. providing examples. Critically, here we ofﬂoad relevance modeling from representation learning model to an NLG model that generalizes signiﬁcantly more easily, naturally, and effectively ( Brown et al. , 2020 ; Ouyang et al. , 2022 ). Generating examples also replaces explicit modeling of relevance scores. We can now encode the generated document using the document encoder f . Write,

E [ v q ij ] = E [ f ( g ( q ij , INST i ))]

(5)

Formally, g deﬁnes a probability distribution based on the chain rule. In this paper, we simply consider the expectation value, assuming the distribution of v q ij is uni-modal, i.e. the query is not ambiguous. The study of ambiguous queries and diversity is left to future work. We estimate Equation 5 by sampling N documents from g , [ ˆ d 1 , ˆ d 2 , ..., ˆ

d N ] .

X

f ( d k )

(6)

N

ˆ

d k ∼ g ( q ij , INST i ) N

X

f ( ˆ d k )

(7)

N

k =1

We also consider the query as a possible hypothesis,

N

X

f ( ˆ d k ) + f ( q ij )]

ˆ v q ij =

N + 1 [

(8) k =1

Inner product is computed between ˆ v q ij and the set of all document vectors { f ( d ) | d ∈ D i } . The most similar documents are retrieved. Here the encoder function f serves as a lossy compressor that outputs dense vectors, where the extra details are ﬁltered and left out from the vector. It further grounds the hypothetical vector to the actual corpus and the real documents. The full HyDE system is illustrated in Figure 1 .

4 Experiments

Implementation

We implement HyDE using InstructGPT , a GPT-3 model from the instruct series ( text-davinci-003 ; Ouyang et al. ( 2022 )) and Contriever models ( Izacard et al. , 2021 ). We

sample from InstructGPT using the OpenAI playground default temperature of 0.7 for open-ended generations. We use the English-only Contriever model for English retrieval tasks and multilingual mContriever for non-English tasks. We conducted retrieval experiments with the Pyserini toolkit ( Lin et al. , 2021a ).

Datasets
----

### GAP
[043_gap_2|E:E002|P:P043-H2-06-01|F:RELATED_WORK|SUPPORTS:GAP]
Dense Retrieval (Lee et al., 2019; Karpukhin et al., 2020) has been extensively studied after the emergence of pre-trained Transformer language models . Researchers studied the metric learning problems, such as training loss and negative sampling (Xiong et al., 2021; Qu et al., 2021), and also introduced distillation (Qu et al., 2021; Lin et al., 2021b; Hofstätter et al., 2021). Later works studied the second stage pre-training of language model specifically for retrieval (Izacard et al., 2021; Gao and Callan, 2021; Lu et al., 2021; Gao and Callan, 2022; Liu and Shao, 2022).

The popularity of dense retrieval can be partially attributed to the rich and successful research in very efficient minimum inner product search (MIPS) at very large (billion) scales .

Instructions-Following Language Models Soon after the emergence of LLMs, several groups of researchers discover that LLMs trained on data consisting of instructions and their execution can zero-shot generalize to perform new tasks with new instructions (Ouyang et al., 2022; Sanh et al., 2022; Min et al., 2022; Wei et al., 2022). This can be done by standard supervised sequence-to-sequence learning or more effectively with reinforcement learning .

Concurrent to us, Asai et al. (2022) studied “Task-aware Retrieval with Instructions”. They fine-tuned dense encoders that can also encode task-specific instruction prepended to query. In comparison, we use an unsupervised encoder and handle different tasks and their instruction with an

instruction following generative LLM, as described above.

Zero-Shot Dense Retrieval The tasks of zeroshot (dense) retrieval are arguably empirically defined by Thakur et al. (2021) for the neural retrieval community. Their BEIR benchmark consists of diverse retrieval tasks. The paper and many follow-up research generally consider the Transfer Learning setup where the dense retriever is first learned using a diverse and richly supervised corpus and query collection, namely MS-MARCO (Thakur et al., 2021; Wang et al., 2022; Yu et al., 2022).

However, as stated by Izacard et al. (2021), such a large collection can rarely be assumed. In this paper, therefore, we study the problem of building effective dense retrieval systems without relevance labels. Similar to Izacard et al. (2021), we also do not assume access to the test time corpora for training. This is a more realistic setup and prevents over-engineering on the test corpora.

By the definition in Sachan et al. (2022), our setup can be roughly considered as “unsupervised” . Strictly, as with Sachan et al. (2022), the only supervision resides in the LLM, in the processing of learning to follow instructions.

Generative Retrieval Generative search is a new class of retrieval methods that use neural generative models as search indices (Metzler et al., 2021; Tay et al., 2022; Bevilacqua et al., 2022; Lee et al., 2022). These models use (constrained) decoding to generate document identifiers, such as id and sub-string, which map directly to real documents. They have to go through special training procedures over relevance data; effective search may also need to use novel forms of search indices (Bevilacqua et al., 2022; Lee et al., 2022). In comparison, our method uses the standard MIPS index and requires no training or training data. Our generative model produces an intermediate hypothetical document to be fed into a dense encoder, instead of a real document.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[043_futurework_2|E:E004|P:P043-H2-08-01|F:CONCLUSION|SUPPORTS:FUTUREWORK]
At the end of the paper, we encourage the readers to take a moment and reﬂect on the HyDE model. Compare it to some of the other recently seen retrievers or re-ranker. These other models probably differ in their architecture, training method, and/or task, but probably all of them involve modeling relevance scores between a pair of query and docu-

ment. Dense retrievers consider vector similarities while self-attentive re-rankers regression scores. In comparison, the concept of relevance in HyDE is captured by an NLG model and the language generation process. We demonstrate in many cases, HyDE can be as effective as dense retrievers that learn to model numerical relevance scores. So, is numerical relevance just a statistical artifact of language understanding? Will a weak retriever theoretically sufﬁce as the NLU & NLG models rapidly become stronger? Rushing to conclusions is not smart; more works need to be done to get answers. With this paper, we just want to raise these questions. Concretely in this paper, we introduce a new paradigm of interactions between LLM and dense encoder/retriever. We demonstrate (part of) relevance modeling and instruction understanding can be delegated to the more powerful and ﬂexible LLM. As a consequence, the need for relevance labels is removed. We are excited to see how this can be generalized further to more sophisticated tasks like multi-hop retrieval/QA and conversational search. We argue HyDE is also of practical use though not necessarily over the entire lifespan of a search system. At the very beginning of the life of the search system, serving queries using HyDE offers performance comparable to a ﬁne-tuned model, which no other relevance-free model can offer. As the search log grows, a supervised dense retriever can be gradually rolled out. As the dense retriever grows stronger, more queries will be routed to it, with only less common and emerging ones going to HyDE backend.
----
