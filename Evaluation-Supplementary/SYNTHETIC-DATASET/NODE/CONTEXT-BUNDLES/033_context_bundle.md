# 033.pdf

## Metadata
- Title: Cue RAG: Dynamic multi-output cue memory under H framework for retrieval-augmented generation
- Alternate Title: Cue RAG: Dynamic multi-output cue memory under H framework for retrieval-augmented generation Neurocomputing 639 (2025) 130235 Contents lists available at ScienceDirect
- Abstract: Communicated by D. Liu How to find high-quality knowledge related to the input is crucial for retrieval-enhanced generation of RAG. The most relevant knowledge matched directly from the vector library is often the shallow knowledge that the Keywords RAG model has already mastered. This paper introduces the concept of cue memory to help the model pay more Cue memory attention to the underlying knowledge that matches the input. And through rigorous theoretical derivation, it is LLM proved that cue memory is conducive to improving the answer accuracy of the model. At the same time, this H framework paper proposes a new retrieval-enhanced generation framework-H framework. This framework incorporates the concept of cue memory, uses a global dependency encoder to obtain relevant contextual knowledge and feeds it into the information filter. The filter only retains the underlying knowledge that has not yet been learned to obtain cue memory. The cue memory is then output as a high-quality memory through a sequential decoder. Finally, an infinite memory pool is built, and all enhanced memories will be fed back to the pool. The quality of the memory pool continues to improve with continuous feedback. This paper has achieved good results on the public dialogue dataset DailyDialog, the translation dataset JRC-Acquis and private data. In particular, in the dialogue task, our H model achieved the best B-1/2 result, and the large model with cue memory also achieved SOTA results in the noise test. The relevant project code of this paper is publicly at
- Keywords: RAG, Cue memory, LLM, H framework

## Retrieval Context

### BACKGROUND
[033_background_1,033_gap_1,033_background_2|E:E001|P:P033-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP]
With the rapid development of large language models (LLMs), such as GPT, Gemini, and LLaMA [1–3], these models have demonstrated remarkable performance across a variety of tasks, including summarization, language modeling, and machine translation. In certain knowledge-intensive domains, they have even exhibited superhuman capabilities . However, the practical application of LLM is still hindered by issues such as constrained knowledge , hallucination , and inaccessible information .

Retrieval-Augmented Generation (RAG) techniques are widely regarded as effective solutions to these challenges . In this approach, for a given input, RAG retrieves the top-K relevant chunks from external documents, which are then used by the LLM to generate more reliable answers. This non-parametric knowledge base (KB) alleviates the need for frequent model updates while simultaneously enhancing the model’s ability to retrieve and process information, resulting in more accurate and contextually appropriate responses.

Nevertheless, RAG faces several limitations due to the constraints of its fixed memory pool . Additionally, it suffers from a fixed ranking

cutoff when using probabilistic ranking methods [11–15]. Specifically, when dealing with knowledge-intensive and long texts, this fixed memory pool limits the effectiveness of retrieval-enhanced LLM , as it often results in repetitive and redundant information, thereby reducing retrieval efficiency . Moreover, the data stored in the fixed memory pool is primarily low-level knowledge, which has not been effectively enhanced. Consequently, this data is inadequate for enabling LLM to reason about general summary knowledge , and may even degrade the model’s accuracy. In fact, the output memory of most LLMs could significantly improve their performance, which has become a hot research topic in recent years.

In response to these challenges, Asai et al. proposed the concept of self-reflection, where the model evaluates its own outputs and critiques them to assess the relevance of retrieval and the quality of the generated content during the generation process. Reflective labeling is applied when the model retrieves textual knowledge, and Yan et al. introduced a lightweight retrieval evaluator to assess the quality of retrieved documents and quantify the information retrieved. This

E-mail addresses: 202421230104@std.uestc.edu.cn (Y. Fu), liudan@uestc.edu.cn (D. Liu), 202421230105@std.uestc.edu.cn (B. Zhang), 202422230136@std.uestc.edu.cn (Z. Jiang), haibo.mei@uestc.edu.cn (H. Mei), 202421230106@std.uestc.edu.cn (J. Guan).

0925-2312/© 2025 Elsevier B.V. All rights are reserved, including those for text and data mining, AI training, and similar technologies.

Y. Fu et al.

evaluation process triggers corresponding retrieval actions, while largescale web searches extend static knowledge bases to enhance retrieval results. Through iterative training, the model’s best outputs are fed back into the memory pool, expanding and improving its quality. The feedback mechanism introduces high-quality enhanced memory, which ultimately improves both the memory pool and the generated content . Furthermore, Wang et al. proposed the DiffusionInspired Truncated Sampler (DITS) to address the modality gap in text–video retrieval. Wang et al. introduced a new text modeling approach, T-MASS (Text Is Modeled As Stochastic), to improve text embedding for text–video retrieval tasks. Additionally, Song et al. presented the DS-LLM framework, which utilizes dynamical system (DS) machines to enhance the efficiency of LLM during training and reasoning. Finally, Wang et al. introduced a new multimodal prompt tuning method, M2PT (Multimodal Prompt Tuning), to improve the generalization ability of large-scale multimodal language models (MLLMs) in zero-shot tasks.

While current approaches primarily focus on optimizing output by further processing it, most methods stop short of enhancing the memory pool itself after refining the output content. Expanding memory through web searches addresses the issue of limited memory, but often leads to the inclusion of redundant or irrelevant information. Blind reliance on web searches can degrade the quality of the memory pool. In contrast, processing existing knowledge within the memory pool can reveal implicit answers. Current feedback models select the best output memory through a memory selector, but this process is computationally expensive and has a limited impact on the expansion of the memory pool. Additionally, fixed cut-off points in ranking lists lead to static candidate output sizes, disregarding dynamic training effects. This static approach may either result in high cut-off points or cause high-quality memories to be overlooked. To address these issues, this paper introduces the following contributions:

(1) Cue Memory Concept: Cue memory is defined by two criteria: relevance to the input (including both direct and indirect semantic relevance) and the absence of redundant or overlapping information. Dynamic context correlation ensures multi-feedback while avoiding overlap, preventing ineffective memory pool expansion caused by duplicate information. The final feedback to the memory pool is based on cue memory, ensuring that only novel and valuable data are added.
----

### METHODOLOGY
[033_methodology_1,033_objective_1,033_methodology_2|E:E003|P:P033-H3-08-03|F:METHODOLOGY|SUPPORTS:METHODOLOGY,OBJECTIVE]
Output new text T containing contextual information;

Filter F Process T to output non-overlapping information T’;

Decoder D dynamically truncates T’ to generate cue memories;

Feed cue memory to Memory pool M;

8: end if

9: if Paradigm II: then

Directly feed cue memory back to Memory pool M;

Using models such as GPT/GLM-4 output results;

12: end if

and two benchmark models, and unfolds model training on 2A100+2 A6000.

Conversation and Q&A task [ 56 ]: the dataset used in this paper is

the adopted dataset is DailyDialog [ 50 ], which mainly consists of mul-

tiple rounds of conversations in daily life, while the private validation

dataset constructed in this paper is mainly used for Paradigm II, to

test the degree of the model’s resistance to noise and hallucinations.

Translation task: The experiments in this paper are based on the bench-

mark data of translation task JRC-Acquis datasets [ 57 ], and tested four

directions of English ↔ German (En ↔ De), German ↔ English (De ↔ En),

Español ↔ English, English ↔ Español.

LEU is one of the most widely used evaluation metrics in machine

translation, particularly for multilingual legal and official text trans-

lation tasks like JRC-Acquis. Due to its widespread acceptance, many

studies and reviews use BLEU as the primary evaluation criterion.

Using BLEU ensures consistency with existing research, making the

results more comparable. BLEU evaluates machine translation quality

by calculating the n-gram overlap between the generated and reference

texts, focusing on exact vocabulary matching. In machine translation,

especially for tasks with complex legal language like JRC-Acquis, exact

vocabulary matching is crucial for translation quality. BLEU focuses on

whether the generated translation matches the reference translation,

rather than considering edit operations like TER (Translation Edit

Rate) or semantic and contextual consistency like COMET. Although

TER and COMET may offer more detailed quality feedback in some

tasks, BLEU remains effective in machine translation due to its concise

and intuitive calculation method, particularly for evaluating overall

translation quality. The evaluation indicator in this paper mainly uses BLUE.

Since the screener is the model hub, the key node, the screener

benchmark model is compared and verified with the Star Semantic Big

Model-TeleChat [ 58 ] and the XLM-R base [ 59 ] Big Model to ensure the

reliability of the experimental results. Paradigm I is a traceable local

retrieval enhancement technique with locally trained feedback models;

Paradigm II uses the current advanced GPT-4 and GLM-4 models to

directly feedback memories to the memory pool.

In this paper, the Elasticsearch search engine [ 60 ] is used for initial

retrieval. For both tasks, the initial memory 𝑀 is generated with a

beam width of 40. The initially obtained relevant text memory 𝑀

contains only sorting information and does not yet meet either of the

two conditions.

Es → En

De-En

En → Es 59.56

63.32

63.45

60.51

used, with TeleChat as the framework for the screener. The evaluation

metrics are BLEU (B-1/2) and Distinct (D-1/2) scores [ 64 ].

The overall process is as follows:

After processing by the global encoder 𝐸 , the new text 𝑇 contains

sorted information while retaining contextual meaning to satisfy Con-

dition II. The overlapping information filter is then used to eliminate

duplicate information, resulting in cue memories that satisfy both

Condition I and Condition II. Finally, the cue memories are output

through dynamic truncation by the multilateral dynamic decoder and

fed back to the memory pool to continuously enhance the quality of

the memory pool 𝑀 .

Paradigm I: This paper compares our model with other different

retrieval models in the four translation directions of the JRC-Acquis

dataset [ 65 ], as shown in Table 2 . Bolding indicates SOTA (State-of-

the-Art) performance, and indicates a p-value < 0.05 for the system

test [ 66 ]. ‘‘H-framework (fixed)’’ denotes that the model parameters re-

main unchanged, and the only variable is the input memory. Although

the model’s structural parameters did not change, our model achieved

the second-best result in the En-De direction, trailing the SOTA value

by only 0.07 points. Table 3 shows the quality of the final memories fed

back into the memory pool, evaluated using BLEU for this experiment.

The feedback quality is presented in Table 2 .

Although BLEU is a standard metric, it is not perfect. For example,

COMET focuses on semantic consistency and contextual understanding,

while TER measures a more complex edit distance, enabling it to

capture different dimensions of translation quality. In some tasks, using

COMET or TER may provide more insight into the model’s semantic

understanding and generation diversity. Therefore, this paper combines
----

### GAP
[033_gap_2|E:E002|P:P033-H3-06-01|F:RELATED_WORK|SUPPORTS:GAP]
The knowledge parameterized in large models is often outdated , and when the model encounters unfamiliar information, it may produce responses that are irrelevant or even incorrect—a phenomenon

known as hallucination . By accessing external knowledge sources and integrating non-parametric knowledge, the computational cost of improving the model can be significantly reduced, especially when compared to more resource-intensive approaches such as fine-tuning and retraining. Guided knowledge compensates for the limitations of large models in knowledge-intensive domains, enabling the generation of more accurate and reliable responses [26–28]. This approach has achieved significant success in areas such as dialogue systems , domain-specific question answering , and code generation .

The performance of retrieval enhancement is affected by the size and ordering of the library text . As a result, the processing of external databases has certain limitations. Among ranking algorithms, independent modeling ranking based on the principle of probabilistic ranking is one of the most commonly used methods [33–35]. Reranking is followed by truncation, but feedback on retrieval results is often based on the entire ranked list [36–38]. Ai et al. A Recurrent Neural Network (RNN) is used to rank the importance of documents. Ai et al. proposed a comprehensive scoring system for processing and evaluating multiple related variables or features, which is efficient for processing multiple input questions. Pang et al. uses a multihead attention mechanism to capture information, while Liu et al. uses Graph Neural Networks (GNNs) to capture the relationships among candidates. In text summarization, Liu et al. proposed a sub-stage framework to address the inconsistency between training and testing. Liu and Liu Automatically generates an optimal ranking from a set of features. Raunak et al. Adopted a multitask hybrid expert model to achieve more efficient and comprehensive performance optimization in complex generation tasks by integrating multiple evaluation criteria and dynamically calling different experts. Using machine learning to achieve dynamic truncation is an effective method [46–48]. Pang et al. proposed a list-aware retrieval model to obtain the content of previous and subsequent articles, dynamically truncate points, and re-score each document by leveraging context.

The limitation of the above sorting algorithms is that they only aim to obtain better memories without further processing the results. Although Paper provided feedback, only the best memory was selected, and memories were independently re-ranked and truncated during the selection process. In this paper, we integrate context, perform sorting and truncation simultaneously, select a series of highquality memories for feedback, and achieve ideal results on multiple tasks.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E003]

### FUTUREWORK
[STATUS:EMPTY]
