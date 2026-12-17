# 048.pdf

## Metadata
- Title: Zero-shot Topical Text Classification with LLMs - an Experimental Study
- Alternate Title: Shai Gretz , Alon Halfon , Ilya Shnayderman, Orith Toledo-Ronen, Lena Dankin , Yannis Katsis , Ofir Arviv , Yoav Katz , Noam Slonim , Liat Ein-Dor
- Abstract: Topical Text Classification (TTC) is an ancient, yet timely research area in natural language processing, with many practical applications. The recent dramatic advancements in large LMs raise the question of how well these models can perform in this task in a zero-shot scenario . Here, we share a first comprehensive study, comparing the zero-shot performance of a variety of LMs over TTC , a large benchmark collection of 23 publicly available TTC datasets, covering a wide range of domains and styles. In addition, we leverage this new TTC benchmark to create LMs that are specialized in TTC, by fine-tuning these LMs over a subset of the datasets and evaluating their performance over the remaining, held-out datasets. We show that the TTC-specialized LMs obtain the top performance on our benchmark, by a significant margin. Our code and model are made available for the community. We hope that the results presented in this work will serve as a useful guide for practitioners interested in topical text classification.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[048-BG-2,048-O-1,048-O-2|E:E001|P:P048-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,OBJECTIVE]
The recent emergence of Transformer–based Language Models (LMs) has led to significant breakthroughs in various NLP tasks (Brown et al., 2020; Chung et al., 2022). In particular, LMs have shown dramatic performance improvements in text classification (e.g., Zhang et al. (2023)), which is one of the most common use cases considered by NLP practitioners. Notably, these improvements are also present in the challenging setting of zero-shot classification, where no labeled data are available for the target categories . Manual collection of labeled data is known to be notoriously costly, complicated, and time consuming, representing a major blocker in the adoption of text

> ∗ These authors equally contributed to this work. 1 zero-shot-topical-text-classification

classification solutions in practice. Hence, gaining a better understanding of the current performance of LMs in this zero-shot scenario is a timely issue with great practical importance.

Text classification is a relatively broad umbrella term, covering tasks such as (i) Sentiment Analysis (SA) in various forms ; (ii) Style Detection - e.g., spam filtering , authorship attribution, etc.; and (iii) Topical Text Classification (TTC), where the goal is to associate a text example with one or more topics out of a pre-defined set of topics, or categories (e.g., Lang (1995)).

The zero-shot scenario is of crucial importance for the latter, TTC task. Specifically, for tasks such as SA, the categories are typically the same between different use cases – Positive, Negative, and Neutral. Hence, in principle, one can rely on existing SA labeled datasets to fine-tune the LM. In contrast, in TTC the list of categories is likely to change from one downstream task to another, hence relying on previously labeled datasets is not straightforward.

Thus, the main motivation for the present work relies on three intertwined pillars – (i) the special importance of the zero-shot setup for TTC; (ii) the wide range of practical TTC use cases – e.g., in domains such as customer-care, healthcare, and legal ; and (iii) the assumed potential of LMs to obtain strong zero-shot performance in TTC tasks.

Correspondingly, here we report the results of a comparative study - to the best of our knowledge, first of its kind - focused on the zero-shot TTC performance of a plethora of LMs over a large collection of TTC datasets. Specifically, we consider 23 datasets, across a variety of domains, styles and complexity levels, including news, legal contracts, chats and more.

> 2We use the terms topics and categories interchangeably throughout the paper.

Moreover, while previous work used LMs for zero-shot TTC without specific tuning for this task, here, we suggest that specializing LMs in the TTC task can provide significant performance gains. To that end, we show that one can fine-tune a LM over existing TTC labeled datasets to significantly improve its performance over new TTC tasks, with categories never seen before. We show the value of this approach in zero-shot TTC by training the LM on a subset of the datasets, and evaluating its performance on the remaining, held-out datasets.

To summarize, the main contribution of this paper is three-fold: (1) We introduce TTC , a heterogeneous collection of 23 TTC datasets, that we propose as a new benchmark for this task; (2) we share the results of a comprehensive comparative study of the zero-shot performance of various LMs at different sizes over TTC , addressing both prediction performance and run-time considerations; and finally, (3) we show that TTC can be leveraged to create models with significantly enhanced zero-shot performance in new TTC tasks.
----

### METHODOLOGY
[048-M-1,048-M-2|E:E002|P:P048-H3-06-05|F:RELATED_WORK|SUPPORTS:METHODOLOGY]
XXL. In order to be able to fine-tune this model, we use the efficient fine-tuning approach of Low Rank Adapters (LoRA) ( Hu et al. , 2021 ). We fine-tune the model for 3 epochs and use the dev set for early stopping.

Recent advancements exhibited in GPT-4 and Chat- GPT suggest they could be suitable for TTC as well. However, there are several issues associated with evaluating these models. First, assessing the zero-shot performance of the GPT family is challenging due to its undisclosed training data, potentially encompassing supervised training from our evaluation datasets. Second, given its paid nature, extensive inference at the scale presented in this work is not only costly but also non-reproducible should the service evolve in the future. Thus, we excluded them from this paper.

Multi-class.

For multi-class datasets, we take the highest scoring predicted category per example, and report macro-averaged f1 over all categories.

Multi-label.

For multi-label datasets, to avoid sensitivity to any decision threshold, we report macro-average AUC-ROC over all categories. We report the average of 3 seeds.

6 Results and Analysis

Model Type Off-the-shelf Models S-BERT RoBERTa-Large-QA

QA-based RoBERTa-Large-NLI

NLI-based DeBERTa-Large-NLI

NLI-based Flan-T5-Large

Instruction-tuned Flan-T5-XL

Instruction-tuned Flan-T5-XXL

Instruction-tuned Models fine-tuned on TTC 23 RoBERTa-Large-NLI FT NLI-based DeBERTa-Large-NLI FT NLI-based Flan-T5-XXL FT

Instruction-tuned

#Params MC MC MC ML

- 355 M 51 . 05 47 . 89 51 . 26 82 . 97 435 M 54 . 40 51 . 08 55 . 15 88 . 26 770 M

355 M 58 . 59 57 . 51 59 . 34 90 . 64 435 M 64 . 00 63 . 14 65 . 36 93.19 11 B

67.32

averaged over all respective datasets.

Considering the top part of Table 2 , Flan-T5-XXL model is clearly the best zero-shot model for TTC. As expected, the performance of Flan-based models increases with model size (see MC column). Note, that QA and Flan models were trained on multiple tasks (including TTC ones), making them a stronger baseline compared to the NLI-based models which were trained on a single and somewhat different entailment task. It is also worth noting that S-BERT is competitive with off-theshelf encoder-only models, representing a much faster cost-effective alternative when resources are limited. 6

6.2 The results of models fine-tuned over TTC 23 in leave-one-fold-out setup are presented at the bottom of Table 2 . Remarkably, fine-tuning RoBERTa and DeBERTa models significantly improves their macro-f1 performance on MC datasets by 8 and 10 points, respectively; and by 10 and 12 points, respectively, over the MC datasets. Fine-tuning Flan-T5-XXL yields a more moderate, yet significant improvement of 2 . 5 f1 points on the MC datasets, leading to the top zero-shot performance in our MC experiments with an impressive macro-

In addition to the models presented here, we experimented :

with the Llama family of models. Our trials in zero-shot clas-

sification with them on TTC 23 yielded significantly inferior results, leading to its exclusion.

averaged f1 score of 67 . 32 . As can be seen in Table 4 , it is the best model for 10 / 14 of the MC datasets. Interestingly, DeBERTa-Large-NLI FT outperforms the much larger Flan-T5-XL, which further highlights the advantage of the task-specific training. Focusing on encoder-only models, and the MC column, fine-tuning on TTC 23 yields better performance compared to the QA-based model, that uses a different training scheme.

We compare the results of our in-domain setup to an out-of-domain setup, where the evaluated datasets in each fold come from a domain not present in the training data, using DeBERTa-Large-NLI FT. This enables to quantify the impact of domain similarity between train and test on model performance. The results are in Table 3 . When moving to an outof-domain setup macro-f1 and macro-AUC-ROC drop by 1 - 2 points, as expected. The out-of-domain setup is more challenging, but not necessarily more realistic. Given that we envision a model trained on hundreds of classes and multiple domains, it might be reasonable to assume that in real-world applications this model will be tested over datasets it is already somewhat familiar with.

6.4 Does Category Similarity Help?
----

### GAP
[048-G-1,048-FW-1,048-G-2,048-FW-2|E:E003|P:P048-H2-07-01|F:CONCLUSION|SUPPORTS:GAP,FUTUREWORK]
TTC is an ancient problem in computer science research, dating back to 1961 ( Maron , 1961 ). The recent advancements in large LMs led us to explore how well they perform on this problem in a zero-shot setting. In this paper we introduce a comprehensive evaluation of existing approaches to zero-shot TTC over a diverse set of datasets, TTC 23 . Our results indicate that large LMs indeed

exhibit a significant improvement over the smaller encoder-only models that were the main focus on previous studies on zero-shot TTC (e.g., ( Yin et al. , 2019 ; Schopf et al. , 2023 )). Furthermore, we show that fine-tuning RoBERTa and DeBERTa models as well as Flan-T5-XXL over existing TTC datasets can significantly boost their respective zero-shot performance on new TTC datasets, with category names not included in the training data. In other words, even LLMs that represent very strong baselines, can be further significantly improved with additional fine-tuning focused on the target task. Our run-time analysis has shown that this superior performance comes with a cost of additional run-time, something the practitioner needs to take into account. Our fine-tuned Flan-T5-XXL model obtained very impressive zero-shot performance - macroaveraged f1 of 67 . 32 when averaging across 14 multi-class datasets. Nonetheless, these results are typically still not satisfactory in practice, and we expect that a traditional process of collecting labeled data for the target task under consideration to further fine-tune the model would be required. That said, a strong zero-shot TTC model can serve as an excellent starting point to perform domain adaptation on a target dataset, e.g., by means of self-training ( Gera et al. , 2022 ) or active learning ( Ein-Dor et al. , 2020 ; Shnarch et al. , 2022 ), as we plan to explore in future work.

8 Limitations

The approach taken in this work has a few limitations:

For reasons detailed in Section 5.4.1 , we do :

not present an evaluation of decoder-only models such as GPT-4 or ChatGPT.

For Flan-based models, it could be that with :

better prompt engineering, e.g., including trying few-shot prompts, one could improve their performance.

datasets with the generative models is a rough attempt to adapt these models to this setup. It could be that other approaches for multi-label classification could be utilized, e.g., by asking the model to generate zero or more categories.

data on model performance in Sections 6.3 and 6.4 . However, perhaps there are other, more subtle ways in which the training data impacts the performance which are not directly evaluated in this work.

model, which could have benefited from it as well.

6. We consider datasets containing sentences, paragraphs, or short sections. We do not test our approach on document-level inputs, though in theory this should be feasible.

of freedom – what templates to use, which datasets to evaluate on, what hyper-parameters to tune, which runtime measures to consider, etc. We attempted to prioritize them in order to cover the issues we consider most important. However, dedicating more time and effort to these items could have yielded additional insights.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[STATUS:REDIRECTED|READ:E003]
