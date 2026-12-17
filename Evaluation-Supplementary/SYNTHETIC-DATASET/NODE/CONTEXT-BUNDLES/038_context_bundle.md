# 038.pdf

## Metadata
- Title: Graph-Based Structure Aware Citation Intent Classification
- Alternate Title: Xinwei Du, Kian Ahrabian, Arun Baalaaji Sankar Ananthan, Richard Delwin Myloth, Jay Pujara
- Abstract: Citations are scientists tools for grounding their innovations and findings in the existing collective knowledge. However, not all citations are semantically identical. Scientists use citations at different parts of their work to convey precise information. Hence, to understand scientific documents best, it is crucial for machines to recognize the intent behind each citation. Current state-of-the-art methods rely on contextual sentences surrounding each citation to classify the intent. In the absence of the actual content, these approaches become unusable. In this work, we propose a text-free citation intent classification method. The proposed method uses a knowledge graph built on top of the SciCite dataset to extract citation information for publications and learn to predict citation intent. We study this problem in both transductive and inductive settings. Our experimental results show that we can achieve a comparable macro F1 score to word embedding contentbased methods by only relying on a knowledge graph. Specifically, we achieve macro F1 scores of 62.16 and 59.81 in the transductive and inductive settings, respectively, on the linklevel SciCite dataset.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[038_background_1,038_objective_1,038_background_2,038_objective_2|E:E001|P:P038-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,OBJECTIVE]
Citations are the primary way of identifying past contributions and connecting progress in new publications to existing literature. Nevertheless, not all citations indicate the same meaning. Authors use citations sparingly with specific intent behind them. For example, some papers are cited for providing background information in a domain, while others are cited for using their methodologies. There are also scenarios where the same paper is used as background information and methodology use-case in different contexts simultaneously. Understanding citation intent is crucial to studying scholarly works, given the universality of using citations. In this work, we propose a general citation intent classification method that relies purely on structural information.

Besides helping researchers better understand the relationship among publications, citation intent analysis has been used for studying various other aspects of scientific works such as research domain evolution (Jurgens et al. 2018), scientific impact analysis (Small 2018), scientific document summarization (Cohan and Goharian 2017), and retrieving related scientific works (Ritchie 2009).

The main three categories of citations are “Background,” “Method,” and “Result” (Cohan et al. 2019). These categories describe the reasons behind making a scientific connection, referencing a publication in another publication. Classifying citations into these groups has traditionally required a high level of expertise in the respective scientific domains. This constraint, combined with the high cost of expert human labor, has resulted in highly scarce datasets, which makes the task even more difficult.

Many feature engineering-based (Jurgens et al. 2018) and representation learning-based (Beltagy, Lo, and Cohan 2019) methods have been proposed to classify citation intent. However, most of these methods rely heavily on textual information. As a result, they require a complex multi-stage pipeline of parsing documents, identifying citation contexts, and predicting citation intent (Lo et al. 2020). Besides being prone to error propagation from various pipeline stages, the use of these models is limited to situations where the full text is available in a proper format.

This work introduces a pure graph-based approach to classifying citation intent. To this end, we extend the existing SciCite dataset with multi-hop neighborhoods extracted from the Semantic Scholar corpus. Our main idea is to use contextual, relational patterns to make predictions, relinquishing the need for textual context. Given this newly built knowledge graph (KG), we cast the intent classification problem into the common link prediction problem on KGs. This conversion allows us to adapt and extend widely used KG embedding models to this problem. We study the link prediction problem in both transductive and inductive settings. Our experimental results show that although our KG-based method underperforms compared to the large language model-based approaches, it is comparable or even superior to the word embedding-based methods. This finding further signifies the importance of relational patterns for citation intent classification.

Our contributions can be described as follows:

1. Extending the SciCite dataset using the Semantic Scholar corpus to generate a large-scale citation graph.

2. Gathering weakly labeled data to create a large-scale knowledge graph.

3. Introducing a novel graph-based approach to citation intent classification.

4. Presenting benchmarks for both transductive and inductive settings.
----

### METHODOLOGY
[038_methodology_1,038_methodology_2|E:E003|P:P038-H3-09-01|F:METHODOLOGY|SUPPORTS:METHODOLOGY]
Knowledge Graph Embedding Models : Traditional KGE models consist of two shallow embeddings as entity and relation encoders and a score function as a decoder to predict the likelihood of a link. These models are trained in a contrastive way by masking either one of the entities in a given triplet (head, relation, tail) and sampling a set of negative entities, contrasting the positive entity. Since the traditional KGE methods rely on shallow embeddings for encoding entities and relations, they can only be used in the transductive setting and cannot operate on unseen nodes. For our experiments, we use the available implementations of TransE, ComplEx, and RotatE in the DGL-KE toolkit (Zheng et al. 2020). In the evaluation phase, we calculate the likelihood of all different relation types for each link and consider the highest likelihood as the model’s intent prediction.

Hybrid Models : To increase the reasoning power of the traditional KGE models, we devise a two-stage approach based on multilayer perceptron (MLP). We first use the traditional KGE models to learn embeddings for entities and relations. Then, instead of relying on the produced likelihood scores, we concatenate the vectors of two entities and pass that through an MLP to get logit values. Formally, given a link ( u, v ) and their respective learned representation ( z u , z v ) , we calculate the logit values as

p = MLP ([ z u ∥ z v ])

(13) where p ∈ R C contains the unnormalized logits for each class. The predicted class c is then calculated as

argmax c sigmoid ( p ) .

Setting Accuracy Precision Random

Universal

33.05

33.05 Most Common

Universal

53.57

Transductive 40.41

37.09 ComplEx

Transductive 49.01

44.11 RotatE

Transductive 23.54

32.97 TransE + MLP

Transductive 54.16

45.77 ComplEx + MLP

Transductive 55.72

47.80 RotatE + MLP

Transductive 56.37

48.79 Random + MLP

Transductive 49.60

30.58 Infersent-KMeans

Universal

58 Infersent-HDBSCAN Universal

57 Glove-KMeans

Universal

51 Glove-HDBSCAN

Universal

52 Ours (MHLR)

Transductive 66.20

62.18 Ours (MHLR)

Inductive

63.94

58.36 Structural Scaffolds

Universal

84.7 SciBERT

Universal

Recall F1 Accuracy Precision Recall F1 33.83 31.22 32.99

32.88 33.85 31.89 33.33 23.26 42.63

35.96 35.70 35.59 37.94 33.30 40.25

41.85 35.64 28.78 32.74 22.98 28.12

36.88 36.31 27.88 45.21 45.24 51.93

45.68 44.16 43.89 45.19 44.77 48.64

43.46 43.15 43.24 46.15 46.55 51.81

46.92 45.46 45.63 35.17 32.42 45.35

63.69 61.33 62.16 55.05 56.13 64.17

59.86 59.83 59.81 83.6 84.0

Natural Language Processing Models : We include the reported results of several state-of-the-art Natural Language Processing (NLP) methods. Specifically, we include results from the word embedding-based methods such as Infersent- KMeans, Infersent-HDBSCAN, Glove-KMeans, and Glove- HDBSCAN (Roman et al. 2021), BiLSTM-based method Structural Scaffolds (Cohan et al. 2019), and large language model-based method SciBERT (Beltagy, Lo, and Cohan 2019). All these methods make use of textural information.

In this section, we report our experimental results on both SciCite origin and SciCite resplit datasets. All the graph-based experiments are carried out on the G 1 KG. For the MHLR method, in both transductive and inductive settings, we use a 1-layer variation on top of the normalized features extracted as described in Sections 4.1. For traditional KGE methods, we tune their hyperparameters as described in Appendix A.1 and train them using the hyperparameters showcased in Table 4. For hybrid methods, the KGE component is first trained to generate node features using the hyperparameters described in Table 4. Then, the MLP component is trained using the procedure described in A.2 to predict the citation intent. To control for the effect of the pre-training using traditional KGE models, we also run a variation with randomly initialized node features and designate it as “Random + MLP.” For the NLP models, we use the reported results to compare our models on the test set-aligned SciCite origin dataset. Finally, we also include the results from random and most common class predictions as sanity checks.

Our method achieves 57.88 and 62.16 macro F1 scores on SciCite origin and SciCite resplit datasets. Furthermore, the inductive results showcase the resilience of our approach in an out-of-distribution setting, losing less than 1% of the F1 score. Compared to previously reported results (Roman et al. 2021), our model achieves superior performance to Glove-based models while slightly lagging behind Infersentbased models. The significance of these results is that we show structural and relational information could be used to achieve relatively high performance without using textual information. Moreover, although our models underperform compared to language model-based approaches such as Structural Scaffolds and SciBERT, we showcase interesting future directions for combining graph-based and NLP-based methods.
----

### GAP
[038_gap_1,038_gap_2|E:E002|P:P038-H2-06-01|F:RELATED_WORK|SUPPORTS:GAP]
With the advent of deep learning models and the emergence of large language models in recent years, representation learning-based methods have outperformed the handcrafted methods achieving a higher accuracy by considering the textual information. Recent works have proposed the use of structural scaffolds (Cohan et al. 2019), BERT-based models trained on the scientific corpus (SciBERT) (Beltagy, Lo, and Cohan 2019), word embedding-based approaches (Roman et al. 2021), and creating a heterogeneous context graph based on an academic network (Yu et al. 2020)

Knowledge Graph Embedding Models: KGs are structured information repositories consisting of a set of nodes representing entities and a set of typed edges representing relations. Since, in most cases, the KG nodes and edges are not attributed, KG embedding (KGE) models aim to learn low-dimensional representations for all entities and relations. The most common traditional shallow KGE methods are TransE (Bordes et al. 2013), ComplEx (Trouillon et al. 2016), and RotatE (Sun et al. 2019). More recent GNN-based KGE methods leverage the message-passing scheme of GNNs, enabling more complex multi-hop reasoning. Examples of these methods are GCN (Kipf and Welling 2016), which leverages the spectral information for information propagation but is limited to mono-relational KGs, R-GCN (Schlichtkrull et al. 2018), which extends GCN to support multi-relational KGs, and GraphSAGE (Hamilton,

Ying, and Leskovec 2017) which introduces an inductive framework to handle unseen nodes.

The SciCite dataset focuses on individual citation links and ignores the significance of broader relational connections and features. To overcome this issue, we construct a knowledge graph by mapping each entity in the SciCite dataset to the Semantic Scholar corpus and adding their multi-hop citation neighborhoods. Moreover, the SciCite dataset is tailored for sentence classification methods. Hence, to adapt it to our link prediction setting, we reconstruct two datasets: SciCiteorigin and SciCiteresplit.

We first map each paper in the SciCite dataset to the Semantic Scholar corpus by matching SciCite’s IDs to Semantic Scholar’s SHA IDs. Since a publication could have many SHA IDs and only one Corpus ID, we then map each SHA ID to the unique Corpus ID to extract unique entities. From the 13,080 papers with unique IDs in SciCite, we successfully map 13,019 of them to valid SHA IDs in semantic scholar, while the remaining 61 papers do not have any corresponding records. We believe this is due to publication removals, as the SciCite dataset was created from the Semantic Scholar corpus in 2019. After converting SHA IDs to Corpus IDs, we end up with 13,011 unique entities and 8 duplicate entities.

The original SciCite dataset contains 11,020 human-labeled samples. These samples are labeled based on citation sentences by human experts. We map sentence-based samples onto a link prediction task and create two datasets: 1) SciCiteorigin which uses the same split as SciCite, and 2) SciCiteresplit which creates a new split from the whole dataset. Table 1 showcases the statistic of these datasets.

SciCiteorigin: To make methods comparable, we use the same validation and test sets as SciCite for this dataset and try to keep the training set as close as possible. We convert each publication in the SciCite dataset to a Semantic Scholar entity using the mapped Corpus IDs and drop the contextual sentence-level information. We assign a random unique ID to publications without a Corpus ID. After this procedure, we end up with a set of links for our link prediction task.

Due to the removal of the contextual information, some of the training links appear exactly the same in the test set. Hence, we remove 641 training set samples that also appear in the test set to prevent data leakage.

Moreover, since only one link in the test set has multiple intents, we treat the link prediction problem as a multiclass task rather than a multi-label task. In this scenario, the multi-intent links are represented as separate samples with the same inputs and different outputs. The multi-label variation is left to explore in future works.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[038_futurework_1|E:E004|P:P038-H2-10-01|F:CONCLUSION|SUPPORTS:FUTUREWORK]
In this work, we first introduced an expansion to the Sci- Cite dataset by extracting scholarly information from the Semantic Scholar corpus and creating an extended citation graph. Then, we gathered a large-scale weakly labeled dataset to augment the extracted citation graph with citation intents and create a multi-relational knowledge graph. Following this, we adapted the sentence-based intent classification into a citation-based link prediction task on graphs.

(b) Features after normalization

We then introduced a set of engineered graph-based and citation-based features. Built on top of these features, we introduced a graph-based multi-hop reasoning approach for the newly introduced task. Our approach achieves 62.16 and 59.81 macro F1 scores in the transductive and inductive settings, respectively. The result in the inductive setting showcases the robustness of the proposed approach in the information-deprived out-of-distribution environment. Moreover, compared to NLP-based models, we reached a comparable performance to, and in some cases outperform, the word embedding-based methods that rely on contextual sentences to make predictions. These results further signify the strong signal in relational information and highlight the importance of future analysis and studies in this domain. For future works, one straightforward idea is to extend the knowledge graph with more scholarly information, such as venues, institutions, and fields of study. There already exist some open repositories such as OpenAlex (Priem, Piwowar, and Orr 2022), and Microsoft Academic Graph (MAG) (Wang et al. 2020) that contain this information. Another direction is further investigation into the temporal signals. Finally, since the link-level intent classification has its natural limitations due to ignoring the contextual information for each citation, a fusion between graph-based and NLP-based methods could prove superior to the current state-of-the-art model, i.e., SciBERT.
----
