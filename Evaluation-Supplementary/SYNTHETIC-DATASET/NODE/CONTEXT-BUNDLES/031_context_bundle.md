# 031.pdf

## Metadata
- Title: ACTC: Active Threshold Calibration for Cold-Start Knowledge Graph Completion
- Alternate Title: _Empty_
- Abstract: Self-supervised knowledge-graph completion (KGC) relies on estimating a scoring model over (entity, relation, entity)-tuples, for exam ple, by embedding an initial knowledge graph. Prediction quality can be improved by calibrat ing the scoring model, typically by adjusting the prediction thresholds using manually anno tated examples. In this paper, we attempt for the first time cold-start calibration for KGC, where no annotated examples exist initially for calibration, and only a limited number of tuples can be selected for annotation. Our new method ACTC finds good per-relation thresholds efficiently based on a limited set of annotated tuples. Additionally to a few anno tated tuples, ACTC also leverages unlabeled tuples by estimating their correctness with Lo gistic Regression or Gaussian Process classi fiers. We also experiment with different meth ods for selecting candidate tuples for annota tion: density-based and random selection. Ex periments with five scoring models and an or acle annotator show an improvement of 7 points when using ACTC in the challenging setting with an annotation budget of only 10 tu ples, and an average improvement of 4 points over different budgets.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[031-background-1,031-gap-1,031-objective-1,031-background-2,031-methodology-2,031-objective-2|E:E001|P:P031-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,METHODOLOGY,GAP,OBJECTIVE]
Knowledge graphs (KG) organize knowledge about the world as a graph where entities (nodes) are connected by different relations (edges). The knowledge-graph completion (KGC) task aims at adding new information in the form of (entity, relation, entity) triples to the knowledge graph. The main objective is assigning to each triple a plausibility score , which defines how likely this triple belongs to the underlying knowledge base. These scores are usually predicted by the knowledge graph embedding (KGE) models. However, most KGC approaches do not make any binary decision and provide a ranking, not

classification, which does not allow one to use them as-is to populate the KGs . To transform the scores into predictions (i.e., how probable is it that this triple should be included in the KG), decision thresholds need to be estimated. Then, all triples with a plausibility score above the threshold are classified as positive and included in the KG; the others are predicted to be negatives and not added to the KG. Since the initial KG includes only positive samples and thus cannot be used for threshold calibration, the calibration is usually performed on a manually annotated set of positive and negative tuples ( decision set ). However, manual annotation is costly and limited, and, as most knowledge bases include

dozens , hundreds (Toutanova and Chen, 2015) or even thousands of different relation types, obtaining a sufficient amount of labeled samples for each relation may be challenging. This raises a question:

How to efficiently solve the cold-start thresholds calibration problem with minimal human input ?

We propose a new method for Ac tive T hreshold C alibration ACTC , which estimates the relation thresholds by leveraging unlabeled data additionally to human-annotated data. In contrast to already existing methods (Safavi and Koutra, 2020; Speranskaya et al., 2020) that use only the annotated samples, ACTC labels additional samples automatically with a trained predictor (Logistic Regression or Gaussian Process model) estimated on the KGE model scores and available annotations. A graphical illustration of ACTC is provided in Figure 1. Our main contributions are:

- We are the first to study threshold tuning in a budget-constrained environment. This setting is more realistic and challenging in contrast to the previous works where large validation sets have been used for threshold estimation.

- We propose actively selecting examples for manual annotation, which is also a novel approach for the KGC setting.

- We leverage the unlabeled data to have more labels at a low cost without increasing the annotation budget, which is also a novel approach for the KGC setting.

Experiments on several datasets and with different KGE models demonstrate the efficiency of ACTC for different amounts of available annotated samples, even for as little as one.
----

### METHODOLOGY
[031-methodology-1,031-gap-2|E:E002|P:P031-H2-06-01|F:RELATED_WORK|SUPPORTS:METHODOLOGY,GAP]
Knowledge graph embedding methods (Dettmers et al., 2017; Trouillon et al., 2016; Bordes et al., 2013; Nickel et al., 2011) have been originally evaluated on ranking metrics, not on the actual task of triple classification, which would be necessary for KGC. More recent works have acknowledged this problem by creating data sets for evaluating KGC (instead of ranking) and proposed simple

> 1The code for ACTC can be found here:

algorithms for finding prediction thresholds from annotated triples (Speranskaya et al., 2020; Safavi and Koutra, 2020). In our work, we study the setting where only a limited amount of such annotations can be provided, experiment with different selection strategies of samples for annotation, and analyze how to use them best. Ostapuk et al. (2019) have studied active learning for selecting triples for training a scoring model for KG triples, but their method cannot perform the crucial step of calibration. They consequently only evaluate on ranking metrics, not measuring actual link prediction quality. In contrast, our approach focuses on selecting much fewer samples for optimal calibration of a scoring model (using positive, negative, and unlabeled samples).

ACTC consists of three parts: selection of samples for manual annotation, automatic labeling of additional samples, and estimating the per-relation thresholds based on all available labels (manual and automatic ones).

The first step is selecting unlabeled samples for human annotation. In ACTC this can be done in two ways. One option is a random sampling from the set of all candidate tuples ( ACTC rndm ; the pseudocodes can be found in Algorithm 1). However, not all annotations are equally helpful and informative for estimation. To select the representative and informative samples that the system can profit the most from, especially with a small annotation budget, we also introduce density-based selection ACTC dens inspired by the density-based selective sampling method in active learning (Agarwal et al., 2020; Zhu et al., 2008) (the pseudocode can be found in Algorithm 2 in Appendix A). The sample density is measured by summing the squared distances between this sample’s score (predicted by the KGE model) and the scores of other samples in the unlabeled dataset. The samples with the highest density are selected for human annotation.

In a constrained-budget setting with a limited amount of manual annotations available, there are sometimes only a few samples annotated for some relations and not even one for others. To mitigate this negative effect and to obtain good thresholds even with limited manual supervision, ACTC labels more samples (in addition to the manual annotations) with a classifier trained on the manually annotated samples to predict the labels based on

Input: unlabeled dataset X , annotation budget size l , minimal decision set size n , KGE model M , classifier C : R → Output : set of per-relation thresholds T

the KGE model scores. We experiment with two classifiers: Logistic Regression ( ACTC-LR ) and Gaussian Processes ( ACTC-GP ). The amount of automatically labeled samples depends on hyperparameter n , which reflects the minimal amount of samples needed for estimating each threshold (see ablation study of different n values in Section 5). If the number of samples annotated for a relation r ( lr ) is larger or equal to n , only these lr annotated samples are used for threshold estimation. If the amount of manually annotated samples is insufficient (i.e., less than n ), the additional n − lr samples are randomly selected from the dataset and labeled by a LR or GP classifier. The automatically labeled and manually annotated samples build a per-relation threshold decision set, which contains at least n samples for a relation r with (manual or predicted) labels . The threshold for relation r is later optimized on this decision set.

The final part of the algorithm is the estimation of the relation-specific thresholds. Each sample score from the decision set is tried out as a potential threshold; the relation-specific thresholds that maximize the local accuracy (calculated for this decision set) are selected.
----

### GAP
[STATUS:REDIRECTED|READ:E001,E002]

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[STATUS:EMPTY]
