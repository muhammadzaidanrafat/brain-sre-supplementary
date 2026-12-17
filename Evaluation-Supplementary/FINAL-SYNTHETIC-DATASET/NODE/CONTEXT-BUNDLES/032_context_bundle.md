# 032.pdf

## Metadata
- Title: Correcting inconsistencies in knowledge graphs with correlated knowledge
- Alternate Title: _Empty_
- Abstract: _Empty_
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[doc032_background_1,doc032_objective_1,doc032_background_2,doc032_objective_2|E:E001|P:P032-H2-04-01|F:BACKGROUND|SUPPORTS:BACKGROUND,OBJECTIVE]
Nowadays knowledge graphs (KGs) are playing increasingly important role in many applications such as search engines, question answering, intelligent information retrieval and so on. Many large-scale KGs such as DBpedia and Wikidata are constructed by extracting semantics from various structured, semi-structured and unstructured data sources, and then fusing the knowledge debris. As a result, these KGs are far from perfect and have a large variation in data quality . The core knowledge sources of DBpedia and Wikidata, for example, are estimated to have an error rate of 2.8% . Errors and conflicts in KGs may come from the data sources, the extraction , or/and fusion stages . Being a kind of conflicts, inconsistency issues include constraint violations and erroneous assertions [3–5].

KGs have been widely applied for problem solving and decision making such as question answering and recommender systems. KGs with inconsistencies have quality issues, which have big impact on the credibility and usability of the KGs. To further increase the utility of KGs with inconsistencies in downstream tasks, it is necessary to improve KG quality from inconsistency detection and assessment to inconsistency correction. Concerning inconsistency detection and assessment, inconsistent triples can be detected by various methods, including calculating the validity of triples with distributed representation of entities and relations , prediction by machine learning or statistical methods , and evaluation by graph representation structure . For

the inconsistent triplets that are detected, they are often eliminated directly , and there are only few efforts to develop robust methods correcting them.

It is identified in and that most inconsistent triples are due to confusion or lexical similarity leading to entity misuse. Let us look at an example. Suppose that there is a confusion between ManchesterUnited and ManchesterCity , where two football clubs in Manchester, UK can lead to facts about ManchesterUnited being incorrectly asserted about ManchesterCity . Both studies in and propose to seek an entity that can replace either the subject or the object of an erroneous assertion, where (i.e., triple). Note that, however, a subject replacement uses a simple graph metric and keyword matching, and this fails to capture the contextual semantics of the assertion. In addition, an object replacement relies on Wikipedia disambiguation pages, which may be inaccessible or non-existent and then it fails to capture contextual semantics also.

There are other efforts in quality improvement of KGs. To add missing type statements, Paulheim et al . exploit statistical distributions of assertions . The lack of entity type information is a potential threat to large-scale knowledge bases such as DBpedia and Nell. At this point, the work in makes a great contribution in enhancing the quality of the knowledge bases. For the assertions whose objects are literals that represent entities (i.e., entity mentions), Chen, Jim´enez-Ruiz and Horrocks investigate how to canonicalize them. The literal object “three gorges district” in the assertion 〈 YangtzeRiver,

- We propose a general framework to correct major types of inconsistent triples, including entity-related inconsistency, relationrelated inconsistency and type-related inconsistency.

- We design a graph metric and relation similarity measurement for entity and relation candidate selection in triples.

- Both semantic embeddings and observed features are utilized to capture the local context, which is used for verifying the correctness of candidate knowledge.

- The proposed framework is evaluated with three synthetic datasets, which origin from FB15k and contain inconsistent triples.

The rest of this paper is structured as follows. We review related work in Section 2 and present the methodology for correcting inconsistencies in KGs in Section 3. Section 4 reports the experimental results and dataset descriptions. We conclude this paper and our future work in Section 5.
----

### METHODOLOGY
[doc032_methodology_1,doc032_gap_1,doc032_methodology_2|E:E002|P:P032-H2-05-01|F:RELATED_WORK|SUPPORTS:METHODOLOGY,GAP]
It is a common case that KGs may have quality issues. The work related to knowledge quality assurance includes error detection and correction of error assertion. The triple with error is called error assertion.

Error detection in KGs is an important consideration for the quality assurance of KGs. One task of KG error detection is to check if there exists inconsistency against data distribution characteristics in KGs. Some efforts are devoted to mining logical constraints that are hidden in KG triples. Topper, Knuth and Sack ¨ take use of ontology rules for DBpedia inconsistency detection. They enrich the rules with class disjointness, and property domain and range constraints which derived from statistical analysis. Paulheim and Bizer probe into the statistical distributions of the types and relations with SDValidate, finding the incorrect objects that are incompatible with the characteristic

The goal of error detection in KGs is to automatically correct the detected error assertions. Assertion correction of KGs is another aspect of KG quality assurance. Several efforts devote to repairing integration constraints for assertions in KGs. Chortis and Flouris define new properties to avoid violating integration constraints. De Melo propose to remove the assertions related to the predicate “sameAs” that leads to constraint violation. These methods can ensure the integration consistency of KGs, but they cannot correct the knowledge itself and also cannot deal with the situation that assertions are wrong but do not satisfy the constraints.

There are several efforts that aim at correcting assertions without compromising completeness of KGs. Melo and Paulheim utilize approximate string matching to generate entity candidates and substitute subject or object in the wrong fact. Wang, Zhang, He and Zhou model the Wikepedia links to other resources as weighed directed mono-relational graph and rank the links to search relation candidate in order to fix relation wrong fact. Chen et al . search for entity candidates with lexical matching and semantic embedding. They replace the objects in wrong assertions with the candidates and check the likelihood of candidates with link prediction. The above studies can be applied only for correcting specific type of error assertions, failing to dealing with diverse types of inconsistent knowledge contained in KGs. This work will fill this gap by correcting entity-related inconsistency, relation-related inconsistency and type-related inconsistency simultaneously.

To correct inconsistent triples, based on substituting strategy, we propose a correction framework shown in Fig. 1, including candidate generation, link prediction and constraint validation . There are three types of inconsistent knowledge : entity-related inconsistency, relation-related inconsistency and type-related inconsistency. For an inconsistent triple with its inconsistent category, the candidate generation is firstly to identify the possible replacement elements that are

S. Zhai et al.

relevant to this target triple. Let 〈 h, r, t 〉 be a target triple for correction. The candidate substitutes include entity candidates, relation candidates and/or type candidates, which are firstly obtained through entity semantic subnet or relation similarity measurement. The new synthetic knowledge called candidate knowledge are then generated, which may be used to replace wrong element(s) of 〈 h, r, t 〉. Note that the generated candidate knowledge cannot be used directly until it is extended with its correlated entities and relations, and validated on constraints. The link prediction is secondly used to estimate the likelihood of candidate knowledge. To train the prediction model, we construct a sub-graph based on the candidate knowledge, which contains all correlated entities and relations of the candidate knowledge. Clearly the constructed sub-graph presents the context of the candidates, and can be used for positive and negative sampling. Here we adopt state-of-art semantic embedding methods to observe the graph feature for link prediction model. The constraint validation is finally to examine the degree that candidate knowledge is consistent on the cardinality and range constraints of the relation. Viewed from the perspective of instances of KGs, an approximate constraint model is built, which can filter out the candidates that violate the constraints.

The three-step processing of inconsistent correction is illustrated in Fig. 1. In the following, we first present three types of inconsistent knowledge in Section 3.1. On the basis, we in return investigate three-step processing of inconsistent correction: candidate generation in Section 3.2, link prediction in Section 3.3, and constraint validation in Section 3.4.

Here 〈 e, r, t 〉 and 〈 h, r, e 〉 are right triples of KGs, which are obtained by correcting the inconsistent 〈 h’, r, t 〉 and 〈 h, r, t’ 〉, respectively.

Here 〈 h, r, t 〉 is a right triple of KGs, which is obtained by correcting the inconsistent 〈 h, r’, t 〉.
----

### GAP
[doc032_gap_2|E:E003|P:P032-H3-06-05|F:RELATED_WORK|SUPPORTS:GAP]
( FB15k-EI ), Rel-related Inconsistency ( FB15k-RI ) and Type-related

Inconsistency ( FB15k-TI ). FB15K with (#Rel: 1346, #Ent: 14,951,

#Train: 483,142, #Valid: 50,000, #Test: 59,071, #Type-info: 168,584)

is a typical benchmark knowledge graph extracted from Freebase .

However, the absence of explicit labeled conflicts or noises is another

problem in hand to be solved. Therefore, we generated new datasets

with following measurements.

In terms of the synthesized and labelled negative facts, we employed

the same methods represented in . In details, given that errors in the

real-world knowledge graphs mostly stem from the ambiguous cognition

for the similar objects or the wrong projection between entities, we

replace one entity in the given relation triple in a random way to

generate a negative triple. Specially, for the type-related information,

we change the type of entity with the type information in Freebase by

stochastic means in light of the entity-to-type mapping errors in the

construction of the knowledge graph. Following this protocol, we used

FB15k to build a corpus for our experiments and its type information, in

which entity-related inconsistency, relation-related inconsistency and

type-related inconsistency respectively account for 10%, 5% and 5%

with one of three kinds of fake ones, may be constructed for each true

triple in a quantitatively balanced way. The statistics of these datasets

are listed in Table 1 .

In the following section, we independently analyze candidate gen­

eration and link prediction. For the candidate generation, we report the

recall of candidates of different methods with varying top-k values. In

the link prediction, we compare the performance of KG embeddings and

graph feature with those target triples, which are incorporated with

candidate elements in the candidate generation. The candidate knowl­

edge is first ranked according to the prediction score, and then some

standard metrics, including MRR (Mean Reciprocal Rank), Hits@1 and

Hits@5, are calculated for the link prediction evaluation. In the next

step, we evaluate overall results of the correction framework, in which

Three used datasets. Datasets Ent-related

Rel-related

Type-related

Inconsistency

Inconsistency

Inconsistency

(FB15k-EI)

(FB15k-RI)

(FB15k-TI) #Neg

190,19

47,549

47,549

RCP and TCP represent the ratio of correction in the candidate

knowledge.

Our experiments are set as follows. In the candidate generation, the

depth of entity searching is limited to 2. In the link prediction, the state-

of-art semantic embedding methods such as TransE and DistMult

are used for the embedding feature and the embedding dimension

that is set to be 100. And other training hyper parameters such as the

number of epochs and RF estimators are set such that the highest MRR is

achieved on an evaluation sample set. In the constraint validation, σ ,

ω spec and ω hierar are set to be 1.0, 0.8 and 0.2, respectively.

We compared several different methods and settings used in the

candidate generating with the results shown in Fig. 2 , where the recall of

different kinds of candidates by top- k related elements are presented,

and RI-MI and RI-V respectively denote relation relevance measurement

with mutual information and vector. The following can be observed

from Fig. 2 .

(1) With the increase of k , the recalls of EI, RI-MI, RI-V and TI are

generally at an upward level and tend to be stable. This means

that the proposed method for entity and relationship candidate

generation has the ability to find right candidate.

(2) Compared with RI-MI, RI-V and TI , the recall of EI curve is the

highest and reaches about 92% at k = 30, the recall rate of Ti

curve is the lowest and reaches 65% at k = 40, and the peaks of

RI-MI and RI-V reach 75% and 83% at k = 25, respectively. This

indicates that the method for EI candidate generation achieves

the best effect, and further verifies the correctness of the strategy

of constructing entity semantic subnet. The TI curve is the lowest.

This means that the semantic subnet of tail entity has poor effect

on type, and the correction of TI can be further constrained ac­

cording to the relation constraints.

(3) The overall level of RI-V is higher than that of RI-MI . This is

because the similarity measurement method based on distributed

vector can better obtain the semantic relevance. The goal of the

candidate generation method is to gain a higher recall by using a

lower k , so as to improve the accuracy and efficiency of link

prediction. Based on the results of the candidate generation

method, the k values of EI, RI and TI are respectively selected as

30, 25 and 40, and the distributed vector method is selected to
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[STATUS:EMPTY]
