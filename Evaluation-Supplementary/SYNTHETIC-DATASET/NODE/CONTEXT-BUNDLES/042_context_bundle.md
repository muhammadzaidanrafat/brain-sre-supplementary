# 042.pdf

## Metadata
- Title: NLP-KG: A System for Exploratory Search of Scientific Literature in Natural Language Processing
- Alternate Title: _Empty_
- Abstract: Scientific literature searches are often ex ploratory, whereby users are not yet familiar with a particular field or concept but are in terested in learning more about it. However, existing systems for scientific literature search are typically tailored to
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[042-background-1,042-objective-1,042-background-2|E:E001|P:P042-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,OBJECTIVE]
The body of natural language processing (NLP) literature has experienced remarkable growth in recent years, with articles on various topics and applications being published in an increasing number of journals and conferences . To browse and search the increasing amount of NLP-related literature, researchers may use systems such as Google Scholar or Semantic Scholar . Both systems cover a wide variety of academic disciplines. Although this has advantages, the lack of focus on NLP literature also

----- Start of picture text -----
response
frontend
User Interface request
Graph Ask This Conversational
Filtering Visualization Paper Search
backend
search query
Semantic
LLM search results Search
paper search query +
metadata top-𝑘 paper IDs
Reranking
NLP-KG paper IDs Module Vector DB
Preprocessing
Module
database updates
ACL Semantic
arXiv
Anthology Scholar
paper embeddings
reranked top-𝑘 papers
processed data
response
request
paper ID
paper full text
query
question
answer
ACL IDs
paper
metadata
requestresponse requestresponse
query
search query
query
Field of Study data
query arXiv IDs
request response
question answer
paper metadata
query
----- End of picture text -----

has disadvantages, e.g., the potential to retrieve lots of search results containing many irrelevant papers . For example, when interested in NLP literature on emotion or privacy , searching for it on Google Scholar is less efficient than searching for it on a platform dedicated to NLP literature. Further, scholarly literature searches are often exploratory, whereby users are not yet familiar with a particular field or concept and are interested in learning more about it . How-

ever, commonly used search systems are usually optimized for targeted lookup searches, limiting search and exploration to keyword-based searches and citation-based exploration.

In this paper, we present a system to support the exploration of NLP research literature from unfamiliar fields using a knowledge graph (KG) and state-of-the-art retrieval approaches. Our main contributions comprise the following features:

- Graph visualization of hierarchically structured Fields of Study (FoS) in NLP. FoS are academic disciplines and concepts, commonly comprised of (but not limited to) tasks or methods . The graph visualization offers researchers new to a field a starting point for their exploration and supports them to familiarize themselves with a field and its related areas.

- Semantic search provides a familiar interface to enable keyword-based searches for publications, authors, venues, and FoS in NLP.

- Conversational search responds to NLPrelated user questions in natural language and grounds the answers in knowledge from academic publications using a Retrieval Augmented Generation (RAG) pipeline. This feature allows users to ask questions about unfamiliar concepts and fields in NLP and provides explanations as well as reference literature for further exploration.

- Ask this paper uses an autoregressive Large Language Model (LLM) to answer in-depth user questions about specific publications based on their full texts. This can support users to understand papers from unfamiliar fields.

- Advanced filters can filter the search results for specific FoS, venues, dates, citation counts, or survey papers. Especially filtering by survey papers can support users to quickly get an introduction to their field of interest.

Our system is not intended to replace commonly used search engines but to serve as a supplementary tool for dedicated exploratory search of NLP research literature.
----

### METHODOLOGY
[042-methodology-1|E:E002|P:P042-H2-06-01|F:RELATED_WORK|SUPPORTS:METHODOLOGY]
Google Scholar, Semantic Scholar , ArnetMiner , Microsoft Academic Graph (MAG) (Sinha et al., 2015; Wang

et al., 2020), OpenAlex , and Open Research Knowledge Graph (ORKG) (Jaradeh et al., 2019; Auer et al., 2020) are all systems for search and discovery of academic literature covering a wide range of scholarly domains.

Weitz and Schäfer (2012) focus on citation analyses of NLP-related literature. CL Scholar is a system that can answer binary, statistical, and list-based queries about computational linguistics publications. Additionally, NLP Scholar provides interactive visualizations of venues, authors, n-grams, and keywords extracted from NLP-related publications, while the NLP Explorer provides FoS tags and temporal statistics to search and explore the field of NLP.

A well-organized hierarchical structure of FoS and an accurate mapping between these FoS and scholarly publications can enable a streamlined and satisfactory exploration experience . Further, semantic relations between scholarly entities can be easily modeled in a graph representation. Therefore, we construct the Natural Language Processing Knowledge Graph (NLP-KG) as the core of our system that links FoS, publications, authors, and venues via semantic relations. In addition, we integrate a LLM in our retrieval pipeline that can enhance the exploration experience by providing accurate responses to user queries . Figure 1 illustrates how the knowledge graph and the LLM are integrated into our system.

During exploration, users typically navigate from more well-known general concepts to less wellknown and more specific concepts. Therefore, we use a semi-automated approach to construct a high-quality, hierarchical, acyclic graph of FoS in NLP. As a starting point, we use a readily available high-level taxonomy of concepts in NLP . At the top level, this NLP taxonomy includes 12 different concepts covering the wide range of NLP, and consequently, additional concepts can be considered as hyponyms thereof. In total, this NLP taxonomy already includes 82 different FoS, to which we subsequently add further FoS as hyponyms and co-hyponyms.

Automated Knowledge Extraction For automated extraction of FoS and hierarchical relations,

we use a corpus of titles and abstracts of research publications from the ACL Anthology and the cs.CL category of arXiv . After removing duplicates, the corpus includes a total of 116,053 documents. For entity and relation extraction, we finetune Packed Levitated Marker (PL-Marker) models on a slightly adapted SciERC dataset . Since we do not distinguish between different entity types in our FoS hierarchy graph, we process the SciERC dataset to unify all entity types and transform the original named entity recognition task into a more simple entity extraction task. Additionally, we only use the Hyponym-of relationship to extract hierarchical relations. Finally, we experiment with BERT , SciBERT , SPECTER2 , and SciNCL as base models.

The evaluation results for PL-Marker fine-tuning are shown in Table 1. Based on these results, we select the SciBERT-based PL-Marker models to extract entities and relations from our corpus of NLP-related research articles, resulting in large sets of entities and relations. To resolve duplicate entities, we use a rule-based approach that recognizes synonyms by unifying special characters and extracting abbreviations of terms that appear in parentheses immediately following an entity. In order to limit the set of eligible entities and relationships to high-quality ones, we select only those that are extracted more frequently than the thresholds of tentities = 100 and trelations = 3.

Manual Correction & Construction The extracted entities and relationships are passed to domain experts for validation and correction. In this case, the authors of the present work act as domain experts. If the domain experts consider a candidate

triplet valid, it is manually inserted into the FoS hierarchy graph at the correct position. Otherwise, the candidate triplet is corrected, if possible, and only then inserted. Some candidate triples cannot be corrected since they involve out-of-domain terms, e.g., from the legal or medical field, and are, therefore, intentionally disregarded. Finally, we use GPT-4 to generate short textual descriptions for each FoS. Table 2 shows an overview of the resulting FoS hierarchy graph.

To automatically assign research publications to the corresponding FoS in the hierarchy graph, we use a two-step classification approach. In the first step, we use the fine-tuned classification model of Schopf et al. (2023). It achieves an F 1 score of 93.21, using the 82 high-level FoS of the NLP taxonomy as classes, which we use as the starting point for our hierarchy graph.
----
[042-methodology-2|E:E003|P:P042-H3-07-02|F:RELATED_WORK|SUPPORTS:METHODOLOGY]
databases encompass publications from the entire ACL Anthology and the arXiv cs.CL category, enriched with metadata from Semantic Scholar. As illustrated in Figure 1 , the preprocessing module regularly fetches new publications, classifies them, and updates our databases. Figure 2 shows the semantic search interface, allowing users to search for publications, authors, venues, and FoS using keywords via the top search bar. The central area shows retrieved publications, while relevant authors are listed on the right-hand side. Additionally, the top right corner showcases the annual publication count among the search results. On the left-hand side, users can access various filtering options, including the ability to filter by survey publications. Further, a list of FoS related to the search results is displayed at the top of the page, enabling users to navigate to dedicated FoS pages. Figure 3 shows the FoS page, featuring a brief description of the respective FoS at the top, along with statistics on the annual publication count. The top right corner showcases a relevant section of the FoS hierarchy, enabling exploration of related

fields. At the bottom of the page, users can explore and filter relevant authors and articles published on this topic. Figure 4 shows the conversational search feature. Users can pose NLP -related questions to the LLM , which generates responses utilizing knowledge obtained from retrieved publications, accompanied by reference information. To enhance usability, the web application provides clickable links to referenced papers. Additionally, users can conveniently access their conversation history on the left-hand side.

To evaluate the correctness of the FoS hierarchy graph, we conduct a user study involving ten NLP researchers at the PhD level. Participants list five NLP concepts related to their expertise while we ensure their presence in our graph. Subsequently, participants are presented with a visual representation of the constructed graph, initially showing only the first level of FoS in the hierarchy. This requires participants to expand the view by clicking to show the related FoS. Participants are then tasked with locating their provided FoS in the fewest steps possible, with each click or view extension counting as one step. Since the participants selected the FoS for the search themselves, we ensure their familiarity with the target field and related fields. We observe

their search process. Upon locating their FoS, participants evaluate the correctness of the relations utilized during their navigation and determine potential missing relations. Based on this assessment, we compute Precision, Recall, and F 1 scores, as shown in Table 4 , to evaluate the correctness of the traversed relations. Furthermore, we use Mean Absolute Percentage Error ( MAPE ) to measure the percentage of errors or extra steps that participants make as they navigate the graph to reach their target FoS . We adopt the MAPE metric as follows:

X

,

Total #Steps - Ideal #Steps

(1)

Ideal #Steps

n where n = 50 denotes the number of FoS searches over all participants. In this context, a lower score means that, on average, users were able to find their target FoS with fewer extra steps. For example, a score of zero would mean that each user was able to find their target FoS with the optimal number of steps. Table 4 shows the evaluation results that demonstrate the high quality of the FoS hierarchy graph.

Precision Recall F 1 MAPE 99.95 99.65 99.80 0.478

To evaluate the conversational search feature, we use the RAGAS framework ( Es et al. , 2024 ), focusing on the Faithfulness and the Answer Relevance of generated responses. Faithfulness evaluates if the generated answer is grounded in the given context, which is important to avoid hallucinations. Answer relevance evaluates if the generated answer actually addresses the provided question. We use GPT-4 to generate 50 random questions related to NLP , such as "Define perplexity in the context of language models" . Subsequently, we utilize GPT- 3.5 ( OpenAI , 2022 ) and GPT-4 in our conversational search pipeline described in § 3.6 to generate grounded answers from retrieved publications. Finally, we use RAGAS to evaluate the generated responses. As shown in Table 5 , both LLMs exhibit high faithfulness and answer relevance scores, indicating their ability to retrieve relevant publications from the RAG pipeline to effectively answer

Model

Faithfulness Answer Relevance gpt-3.5-turbo-0125

0.9661

0.8670

Search Systems We compare NLP-KG with other publicly accessible systems for scholarly literature search, including Google Scholar, Semantic Scholar, ORKG , NLP Explorer, and NLP Scholar. A feature comparison is shown in Table 6 .

Google Semantic

NLP

NLP

ORKG

NLP-KG

Scholar Scholar

Explorer Scholar Keyword-based Search

✓

✓

✓

✓

✓

✓ NLP specific

✗
----

### GAP
[042-gap-1,042-gap-2|E:E004|P:P042-H2-08-01|F:CONCLUSION|SUPPORTS:GAP]
This paper introduces NLP-KG , a system for search and exploration of NLP research literature. NLP-KG supports the exploration of unfamiliar fields by providing a high-quality knowledge graph of FoS in NLP and advanced retrieval features such as semantic search and filtering for survey papers. In addition, a LLM integration allows users to ask questions about the content of specific papers and unfamiliar concepts in NLP and provides answers based on knowledge found in scientific publications. Our model evaluations demonstrate strong classification and retrieval performances, making

Limitations The construction of the FoS hierarchy graph depends on the personal choices of the domain experts, which may bias the final result. The hierarchy graph may not cover all possible FoS and offers potential for discussions as domain experts have inherently different opinions. As a countermeasure, we automatically extracted entities and relations from a corpus of NLP -specific documents and aligned the opinions of domain experts during the manual construction process. We have limited the database of our system to papers published in the ACL Anthology and the arXiv cs.CL category. However, NLP research is also presented at other conferences such as AAAI, NeurIPS, ICLR, or ICML, which may not be included in our system.

Ethical Considerations NLP-KG supports the search and exploration of NLP research literature in unfamiliar fields. To enable an intuitive user experience, the application integrates LLM -based features. However, LLMs (e.g., GPT-4, used in this work) are computationally expensive and require significant compute resources. Additionally, although we aim to minimize model hallucinations by grounding the model responses in knowledge retrieved from scientific publications, the integrated LLM can nevertheless make mistakes. Therefore, users should always check important information provided by our LLM based features.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[STATUS:EMPTY]
