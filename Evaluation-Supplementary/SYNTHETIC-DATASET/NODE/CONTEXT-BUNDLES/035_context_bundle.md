# 035.pdf

## Metadata
- Title: Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction
- Alternate Title: _Empty_
- Abstract: In this work, we are interested in automated methods for knowledge graph creation (KGC) from input text. Progress on large language models (LLMs) has prompted a series of recent works applying them to KGC, e.g., via zero/few-shot prompting. Despite successes on small domain-specific datasets, these models face difficulties scaling up to text common in many real-world applications. A principal issue is that, in prior methods, the KG schema has to be included in the LLM prompt to generate valid triplets larger and more complex schemas easily exceed the LLMs context window length. Furthermore, there are scenarios where a fixed pre-defined schema is not available and we would like the method to construct a high-quality KG with a succinct selfgenerated schema. To address these problems, we propose a three-phase framework named Extract-Define-Canonicalize (EDC) open information extraction followed by schema definition and post-hoc canonicalization. EDC is flexible in that it can be applied to settings where a pre-defined target schema is available and when it is not in the latter case, it constructs a schema automatically and applies selfcanonicalization. To further improve performance, we introduce a trained component that retrieves schema elements relevant to the input text this improves the LLMs extraction performance in a retrieval-augmented generationlike manner. We demonstrate on three KGC benchmarks that EDC is able to extract highquality triplets without any parameter tuning and with significantly larger schemas compared to prior works. Code for EDC is available at https //github.com/clear-nus/edc.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[035_background_1,035_methodology_1,035_gap_1,035_background_2,035_gap_2|E:E001|P:P035-H2-01-03|F:UNKNOWN|SUPPORTS:BACKGROUND,METHODOLOGY,GAP]
Knowledge Graph Construction. Traditional methods typically addressed KGC using “pipelines”, comprising subtasks like entity discovery (Žukov-Gregoriˇc et al., 2018; Martins et al., 2019), entity typing (Choi et al., 2018; Onoe and Durrett, 2020), and relation classification (Zeng et al., 2014, 2015). Thanks to advances in pre-trained generative language models (e.g., T5 and BERT), more recent works instead frame KGC as a sequence-to-sequence problem and generate relational triplets in an end-to-end manner by fine-tuning these moderately-sized language models . The success of large language models (LLMs) has pushed this paradigm further: current methods directly prompt the LLMs to generate triplets in a zero/few-shot manner. For example, ChatIE extracts triplets by framing the task as a multi-turn question-answering problem and CodeKGC approaches the task as a code generation problem. As previously mentioned, these models face difficulties scaling up to general text common in many real-world applications as the KG schema has to be included in the LLM prompt. Our EDC framework circumvents this problem by using post-hoc canonicalization (and without requiring fine-tuning of the base LLMs).

Open Information Extraction and Canonicalization. Standard (closed) information extraction requires the output triplets to follow a pre-defined schema, e.g. a list of relation or entity types to be extracted from. In contrast, open information extraction (OIE) does not have such a requirement. OIE has a long history and we refer readers who want comprehensive coverage to the excellent surveys (Liu et al., 2022; Zhou et al., 2022; Kamp et al., 2023). Recent studies have found LLMs to exhibit excellent performance on OIE tasks . However, the relational triplets extracted from OIE systems are not canonicalized; multiple semantically equivalent relations can coexist without being unified to a canonical form, causing redundancy and ambiguity in the induced open knowledge graph. An extra canonicalization step is required to standardize the triplets to make

the KGs useful for downstream applications.

Canonicalization methods differ depending on whether a target schema is available. In case a target schema is present, the task is sometimes referred to as “alignment” . For example, Putri et al. (2019) uses WordNet as side information to obtain definitions for the OIE-extracted relation phrases and a Siamese network to compare an OIE relation definition and a pre-defined relation in the target schema. In case no target schema is available, state-of-the-art methods are commonly based on clustering (Vashishth et al., 2018; Dash et al., 2020). CESI creates embeddings for the OIE relations using side information from external sources like PPDB and WordNet. However, clustering-based methods are prone to over-generalization (Kamp et al., 2023; Putri et al., 2019), e.g., CESI may put “is brother of”, “is son of”, “is main villain of”, and “was professor of” into the same relation cluster.

Compared to the existing canonicalization methods, EDC is more general; it works whether a target schema is provided or not. Instead of using static external sources like WordNet, EDC utilizes contextual and semantically-rich side information generated by LLMs. Furthermore, by allowing the LLMs to verify if a transformation can be performed (instead of solely relying on the embedding similarity), EDC alleviates the over-generalization issue faced by previous methods.

This section outlines our primary contribution: an approach to constructing knowledge graphs that leverages LLMs in a structured manner. We first detail the EDC framework followed by a description of refinement ( EDC+R ). Given input text, our goal is to extract relational triplets in a canonical form such that the resulting KGs will have minimal ambiguity and redundancy. When there is a predefined target schema, all generated triplets should conform to it. In the scenario where there is not one, the system should dynamically create one and canonicalize the triplets with respect to it.

At a high level, EDC decomposes KGC into three connected subtasks. To ground our discussion, we will use a specific input text example: “ Alan Shepard was born on Nov 18, 1923 and selected by

NASA in 1959. He was a member of the Apollo 14 crew ” and walk through each of the phases: Phase 1: Open Information Extraction: we first leverage Large Language Models (LLMs) for open information extraction. Through few-shot prompting, LLMs identify and extract relational triplets ([Subject, Relation, Object]) from input texts, independent of any specific schema. Using our example above, the prompt is:

OIE Prompt
----

### METHODOLOGY
[035_methodology_2|E:E002|P:P035-H3-06-02|F:UNKNOWN|SUPPORTS:METHODOLOGY]
The inclusion of entities and relations from both the LLM and the schema retriever provides a richer pool of candidates for the LLM, which addresses issues where the absence of entities or relations impairs the LLM’s effectiveness. By merging the entities and relations extracted in earlier phases with new findings from entity extraction and schema retrieval, the hint serves to aid the OIE by bootstrapping from the previous round. To scale EDC to large schemas, we employ a trained Schema Retriever which allows us to efficiently search schemas. The Schema Retriever works in a similar fashion to information retrieval methods based on vector spaces ( Ganguly et al. , 2015 ; Lewis et al. , 2020 ); it projects the schema components and the input text to a vector space such that cosine similarity captures the relevance between the two, i.e., how likely a schema compo-

our setting, the similarity space is different from the standard sentence embedding models where cosine similarity in the vector space captures semantic equivalence. Our Schema Retriever is a fine-tuned variant of the sentence embedding model E5-mistral-7b-instruct ( Wang et al. , 2023 ). We follow the original training methodology detailed in the paper, which involves utilizing pairs of text and their corresponding defined relations. For details, please refer to the Appendix A.3 . For a given positive text-relation pair ( t + , r + ) , we employ an

instruction template on t + to generate a new text t +

inst = “Instruct: retrieve relations that are present

in the given text \ n Query: { t + } ”.

We then finetune the embedding model to distinguish between the correct relation associated with a given text and other non-relevant relations using the InfoNCE loss. Back to our example, refinement with the schema retriever adds the following relation to the previous set: [‘Alan Shepard’, ‘selectedByNasa’, ‘1959’] . The relation ‘selectedByNasa’ is rather obscure but was specified in the target schema.

4 Experiments In this section, we describe experiments designed to evaluate the performance of EDC and EDC+R. Briefly, our results demonstrate that EDC significantly outperforms the state-of-the-art methods in both Target Alignment and Self Canonicalization settings. Refinement further improves EDC. Source code for EDC and to replicate our experiments are available in the supplementary materials, with full tables in the Appendix C .

Datasets.

We evaluate EDC using three KGC datasets:

• WebNLG ( Ferreira et al. , 2020 ): We use the test split from the semantic parsing task of WebNLG+2020 (v3.0). It contains 1165 pairs of text and triplets. The schema derived from these reference triplets encompasses 159 unique relation types.

• REBEL ( Cabot and Navigli , 2021 ): The original test partition of REBEL comprises 105,516 entries. To manage costs, we select a random sample of 1000 text-triplet pairs. This subset induces a schema with 200 distinct re-

• Wiki-NRE ( Distiawan et al. , 2019 ): From Wiki-NRE’s test split (29,619 entries), we sample 1000 text-triplet pairs, resulting in a schema with 45 unique relation types. These datasets were chosen due to their richer variety of relation types over alternatives like ADE ( Gurulingappa et al. , 2012 ) (1 relation type), SciERC ( Luan et al. , 2018 ) (7 relation types), and CoNLL04 ( Roth and Yih , 2004 ) (4 relation types) used to evaluate previous LLM-based methods ( Bi et al. , 2024 ; Wadhwa et al. , 2023 ). This diversity better mimics real-world complexity. In our experiments, we focus on extracting relations as the only schema component available across all datasets. Relations, being a foundational element of KGs, are prioritized over other components like entity or event types. However, note that EDC can be readily extended to other schema components. EDC Models.

EDC contains multiple modules that are powered by LLMs. Since the OIE module is the key upstream module that determines the semantic content captured in the KG, we tested different LLMs of different sizes including GPT- 4 ( Achiam et al. , 2023 ), GPT-3.5-turbo ( Brown et al. , 2020 ), and Mistral-7b ( Jiang et al. , 2023 ). Mistral-7b was deployed on a local workstation, whereas the GPT models were accessed via the OpenAI API. For the framework’s remaining components which required prompting, we used GPT- 3.5-turbo. In the canonicalization phase, the E5- Mistral-7b model was utilized for vector similarity searches without modifications.
----

### GAP
[STATUS:REDIRECTED|READ:E001]

### OBJECTIVE
[STATUS:EMPTY]

### FUTUREWORK
[035_futurework_1|E:E003|P:P035-H2-07-01|F:CONCLUSION|SUPPORTS:FUTUREWORK]
that EDC and EDC+R are able to extract better KGs than specialized trained models when a target schema is available and dynamically create a schema when none is provided. The scalability and versatility of EDC opens up many opportunities for applications: it allows us to automatically extract high-quality KGs from general text using large schemas like Wikidata ( Vrandeˇci´c and Krötzsch , 2014 ) and even enrich these schemas with newly discovered relations.

• We only considered schema canonicalization within the scope of this paper, it is of great interest to incorporate an entity de-duplication mechanism in the future to reduce the redundancy in the constructed KGs, e.g., via coreference resolution ( Sukthanker et al. , 2020 ). We briefly explored this approach and the preliminary results can be found in Appendix F .

• EDC’s components can be further improved to boost performance. Specifically, the schema retriever may benefit from training on more diverse and higher-quality data.

• Due to time and resource constraints, we only tested different LLMs for OIE while all the other modules of EDC rely on GPT-3.5-turbo, it will be beneficial to test the smaller opensource models’ performance on the other tasks as well.

• EDC is a costly framework, involving a large number of LLM calls. When GPT-3.5-turbo is used for all components, the cost was around 0.009 USD per example in our experiments. It is possible to have certain components replaced by smaller fine-tuned models — previous works have shown smaller language models can be fine-tuned for OIE ( Wadhwa et al. , 2023 ) and smaller BERT-based classifiers can be trained for schema canonicalization. We also explored the possibility of combining the two stages of OIE and Schema Definition in Appendix G .

• We are looking to apply EDC towards embodied AI and robotics. Specifically, KGs can

facts about humans ( Zhang and Soh , 2023 ), the task or goal ( Xie et al. , 2023 ), and the environment.

7 Ethical Considerations Artifact usage.

The datasets we used in the paper are only leveraged for research purposes and we strictly follow the corresponding licenses (e.g. WebNLG uses cc-by-nc-sa-4.0). It is to be noted that, due to the nature of the task, the datasets may inherently contain information about individuals (especially celebrities). Software and code for this paper is publicly available at https: //github.com/clear-nus/edc . Human annotators.

The two annotators (1 male and 1 female) are recruited university students. The annotators are compensated fairly and given abundant and flexible time to complete the tasks. The collection protocol is determined exempt by our institution’s IRB committee. Potential Risks.

The use of current LLMs may incur risks such as hallucinations ( Xu et al. , 2024 ) and privacy issues ( Yao et al. , 2024 ).
----
