# 034.pdf

## Metadata
- Title: Evidence and Axial Attention Guided Document-level Relation Extraction
- Alternate Title: Jiawei Yuana,c,d , Hongyong Lengc,d,e , Yurong Qiana,c,d, , Jiaying Chena,c,d , Mengnan Maa,c,d , Shuxiang Houb Contents lists available at ScienceDirect
- Abstract: _Empty_
- Keywords: Information extraction

## Retrieval Context

### BACKGROUND
[034_background_1,034_background_2,034_gap_2|E:E001|P:P034-H2-04-01|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP]
Relation Extraction (RE) is a significant task in the area of information extraction (IE) and natural language processing (NLP), which aims at extracting semantic relations between entity pairs. This task has abundant downstream applications such as knowledge graph construction , question answering , and dialogue system . Early studies mostly centers on extracting relations in a single sentence (Lin et al., 2016; Zhang et al., 2018). However, in real-world scenarios, a significant number of relations are predicted across multiple sentences in a document. As a result, an increasing number of researchers pay more attention to the document-level relation extraction (DocRE) (Peng et al., 2017; Yao et al., 2019; Zeng et al., 2020).

Compared to sentence-level RE, document-level RE is a more challenging natural language processing task. Because, in reality, a document such as a blog or a Weibo post usually includes many entities, and these entities may have multiple mentions. And the

E-mail addresses: yjw@stu.xju.edu.cn (J. Yuan), leng@xju.edu.cn (H. Leng), qyr@xju.edu.cn (Y. Qian), Chenjy@xju.edu.cn (J. Chen), mamengnan@xju.edu.cn (M. Ma), keenyhsx@stu.xju.edu.cn (S. Hou).

0885-2308/© 2024 Elsevier Ltd. All rights are reserved, including those for text and data mining, AI training, and similar technologies.

Computer Speech & Language 90 (2025) 101728

J. Yuan et al.

relations between entity pairs often require multiple sentences to be inferred. In order to expedite the development of document-level RE, Yao et al. first propose a large-scale and general-purpose dataset: DocRED, which is widely used in various document-level RE studies, currently. Typical DocRE models encode the whole document as input, however, in most cases, a small subset of sentences is sufficient to infer the relation of an entity pair. Huang et al. (2021b) find that more than 95% instances of DocRED require no more than 3 sentences as supporting evidence. Fig. 1 shows an example (adapted from DocuNet Zhang et al., 2021) of DocRED. We can observe that sentence 1 is sufficient to infer the relation ‘‘country’’ between ‘‘ Maryland ’’ and ‘‘ U.S. ’’. The sentence serves as evidence to infer this relation. Although, the sentence 2 and 7 also appear ‘‘ Maryland ’’, it is not pertinent to this specific relation. Incorporating such not pertinent sentences into input might sometimes bring in noise to the model and be more harmful than beneficial.

The task of evidence extraction is first proposed by Yao et al. (2019) and obtains further develop in subsequent works. In particular, Huang et al. (2021a) introduce extra neural network jointly learns relation extraction and evidence prediction. Huang et al. (2021b) find that the relation can be inferred from no more than 3 sentences and they construct three heuristic rules to select evidence sentences. Xie et al. (2022) further organize the extracted evidences into a pseudo document. In order not to miss significant information in the original document, they combine the evidence information with original data to jointly extract relations. Xu et al. (2022) build a graph structure from the original document and design a path searching strategy to extract evidence sentences. However, the models mentioned above consume abundant memory to calculate the importance of each sentence for each relation triple, especially when a document contains a large number of entities and sentences.

Besides, from Fig. 1, we can also observe that it is simple to infer the intra-sentence relations, such as ( Maryland , country, U.S. ), ( Baltimore , located in, Maryland ), and ( Eldersburg , located in Maryland ), because the subject entity and object entity are present in the same sentence. By contrast, to extract the relations between ‘‘ Baltimore ’’ and ‘‘ U.S. ’’ and between ‘‘ Eldersburg ’’ and ‘‘ U.S. ’’ are difficult for a model, due to these entities distributed across different sentences and exist long-distance dependencies. To obtain entity representation, previous methods mainly center on token-level syntactic or contextual information instead of global interactions among entity pairs, ignoring the interdependency between relations within the same document. But the interdependency is beneficial, for example, based on the triples that Baltimore is located in Maryland and Maryland belongs to U.S. , we can infer that Baltimore belongs to U.S. .
----

### METHODOLOGY
[034_methodology_1|E:E003|P:P034-H3-06-01|F:METHODOLOGY|SUPPORTS:METHODOLOGY]
From Fig. 2, we can see that our framework mainly contains three parts: (1) encoder module; (2) axial attention module; (3) classification module. For the encoder module, we use a pre-trained language model encoder to obtain entity embedding, simultaneously guide its internal attention. The entity embedding is further strengthened by the axial attention module, which encodes the global interdependency information between entities. Then we adopt a bilinear classifier to obtain relation logits between each entity pair and calculate the loss. We use a balance loss to alleviate the imbalance of relation distribution for relation classification and use Kullback–Leibler (KL) Divergence loss for evidence prediction. We will delve into the specifics of each component in the upcoming sections.

𝑗 exp( 𝐦 𝐢

Considering the excellent performance of pre-trained language model (PLM, Vaswani et al. , 2017 ) in miscellaneous downstream tasks, we turn to PLM for encoding the document d . Following previous work ( Zhou et al. , 2021 ), before encoding, we insert a special marker ‘‘’’ at the before and after of each entity mention to indicate its position. Then we use PLM’s encoder to obtain the token embeddings 𝐇 ∈ R 𝑁 𝑑 × 𝐻 and the cross token attention 𝐀 ∈ R 𝑁 𝑑 × 𝑁 𝑑 as follows:

𝐇 , 𝐀 = 𝐏𝐋𝐌 ( 𝑑 )

where A is the average of the attention head in the last transformer layer ( Vaswani et al. , 2017 ). 𝑁 𝑑 is the number of tokens in 𝑑 , and the H is the embedding dimension of the PLM. We leverage the embedding of the start symbol ‘‘’’ as each entity mentions

embedding 𝐦 𝐢

(1)

𝐣 . Then, we obtain the embedding of entity 𝑒 𝑖 by adopting LogSumExp pooling ( Jia et al. , 2019 ; Zhou et al. , 2021 )

𝐣 ) .

To capture the valid context of each entity pair ( 𝑒 ℎ , 𝑒 𝑡 ) , we multiply the entity-level attention of 𝑒 ℎ and 𝑒 𝑡 based on the attention

matrix A to get its context embedding. Specifically, we have ( Zhou et al. , 2021 ):

𝒒 ( ℎ,𝑡 ) = 𝐀 ℎ ◦ 𝐀 𝑡

𝐀 ⊤

ℎ 𝐀 𝑡 𝒄 ( ℎ,𝑡 ) = 𝐇 ⊤ 𝒒 ( ℎ,𝑡 )

where ◦ represents the Hadamard product. 𝒒 ( ℎ,𝑡 ) ∈ R 𝑁 𝑑 is thus a distribution that shows the significance of each token for the entity

pair ( 𝑒 ℎ , 𝑒 𝑡 ) .

Following Zhang et al. ( 2021 ), we rely on the relevance between entities to construct an entity-level relation matrix. Specifically,

(2)

(3)

we introduce a context-based strategy which use entity-aware attention with affine transformation to compute the relevance as

follows:

𝒇 ( ℎ,𝑡 ) = 𝐖𝐇 𝒒 ( ℎ,𝑡 )

where 𝒇 ( ℎ,𝑡 ) ∈ R 𝐷 , D stands for the embedding dimension of entity-to-entity relevance. W is the learnable weight matrix.

(4)

Evidence is sentences which include significant facts for inferring the true relations between entities. Hence, the evidence retrieval is a very significant auxiliary task to relation extraction and also supplies interpretability for the model. We will describe our evidence

retrieval method in the rest of this section.

∑

∑

𝑝 ( ℎ,𝑡 )

𝑡𝑜𝑝𝑘 𝑖 ( 𝑞 ( ℎ,𝑡 )

=

)

𝑛

𝑖 𝑛 =1

is introduced for each valid relation label 𝑟 ∈  ℎ,𝑡 ⊂  . 𝑣 ( ℎ,𝑟,𝑡 )

is set to 1, if 𝑠 𝑖 ∈  𝑑 is evidence for relation triple ( 𝑒 ℎ , 𝑟, 𝑒 𝑡 ) , and

otherwise 0. Then we marginalize all valid relations and normalize the marginalized vector to obtain 𝒗 ( ℎ,𝑡 ) :

The rationale behind 𝒗 ( ℎ,𝑡 ) is that modules before the relation classifier are not clearly aware of the specific relation types. We thus

guide attention modules within the encoder to produce relation-agnostic token dependencies. Finally, to obtain the evidence-focused sentence-level embedding, we use the Kullback–Leibler (KL) Divergence loss to make the

distribution of 𝒑 ( ℎ,𝑡 ) closer to the human evidence 𝒗 ( ℎ,𝑡 ) :  𝐸𝑅 = − 𝐷 𝐾𝐿 ( 𝒗 ( ℎ,𝑡 ) ∥ 𝒑 ( ℎ,𝑡 ) )

In order to capture the global interdependency of relation triples, we propose to adopt axial attention to encode the axial neighbor information of each entity pair. Previous work ( Zhang et al. , 2021 ) use the Convolution Neural Network (CNN) to encode neighbor

(7)
----
[034_methodology_2|E:E004|P:P034-H3-06-03|F:METHODOLOGY|SUPPORTS:METHODOLOGY]
Configuration We implemented our model based on the PyTorch version of the Hugging Face’s Transformers ( Wolf et al. , 2020 ). Following prior works, we assess the performance of our model using BERT 𝑏𝑎𝑠𝑒 ( Devlin et al. , 2019 ) and RoBERTa 𝑙𝑎𝑟𝑔𝑒 ( Liu et al. , 2019 ) as the document encoder. We use the AdamW ( Ilya and Frank , 2018 ) to optimize our model with learning rate 3e − 6 and leverage a linear warmup for the initial 6% steps. The matrix size is set to 42. The most important hyperparameters are shown in Table 2 . Our models that based on BERT 𝑏𝑎𝑠𝑒 and RoBERTa 𝑙𝑎𝑟𝑔𝑒 are all trained and evaluated on a single NVIDIA GeForce RTX 3090
----

### GAP
[034_gap_1,034_objective_1,034_objective_2|E:E002|P:P034-H2-04-02|F:BACKGROUND|SUPPORTS:GAP,OBJECTIVE]
To alleviate these issues, in this work, we propose Evidence and Axial Attention Guided Relation Extraction (EAAGRE). We adopt ATLOP as the backbone, which is a Transformer-based document-level relation extraction system and frequently employed in the DocRE task. Previous evidence-enhanced DocRE models introduce additional neural network to learn evidence prediction. This practice inevitably results in memory consumption. Inspired by Ma et al. (2023), we propose directly guiding the attention extracted from the last layer of pre-trained LM encoder to make the model focus on evidence sentence. Specifically, we compute a entity-pair-specific sentence-level context embedding by summing the attention of the top-k tokens in attention weight ranking for each sentence. We consider that the rationale behind the operation is similar to the effect of evidence sentences. The sentence-level context embedding is trained to assign higher weights to evidence sentence and lower weights otherwise during training time. Then, in order to capture the global interdependency among relation triples, we reformulate the DocRE task as a classification problem at entity level. Subsequently, we construct an entity-level relation matrix based on entity-entity relevance and leverage an axial attention module on it. This module enables us to further extract the relationships that require multiple entity pairs for inferring.

> 1

- We propose EAAGRE. This model jointly considers the evidence information and the global interaction of relation triples.

- For evidence prediction, we propose directly guiding the attention of the top-k tokens for each sentence from the last layer of pre-trained language model encoder, without introducing extra trainable parameters.

- Experimental results on DocRED show that our model EAAGRE improves the performance on both relation extraction and evidence prediction compared with baseline models.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E002]

### FUTUREWORK
[034_futurework_1|E:E005|P:P034-H2-08-01|F:CONCLUSION|SUPPORTS:FUTUREWORK]
In this paper, we propose a novel method EAAGRE (Evidence and Axial Attention Guided Relation Extraction) for documentlevel relation extraction and evidence prediction on DocRED. The first step of our method is to retrieval evidence sentences. Unlike previous approaches that train an extra neural network classifier for ER, EAAGRE directly supervise the attention extracted from the last layer of pre-trained LM encoder to focus more on evidence sentences than on others. The analysis of memory efficiency shows the approach can significantly reduce the computation cost of ER. Subsequently, in order to capture the global information among multiple triples, we construct an entity-entity relation matrix and use the axial attention module to capture the interdependency information. By the experiment through entity grouping, we validate the effectiveness of axial attention module. Finally, the experiment on the DocRED dataset shows our model outperforms prior approaches and we conduct ablation studies to validate

the effectiveness of each module.

In the future, we intend to transfer the evidence knowledge gained from training EAAGRE on DocRED to other DocRE datasets

and apply our method on them.

CRediT authorship contribution statement

Jiawei Yuan: Writing – original draft, Methodology, Conceptualization. Hongyong Leng: Funding acquisition. Yurong Qian: Supervision. Jiaying Chen: Funding acquisition. Mengnan Ma: Funding acquisition. Shuxiang Hou: Funding acquisition.

Declaration of competing interest
----
