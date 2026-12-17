# 041.pdf

## Metadata
- Title: Modeling Structural Similarities between Documents for Coherence Assessment with Graph Convolutional Networks
- Alternate Title: _Empty_
- Abstract: Coherence is an important aspect of text quality, and various approaches have been applied to coherence modeling. However, existing methods solely focus on a single documents coherence patterns, ignoring the underlying correlation between documents. We investigate a GCN-based coherence model that is capable of capturing structural similarities between documents. Our model first creates a graph structure for each document, from where we mine different subgraph patterns. We then construct a heterogeneous graph for the training corpus, connecting documents based on their shared subgraphs. Finally, a GCN is applied to the heterogeneous graph to model the connectivity relationships. We evaluate our method on two tasks, assessing discourse coherence and automated essay scoring. Results show that our GCN-based model outperforms all baselines, achieving a new state-of-the-art on both tasks.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[041_background_1|E:E001|P:P041-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND]
Coherence describes the relationship between sentences that makes a group of sentences logically connected rather than just a random collection of them (Jurafsky and Martin, 2021). It is an important aspect of text quality , and its modeling has been applied in many downstream tasks, including summarization (Parveen et al., 2015; Wu and Hu, 2018), dialogue generation (Mesgar et al., 2020; Xu et al., 2021), machine translation (Xiong et al., 2019; Tan et al., 2019) and document-level text generation (Wang et al., 2021; Diao et al., 2021). Given the importance of the task, there is a long line of methods proposed for coherence modeling.

Previous models leverage linguistic features to solve the problem. For example, entity grid-based methods (Barzilay and Lapata, 2005; Elsner and Charniak, 2011) capture the entity transition between adjacent sentences of a text to model local

----- Start of picture text -----
"! "# "$
!! !# !$ !"
----- End of picture text -----

coherence; in contrast, graph-based models (Guinaudeau and Strube, 2013; Mesgar and Strube, 2015) measure coherence using the entity-graph of a document. Recently, neural network models (Li and Hovy, 2014; Li and Jurafsky, 2017; Mesgar and Strube, 2018; Xu et al., 2019b; Farag and Yannakoudakis, 2019; Moon et al., 2019; Jeon and Strube, 2020a,b; Mesgar et al., 2021) have been applied to the task due to their strength in representation learning and feature combination. Those models learn a document’s representation from word embeddings or pre-trained language models, giving significantly better performance than previous statistical methods.

However, one drawback of existing neural-based methods is that they solely focus on extracting features within a single document, ignoring the underlying correlations between documents. Coherence describes how sentences of a text connect to each other (Reinhart, 1980; Foltz et al., 1998; Schwarz, 2001). Theoretically, documents with similar connection structures should tend to have similar degrees of coherence, which can be useful prior knowledge for coherence modeling. For example, a model is more likely to accurately assess a new document’s coherence if it can refer to the labels of known documents with a similar organizational structure (see Appendix E.1 for an example).

To fill this gap, we investigate a graph-based approach to model the correlation between docu-

ments from the perspective of structural similarity. The main idea is to connect structurally similar documents through a graph and capture those connectivity relationships using Graph Convolutional Networks (GCN) (Kipf and Welling, 2017). In particular, inspired by Guinaudeau and Strube (2013), we first represent a document as a sentence graph, where nodes are sentences and two nodes will be connected if they contain semantically related nouns. Our method further converts each sentence graph into a subgraph set as it proves to be an efficient approach for measuring the topological similarity between graphs (Shervashidze et al., 2009; Kondor et al., 2009). Then, we construct a heterogeneous graph for the training corpus, containing document and subgraph nodes, based on subgraphs shared between documents. In this way, structurally-similar documents are explicitly linked through the subgraphs (shown in Figure 1). Finally, a GCN is applied to the heterogeneous graph to learn the representation of document nodes while considering the connections between them.

We evaluate our method on two benchmark tasks : assessing discourse coherence and automatic essay scoring. Experimental results show that our method significantly outperforms a baseline model that does not consider structural similarities between documents, achieving a new state-ofthe-art performance on both tasks. In addition, we provide a comprehensive comparison and detailed analysis, which empirically confirm that structural similarity information helps to mitigate the effects of uneven label distributions in datasets and improve the model’s robustness across documents with different lengths.
----

### METHODOLOGY
[041_methodology_1,041_methodology_2|E:E002|P:P041-H3-07-01|F:METHODOLOGY|SUPPORTS:METHODOLOGY]
To model the structural similarities between documents, we need to identify each document’s structure. We follow Guinaudeau and Strube (2013) to represent a document as a directed sentence graph but with some modifications in graph construction. Specifically, in our implementation, two sentences are semantically connected if there are strong semantic relations between nouns in the two sentences. We use nouns instead of entities (Guin-

audeau and Strube, 2013) because the former shows better performance than the latter in modeling semantic connection between sentences (Elsner and Charniak, 2011; Tien Nguyen and Joty, 2017).

Given a document, we use the Stanza toolkit to segment it into sentences {s 1 , s 2 , ..., sL} and recognize all nouns in each sentence. For a pair of sentences su and sv ( u < v ), we compute the similarity score for each pair of nouns from them (one noun from su and the other from sv ) and use the maximum similarity score to measure their semantic connection. The score between two nouns is obtained by calculating the cosine value of their embedding. If the maximum similarity score is greater than the preset threshold δ , then the two sentences are considered semantically connected, and we add a directed edge between them (from su to sv ). After computing all combinations of su and sv ( u < v ) in the document, we can build a directed graph containing sentences as nodes (refer to Algorithm 1 in Appendix A).

After obtaining the graph structure of documents, we represent each sentence graph as a subgraph set. The subgraph set is an efficient way to compare topological similarities between graphs , which we can employ to compare documents in terms of structure.

Graph g is a subgraph of graph G if the nodes in g can be mapped to the nodes in G and the connection relations within the two sets of nodes are the same. If the subgraph contains k nodes, we call it a k -node subgraph. In our method, we only consider subgraphs without backward edges. This

"

& #

%

! ! $ %

!

#

!"#

!$#

!%#

is because when constructing the sentence graph, we process the document from left to right and never look back. We use weakly connected and disconnected subgraphs (shown in Figure 3 ) since we empirically find they both reflect the properties of a document in terms of coherence. Given a sentence graph G i of a document d i , we first mine the contained k -node subgraphs by enumerating all combinations of k nodes and corresponding edges in G i . Subgraphs with intersentence distances greater than w are filtered out because far-distant sentences are less likely to be related. It also reduces the search space when mining subgraphs. In the retained subgraphs, two can have the same structure but only differ in node IDs. We consider them as the same subgraph since they are isomorphic in graph theory. Then, we count the frequency of each k-node subgraph and identify the isomorphic subgraphs using the pynauty tool. Consequently, a sentence graph is represented as a k-node subgraph set (refer to Algorithm 2 in Appendix A ).

A graph is an efficient way to model the correlation between items and has been used in different domains, such as knowledge graphs ( Carlson et al. , 2010 ) and social networks ( Tang and Liu , 2009 ). We build a corpus-level undirected graph (on the training dataset), named doc-subgraph graph, to explicitly connect structurally similar documents through their shared subgraphs (shown in Figure 2 ). The graph contains document nodes and subgraph nodes, and the total number of nodes is the sum of the number of documents ( N ) and the number of k-node subgraph types ( M ) mined in Section 3.2 . We design two types of edges in the graph, including edges between document and subgraph, and edges between subgraphs. We build the first type of edge if a document’s subgraph set contains a subgraph, and set its weight as the product of the subgraph’s normalized frequency in the subgraph set and the subgraph’s inverse document frequency in the corpus. The definition of inverse document
----

### GAP
[041_gap_1,041_objective_1,041_futurework_1,041_gap_2,041_futurework_2|E:E003|P:P041-H2-08-01|F:CONCLUSION|SUPPORTS:GAP,OBJECTIVE,FUTUREWORK]
In this paper, we investigated the effectiveness of structural similarity information between documents for coherence modeling. We proposed a graph-based method to connect structurally similar documents based on shared subgraphs, and model the connectivity relations with a GCN. Experiments on two benchmark tasks show that our method consistently outperforms the baseline model, achieving state-of-the-art results on both tasks.

6 Limitations

Despite showing impressive performance, our graph-based approach still has several limitations. The first one is related to the construction of the sentence graph. At present, we consider two sentences to be semantically related if they share similar nouns. But coherence can be achieved not only by describing similar entities but also by discourse (rhetorical) relations ( Jurafsky and Martin , 2021 ). So it will be an exciting direction to incorporate discourse relations into the construction of a graph. The second one is that we implemented our method using only a plain GCN. Recent work has pointed out that the original GCN can be further improved with more advanced aggregation functions ( Xu et al. , 2019a ) or attention mechanisms ( Velickovic et al. , 2018 ). So another interesting direction is to explore the benefits of more powerful graph neural networks for our method, which we leave for future study.

Acknowledgements The authors would like to thank the four anonymous reviewers for their comments. This work has been funded by the Klaus Tschira Foundation, Heidelberg, Germany. The first and second authors have been supported by a Heidelberg Institute for Theoretical Studies Ph.D. scholarship.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E003]

### FUTUREWORK
[STATUS:REDIRECTED|READ:E003]
