# 045.pdf

## Metadata
- Title: Scientific document processing: challenges for modern learning methods
- Alternate Title: _Empty_
- Abstract: Neural network models enjoy success on language tasks related to Web documents, including news and Wikipedia articles. However, the characteristics of scientiﬁc publications pose speciﬁc challenges that have yet to be satisfactorily addressed: the discourse structure of scientiﬁc documents crucial in scholarly document processing (SDP) tasks, the interconnected nature of scientiﬁc documents, and their multimodal nature. We survey modern neural network learning methods that tackle these challenges: those that can model discourse structure and their interconnectivity and use their multimodal nature. We also highlight efforts to collect large-scale datasets and tools developed to enable effective deep learning deployment for SDP. We conclude with a discussion on upcoming trends and recommend future directions for pursuing neural natural language processing approaches for SDP.
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[doc045_background_1,doc045_methodology_1,doc045_gap_1,doc045_objective_1,doc045_background_2,doc045_gap_2,doc045_objective_2|E:E001|P:P045-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,METHODOLOGY,GAP,OBJECTIVE]
A large number of scientific articles are published everyday, making it challenging for researchers to stay abreast of current developments in their fields. In biomedicine alone, researchers publish a new article every 2 min on average, resulting in more than a million publications per year . Thismakesitdifficultforresearcherstofindandreadpublications, and synthesize and summarize them. Automated ways to help them in their daily activities are necessary. Automatic

Abhinav Ramesh Kashyap and Yajing Yang contributed equally.

This work was partially funded by the Singapore Ministry of Education’s grant entitled “Scholarly Document Information Extraction” (MOE T1 251RES20237).

B Abhinav Ramesh Kashyap

abhinavkashyap@asus.com; abhinav@comp.nus.edu.sg

- B Yajing Yang yajing.yang@u.nus.edu

Min-Yen Kan kanmy@comp.nus.edu.sg

scientific document processing (SDP) is such an avenue that it can enhance and simplify research tasks. For example, SDP-enabled digital libraries, such as Semantic Scholar and Aminer, equip researchers with tools that search and filter papers, track citation counts, extract figures, tables, and equations, among other functions.

The current wave of modern neural network methods has enabled useful applications such as automatic summarization , the extraction of figures, tables and mathematical equations , and the recommendation of articles based on user interests . It is natural to bring such advances to SDP, but so far the peculiarities of scientific publications have challenged conventional neural network models. For example, long short-term memory networks (LSTMs) , which are widely used, can process only a few hundred words at once, while scientific publications are much longer. This requires innovations in neural network architectures to enable the processing of longer text . Similar innovations are required to consider the hierarchical discourse structure of scientific documents (Sect. 2). Given these challenges offered by scientific document processing, can researchers reinvent modern methods to handle these peculiarities?

- 1 ASUS Intelligent Cloud Services (AICS), Singapore, Singapore

- 2 School of Computing, National University of Singapore, Computing 1, 13 Computing Drive, Singapore 11741, Singapore

A. Ramesh Kashyap et al.

connected nature of scientific documents for neural network processing. Multimodality forms a final challenge, as neural methods currently handle non-textual modalities poorly

New methods and strategies to deal with the unconventional setting present in SDP have been on the rise. This warrants a literature survey to better understand the challenges and opportunities offered by SDP and the techniques developed to address them. Here, we synthesize the different challenges posed by SDP for neural networks, concluding each challenge with a representative rhetorical question.

First, scientific documents from STEM (science, technology, engineering, and mathematics) fields follow a specific, conventionalized discourse structure . In addition to identifying the different sections of the document, applications must effectively utilize this information for SDP tasks, such assummarizingandclassifyingcitationintents,amongothers . For example, interpreting the purpose of equations is section-dependent; ones introduced in the evaluation section may explain how a work is quantitatively evaluated, but ones introduced in a method section may describe key mathematical proofs. How can we adapt vanilla neural architectures to deal with hierarchical document structure?

Second, scientific work has the intrinsic characteristic of referencing prior work through citations. Citations serve many purposes. Citations are used to acknowledge the existence of closely related works, to refer to background knowledge beyond the scope of the current work, and to compare or contrast with other works, among others. The interconnected nature of scientific documents requires combining information from multiple documents to solve tasks such as citation recommendation , paper recommendation, and summarization. However, neural networks largely consider only one sentence or paragraph at a time. How do we adapt neural networks to effectively incorporate information from multiple related documents?

Third, scientific work is rich in its multimodal representations. In many subject areas, scientific work incorporates tables, figures, and diagrams as embedded artifacts within the document itself. There are also auxiliary artifacts related to the work, inclusive of data, computer code, and other forms of attachments, that together with the manuscript provide a completescientificpackage. Howcanwerepresentandlever-

age such multimodal information to improve performance on key SDP tasks, and how do these multimodal artifacts enrich such tasks?

We provide a review of the literature that answers these questions. Our contributions can be summarized as follows.

1. We identify three specific challenges (cf. Figure 1) that SDP poses to modern neural network learning models: discourse structure (Sect. 3), citation networks (Sect. 4), and multimodal data (Sect. 5). Then we outline the techniques to adapt such methods to overcome these challenges.

2. We collate and compare recent tools, datasets, and other resources that have been contributed by the SDP community (Sect. 6), which can serve as a starting point for parties in investigating possible solutions for SDP tasks.
----

### METHODOLOGY
[STATUS:REDIRECTED|READ:E001]

### GAP
[STATUS:REDIRECTED|READ:E001]

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[doc045_futurework_1|E:E002|P:P045-H3-08-05|F:FUTUREWORK|SUPPORTS:FUTUREWORK]
To focus on the challenges in multi modality, we constrain our discussion to the representation of more than one modality. We summarize multimodal representation methods in different combinations of modalities, constraining our discussion to modalities common in scientiﬁc documents. As the textual modality is central in scientiﬁc document processing, we examine multimodal representations in which text is combined with other modalities.

Text + Figures / Tables . Figures and tables are internal artifacts commonly seen in a scholarly document, containing information not covered by the text. To generate a joint representation of texts and ﬁgures of a document, a gen-

separately and then combine the two sets of features. Anastasopoulos et al. [ 8 ] apply concatenation to fuse the textual and visual features extracted using two pretraining models. The models proposed by Lu et al. [ 117 ] and Tan and Bansal [ 170 ] are of similar structure, but fuse features differently. They consist of two single-modal networks to separately encode input text sequences and images, and a cross-modal transformer to combine modalities. Zhang et al. [ 209 ] project features from one modality to the other as cross-modal attention, and design a cross-modal transformer that models both self-attention and cross-modal attention. Li et al. [ 113 ] and Yu et al. [ 206 ] include the object tags, attributes, and relations extracted from the source image as input to ease the text–image alignment. Although they have only tested on neural images, similar methods can be applied to scientiﬁc document representation by extracting features of scientiﬁc charts, such as the data’s trend (rise and fall), minimum and maximum. Bilinear pooling, which originated in the computer vision community, is another common method for combining features of different modalities [ 172 ]. It combines every pair of multimodal input channels. However, while powerful, this results in an explosion in feature dimensionality and can result in overﬁtting and poor performance. To address this, multimodal low-rank bilinear pooling [ 57 , 96 ] targets to solve this dimensionality problem by means of a low-dimensional approximation. Furthermore, multiple attempts have been made to integrate the attention mechanism with multimodal bilinear pooling to improve representation effectiveness. For example, Kim et al. [ 95 ] introduces bilinear attention networks to ﬁnd bilinear attention distributions of a bimodal input before proceeding with low-rank bilinear pooling. Tables contain text content as cells, thus can be linearized andconcatenatedwiththetextualinputs[ 191 ]formultimodal representation. Although such a method requires no feature fusion, it neglects the 2D structure of tables. Table parsers [ 78 ] solve this problem by including the cell locations in the modeling process, but how to fuse the extracted table features and textual features effectively becomes a challenge.

Text + Layouts . Layout is an important visual component of a scientiﬁc document. As the relative positions of document components (text blocks/ﬁgures/tables) signiﬁcantly contribute to the document’s semantics, incorporating layout information improves the multimodal representation of a visually rich document. Layout information is included as a 2D position of a document component to build its representation. For example, Xu et al. [ 194 ] build a layoutaware transformer with text tokens and their 2D positions as input. To utilize the visual information, Li et al. [ 112 ] slice the document images into rows, representing text and images with their textual/visual features and positional

cross-modality encoder. Wu et al. [ 187 ] divide the documents into blocks to accommodate the various size of document components, and represent the location of the block with its top left and bottom right coordinates. They design a two-level structure to encode each block, then aggregate block-level representations, and pretrain using hierarchical objectives. For scientiﬁc documents that contains multiple pages, Pramanik et al. [ 147 ] utilize a special transformer [ 14 ] network architecture, in which the attention mechanism scales linearly with the sequence length, to encode the multimodal information. The model uses page images and page numbers as inputs, in addition to token features. The system proposed by Huang et al. [ 83 ] is an extension to [ 194 ], with an emphasis on alignment between word and image patches. It projects the patches and word tokens linearly to generate contextualized vector representations. The model is pretrained to learn cross-modal alignment between words and patches.
----
