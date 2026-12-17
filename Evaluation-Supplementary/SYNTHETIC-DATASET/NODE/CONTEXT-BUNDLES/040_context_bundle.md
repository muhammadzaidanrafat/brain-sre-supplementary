# 040.pdf

## Metadata
- Title: Margin-based Parallel Corpus Mining with Multilingual Sentence Embeddings
- Alternate Title: _Empty_
- Abstract: Machine translation is highly sensitive to the size and quality of the training data, which has led to an increasing interest in collecting and filtering large parallel corpora. In this paper, we propose a new method for this task based on multilingual sentence embeddings. In contrast to previous approaches, which rely on nearest neighbor retrieval with a hard threshold over cosine similarity, our proposed method accounts for the scale inconsistencies of this measure, considering the margin between a given sentence pair and its closest candidates instead. Our experiments show large improvements over existing methods. We outperform the best results on the BUCC mining task and the UN reconstruction task by more than 10 F1 and 30 precision points, respectively. Filtering the EnglishGerman ParaCrawl corpus with our approach, we obtain 31.2 BLEU points on newstest2014, an improvement of more than one point over
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[040-background-1,040-methodology-1,040-gap-1,040-methodology-2,040-gap-2|E:E001|P:P040-H2-01-03|F:UNKNOWN|SUPPORTS:BACKGROUND,METHODOLOGY,GAP]
The multilingual encoder can be used to mine parallel sentences by taking the nearest neighbor of each source sentence in the target side according to cosine similarity, and filtering those below a fixed threshold. While this approach has been reported to be competitive , we argue that it suffers from the scale of cosine similarity not being globally consistent across different sentences. For instance, Table 1 shows an example where an incorrectly aligned sentence pair has a larger cosine similarity than a correctly aligned one, thus making it impossible to filter it through a fixed threshold. In that case, all four nearest neighbors have equally high values. In contrast, for example B, there is a big gap between the nearest neighbor and its other candidates. As such, we argue that the margin between the similarity of a given candidate and that of its k nearest neighbors is a better indicator of the strength of the alignment. We next describe our scoring method inspired by this idea in Section 3.1, and discuss our candidate generation and filtering strategy in Section 3.2.

> 3Note that, even if cosine similarity is normalized in the (-1, 1) range, it is still susceptible to concentrate around different values.

> 4As a downside, this approach will penalize sentences with many paraphrases in the corpus. While possible, we argue that such cases rarely happen in practice and, even when they do, filtering them is unlikely to cause any major harm.

----- Start of picture text -----
ENCODER DECODER
sent emb y1 y2 </s>
max pooling softmax softmax … softmax
BiLSTM BiLSTM … BiLSTM W LSTM LSTM … LSTM
BPE emb BPE emb … BPE emb sent BPE Lid sent BPE Lid … sent BPE Lid
x1 x2 </s> <s> y1 yn
----- End of picture text -----

We consider the margin between the cosine of a given candidate and the average cosine of its k nearest neighbors in both directions as follows:

where NNk(x) denotes the k nearest neighbors of x in the other language excluding duplicates, and analogously for NNk(y). We explore the following variants of this general definition:

- Absolute (margin(a, b) = a): Ignoring the average. This is equivalent to cosine similarity and thus our baseline.

- Distance (margin(a, b) = a − b): Subtracting the average cosine similarity from that of the given candidate. This is proportional to the CSLS score , which was originally motivated to mitigate the hubness problem on Bilingual Lexicon Induction (BLI) over cross-lingual word embeddings.

- Ratio (margin(a, b) = ab[):][The][ratio][be-] tween the candidate and the average cosine of its nearest neighbors in both directions.

When mining parallel sentences, we explore the following strategies to generate candidates:

> 5Unless otherwise indicated, we use k = 4.

6 While our work is motivated by thresholding, which is not used in BLI, this connection points out a related problem that our approach also addresses: even when the source sentence is fixed, the potentially different scales of its target candidates might also affect their relative ranking, which ultimately causes the hubness problem. Thanks to its bidirectional nature, our proposed scoring method penalizes target sentences with overall high cosine similarities, so it can learn better alignments that account for this factor.

- Forward: Each source sentence is aligned with exactly one best scoring target sentence. Some target sentences may be aligned with multiple source sentences or with none.

- Backward: Equivalent to the forward strategy, but going in the opposite direction.

- Intersection of forward and backward candidates, which discards sentences with inconsistent alignments.

- Max. score: Combination of forward and backward candidates that, instead of discarding all inconsistent alignments, it selects those with the highest score.

These candidates are then sorted according to their margin scores, and a threshold is applied. This can be either optimized on the development data, or adjusted to obtain the desired corpus size.

We next present our results on the BUCC mining task, UN corpus reconstruction, and machine translation over filtered ParaCrawl. All experiments use an English/French/Spanish/German multilingual encoder trained on Europarl v7 for 10 epochs. To cover all languages in BUCC, we use a separate English/French/Russian/Chinese model trained on the UN corpus for 4 epochs.

The shared task of the workshop on Building and Using Comparable Corpora (BUCC) is a wellestablished evaluation framework for bitext mining (Zweigenbaum et al., 2017, 2018). The task is

> 7For efficiency, only the k nearest neighbors over cosine similarity are considered, where the neighborhood size k is the same as that used for the margin-based scoring.

EN-FR

Func. Retrieval P R F1 P R F1
----

### METHODOLOGY
[STATUS:REDIRECTED|READ:E001]

### GAP
[STATUS:REDIRECTED|READ:E001]

### OBJECTIVE
[STATUS:EMPTY]

### FUTUREWORK
[STATUS:EMPTY]
