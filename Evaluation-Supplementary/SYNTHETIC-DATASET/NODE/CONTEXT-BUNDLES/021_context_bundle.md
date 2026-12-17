# 021.pdf

## Metadata
- Title: Combining generative adversarial networks and agricultural transfer learning for weeds
- Alternate Title: _Empty_
- Abstract: _Empty_
- Keywords: _Empty_

## Retrieval Context

### BACKGROUND
[doc021_background_1,doc021_background_2|E:E001|P:P021-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND]
Nowadays, the damage caused by pests such as weeds and insects accounts for about 40% of global yield losses and is expected to increase in the coming years (European Crop Protection (ECPA), 2017). There is a tendency in the European Union policy to stimulate the reduction of plant protection products since they are often perceived as harmful for human health and the environment. To deal with this situation, automatic or robotic weed control arises as a possible solution

for increasing agricultural productivity while reducing herbicide through a more efficient selective application to weed targets (Fernandez-Quintanilla� et al., 2018; Gonzalez-deSantos et al., 2016; van Evert et al., 2017).

Within this context, advances in image classification algorithms provide an opportunity for the improvement of automatic weed control (Søgaard, 2005). The use of deep learning-based image analysis presents a relatively quick, non-invasive, and non-destructive way of controlling weeds spread. In agriculture, deep learning models are used in the

b i o s y s t e m s e n g i n e e r i n g 2 0 4 ( 2 0 2 1 ) 7 9 e8 9

detection of plant diseases and weeds identification (Mohanty et al., 2016; Reyes et al., 2015; Sladojevic et al., 2016). Convolution Neural Networks (CNNs) are currently a popular method in the agricultural domain since, theoretically, they can cope with several challenges such as inter-class similarities within a plant family and large intra-class variations in background, occlusion, pose, color, and illumination. Some of the state-of-the-art CNN architectures include: GoogLeNet Inception V3 , Inception-Resnet , ResNet and DenseNets . Besides their good classification performances, some of these networks have shown to be feasible for realtime agricultural weed control . However, in order to make deep neural networks able to discover highlevel features automatically from a dataset, massive amounts of data samples are required . This is a drawback since available datasets for precision agriculture are usually small, and do not contain enough data covering images captured at variable conditions. In addition, gathering data can be a time-consuming process that requires the work of domain experts for the labeling tasks in order to avoid misclassification or other errors (Dyrmann et al., 2016; Minervini et al., 2017).

For the problem of data scarcity, several techniques have been used by researchers to create more images based on the available datasets. The first one is the data augmentation by performing different geometric and colour transformations into the images (Barbedo, 2019; Cruz et al., 2017; Dyrmann et al., 2016; Ferentinos, 2018; Fuentes et al., 2017; Liu et al., 2018; Mohanty et al., 2016). Within this data augmentation set of techniques, images can be rotated by various angles, cropped, scaled, blurred, noised, gray-scaled, or mirrored. The second technique for overcoming data scarcity is the use of transfer learning. This technique refers to exploiting what has been learned from one problem into a different but related problem . Transfer learning has recently been applied in several agricultural applications (Espejo-Garcia et al., 2020a; Ghazi et al., 2017; Olsen et al., 2019; Suh et al., 2018; Too et al., 2019; Wang et al., 2017; Zheng et al., 2019). In all related research, authors used state-of-the-art architectures, such as Inception, VGGNets, DenseNet, Xception or ResNet to improve the performance of disease classification and weeds identification systems. In most of the cases, the accurate use of transfer learning or the relevance of the image dataset for the domain led to improvements. The third approach for addressing data scarcity is Generative Adversarial Networks (GANs) . This

method, which is obtaining promising results in several fields (Doman et al., 2020; Guan & Loew, 2019), consists of generating synthetic data based on the existing dataset. A plain GAN architecture contains two neural networks: (i) the discriminator, which tries to determine whether the data is real or fake and (ii) the generator that tries to create the data with all of the required features to trick the discriminator into thinking that the data are real. By applying this approach, a dedicated GAN would generate synthetic images that could be used in the training phase of a weeds identification system.
----

### METHODOLOGY
[doc021_methodology_1,doc021_methodology_2|E:E003|P:P021-H2-07-01|F:RESULTS|SUPPORTS:METHODOLOGY]
The ﬁrst step in the evaluated methodology was to select the best DCGAN conﬁguration for each dataset: tomato and black nightshade. To reduce the volatility of the experiments, each GAN conﬁguration was evaluated 5 times under different random seeds, and results reported the mean per conﬁguration. The same applied to the transfer learning experiments. In this case, a stratiﬁed split was also performed with 65% of the samples used for training, 15% for validation and 20% for testing.

an average FID of 86.93 around the iteration 46,000. It can be observed that all best conﬁgurations used 3  3 as kernel size. Another interesting observation is that the Adam optimisation algorithm was part of all the best systems. Regarding the rest of the factors (label smoothing, separate batches and upsampling method), there was no clear difference between using them or not.

3.1.2. Visual inspection of artiﬁcial samples at different

epochs and FIDS with best architecture After ﬁnding the conﬁguration with the lowest FID, some pictures have been generated during the training process. Figure 3 shows synthetic pictures generated at 5 different learning stages: epochs 1000, 10,000, 20,000, 30,000 and the epoch with the lowest FID value, which will be used for data augmentation in the ﬁnal weeds identiﬁcation system. As it can be observed, FID value decreased at the same time that the synthetic pictures get a more plausible representation. However, these ﬁnal representations lost some of the nuances presented in the original dataset (see Fig. 2 , ﬁrst row). Since the FID in the ﬁrst iteration was on average 656.15, the best FID (86.93) represented a ratio of 0.13. On the other hand, in comparison to the original FID (35.44), the best FID represented a ratio of 2.45.

generation Table 5 presents a ranking of the 5 best networks in terms of the FID score regarding the black nightshade dataset. The original FID computed with 100 random original images of this dataset was 45.55. Again, ideally, this should be the value where the evaluated GANs should converge in order to ﬁnd realistic artiﬁcial representations. The best conﬁguration was a combination of 3  3 kernel size, Adam as optimisation algorithm, the use of one-sided label smoothing, training with separate batches, and the use of the traditional upsampling

FID conﬁguration.

the best conﬁgurations used 3  3 as kernel size. Another interesting observation is that the four best conﬁgurations updated the discriminator in separate batches. Again, the Adam optimisation algorithm seemed to be the most suitable approach for ﬁtting the problem. Regarding label smoothing and upsampling method, there was no clear upper approach.

3.1.4. Visual inspection of artiﬁcial samples at different

epochs and FIDS with best architecture After ﬁnding the conﬁguration with the lowest FID, some pictures have been generated during the training process. Figure 4 shows synthetic pictures generated at 5 different learning stages: epochs 1000, 10,000, 20,000, 30,000, and the epoch with the lowest FID value, which will be used for data augmentation in the ﬁnal weeds identiﬁcation system. As can

Separate Batches Upsampling Method Best FID

Iteration

153.44 ± 9.83 29,500 ± 12,049

Yes

Upsampling2D 153.61 ± 4.01 39,250 ± 13,966

Yes

Yes

Conv2DTranspose 156.34 ± 9.52 28,500 ± 10,770

Yes

No

Upsampling2D

ﬁnal representations seemed to preserve more nuances and texture details than the tomato ones (see Fig. 2 ) despite that the FID values are higher. Observing the relation between some signiﬁcant iterations, the FID in the ﬁrst iteration was 582.86, while the best FID was 153.44, which represented a ratio of 0.26. On the other hand, in comparison to the original FID (45.55), the best FID represented a ratio of 3.36. It can be observed that FID value is hardly comparable among datasets.

As it was done with the GANs for generating artiﬁcial tomatoes, some samples from the PlantVillage dataset were also created for analyzing the generalisation ability of the chosen DCGAN architecture. Figure 5 shows some of these samples from 3 different classes: Tomato leaves with Bacterial Spot,

sample. Leaves showed again a fair realistic appearance; and it could be said to be slightly better than the ones generated by the previously developed GAN for synthetic tomato crops.

As it was explained in Section 2.1 , the very ﬁrst objective of this methodology was to improve the performance of a weeds identiﬁcation system. The next tables present the performance obtained by different conﬁgurations of these implemented systems. Their difference was based on which
----

### GAP
[doc021_gap_1,doc021_objective_1,doc021_gap_2,doc021_objective_2|E:E002|P:P021-H2-05-02|F:BACKGROUND|SUPPORTS:GAP,OBJECTIVE]
Among the different types of GANs, Deep Convolutional GAN (DCGAN) is one of the models that have demonstrated promising results in the past years . Some authors have proposed using different DCGAN models for image augmentation and overcoming the problem of a limited number of images in available datasets of the agricultural domain. Giuffrida et al. (2017) applied GAN to create artificial samples of Arabidopsis plants. They showed that artificial images can be used to augment the training data and reduce the absolute difference by 5.4% on leaf counting. Zhu et al. (2018) also used a conditional GAN setup to create artificial images of Arabidopsis plants, with the focus on improving leaf counting. They reported a 16.7% reduction in the absolute difference in counting when artificial images were used to augment the training data. In Arsenovic et al. (2019), they proposed a two-stage neural network architecture for realenvironment plant disease classification. They used both traditional data augmentation and GANs techniques, obtaining a final accuracy of 93.67%. Finally, in Madsen et al. (2019), a GAN-based architecture called WacGAN was used in order to generate synthetics seedlings of 9 different species. They reported a performance of 58.9% for image generation and a classification accuracy of 92.4% by using transfer learning techniques on a ResNet-101 architecture.

Although aforementioned research works have evaluated GANs and transfer learning, there is still the need for increasing the experimental results of these deep learningbased techniques into dealing with different images taken on the field under real world conditions. Additionally, GANs is a rather new field, and more exhaustive empirical works comparing several architectures and configurations in similar benchmarks are also necessary. Thus, the objective of this paper was to evaluate whether the combination of these techniques could improve, in general, more traditional techniques. The main contribution of this paper was four-fold:

1. A two-stage methodology mixing GANs and transfer learning designed to improve weeds identification in real environment images with complex backgrounds.

2. DCGANs implementation and analysis of their performance using several architectural configurations.

3. Comparison of several transfer learning approaches: Random, ImageNet, Agricultural dataset.

4. Comparison of traditional and GAN-based data augmentation techniques for weeds identification.

The rest of this paper is organised as follows: Section 2 presents the methodology proposed and the decisions about the experimental setup. Section 3 presents the results analysis, while Section 4 is dedicated into discussing the obtained

b i o s y s t e m s e n g i n e e r i n g 2 0 4 ( 2 0 2 1 ) 7 9 e8 9

results and the suitability of the methodology. Finally, Section 5 wraps up the paper with conclusions and future work.

In this paper, a methodology mixing data augmentation through GANs and agricultural transfer learning was evaluated. The assumption was that this combination with the correct configuration would obtain better performances when compared to more traditional approaches. As shown in Fig. 1, the first two steps were used to pre-train the neural network so that the resulting neural network was able to extract basic shapes (learned from ImageNet database) and agricultural features (learned from an agricultural dataset like The Plant Seedling Dataset). We hypothesise that this pre-trained neural network should be more suitable for the specific weeds identification problem.

Afterwards, it was necessary to fine-tune the neural network with the problem-specific dataset. In this part of the workflow, the use of synthetic pictures generated by DCGANs was adopted, so that the final neural network used by the weeds identification system, can train with images of greater variability. Under this methodology, it was also necessary to have a different DCGAN for each of the target classes that would be identified by the system: tomato and black nightshade.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E002]

### FUTUREWORK
[doc021_futurework_1,doc021_futurework_2|E:E004|P:P021-H2-09-01|F:CONCLUSION|SUPPORTS:FUTUREWORK]
In this work, a weeds identiﬁcation system was evaluated by using a combination of agricultural transfer learning and synthetic pictures generated by GANs. This has been achieved by using a dataset containing tomato and black nightshade pictures. The best-evaluated systems under the proposed methodology have shown promising performances between

generative models should be improved in the future. The use of new GAN-based architectures, besides the implementation of new promising practices in DCGANS, such as the use of noisy labels, will also be examined. Moreover, using new datasets, such as the DeepWeeds dataset, 5 for creating artiﬁcial images under complex real-world conditions will also be explored. Finally, the use of pre-trained agricultural networks has shown a robust performance, making this approach a promising practice in the future of precision agriculture in general and automatic weed control in speciﬁc. On the other hand, the use of pre-trained networks as feature extractors, instead of a pure weight initialisation schema, will also be studied in future research.

Declaration of competing interest

The authors declare that they have no known competing ﬁnancial interests or personal relationships that could have appeared to inﬂuence the work reported in this paper.
----
