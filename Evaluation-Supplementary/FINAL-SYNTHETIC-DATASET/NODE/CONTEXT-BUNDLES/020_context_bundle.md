# 020.pdf

## Metadata
- Title: Estimating Leaf Nitrogen Content in Corn Based on Information Fusion of Multiple-Sensor Imagery from UAV
- Alternate Title: _Empty_
- Abstract: With the rapid development of unmanned aerial vehicle (UAV) and sensor technology, UAVs that can simultaneously carry different sensors have been increasingly used to monitor nitrogen status in crops due to their ﬂexibility and adaptability. This study aimed to explore how to use the image information combined from two different sensors mounted on an UAV to evaluate leaf nitrogen content (LNC) in corn. Field experiments with corn were conducted using different nitrogen rates and cultivars at the National Precision Agriculture Research and Demonstration Base in China in 2017. Digital RGB and multispectral images were obtained synchronously by UAV in the V12, R1, and R3 growth stages of corn, respectively. A novel family of modiﬁed vegetation indices, named coverage adjusted spectral indices (CASIs (CASI VI/ ( 1 FV cover ) , where VI denotes the reference vegetation index and FV cover refers to the fraction of vegetation coverage), has been introduced to estimate LNC in corn. Thereby, typical VIs were extracted from multispectral images, which have the advantage of relatively higher spectral resolution, and FV cover was calculated by RGB images that feature higher spatial resolution. Then, the PLS (partial least squares) method was employed to investigate the relationships between LNC and the optimal set of CASIs or VIs selected by the RFA (random frog algorithm) in different corn growth stages. The analysis results indicated that whether removing soil noise or not, CASIs guaranteed a better estimation of LNC than VIs for all of the three growth stages of corn, and the usage of CASIs in the R1 stage yielded the best R 2 value of 0.59, with a RMSE (root mean square error) of 22.02 and NRMSE (normalized root mean square error) of 8.37. It was concluded that CASIs, based on the fusion of information acquired synchronously from both lower resolution multispectral and higher resolution RGB images, have a good potential for crop nitrogen monitoring by UAV. Furthermore, they could also serve as a useful way for assessing other physical and chemical parameters in further applications for crops.
- Keywords: RGB, multispectral, coverage adjusted spectral index, vegetation index, vegetation coverage

## Retrieval Context

### BACKGROUND
[020-B1,020-G1,020-B2|E:E001|P:P020-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP]
Nitrogen is a critical nutrient element for crop growth. The proper application of nitrogen fertilizer has a significant influence on final crop yield and quality. Leaf nitrogen in crop canopies is an important indicator that characterizes the nitrogen nutrition status in crops. Accurate and dynamic estimation of crop leaf nitrogen is of significance for rationally managing nitrogen fertilization .

Conventional methods for detecting crop nitrogen usually involve outdoor sampling and indoor testing, which is not only time-consuming and laborious but also destructive and lagging. With the development of spectral detection technology, non-destructive

remote sensing has become an attractive tool for crop nitrogen assessment. For regionalscale monitoring of crop nitrogen, satellite-based optical remote-sensing technology is widely used, but at a field scale it is often hindered by cloud cover and high cost . In recent years, family farms have gradually become an important mode of operation in Chinese agriculture, and there is a great demand for new technologies. As a rapidly developing technology, with the advantages of high efficiency, low cost, and convenience of use [4–6], UAVs (unmanned aerial vehicle) have begun to play an active role in agricultural field management [7–9]. The spatial resolution of UAV images can reach centimeter or even millimeter scales, which has unparalleled advantages on the field scale for diagnosing crop nitrogen nutrition in family farms. Recently, there have been many reports on crop nitrogen assessment using UAVs. Some vegetation indices (VI) and spectral bands from UAV-based multispectral imagery have been used with machine learning methods to effectively predict leaf nitrogen content (LNC) in maize , and have also been employed to evaluate the nitrogen accumulation in corn canopies, and map the spatial nitrogen variation in corn fields . UAV-based hyperspectral data with plenty of shallow bands had a good performance for evaluating LNC in the different growth stages of wheat . The combined features of vegetation coverage and VIs extracted from UAV-based RGB images could show some potential for estimating LNC in maize . In addition, UAVbased images from RGB, multispectral, and thermal sensors have been used to acquire vegetation and temperature parameters for assessing nitrogen use efficiency in crops .

It is noted that UAV images have a higher spatial resolution compared with conventional satellite images, and the problem of soil background affecting crop canopy spectra is more prominent. Knowing how to decrease the influence of soil noise as much as possible is vital to the accurate estimation of crop nitrogen by remote sensing . A few vegetation indices (VIs) have been developed to eliminate or minimize the effects of soil background. Huete et al. proposed the soil adjusted vegetation index (SAVI) to describe soil–vegetation systems, and lessen the sensitivity of vegetation indices (VIs) to soil background. Rondeaux et al. recommended the optimized SAVI (OSAVI) to increase the response to vegetation, while decreasing the variability from the soil. Due to changes of soil humidity and solar incidence angle, Major et al. suggested three modified SAVIs (SAVI2, SAVI3, and SAVI4) to alleviate the influence of soil background. In the above studies, these VIs were designed to generally decrease soil noise by adding an adjusting factor into the combination of both red and near-infrared reflectance bands, usually suitable for remote sensing images with relatively low spatial resolution or more mixed pixels. Liu et al. used three threshold methods with RGB digital images from UAV to separate wheat from soil, and then evaluate nitrogen status in wheat with RGB-based VIs. Yao et al. developed a coverage adjustment spectral index (CASI), into which fractional vegetation cover (FVcover) was introduced to monitor LNC in winter wheat with ground hyperspectral measurements under different soil backgrounds, and obtained a better accuracy of LNC estimation. In the existing reports on crop nitrogen assessment, the selected VIs are usually calculated only using the UAV images from a single sensor, even if there are multi-sensor images acquired synchronously from an aerial platform, and it is seldom considered that, in terms of the complementary advantages of different sensors in spatial and spectral resolution, the multiple-sensor images could be simultaneously applied to extract some VIs for crop nitrogen evaluation. Possibly, VIs using a fusion of information will have a better performance in assessing nitrogen status in crops.
----

### METHODOLOGY
[020-M1|E:E003|P:P020-H3-06-01|F:BACKGROUND|SUPPORTS:METHODOLOGY]
and the two cultivars (JK968 and ZD958) that are the most widely cultivated in North China were selected to sow in the 12 plots (Figure 1 ). Management procedures, such as pest management, weed control, and phosphate and potassium application in all plots

were carried out according to local practical standards.

28.8m

N2

80m

JK968

80m

ZD958

This experiment covered the three important growth stages, the V12, R1, and R3 stages of summer corn. V12 is a critical stage during corn vegetative growth, the twelfth leaf of the corn plant is fully unfolded, and the female ear begins ﬂoret differentiation in the V12 stage. R1 belongs to the transition period from vegetative growth to reproductive growth, and in this stage the ﬁlament of the female ear emerges from the bract. R3 is an important stage during corn reproductive growth, and the corn seeds turn yellow in the R3 stage [ 20 ]. In the three stages, the differences of corn canopy structure are relatively obvious and representative, which can result in different inﬂuences of the soil background

on canopy spectra.

The collections of ground samples were conducted on 7 and 18 August, and 1 September in 2017. Three representative corn plants were selected in each of the forty-eight plots, and the aboveground corn plants were collected for subsequent analysis. In laboratory conditions, the green leaves of the three corn plants from each plot were separated from

stems and de-enzymed at 105 ◦ C for 30 min, and then dried at 80 ◦ C to constant weight for chemical analysis. LNCs (g 100 g − 1 , %) for the dried leaf samples were determined by a Kjeldahl meter (Buchi B–339, FOSS, Sweden). Table 2 shows the statistics for the

measured LNC.

Max

Min

Mean

SD

CV

3.17

1.42

2.38

0.43

1.17

2.63

0.35

1.37

2.36

0.45

0.19

SD: standard deviation, CV: coefﬁcient of variation.

UAV surveys with two camera sensors collecting digital RGB and multispectral imagery were conducted under clear and cloudless weather conditions from 10:00 a.m. to 14:00 p.m. on 7 and 18 August, and 1 September in 2017. The UAV missions investigating the 48 plots were performed at a ﬂight height of 60 m and a ﬂight speed of 6 m · s − 1 , with a tilt angle of 0 ◦ for the two cameras, and a shortest interval of 2 s between imagery acquisitions. Both the front overlap and the side overlap of UAV ﬂights were set to 80%.

It has been proven that high-deﬁnition digital images can be transformed into new color spaces by HSV (hue saturation value), and it is very easy to distinguish soil from vegetation in the HSV-based images [ 21 , 22 ]. In this study, the colors (red, green, blue) of digital RGB images from the UAV were converted into hue, saturation, and value by HSV, and then threshold segmentation was used to differentiate between vegetation and soil in the images. Figure 2 shows the spatial color transformation distribution of the study area. It can be seen that after the original RGB images have been transformed by HSV two times, the soil is able to be clearly distinguished from crop vegetation in the HSV2 images. Some existing studies have demonstrated that random forest classiﬁcation (RFC) can be well adopted for medical disease classiﬁcation, habitat identiﬁcation in ecological environments, and land cover classiﬁcation based on multispectral images [ 23 – 25 ]. For the UAV multispectral images in this study, RFC was implemented to differentiate between vegetation and soil, and then created a vector including corn vegetation and soil.

Fractional vegetation coverage ( FV cover ), which refers to the percentage of vertical projection area of vegetation per ground surface area, is a critical parameter for assessing crop density and soil factor. Ground-based RGB images have been used to effectively extract vegetation coverage by methods of color transformation and threshold segmentation [ 26 , 27 ]. By comparison, UAV-based RGB images have the distinct advantages of monitoring a largescale area, as well as high spatial resolution, which facilitate the acquisition of vegetation coverage and the evaluation of crop growth in ﬁelds. In the present study, RGB images derived from UAV were converted into new image data via two HSV transformations, so as to identify background soil and corn canopy area more easily [ 21 ]. Identiﬁed corn pixels in each plot were then divided by the total number of pixels in the same plot to acquire

FV cover . Vegetation coverage is calculated as follows:

FV cover = A veg

(1)

A total
----
[020-M2|E:E004|P:P020-H3-07-03|F:RESULTS|SUPPORTS:METHODOLOGY]
Compared with satellite remote-sensing images, the low-altitude UAV images have a higher spatial resolution, and the vegetation textures in images are also more prominent, however, there is also much more soil or shadow background in UAV-based images. Lowaltitude UAV remote-sensing images are strongly affected by planting density, row distance, canopy structure, and other factors, but these factors are usually linked with the soil [ 16 , 51 ]. For instance, lower crop planting density will lead to lower vegetation coverage, and the soil background and shadow will certainly increase in images. Hence, the problem of how to alleviate the inﬂuence from soil or shadow noise must inevitably be considered in UAV applications. In previous studies, RGB images have been usually converted into HSV color space for soil and shadow detection [ 52 – 54 ]. In this study, HSV color transformation was applied for the elimination of soil and shadow background from UAV RGB images, and this indicates that it is very effective to remove soil or shadow by HSV. Particularly, HSV was consecutively used two times in this study, and the soil and shadow could be clearly identiﬁed in the HSV2 images (Figure 2 ), which may have a certain signiﬁcance for the other related studies.

Vegetation indices (VIs) derived from the combination of characteristic bands in multispectral data can highlight the properties of vegetation, and be widely used for estimating crop parameters, such as nitrogen and chlorophyll content [ 48 , 49 , 55 ]. However, VIs are usually affected by many factors, and exhibit different traits. Some have great potential for suppressing soil noise [ 16 , 34 ], and others are good at anti-saturation for vegetation spectra [ 36 , 41 ]. Therefore, effectively selecting sensitive features from VIs to assess nitrogen status should be considered [ 10 , 56 , 57 ]. In the present study, the random frog algorithm (RFA) was implemented to select a set of the sensitive features from UAV images to estimate LNC in the V12, R1, and R3 stages of corn. Among the sets of sensitive features for the three stages, the red-edge (REG) and near infrared (NIR) band features were signiﬁcantly selected for LNC estimates; the two features had also been used to predict maize LNC in an existing report [ 10 ]. In practice, REG is one of the most widely used spectral features for evaluating crop parameters [ 39 , 55 – 59 ] and NIR is also the key component for most typical VIs [ 16 , 31 – 43 ]. CASI is actually a kind of VI, just adding the parameter of vegetation cover, FV cover , to the conventional VI. Compared with VIs, CASIs had generally better correlations with LNC in this study, which is in line with a previous study [ 19 ]. The existing research has demonstrated that soil background can greatly inﬂuence the relationships between canopy spectra and N status [ 19 , 60 – 62 ]. The Addition of FV cover to the basis of VI should be a good method for eliminating the inﬂuence of soil, which should make CASI more sensitive to nitrogen status in crops. In addition, it should be noted that in this study the elimination of soil noise was applied only for UAV multispectral images with relatively low spatial resolution. Despite soil removal from multispectral images by threshold segmentation, there were still mixed pixels with soil and vegetation cover derived from UAV RGB images with higher spatial resolution; CASIs integrating VI with FV cover should be able to further eliminate some noise after removing soil noise.

4.3. Advantages and Disadvantages of UAV Data Applications

There have been some reports where UAV images from multiple sensors were simultaneously implemented to estimate crop parameters, and in these studies the images from different sensors were often used to individually extract a variety of spectral variables, then the variables were directly input into various models for evaluating crop growth status, while little attention has been paid to the application of a fusion of information from images of different sensors [ 10 , 14 , 63 ]. In this study, high-deﬁnition RGB images were used to efﬁciently extract vegetation coverage ( FV cover ) in plots, and multispectral images for the
----

### GAP
[020-F1,020-G2|E:E005|P:P020-H3-07-04|F:RESULTS|SUPPORTS:GAP,FUTUREWORK]
calculation of typical vegetation indices (VIs), then CASIs that integrate VIs with FV cover were acquired to estimate LNC in corn. CASIs can make good use of the complementary advantages from two types of UAV images, and are a simple and effective method of information fusion. In fact, it is a developing trend to use a fusion of information for crop growth assessment [ 64 ]. However, there are still some deﬁciencies that need to be improved further. Due to the inﬂuence of the shooting angles and solar-irradiance angles on low-altitude UAV, some soil and shadow could not be completely removed. The training models constructed in this study only used data in three stages of one year. Thus, further validation will be needed using data from many years or different areas in the future.
----

### OBJECTIVE
[020-O1|E:E002|P:P020-H2-05-02|F:BACKGROUND|SUPPORTS:OBJECTIVE]
The above mentioned CASI (CASI = VI/(1 + FVcover)) could decrease the influence of soil noise, and has been proved to be effective in estimating LNC in wheat, but both the VI and FVcover in CASI were calculated by ground canopy spectral measurements and digital pictures, respectively, not using UAV remote sensing images . Hence, it is worth discussing whether CASI is also adaptable to estimate LNC in corn when using UAV-based multi-sensor images, and at present little research on this has been conducted. In this study, CASI was tested to evaluate LNC in corn using UAV multi-sensor images. Digital RGB and multispectral images were acquired synchronously from UAV sensors at three growth

stages of corn. Considering that multispectral images have the advantage of relatively higher spectral resolution, and RGB images are characterized by higher spatial resolution, the two inputs, VI and FVcover, into CASI were extracted from multispectral and RGB images, respectively. Thereby, CASI could make use of the complementary advantages of different sensors in spatial and spectral resolution, and integrated the useful information from two sensors. This might be helpful to effectively assess nitrogen status in crops.

This study focuses on the potential applications of both UAV multi-sensor images and the modified vegetation index, CASI, for LNC assessment. The objectives of this study were: (i) to evaluate the potential performance of CASI for LNC estimates using UAV-based data; (ii) to compare the ability of the selected existing VI and the corresponding CASI to reduce the influence of soil noise; (iii) to provide a new concept and method reference using UAV multi-sensor images to monitor nitrogen status in crops.

In this present study, an eight-rotor electric UAV carrying digital RGB and multispectral cameras was used to collect images in the study area. A DJI-S1000+ (DJI, Guangdong, China) was chosen as the UAV flight platform, which weighs 4.4 kg, and has an automated flight control system allowing for user-defined waypoint operations and custom mission planning, a maximum flight time of 20 min, and a LiPo battery (6S, 10,000~20,000 mAh). The digital RGB imager carried by the UAV was equipped with a high-definition Cybershot DSC-QX100 camera (Sony, Minato, Tokyo, Japan) that weighs 179 g and uses an Exmor R CMOS sensor with an effective 20 megapixels. A Parrot Sequoia (Parrot, USA) multispectral camera which consists of four single-band photoreceptors with 1.2 megapixels was also mounted on the UAV; the Sequoia camera weighs 107 g and has built-in 64 GB storage and SD expansion slots. More details about the parameters of the sensors are in Table 1.

MS: multispectral, FOV: field of view, H: horizonal, V: vertical. for convenience, the 550 nm band is denoted by GRE, 660 nm RED, 735 nm REG, and 790 nm NIR in the subsequent analyses.

The experiment was conducted at the National Precision Agriculture Research Demonstration Base in 2017. The base is located in the northeast of Xiaotangshan Town, Changping District, Beijing (40 [◦] 00 [′] –40 [◦] 21 [′] N, 116 [◦] 34 [′] –117 [◦] 00 [′] E, 36 m). There is a temperate continental monsoon climate in this area, and the soil is a moist and heavy loam, with a nitrate N (NO3-N) content of 3.2–14.8 mg/kg, an ammonium nitrogen (NH4-N) content of · · 10.2–12.3 mg kg [−] , an available phosphorus content of 3.1–21.2 mg kg [−] , an effective potassium content of 86.8–120.6 mg · kg [−] , and an organic matter content of 15.8–20.2 g · kg [−] .

The experiment involved 48 plots, among which 24 plots concerned different cultivars (P) in the north and the other 24 were linked with nitrogen (N) rates in the south, each plot was 6 × 10 m, with a 1 m isolation zone (Figure 1). Eight cultivars were selected for sowing, with three repetitions for each cultivar in the northern experiment field, and among the eight cultivars: four (JK9681, JK528, JK9689, and JK665) belong to the JingKe (JK) corn family in China; two (NK718 and JNK728) are widely cultivated in Northeast China and the northern regions of North China, and have some differences in disease resistance and maturity; and another two (JD58 and XY335) are high-yielding and early-maturing varieties

in North China. For 24 plots in the north of the experiment ﬁeld, N fertilizer treatment was the conventional N rate (N2): 193 kg · ha − 1 . In the southern half of experiment ﬁeld, the 24 plots were treated with the following N rates: no nitrogen application (N0), 97 kg · ha − 1
----

### FUTUREWORK
[STATUS:REDIRECTED|READ:E005]
