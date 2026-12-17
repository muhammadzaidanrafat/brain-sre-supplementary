# 057.pdf

## Metadata
- Title: Artificial Intelligence Adoption in the European Union: A Data-Driven Cluster Analysis (20212024)
- Alternate Title: _Empty_
- Abstract: The adoption of artificial intelligence by enterprises in the EU countries increased significantly between 2021 and 2024, but the recorded values were uneven and very small. This study analyzed the main characteristics of the artificial intelligence adoption process, its dynamics and patterns using principal component analysis and K-means clustering. The results highlighted a shift from using technologies for process automation to more advanced ones like natural language generation. The process was extended and gradually covered almost all business areas. The lack of relevant expertise, high costs and gaps in regulation of the development and use of artificial intelligence are the important barriers identified by 2024. The cluster analysis of EU countries highlighted the existence of two permanent clusters, one containing the leading countries and one containing the countries lagging behind, showing a large gap between them. The increasing dependence on externally developed solutions has characterized a maturing market for artificial intelligence. The equitable adoption of artificial intelligence at the level of EU countries must be based on specific workforce training, investments in infrastructure, financial incentives and, last but not least, on clear regulations. Only in this way can the gap in this area at the EU level be reduced.
- Keywords: artificial intelligence, AI adoption, AI measuring index, K-means clustering, principal component analysis

## Retrieval Context

### BACKGROUND
[057-B1,057-B2|E:E001|P:P057-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND]
Artificial intelligence (AI) is rapidly transforming industries around the world, through the businesses that continuously integrate AI technologies to enhance efficiency, innovation and decision-making. The performance achieved by some AI technologies, like in the case of large language models, seen together with the first release of ChatGPT (based on GPT3.5) in November 2022, amazed everybody. This rapid advancement of AI also presents unprecedented opportunities for economic growth and business innovation . Nowadays, every country in the world understands this enormous potential and wants to benefit from these advances.

The EU has recognized AI as a key driver of digital transformation (European Commission, 2018, 2024), but AI adoption across enterprises from EU countries remains uneven. While some countries and industries have rapidly started using AI-powered solutions, others lag due to barriers such as lack of expertise, cost constraints and regulatory uncertainty. Understanding these differences is vital for shaping policies that ensure equitable AI adoption across EU member states.

The adoption of AI is a complex process and its integration across EU countries faces several challenges. Overcoming these challenges is very important for the successful adoption and deployment of AI technologies. One primary obstacle is the considerable investment required for AI infrastructure, which includes both physical hardware and software systems. Furthermore, there is a pressing need for financial assistance to support AI research and development, alongside the establishment of educational frameworks to cultivate essential AI skills (Li, 2022; Zahidi et al., 2020). At the level of each country, this process must be implemented by enterprises and as well as the government in order to extract all the benefits for his citizens.
----

### METHODOLOGY
[057-M1|E:E004|P:P057-H2-07-01|F:METHODOLOGY|SUPPORTS:METHODOLOGY]
The data used in this paper is based on the results of the annual EU survey on ICT usage and e-commerce in enterprises organized by Eurostat ( Eurostat , 2024 ). Until 2021 there were recorded only data about how many AI technologies enterprises were used. Starting in 2021, the diversity of collected data increased. For 2022, no data regarding AI use in enterprises was recorded, but after ChatGPT was launched in November 2022, the collected data diversity regarding AI increased even more. In 2024, 157,000 of the 1.54 million enterprises in the EU were surveyed. Of the 1.54 million enterprises, approximately 83% were small enterprises, 14% were medium enterprises and 3% were large enterprises. The survey covered enterprises with at least 10 employees and self-employed persons (GE10). From an initial set of 611 collected variables within the survey, 136 were selected as directly related to the AI adoption process and used in this paper. Moreover, as the set of

collected variables changed during the years 2021, 2023 and 2024, the data were processed at the level of each year. The selected set of variables was split into many subsets, each with a specific goal. Variables with missing data at the level of each processed subset/year were eliminated from the dataset. Because some countries did not report the data on Eurostat until the end of 2024, the records for these countries with missing data at the level of a

subset/year were also eliminated from the dataset.

In order to characterize the AI adoption process within EU countries, we studied this topic using a top-down approach, first at the EU level and second at the level of the individual EU countries. This approach allowed us to identify both the commonalities and the differences in AI adoption across EU countries. A preliminary data analysis highlighted that because there are many similarities between countries situated in different regions of the EU due to their cultural, economic and historical backgrounds, groups of countries with similar characteristics regarding the AI adoption process are formed. A cluster analysis is required in this case. We ran an initial cluster analysis for finding the characteristics of clusters to determine which type of clustering analysis is adequate, in a robust manner, using principal component analysis (PCA) visualization and the following four metrics:

•

Silhouette score ( Rousseeuw , 1987 ):

where a —mean intra-cluster distance;

o b —mean nearest-cluster distance.

o

•

Statistic GAP ( Tibshirani et al. , 2001 ):

where

o W b

o o

The standard deviation of the GAP statistic is:

s k =

The optimal number of clusters is:

b − a

S =

(1)

max ( a , b )

Values closer to 1 indicate well-separated spherical clusters.

B

logW b

∑

k − logW k

(2)

B

W k —sum of intra-cluster variances for the observed data; k —sum of intra-cluster variances for the random (null) dataset; B —number of times the null reference distribution is sampled.

v

u

B

B

u

∑

∑

logW b

logW b

(3)

k

B

B

(4)

Higher GAP indicates that the clustering structure is stronger and better than random.

•

Davies–Bouldin Index ( Davies & Bouldin , 1979 ):

k

s i + s j

∑

max

(5)

k

d ij

j ̸ = i

3.

4.

where

o o

•

where k —number of clusters;

o n —total number of data points.

o S B —Between-Cluster Variance:

where

■

■

S W —Within-Cluster Variance:

o

s i —the average distance between points in cluster i and its centroid; d ij —the distance between centroids of clusters i and j .

Lower values indicate better-separated and compact clusters.

Cali´nski–Harabasz Index ( Cali´nski & Harabasz , 1974 ):

(6)

S W / ( n − k )

where x is a data point belonging to cluster C i .

Higher values indicate better-separated and compact clusters.

The results obtained indicated well-separated and relatively compact clusters (Silhouette score > 0.5, Davies–Bouldin Index ≤ 0.71, Statistic GAP ≥ 0.62, Cali´nski–Harabasz

Index ≥ 10). These findings guided us to the use of K-Means algorithm.

K-means clustering works iteratively to assign data points to k clusters based on their similarity ( MacQueen , 1967 ; Lloyd , 1982 ; Hartigan , 1975 ; Hartigan & Wong , 1979 ). The

Initialization: Select k initial cluster centroids, typically chosen randomly.

Assignment Step: Assign each data point x i to the nearest centroid c j , using a chosen

distance metric.

Update Step: Compute new centroids by taking the mean of all points assigned to

each cluster.
----
[057-M2|E:E005|P:P057-H2-07-02|F:METHODOLOGY|SUPPORTS:METHODOLOGY]
Repeat: Iterate the assignment and update steps until centroids no longer change significantly or a stopping criterion is met (e.g., a maximum number of iterations). Given a dataset X = { x 1 , x 2 , . . . , x n } with n observations, the K-means objective function

2 represents the squared Euclidean distance between data point x j and

centroid µ i .

The most commonly used distance metric in K-means is Euclidean distance, defined as:

where x and y are two data points in an m-dimensional space.

The following arguments recommend the use of the K-means algorithm ( Celebi et al. ,

2013 ; Ahmed et al. , 2020 ; Ikotun et al. , 2023 ): •

Computational efficiency: K-means is relatively fast and scales well with large datasets.

Simple and intuitive: The algorithm is straightforward in terms of understanding and

implementation. •

Scalability: Works well with large-scale datasets, making it a practical choice for clustering.

Interpretability: Results are easy to interpret, especially with well-separated clusters. The K-means algorithm assumes that clusters are convex and isotropic and it has a

series of limits that must be taken into consideration before using it:

clusters. •

Based on a fixed number of clusters—The optimum number of clusters k must be fixed

before using K-means algorithm, which can be challenging.

distorted clustering.

With a focus on the interpretability of the resulting clusters, the optimal number of clusters required by the K-means algorithm was determined as the median value of the set formed by the values identified by the four metrics presented above, to which was added the value determined by the “Elbow” method. Given the differences between the metrics and taking into account the characteristics of the clusters determined by the preliminary analysis, we preferred this approach that provides more confidence in the optimal number of clusters chosen. Considering the fact that the K-means algorithm is sensitive to the initial position of the centroids, we ran the algorithm several times, using different random seeds, to ensure the stability of the results obtained. Knowing that possible outliers can influence the clustering result, we performed an assessment of the impact of these possible values on the cluster formation process. It was found that the main structure of the clusters was maintained even when these values were eliminated. The clustering process was repeated using different subsets of variables and it was observed that the main cluster structure

remained, with small variations, almost the same.

Taking into account the characteristics of the clusters identified in the preliminary analysis, we used other algorithms, such as agglomerative clustering and spectral clustering, to identify the existing cluster structure and we obtained results that presented only small variations compared to the result obtained using the K-means algorithm. Finally, the main

cluster structure identified proved to be stable.
----

### GAP
[057-G1,057-G2|E:E002|P:P057-H2-06-04|F:RELATED_WORK|SUPPORTS:GAP]
such as limited AI implementation in healthcare, the absence of specific ethical frameworks and insufficient investment in AI transition. Their analysis is qualitative and covers the state of AI adoption only up to 2021, just before generative AI reaches its recent performance milestones. Moreover, as it is based on policy reports, the analysis may be biased towards an official point of view and does not take into account the perspectives of the private sector. The lack of a quantitative analysis leads to the impossibility of identifying the factors that strongly influence the process of AI adoption. The study does not measure the progress of adoption and does not provide post-2021 perspectives, showcasing the need for an updated, data-driven analysis. Key concerns emerged regarding potential job losses due to AI adoption, along with issues related to data protection and insufficient national investment strategies. Despite these challenges, opportunities exist because many citizens hold positive views on AI and numerous countries have started integrating AI into their national strategies while planning dedicated research centers. Among the attempts to discover the key factor that can stimulate the spread of AI adoption within EU countries, one study, carried out by Gualandri and Kuzior ( 2024 ), used regression and correlation analysis to determine these factors, but the results found were not significant. The main limitation of their study is the lack of concrete results. The approach used did not lead to the identification of factors influencing the adoption of AI. Most likely, the choice of the type of model or the factors analyzed were not appropriate to assess the complexity of the AI adoption process. A cross-sectional analysis only for the years 2022–2023, based on a small number of factors measured at the country level, cannot detect more complex patterns, namely latent structures or influences in the adoption of AI at the level of EU countries, which leads to the need to use alternative analytical frameworks to discover them. Other studies, like Popa ( 2024 ), were focused on other key aspects like promoting transparency regarding AI technologies and algorithms used in the public system to avoid problems caused by bias, for example, by creating a dedicated base for this purpose at EU level. The study of Popa ( 2024 ), does not address the challenges related to the adoption of AI in the private sector or in the economy in general, and does not analyze the factors that stimulate or inhibit the adoption of AI, nor the discrepancies or similarities between EU countries in the adoption process of AI. This article provides a data-driven, enterprise-level analysis of AI technologies adoption across EU countries over the period 2021–2024 and addresses a number of limitations of previous studies. By using Eurostat data for all EU countries, principal component analysis (PCA) and K-means clustering, it goes beyond a single-country focus and reveals a pronounced cross-national specialization in AI adoption strategies. While Rožman et al. ( 2023 ) highlighted internal leadership as a determinant of accelerating AI adoption, our results show that external structural conditions, such as relevant skills shortages or cost pressures, represent the determinant factors of the AI adoption intensity. Furthermore, this article updates the debate on the productivity paradox initiated by Brynjolfsson et al. ( 2018 ). Although the adoption rate of AI in EU enterprises almost doubled from 2020 to 2024, the overall adoption rate still remains low. The explanation for the lag in the correlation between the adoption rate and productivity is given by the existence of three main barriers to the adoption of AI that slow down the productivity increases. These results highlight clear mechanisms, similar to those whose effects Brynjolfsson et al. ( 2018 ) observed, but which they did not identify. Responding to the concerns of Atkinson and Collins ( 2023 ) and Mudholkar and Mudholkar ( 2024 ), we quantitively assess enterprises’ bias-checking practices. By documenting how AI use has expanded from early use in HR ( Kurniawan et al. , 2024 ) to finance, R&D and cybersecurity, this article demonstrates that the same AI potential for transforming the HR sector is now generalizing across all business functions.

2.

3.

4.

5.

As already signaled, on several occasions, with quantitative evidence of its severity and spatial distribution, the main obstacle remains the relevant skills gap, confirming the call

made by Santhosh et al. ( 2023 ) for a large-scale upskilling.
----

### OBJECTIVE
[057-O1,057-O2|E:E003|P:P057-H2-06-05|F:RELATED_WORK|SUPPORTS:OBJECTIVE]
The present paper has allowed for a better understanding of the complex effect of AI adoption on employment, highlighted by Liang ( 2024 ) and Albanesi et al. ( 2023 ). The multivariate methodological approach used in the present article overcomes the inconclusive results of the multiple linear regression approach used by Gualandri and Kuzior ( 2024 ). This approach allowed for the discovery of latent structures that a single-equation model could not have highlighted. The results of this quantitative study extend and clarify the policy-based analysis of Woszczyna and Mania ( 2023 ), Luise ( 2024 ) and Marino et al. ( 2022 ). Finally, by mapping ethical vigilance and transparency deficits, the study operationalizes Popa’s call for an EU transparency register, providing the empirical foundation on which

such a framework can be built.

The main purpose of this study is to comprehensively analyze the adoption of AI technologies by enterprises in EU countries, during the period 2021–2024. The research aimed to uncover the distinct typologies of AI adoption, identify the important factors and barriers influencing the integration of AI in business and provide information on strategies and policies that can be used to facilitate a rapid and balanced process of AI adoption across the EU. Moreover, the analysis also involved studying the differences between the adoption models of AI technologies, as well as how these models have changed over time.

To achieve this, the following objectives were set:

Investigate the adoption models of AI in EU countries by analyzing the current state of AI adoption and assessing the extent and ways in which enterprises implement AI solutions, highlighting regional disparities in adoption rates and use cases. Identify clusters of countries with similar patterns by conducting a cluster analysis based on PCA of a large number of characteristics used to evaluate the AI adoption

process and by analyzing the differences between the identified clusters.

Analyze the changes in the AI adoption process from 2021 to 2024 by tracking the changes in the scale of AI technologies use, changes in the purposes of using AI technologies and the impact of recent innovations in the field of AI on adoption rates. Identify the main barriers influencing the adoption process of AI and their dynamics by discovering the main obstacles that hinder or slow down the adoption process of AI technologies in enterprises in EU countries and analyzing the dynamics of the

perceived importance of these barriers until 2024.

Identify differentiated policies, based on the characteristics of the identified clusters, that allow the adaptation of the adoption process of AI by enterprises in EU countries

to become more efficient and equitable.
----

### FUTUREWORK
[057-F1,057-F2|E:E006|P:P057-H3-09-03|F:RESULTS|SUPPORTS:FUTUREWORK]
have shown significantly lower adoption rates of AI technologies. Between these extreme groups, one or more groups frequently appear, depending on the subject of the analysis, which are formed by countries showing adoption rates of AI technologies with intermediate values, such as the Czech Republic, Austria, Germany, Greece, Portugal or Spain. Grouping countries based on their AI adoption strategies showed that there are countries that have relied on AI technologies used for IR, while others have relied on AI used for PP, TM or PM. The existence of these differences showed that AI technology adoption strategies were carried out under the influence of country-specific policies and not unitary at the EU level and, in addition, depend on the existing ICT infrastructure and economic conditions. It is precisely the existence of these differences between countries with a high degree of adoption of AI technologies and those with a low degree of adoption that allows for the policies to be implemented in the field of AI, the digital infrastructure, and, last but not least, the incentives for investment in AI technology to become the main factors in the future acceleration of AI development and the expansion of its use in EU countries. Another observation highlighted by this study was the different dynamics of AI bias checking. As with other aspects analyzed, countries showed significant differences in the attention paid to bias checking. Countries in the leading group in the adoption of AI technologies, such as Denmark and Belgium, were also leaders in this case. Analyzing the data at the EU country level, it can be concluded that bias checking becomes important, not at early levels of adoption of AI technologies, but after a threshold is exceeded from which the negative effects of bias become visible. Regarding the way in which the checking is carried out depending on the source of origin of AI technologies, a preference for bias checking was observed, especially in the case of externally developed AI systems. A possible explanation is that the enterprises perceived the externally developed AI solutions as being more susceptible to bias than the internally developed models. The lack of a clear legal framework regulating the ethical practices for the development of AI technologies, specifically a set of minimum standards to ensure the fairness and transparency of AI,

becomes evident.

The cluster analysis of the AI adoption level in EU countries identified three distinct clusters: countries with a high level of AI adoption, lagging countries with a low level of AI adoption and niche-focused countries which adopted specialized AI. Each of the clusters presents different challenges and requires tailored digital policy and strategic interventions to accelerate AI adoption. Specific recommendations for each cluster are presented below:

•

Countries with a high level of AI adoption. This cluster includes countries with a broad and advanced integration of AI across all sectors, such as Denmark, Finland, Belgium, the Netherlands or Sweden. Recommended policies for this group aim to maintain the gained advantage and address advanced challenges to further stimulate innovation: Continuous development of highly specialized AI skills and attracting talent globally. The shortage of highly specialized skills in leading AI fields occurs even in their case. Ensuring a permanent resource of expertise to support innovation is achieved by funding advanced AI degree programs at national level, which certify AI professionals and by facilitating partnerships between industry and

academics for the continuous improvement of relevant high skills.

Investment in R&D and in the creation of environments for testing innovations. To translate this into reality, it is necessary to apply policies that balance innovation with AI regulation and control. Recommended measures include increasing funding for AI research and development and creating specialized regulatory testing environments for emerging AI solutions. Countries with high levels of AI adoption should continue to push the boundaries by supporting experimental AI projects in cutting-edge areas. Creating controlled environments with relaxed

sandbox regulations allows companies to test their innovations under supervision,

while also contributing to the development of better future regulations.

Improving AI governance and ethical frameworks. As AI is already widely adopted in these countries, the next logical step is to increase regulatory clarity on data privacy, AI ethics and risk management. It is recommended to update national AI strategies by including robust ethical guidelines and clear standards on transparency, safety and responsibility in AI. An example would be the implementation and popularization of mandatory guidance on algorithmic transparency and bias mitigation to help companies innovate with confidence, while ensuring

public trust in AI systems.
----
