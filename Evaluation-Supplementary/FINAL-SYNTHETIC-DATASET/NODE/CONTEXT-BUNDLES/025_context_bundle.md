# 025.pdf

## Metadata
- Title: Remote Control of Greenhouse Vegetable Production with Artificial IntelligenceGreenhouse Climate, Irrigation, and Crop Production
- Alternate Title: _Empty_
- Abstract: The global population is increasing rapidly, together with the demand for healthy fresh food. The greenhouse industry can play an important role, but encounters di ﬃ culties ﬁnding skilled sta ﬀ to manage crop production. Artiﬁcial intelligence (AI) has reached breakthroughs in several areas, however, not yet in horticulture. An international competition on autonomous greenhouses aimed to combine horticultural expertise with AI to make breakthroughs in fresh food production with fewer resources. Five international teams, consisting of scientists, professionals, and students with di ﬀ erent backgrounds in horticulture and AI, participated in a greenhouse growing experiment. Each team had a 96 m 2 modern greenhouse compartment to grow a cucumber crop remotely during a 4-month-period. Each compartment was equipped with standard actuators (heating, ventilation, screening, lighting, fogging, CO 2 supply, water and nutrient supply). Control setpoints were remotely determined by teams using their own AI algorithms. Actuators were operated by a process computer. Di ﬀ erent sensors continuously collected measurements. Setpoints and measurements were exchanged via a digital interface. Achievements in AI-controlled compartments were compared with a manually operated reference. Detailed results on cucumber yield, resource use, and net proﬁt obtained by teams are explained in this paper. We can conclude that in general AI performed well in controlling a greenhouse. One team outperformed the manually-grown reference.
- Keywords: artificial intelligence, sensors, resource use efficiency, crop production, indoor farming

## Retrieval Context

### BACKGROUND
[025_background_1,025_gap_1,025_background_2|E:E001|P:P025-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP]
The global population is increasing rapidly together with the demand for healthy fresh food . The greenhouse industry can play an important role providing fresh food, such as fruits and vegetables being high in vitamins and minerals. Greenhouses allow a high crop production per area combined with a high water use efficiency per unit of produce . Worldwide, the area of greenhouse production is increasing . However, the greenhouse industry encounters difficulties finding enough skilled labor to manage crop production . A crop manager must have a high level of knowledge and experience in order to control crop growth. As farms become larger, monitoring all details of the various greenhouse compartments becomes more demanding. Moreover, resources (water, fossil energy) are becoming scarcer, which causes an urgent need for maximum resource efficiency.

A greenhouse protects the crop from outside influences, such as rain, wind, low temperatures, or pests. A modern high-tech greenhouse is equipped with active control of actuators (e.g., heating, lighting, irrigation) in order to create a favorable growing climate. Of course, this comes at the cost of resource consumption (e.g., fuel, electricity, water). A grower determines the climate and

irrigation strategy and defines the setpoints for all climate and irrigation parameters. Actuators are operated based on the setpoints, and sensors give feedback on measured data for the control loop. Automated greenhouse climate control algorithms have already been developed decades ago [5–12]. Today, modern high-tech greenhouses are equipped with process computers, which are able to control greenhouse actuators based on the setpoints manually set by the grower.

In order to add more automated control, various greenhouse climate and crop models have been developed. An overview of today’s greenhouse climate models is given in a previous study . An overview of greenhouse crop models and modelling approaches are given in other studies . Dynamic greenhouse climate models and dynamic crop models have been used to determine setpoints automatically and take over the decision of the grower. If climate and crop simulation models are combined and connected to the sensors and actuators of a greenhouse, greenhouse climate and crop growth can be controlled by automated algorithms. Such experiments have been conducted successfully with tomato and sweet pepper in The Netherlands . In this experiment, outside weather conditions and weather forecasts were used for climate simulations. Crop growth simulations were carried out along with the cropping cycle to predict further crop growth and development for different sets of setpoints. The optimum set was then applied in the greenhouse automatically. The computations were repeated every day, and in this way, crops were grown with an optimum control strategy. Other experiments with tomato have previously been conducted .

Another way to take over parts of the decisions of a grower is to use machine learning algorithms for greenhouse climate control . Diverse methods have been applied in research, such as K-algorithms , Bayesian networks , support vector machines regression [24–26], neural networks [27–34], reinforcement learning , or genetic algorithms [36–38]. However, to our knowledge machine learning has not been used yet to control climate and irrigation and make crop management decisions for growing a greenhouse crop autonomously during a longer period with yield levels comparable to commercial practice.

On the other hand, the use of artificial intelligence (AI) has reached major breakthroughs in several areas of daily life and society, such as medical applications , autonomous cars , or robotics . AI algorithms have been shown to outperform humans in complex decisions, e.g., checkers , chess , and go . It is obvious to use AI also for agricultural purposes .
----

### METHODOLOGY
[025_methodology_1,025_objective_1,025_methodology_2,025_objective_2|E:E002|P:P025-H2-05-02|F:BACKGROUND|SUPPORTS:METHODOLOGY,OBJECTIVE]
In order to combine the use of modern AI algorithms and greenhouse climate, irrigation, and crop growth control, in 2018 an international challenge on “autonomous greenhouses” was conducted at the high-tech research greenhouses of Wageningen University and Research in cooperation with five multi-disciplinary international teams. The challenge aimed at combining horticultural expertise with AI to make breakthroughs in fresh food production with fewer resources. The experiment was set-up with the goal of benchmarking the use of state-of-the-art AI algorithms for cucumber production. In the experiment existing commercial greenhouse equipment (actuators), standard sensors for measurement and control, and a standard commercial process computer were combined with the latest AI technology in order to maximize net profit and minimize resource use, while controlling greenhouse crop growing remotely. The goal of this paper is to describe the results obtained by teams concerning net profit and resource use, to analyze differences in climate and crop growing strategies used, and to investigate which lessons can be learned from the results for the future, in terms of optimizing crop yields and net profit.

Six identical greenhouse compartments were available for the cucumber growing experiment. Each compartment was equipped with standard actuators, also available in commercial high-tech greenhouses (Figure 1). Two pipe heating systems, a rail pipe heating on the floor, and a pipe heating on crop height (peak capacity 180 and 30 W/m respectively), were available, both controllable by different

setpoints. Continuous roof ventilation (ventilation area of 0.3 m opening per m greenhouse, equipped with anti-thrips netting), two types of inside moveable screens (LUXOUS 1547 D FR energy screen and OBSCURA 9950 FR W light blocking screen, Ludvig Svenssion, Sweden), a high-pressure-sodium artificial lighting system (capacity of 187 µmol/m /s), a fogging system (maximum capacity of 330 g/m /h), and CO2 supply (maximum capacity 15 g/m /h) were available. Plants were grown in rockwool substrate cubes and placed on rockwool substrate slabs; the plant-substrate system was then located on hanging gutters. Irrigation water and nutrients were supplied with drippers operated by a valve. The surplus of the nutrient solution (drain) was recollected in the hanging gutter in a closed loop system.

Five teams (Sonoma, iGrow, deepgreens, The Croperators, AiCU) were able to control the operation of all actuators remotely based on their own AI algorithm. A sixth greenhouse compartment was controlled by Dutch growers and served as a reference (growers = reference). Competing teams used their own AI algorithms to determine the climate and irrigation control setpoints, such as minimum rail pipe temperature ([◦] C), minimum crop pipe temperature ([◦] C), heating temperature ([◦] C), ventilation temperature ([◦] C), minimum ventilation opening (%), humidity deficit setpoint (g/m ), energy screen position (0–100%), blackout screen position (0–100%), artificial illumination (0% or 100%), CO2 concentration (ppm), and time between last and next irrigation turn (min). Setpoints were sent via a digital interface (LetsGrow.com) to a central climate process computer (IISI, Hoogendoorn, The Netherlands), which then operated the actuators accordingly (Figure 2). A nutrient solution for fertigation was prepared by a central fertigation computer and then stored in a buffer tank per compartment before being provided to the crop with drippers. The composition, concentration (EC), and pH of the nutrient solution was determined by the teams. Based on detailed chemical analysis of
----

### GAP
[025_gap_2|E:E003|P:P025-H3-08-04|F:RESULTS|SUPPORTS:GAP]
time indoor climate, and data from the additional sensors of the team, and generated as an output the ideal climate trajectories, aiming at meeting the daily targets. The bottom layer was the actual operative section, meant to deﬁne the setpoints in order to reach the optimal climate proﬁler. Unlike the other teams The Croperators measured crop fresh weight with a weighing gutter, estimated fruit weight, and incorporated these data along with 24 h climate data into their algorithm. Data from the plant-based monitoring system of a previous study [ 28 ] were also included, as suggested in literature by di ﬀ erent authors [ 28 , 54 , 63 , 64 ]. The teams integrated expert policy into their AI approach in a uniﬁed framework. Decisions regarding the climate and irrigation control strategies were taken autonomously in di ﬀ erent time intervals by the learning algorithms, whereas the additional expert agents corrected for extremes. Despite the available results on crop responses, crop-related decisions, such as leaf pruning strategy for all teams, except The Croperators, were determined by expert policies and not by the algorithms. Artiﬁcial datasets were initially generated with the available climate and crop models and enabled the development of the elementary framework. The predictive and prescriptive power of the algorithms depended partly on the training datasets, and may have restricted algorithms in making early-season crop management decisions. Algorithms capture information present in the data, and the limited variation among the attributes in the training datasets may have a ﬀ ected the performance of the algorithms in the beginning of the experimental period [ 65 ]. However, the idea of the experiment was that over the course of the season, the AI algorithms would be improved on the basis of provided management decisions and their e ﬀ ects on greenhouse climate and crop production. As could be observed, towards the end of the growing period, all algorithms indeed managed to establish a favorable greenhouse climate.

Next to the standard sensors, teams used additional sensors (data not shown). We did not see a correlation of overall yield and net proﬁt results obtained by the teams with the type and number of additional sensors used. Team Sonoma only used an additional leaf wetness sensor for their AI algorithm and obtained the overall best results. The good result was, however, satisfactorily explained by the high light integral and CO 2 concentration. At the beginning of the experiment they also installed 8 RGB cameras. However, the images from these cameras were not used in the AI algorithm. Team iGrow did not install any additional sensors but was able to come close to performance of the reference. The Croperators installed the highest number of additional sensors. They installed several crop related sensors, such as a weighing gutter to determine crop transpiration (by measuring crop and substrate weight), and other sensors to monitor crop temperature, stem diameter, and crop sap ﬂow meters. All the additional information from the other sensors did not seem to give them an obvious advantage concerning the end result. Therefore, no clear correlation of overall performance of teams can be made with the type and number of additional sensors used. However, since in this experiment important crop performance information was still obtained by manual counting and measuring, we cannot conclude that additional sensors may not be useful in the future. It might be that AI control of crops in greenhouses can substantially be improved by a dedicated choice of robust sensors giving direct information on crop performance, instead of indirect information on aerial or root zone environment of the crop (climate and irrigation). Automated information on crop growth parameters (stem elongation, fruit development time, leaves formation rate, cumulative number of leaves), now manually obtained by the greenhouse workers, would be essential.
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E002]

### FUTUREWORK
[025_futurework_1,025_futurework_2|E:E004|P:P025-H2-09-01|F:CONCLUSION|SUPPORTS:FUTUREWORK]
The ﬁrst successful benchmark experiment on remote control of greenhouse cucumber production with the use of state-of-the-art artiﬁcial intelligence algorithms has been carried out. We showed that AI algorithms can compete with experienced manual growers and can even outperform them.

However, more developments towards robustness, scalability, and generalization of algorithms will be essential. For the development of new AI algorithms, a large and complete set of training data with a wide range of variations will be needed. We have shown that artiﬁcial training data do provide a ﬁrst step when real training data is lacking. However, current artiﬁcial data do not cover all aspects (e.g., pest and diseases) and provide only a limited description of the actual crop management. To make the step towards a real “autonomous greenhouse”, it would be required to automate crop registrations and obtain automated data on pest and diseases. Next to that, it might be helpful to explore how manual labor in the greenhouses can be automated or robotized. In the meantime, AI has a ﬃ rmed that a combination of high amount of light, temperature, and CO 2 at the right moments during the production process are essential to obtain high proﬁts in an autumn cucumber crop cycle. Analyses showed that this strategy would have paid o ﬀ even more at high plant densities. Manual growers can apply the lessons learned directly to their daily practice, even without AI. AI-assisted or -managed greenhouse production can potentially improve crop production in locations where knowledge is limited, possibly also in greenhouses operated by highly skilled personnel. The technical make-up of the greenhouse has to meet certain minimum criteria to enable this. For example, sensor and communication facilities have to be in place, the greenhouse construction and installations should enable interventions, and fertigation and crop protections should meet minimum standards. Further development will be needed to make AI a full alternative for the top grower-skills that are nowadays required for (near)-optimal greenhouse production.

Supplementary Materials: Data collected in this research is available on https: // / 10.4121 / uuid:e4987a7b- 04dd-4c89-9b18-883aad30ba9a .

Author Contributions: Conceptualization, S.H.; methodology, F.d.Z., A.E., I.R.; software, F.d.Z., A.E., I.R., A.P.; validation, F.d.Z., A.E.; formal analysis, F.d.Z., A.E., I.R., A.P.; investigation, F.d.Z., A.E., I.R.; resources, S.H.; data curation, F.d.Z., I.R.; writing—original draft preparation, S.H.; writing—review and editing, F.d.Z., A.E., I.R., A.P.; visualization, I.R., A.P.; supervision, S.H.; project administration, S.H.; funding acquisition, S.H.

Funding: This organization of the international challenge has been funded by Tencent and David Wallerstein (CXO, Tencent).

Acknowledgments: The study has been supported by LetsGrow.com by creating the digital interface (API) used to exchange data between teams and the greenhouse. We would like to thank our colleagues of our greenhouse facility who carried out the crop management (workers). We also would like to thank all teams and individual team members participating in this challenge.

Conﬂicts of Interest: The authors declare no conﬂict of interest. The funders had no role in the design of the study; in the collection, analyses, or interpretation of data; in the writing of the manuscript, or in the decision to publish the results.

Appendix A

Figure A1. Young cucumber crop planted in the six greenhouse compartments, pictures of di ﬀ erent stem densities chosen by teams: ( a ) iGrow; ( b ) deepgreens; ( c ) AiCU; ( d ) Sonoma; ( e ) Reference; ( f ) The Croperators.

(d)

(b)

(c)

(e)

(f)

Figure A2. Cucumber crop after 1 month, pictures of di ﬀ erent compartments of teams: ( a ) iGrow;

(b)

(e)

(d)

(c)

(f)

Figure A3. Cucumber crop after 4 months, pictures of di ﬀ erent compartments of teams: ( a ) iGrow;

(a)

(d)

(c)

(b)

(e)

(f)

Cucumbers harvested, pictures of fruits from di ﬀ erent compartments of teams: ( a ) The Croperators; ( b ) Sonoma; ( c ) AiCU; ( d ) Reference; ( e ) deepgreens; ( f ) iGrow.

0 Aug/18

Sep

Oct

Nov

0 Aug/18

Sep

Oct

Nov

Dec

0 Aug/18

Sep

Oct

Nov

Dec

( e )

0 Aug/18

Sep

Oct

Nov

0 Aug/18

Sep

Oct

Nov

Dec

0 Aug/18

Sep

Oct

Nov

Dec ( f )

Figure A5. Validation results of modeled and realized crop production using realized climate setpoints and crop management strategies as input for model simulation for 5 teams: ( a ) iGrow, ( b ) deepgreens,

2.

3.

Greenhouse Grower.

5.

6.

7.

9.

10.

11.

12.

13.

14.

15.

16.

17.

18.

19.

20.

21.

22.
----
