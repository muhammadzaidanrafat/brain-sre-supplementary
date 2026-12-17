# 023.pdf

## Metadata
- Title: Greenhouse Irrigation Control Based on Reinforcement Learning
- Alternate Title: _Empty_
- Abstract: Precision irrigation provides a sustainable approach to enhancing water efficiency while maintaining crop productivity. This study evaluates a reinforcement learning approach, us ing the advantage actorcritic algorithm, for closed-loop irrigation control in a greenhouse environment. The reinforcement learning control is designed to regulate soil moisture near the maximum allowable depletion threshold, minimizing water use without compromising plant health. Its performance is compared against two common strategies: an onoff closed loop controller and a time-based open-loop controller. The results show that the proposed controller consistently reduces irrigation water consumption relative to both benchmarks, while adapting effectively to environmental variability and the crops increasing water demand during growth. These findings highlight the potential of reinforcement learning to achieve a more efficient balance between water conservation and crop health in controlled agricultural systems.
- Keywords: smart farming, controlled environment agriculture, advantage actor, critic, sensor-based irrigation

## Retrieval Context

### BACKGROUND
[023-background-1,023-objective-1,023-objective-2|E:E001|P:P023-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND,OBJECTIVE]
Academic Editor: Wei Wu

According to the United Nations, the global population is projected to reach 9 billion by 2050, posing significant challenges for food production and sustainable resource management . Agriculture must evolve to meet this demand while operating within the limits of increasingly scarce natural resources, particularly fresh water. In this context, greenhouse cultivation has gained prominence as a controlled-environment agriculture technique that enables higher crop yields with lower resource consumption compared to open-field farming .

One of the major resource-intensive processes in greenhouse farming is irrigation. Conventional irrigation strategies, such as time-based or manual scheduling, often result in water waste due to suboptimal soil-moisture levels, which can affect crop health and productivity. Precision irrigation is an approach that integrates sensors, data analysis, and control algorithms to enhance water-use efficiency without compromising plant growth and development. Improving water efficiency involves applying the liquid in real-time according to crop requirements. This can be achieved by controlling the root zone soil moisture between the specific thresholds of the field capacity and permanent wilting point .

Closed-loop irrigation, which utilizes feedback to provide crops with precise water amounts at optimal times, has been proposed as a solution for improving efficient crop water management . Irrigation systems continuously monitor soil-moisture levels using sensors and trigger irrigation only when moisture drops below a predefined threshold. This ensures that crops receive water only when needed, while irrigation is halted before

overwatering occurs, avoiding water waste and maintaining moisture within optimal ranges for plant growth. In this context, different control strategies have been implemented, achieving water savings from 10% up to 40% . However, typically, the predefined moisture threshold remained fixed during the complete irrigation period, without considering the different crop growth stages.

Recent advances in artificial intelligence, particularly reinforcement learning, offer new opportunities for developing adaptive irrigation systems that can learn optimal control policies through interaction with the environment . Unlike traditional control methods, reinforcement learning controllers can dynamically adjust to changing environmental conditions and plant needs, making them ideal for complex, nonlinear systems such as crop irrigation.

The work presented in this paper investigates the application of a reinforcement learning approach, specifically the advantage actor–critic algorithm, for automated irrigation control in a greenhouse environment. The reinforcement learning control is evaluated in terms of its ability to maintain soil moisture near the maximum allowable depletion threshold while minimizing water usage. Its performance is compared with that of two commonly used approaches: an on–off closed-loop controller and a time-based open-loop controller. The findings suggest that reinforcement learning can significantly enhance water efficiency and moisture regulation in greenhouse operations, contributing to the broader goal of sustainable agriculture.

Crop irrigation has traditionally relied on predefined schedules or manual decisionmaking processes, often leading to inefficient water use and inconsistent soil-moisture levels. To address these limitations, several studies have explored the use of sensor-based systems and automatic controllers to enhance water-use efficiency and maintain optimal growing conditions.

One common approach is time-based irrigation, which applies water at fixed intervals regardless of actual soil moisture or plant needs. While easy to implement, this method frequently results in overwatering or underwatering, especially under dynamic environmental conditions . Closed-loop control systems, such as on–off and proportional– integral–derivative (PID) controllers, have demonstrated improved performance by adjusting irrigation based on real-time sensor data . Also, model predictive control (MPC) has demonstrated its applicability and efficiency in irrigation systems [9–11]. However, these classical control methods require manual tuning and often struggle with system nonlinearities and time delays inherent in plant–soil–water interactions.

Artificial intelligence techniques have increasingly been explored to address the limitations of conventional irrigation management in agriculture . In recent years, advances in precision agriculture have promoted the integration of machine learning methods into irrigation decision-making. Supervised learning approaches—such as dynamic neural networks—have been applied to soil-moisture prediction and irrigation scheduling optimization [13–15]. While these models may perform well under controlled conditions, they require substantial labeled datasets and often exhibit limited adaptability to dynamic and heterogeneous field environments.

Reinforcement learning (RL) has emerged as a promising alternative because it enables agents to learn optimal control actions through trial-and-error interactions with the environment . RL establishes a closed-loop decision-making framework in which cumulative rewards guide the system toward improved performance over time . RL methods are commonly grouped into value-based, policy-based, and hybrid actor–critic approaches. Value-based algorithms (e.g., Q-learning) have been widely explored in irrigation applications due to their simplicity, model-free nature, and robustness when soil–plant–atmosphere interactions are difficult to characterize . Actor–critic methods provide a balance
----
[023-background-2|E:E003|P:P023-H3-06-01|F:BACKGROUND|SUPPORTS:BACKGROUND]
Unavailable water: In this region, water is not available to crops, and plants suffer from severe water stress. FC is the amount of water content retained by the soil after excess gravitational water has drained away; it represents the upper limit of the available water region for the plants. PWP represents the lower limit of this region, below which plants can no longer extract water from the soil. The maximum allowable depletion (MAD) is the fraction of the available water in the root zone that can be depleted before irrigation is required to avoid any plant water stress. MAD defines how much of that available water can be used before irrigation should be applied. If the soil water content drops below the MAD level, plants may start to experience stress, which can reduce crop yield. Typically, the MAD value represents 50% of the available water. Irrigation is inherently nonlinear, as the relationship between applied water volume and soil-moisture dynamics depends on factors such as soil texture, compaction, and crop water needs. Additional uncertainties arise from climatic variability (e.g., solar radiation and temperature), heterogeneous plant growth, and sensor measurement noise. Conventional irrigation schedules, such as fixed-time-based approaches, often overlook these dynamic interactions, resulting in inefficient water use or crop stress. Closed-loop strategies that rely on soil moisture feedback improve efficiency, yet their tuning remains challenging under nonlinear and stochastic conditions. Reinforcement learning provides a data-driven alternative, capable of adapting to complex dynamics and uncertainties without requiring explicit system modeling.

Reinforcement learning (RL) is a specific branch of machine learning, distinct from supervised and unsupervised learning approaches. In supervised learning, a dataset labeled by an expert supervisor is given to the algorithm. This label refers to a correct action that the system should perform in a specific situation. In unsupervised learning, this approach identifies hidden patterns or clusters within unlabeled data. Reinforcement learning aims to maximize the value of a reward; it neither identifies a pattern nor knows a priori which action is right or wrong. One of the significant advantages of reinforcement learning algorithms is their ability to improve performance continually. Once exposed to an environment, the RL control, known as a policy, adapts to changes in its process according to predictions it makes about which action provides the largest reward. Precision irrigation can benefit from this approach. The lack of an accurate model and the unpredictable environmental changes in the soil can be addressed with the right tools for more robust irrigation control. One such algorithm that provides a solution to this problem is the actor–critic approach, which employs an agent called an actor to decide on actions and a critic to evaluate them. Specifically, the advantage actor–critic uses the relative performance of the action (advantage) as the learning signal, leading to faster and more stable learning.

As shown in Figure 1 , the RL agent–environment relationship implements a closedloop control system. However, unlike the traditional control approach, whose control law is deterministic, RL control is stochastic by nature. The environment is the irrigation process, while observations are conducted through soil moisture sensors. The policy implements the irrigation schedule, and the reinforcement learning algorithm continuously updates the policy according to the current state ( s k ), action ( a k ), and reward ( r k ) conditions.

For the implementation of the RL control, a Markov decision process (MDP) is considered as the mathematical framework. MDP describes decision-making in the environment under the control of an agent. MDP is formally defined as

where S is the set of all possible states that the process can be in. For the irrigation process, the system states represent the soil moisture regions:

S = { Gravitational , Available , Unavailable } .

A is the space of all actions that are permitted in the dynamic process. Two possible actions are available for the system: irrigate or do not irrigate.

P is the probability function that determines the numerical degree of certainty that a state s k will transition to a state s k + 1 after taking action a k . The probability dynamics that describe how the state evolves after an action is taken can be defined as

p ( s k + 1 | s k , a k ) .
----

### METHODOLOGY
[023-methodology-1,023-methodology-2|E:E004|P:P023-H3-07-01|F:RESULTS|SUPPORTS:METHODOLOGY]
The experimental greenhouse was equipped with integrated climate control, irrigation control, and soil-moisture monitoring systems, as illustrated in Figure 3 . Climate regulation was achieved through an evaporative cooling system consisting of a wet pad and extraction fans, a standard approach for hot and arid regions such as northern Mexico. For irrigation, three independently controlled drip lines were installed, each capable of supplying water to up to 14 green pepper plants. The following elements composed the automation system:

Soil-moisture module:

Nine soil-moisture sensors ECH2O EC-5 (METER Group Inc.,

Pullman, WA, USA) were deployed to measure the volumetric water content, with three sensors assigned to representative plants on each irrigation line. Data acquisition was carried out using an ESP32 microcontroller (Espressif Systems, Shanghai, China), which enabled real-time monitoring and integration with the irrigation control system. Irrigation module: This module manages the actuation of the three irrigation electrovalves and measures the corresponding water flow using YF-S201 sensors (Digiten, Shenzhen, China). The system is implemented on an ESP32 microcontroller, which enables precise valve control, flow-data acquisition, and integration with the overall irrigation manage-

ment framework.

Climate module: The climate monitoring module integrates three sensors: a solar-radiation PYR sensor (Apogee Instruments, Logan, UT, USA), a Davis Cup wind-speed sensor (Davis Instruments Corp., Hayward, CA, USA), and a combined Atmos 14 air temperature–relative humidity sensor (METER Group Inc., Pullman, WA, USA). In addition to data acquisition, the module controls the wet-pad pump and the extraction fans to regulate greenhouse climate conditions. The system is implemented on an ESP32 microcontroller, providing both sensor integration and actuator management within a unified platform. Controller module: The module executes the three evaluated irrigation control algorithms: (1) time-based control, (2) on–off control, and (3) reinforcement learning-based control. It is implemented on a Raspberry Pi 4 single-board computer (Raspberry Pi Ltd., Cambridge, UK), running Python 3.12 (Python Software Foundation, Wilmington, DE, USA), providing sufficient computational resources for real-time algorithm execution, data processing,

and integration with the greenhouse monitoring and actuation systems.

Wireless sensor network: A WiFi communication network is established using a publish–subscribe messaging model implemented via the MQTT protocol (OASIS Open, Burlington, MA, USA), a standard widely used in IoT (Internet-of-Things) applications. This lightweight and flexible protocol enables real-time, asynchronous data exchange between all modules, allowing any device to transmit or receive information at any time with

minimal overhead.

Web server: A computer hosts Node-RED v3.1.6 services (OpenJS Foundation, San Francisco, CA, USA), providing a web-based interface that allows users to monitor and interact with the greenhouse systems in real time. This platform enables intuitive visualization, data logging, and system setup through a graphical, browser-accessible dashboard. The jalapeño green pepper ( Capsicum annuum L.) was used to evaluate the three irrigation control algorithms. This crop requires precise water management, as excessive irrigation increases its susceptibility to diseases, while insufficient irrigation limits plant growth and development. The jalapeño pepper is among the most extensively cultivated and economically relevant chili cultivars in Mexico. In greenhouse conditions with controlled temperature, humidity, and irrigation, the first harvest can be expected around 65–70 days after transplanting. Greenhouse production systems offer several advantages over open-field cultivation, including the potential for continuous year-round production,

increased yields, enhanced fruit quality, and a reduced incidence of pests and diseases. Crop development begins with seed germination, followed by the seedling stage, which takes place in nursery trays. Once seedlings reach adequate physiological maturity, they are transplanted by relocating the young plants to their final growing containers, where the choice of substrate is crucial for optimal establishment. Substrates employed in greenhouse horticulture must ensure appropriate aeration, water-holding capacity, drainage, and nutrient availability. Table 1 specifies the physical properties of the substrate used during the

evaluation to provide a balanced medium for plant growth.

the modules and the web server.

pepper cultivation.

The experiment lasted 10 weeks, including a 2-week adaptation phase, followed by 8 weeks of evaluation. It began immediately after transplantation and concluded with the first harvest. The adaptation phase was devoted to plant establishment, fertilization, and acclimation to greenhouse conditions. During the subsequent 8-week evaluation pe-

crop’s principal developmental stages—vegetative growth, flowering, and fruit development—during which water demand increases markedly due to canopy expansion and fruit set. Insufficient irrigation in these stages has been associated with reduced biomass accumulation and significant yield losses. The crop growth timeline, along with the evaluation period, is illustrated in Figure 4 .
----

### GAP
[023-gap-1,023-gap-2|E:E002|P:P023-H2-05-02|F:BACKGROUND|SUPPORTS:GAP]
between value estimation and policy optimization and offer the important advantage of generating continuous actions, making them suitable for greenhouse systems where irrigation amounts can be precisely adjusted.

Despite these advantages, the application of RL in greenhouse irrigation remains limited. Existing work has primarily focused on greenhouse climate control and crop management and decision optimization , mostly within simulated or digitaltwin environments. Only a small number of studies have addressed RL-based closed-loop irrigation control, and very few include experimental validation under realistic greenhouse conditions or across a complete crop growth cycle.

Previous research has mostly concentrated on methodological or simulation-based contributions. For instance, described general principles for implementing RL irrigation strategies but did not provide experimental evidence. In , irrigation decisions were evaluated exclusively through simulations supported by limited field data and without consideration of specific crop requirements. Similarly, developed an RL approach for open-field rice irrigation guided by weather forecasts; however, the study was purely simulation-based.

Experimental studies are still scarce. In , an RL controller was tested on almond trees over a short 15-day period, achieving 9.52% water savings. More recently, conducted a greenhouse experiment and reported a 14% reduction in water use for leafy vegetables using an RL-based irrigation algorithm. Nevertheless, the authors noted that computational complexity remains a barrier for practical deployment on low-cost hardware platforms.

The present work addresses these limitations by experimentally evaluating an actor–critic irrigation controller in a greenhouse environment and comparing its performance with established irrigation strategies over a complete crop production cycle. This study provides experimental evidence, practical insights, and performance benchmarks that support the realistic adoption of reinforcement learning for greenhouse irrigation, emphasizing the feasibility of implementation on affordable hardware using a lightweight algorithm.

The irrigation process in a greenhouse is governed by the interaction between soil moisture, crop, and environmental variables. Its dynamics follow the water balance principle, which is defined by the following discrete-time equation:

Crop evapotranspiration is the combined water loss due to soil evaporation and plant transpiration. It depends on climatic variables (temperature, relative humidity, solar radiation, and wind speed) and crop characteristics (growth stage, leaf area, and canopy development). Actual crop evapotranspiration is difficult to measure, but it can be approximated by

where ETok is the reference evapotranspiration, which depends only on climatic variables according to the Penman–Monteith equation, as described by , and Kc is the crop coefficient that depends mainly on crop type and growth stage.

Soil moisture is the amount of water contained in the soil. It refers to the water held in the spaces between soil particles and is a critical factor for plant growth, as it determines

how much water is available for roots to absorb. In precision irrigation, soil moisture is typically measured as volumetric water content θ k , which is defined as the ratio of the volume of water in the soil to the total volume of the soil sample at time k . According to the volumetric water content (VWC), soil moisture in an irrigation process can be classified into three regions: •

Gravitational: Soil is oversaturated with water, waterlogging may be visibly present in the crop, and the water drains quickly due to gravity. •

Available water: In this region, water is available for crop roots. This region is delimited by the field-capacity (FC) and the permanent-wilting-point (PWP) thresholds. •
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[023-futurework-1|E:E005|P:P023-H2-09-01|F:CONCLUSION|SUPPORTS:FUTUREWORK]
The reinforcement learning control strategy consistently maintained soil moisture within the efficient soil-moisture range, between the maximum allowable depletion and the field capacity, after its initial learning phase, avoiding both water stress and oversaturation. In contrast, the time-based control led to recurrent over-irrigation, while the on–off control showed acceptable regulation but with less stability. Root mean square error analysis confirmed that reinforcement learning achieved the highest precision in matching irrigation to the maximum allowable depletion threshold, converging to 2%, compared with 3% for

the on–off control and 5% for the time-based control.

Reinforcement learning demonstrated the ability to gradually adjust irrigation frequency in response to both crop growth stage and environmental demand, outperforming the rigid time-based method and the reactive on–off control, which tended to produce abrupt changes. Over the 8-week evaluation period, the proposed approach achieved the greatest net reduction in cumulative water consumption, resulting in savings of more than 30%, despite an initial learning cost. The time-based strategy used the most water, whereas the on–off control only achieved temporary savings. Regarding overall performance, reinforcement learning emerged as the most effective approach, providing a dynamic balance between water savings and maintaining soil moisture within safe limits. These results highlight its potential to support sustainable irrigation management in greenhouse systems,

where both efficiency and crop health are critical.

As part of future research, we plan to investigate the cross-site and cross-crop transferability of the proposed method, assessing whether the learned policy structure and state representations can generalize effectively to other greenhouse environments and diverse

horticultural crops.

Author Contributions: Conceptualization, J.P.P.-N., L.D.G., and C.L.; methodology, C.L., L.O., and A.C.-P.; software, J.P.P.-N. and L.D.G.; validation, C.L., L.O., and A.C.-P.; formal analysis, C.L., L.O., and A.C.-P.; investigation, J.P.P.-N., L.D.G., and C.L.; resources, C.L.; data curation, J.P.P.-N. and L.D.G.; writing—original draft preparation, J.P.P.-N., L.D.G., and C.L.; writing—review and

Funding: This research was funded by the Chihuahua State Government (Mexico) through the “Fondo Estatal de Ciencia, Innovación y Tecnología”, grant number FECTI/2024/CV-CDF/024.

Data Availability Statement: The data presented in this study are available on request from the corresponding author due to privacy agreements with agricultural partners that restrict public sharing of field-level sensor data.

Acknowledgments: The authors would like to acknowledge the financial and technical support of Tecnológico de Monterrey, Mexico, in the production of this work, as well as Mexico’s SECIHTI (Secretaría de Ciencia, Humanidades, Tecnología e Innovación) for its Master’s scholarship grant.

Conflicts of Interest: The authors declare no conflicts of interest. The funders had no role in the design of the study; in the collection, analyses, or interpretation of data; in the writing of the manuscript; or in the decision to publish the results.

Abbreviations The following abbreviations are used in this manuscript:

A2C Advantage Actor–Critic FC

Field Capacity IoT

Internet of Things MAD Maximum Allowable Depletion MDP Markov Decision Process MQTT Message-Queuing Telemetry Transport MPC Model Predictive Control PID

Proportional–Integral–Derivative PWP Permanent Wilting Point RL

Reinforcement Learning RMSE Root Mean Square Error TD
----
