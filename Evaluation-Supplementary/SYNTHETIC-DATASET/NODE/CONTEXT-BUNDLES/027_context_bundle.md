# 027.pdf

## Metadata
- Title: Traceability Platform Based on Green Blockchain: An Application Case Study in Dairy Supply Chain
- Alternate Title: _Empty_
- Abstract: Recent progress in IoT and software development has simpliﬁed data acquisition and immutability of information in the agri-food supply chain. In the last few years, several frameworks and applications were proposed to ensure traceability in the agri-food-sector using distributed ledger technologies (DLT) such as Blockchain technologies. Still, no other study has presented a Blockchain-based traceability platform with a lower impact on the environment and lower cost for each transaction sent by the supply chain. This article presents a traceability platform based on Green Blockchain with low energy consumption and costs savings applied to the Fontina PDO cheese supply chain, part of the project Typicalp, funded by the European Union (EU). The proposed traceability system is based on Algorand Blockchain, which uses the Pure Proof-of-Stake mechanism of consensus that requires minimal computational power, is highly scalable and environmentally sustainable. In addition to the environmental and ﬁnancial beneﬁts, the developed traceability platform has made it possible to digitize the entire production chain, making the data immutable and available in real-time for Fontina consortium operators and ﬁnal consumers.
- Keywords: traceability platform, green blockchain, sustainability, dairy industry, supply chain

## Retrieval Context

### BACKGROUND
[027-background-1,027-background-2|E:E001|P:P027-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND]
The dairy supply chain is among the most complex of the food supply chain, as it comprises a multiplicity of actors and transformation processes. It is the second most relevant agricultural sector in the EU , accounting for over 12% of total agricultural production. More than a million producers annually put on the market millions of tons of cheese, butter, and milk. According to the ISMEA (Institute of Services for the Agricultural Food Market), the dairy supply chain’s main players are feed companies, farmers, milk collection centers, transporters, and milk cooperatives. Italy stands out in the dairy sector with more than 50 PDO (Protected Designation of Origin) cheeses, 2 PGI (Protected Geographical Indication) and 1 TSG (Traditional Specialty Guaranteed, mozzarella). Regarding domestic consumption of milk and dairy products, the percentage share in the value of domestic consumption is 60% for cheeses and dairy products, 13% for UHT milk, 12% for yogurt, and 7% for fresh milk, 3% for butter, and 2% for cream (2018). Food traceability is crucial for food quality and safety and is one of the most significant challenges to assuring sustainability in food supply chains. The globalization of the food supply chain increases food product vulnerabilities. Therefore, traceability is fundamental for managing recalls in supply chains and minimizing risks .

More specifically, traceability is the ability to reproduce the history of products and follow the use of each raw material through all stages of production, transformation, and distribution . This is done through documented identification of material flows and supply chain operators. The implementation of a traceability system, which offers the possibility of being able to trace the origin of the materials used for a food product, is essential for the following aspects :

- guarantee of safety during food production;

- identification of the causes of the problems;

- attribution of responsibilities between supply chain operators;

- • improvement of the quality of the products supplied.

Recent progress in IoT and software development has simplified data acquisition in the production chain. This is particularly useful to collect and monitor critical parameters such as temperature, humidity, and timestamp of events. To ensure the immutability of data and therefore guarantee compliance with regulations, many platforms, especially in the agri-food sector, are taking advantage of the Distributed Ledger Technologies (DLT) such as Blockchains . Several authors have identified the benefits of applying DLT in the agri-food sector and in particular in the dairy sector [10–12]. The principal benefits are for producers that can more efficiently communicate with the other participants of the dairy supply chain system. In addition, it will enhance the confidence of consumers in the quality of food they purchase . The usage of DLT in the logistics supply chain will ensure the reliability of the data, remove the possibility of changing information about the production and transportation phases, and establish trust, efficiency, quality, and resilience [14–16]. The Blockchain is a shared (distributed) and decentralized ledger. This is probably the most significant idea behind the Blockchain, which differs from databases or regular ledgers. On a shared ledger, the data is not in one place, but there are thousands of secure copies of that data on different computers (nodes) worldwide. This increases data security as it is much easier to hack into a centralized ledger with only one copy of the data than thousands of copies in a shared ledger. Bitcoin is the first application of “Blockchain technology”, which relies on cryptographic algorithms and peer-to-peer technologies . Revealed by Satoshi Nakamoto in 2008, Blockchain technology is not only at the foundation of all cryptocurrencies, but it also unlocks the door to new applications such as smart contracts .

However, in the last few years, Distributed Ledger technologies have started attracting negative attention as they require high energy consumption due to the Proof-of-Work (PoW) algorithms commonly used to guarantee consensus within the distributed network, drawing stern criticism from academia, business, and the media . According to Schinckus , the electricity demanded to support the bitcoin market is higher than the annual consumption of some advanced countries such as Switzerland or Denmark.

To mitigate this critical issue, new energy-efficient consensus algorithms are being proposed and implemented, such as Proof of Stake (PoS) algorithms.
----

### METHODOLOGY
[027-methodology-1,027-methodology-2,027-gap-2|E:E003|P:P027-H3-06-05|F:RELATED_WORK|SUPPORTS:METHODOLOGY,GAP]
Seasoning : The semi-ﬁnished cheese is transported to a particular warehouse (usually not near the dairy), where is left to mature for at least three months. Seasoning must occur in warehouses with the following characteristics: humidity of at least 90%, and temperature between 5 and 12 ° C. Consorzio Fontina experts check the entire cheese production after this period and, if it passes the test, the cheese is branded with the exclusive logo of the “Consorzio Tutela Fontina—CTF” (Fontina

Protection Consortium).

Packaging : When the seasoning phase is complete, the entire cheese is stored and transported at refrigeration temperature between 0 ° and +4 ° C to the last actor in the chain, who takes care of the packaging. The packing and portioning of Fontina cheese are done in the seasoning area to guarantee the preservation of the product characteristics up to the ﬁnal consumer. The materials used to package the Fontina PDO cheese are a protective atmosphere, polypropylene ﬁlm, and food paper. Sales : Finally, the whole cheese is divided into portions (0.8–2 kg) and distributed on the market. The shelf life for the entire Fontina PDO cheese is 150 days. While for the

portions 63 days.

Field research was carried out at dairies and mountain pastures. It made it possible to study the current traceability system of Fontina PDO cheese, more focused only on the

milk production phase.

The traceability system of Fontina PDO cheese is managed in collaboration with the CTF. The CTF veriﬁes that all the requirements have been met to assign the quality brand. Based on the requirements provided by the consortium and EU regulations, the operator

collects information for each phase described before.

system. Figure 3 , shows the receipt that the system produces when the transporter delivers the total volume of milk collected in mountain pastures to dairies. The systems employed already detect important information for traceability: Farmer code for the identiﬁcation of farmers, Time and Date when the milk is collected, the number of Liters conferred by each

farmer, its Temperature , and the total Count of delivers.

After this phase, dairy and seasoning operators collect other information manually, writing them every day on a paper form, which causes various potential problems due to

the signiﬁcant amount of information to be traced.

The traceability platform will integrate the existing system to trace information up to the sales phase. Furthermore, the immutability of data will be ensured by the integration

of Blockchain technology.

The traceability system based on Green Blockchain was developed and implemented based on the questionnaires and focus group carried out. The following paragraphs show the architecture, the type of information that operators insert into the system, and the

developed platform’s testing and validation.

The traceability platform employed is based on a web application usable by all operators (i.e., farmers, dairies, seasoning workers, transporters and supervisor authorities.) involved in the Fontina PDO supply chain. It allow operators to record information from the dairy supply chain to guarantee the quality and promotion of Fontina PDO cheese. The consumer will be able to consult the transactions in the different supply chain stages. Figure 4 shows the high level of the architecture of the Fontina PDO production chain. The

main components of the architecture are: Back-end framework;

• • Relational Database Management System (RDBMS); Distributed ledger technology (DLT).

•

The traceability platform is developed based on functional and technological requirements collected in the dairies in Aosta valley. The back-end framework represents the software part of the system and contains all the fundamental functions for entering and reading data. The authors employed the Django full-stack [ 6 , 7 ] framework based on

•

•

•

•

•

the mandatory data and necessary tables and ﬁelds to instantiate in the RDBMS. The database employed is MySQL, which is hosted on Amazon Web Services (AWS). The DLT integrated with RDBMS stores the key ﬁelds for identifying transactions from the relational database, allowing the immutability of the data of the Fontina supply chain. Based on the analysis and evaluation of various Blockchain Technologies, the authors choosed to use the Algorand Blockchain, one of the greenest Blockchain based on low power consumptions

consensus algorithm.
----

### GAP
[027-gap-1,027-futurework-1|E:E004|P:P027-H2-07-01|F:DISCUSSION|SUPPORTS:GAP,FUTUREWORK]
The present article showed an implementation of a Blockchain-based traceability

platform applied to the Fontina PDO cheese supply chain.

The architecture and data model has been designed to link the database with the Algorand Blockchain to register transactions and guarantee data immutability. The operators of the Fontina PDO cheese supply chain record all the transactions but send the JSON data to the Algorand platform only at the packaging phase [ 55 ]. Due to these choices, the platform has low energy consumption, minimum environmental impact, and overall cost savings. The developed platform has been tested and validated in the dairies in Aosta Valley (Italy). Many other studies have proposed conceptual frameworks [ 13 – 15 , 37 , 44 ], proof of concept [ 8 , 47 ], and data models [ 45 , 51 ] to integrate traceability solutions with emergent digital technologies in the agrifood industry. Some of these have implemented traceability platforms based on IoT and centralized databases [ 46 , 48 ], other studies have implemented traceability platforms integrated with Blockchain with traditional consensus

mechanisms [ 12 , 49 ].

In this work the developed Blockchain-based traceability platform has several innova-

tive aspects as compared to other studies that are summarized below:

All production chain phases digitalized : The developed platform allows all operators to record information in all supply chain stages. As a result, this increases the information

exchange between consortium members.

Immutability of data collected : Blockchain guarantees that the data is not changed, improves the production chain’s transparency, and valorizes data for the consumer. Environmental sustainability : In terms of environmental sustainability, it was decided to use a Green Blockchain with a low energy consumption consensus mechanism. With Pure Proof of stake algorithm consensus, the transactions are validated with very low energy

impact and in a few seconds.

Cost : The cost of transactions to be sent to Blockchain is another important aspect. The traceability platform can send a single transaction per every registered phase. Therefore, the costs of issuing transactions into the Blockchain may change. As of February 2022, the transaction fee for the Algorand Blockchain is 0.001 Algo (less than 0.01 cent USD) per transaction. This amount is based on the exchange rates of Algo/USD. Finally, the authors have chosen to query the data once the packaging phase is complete to avoid high costs

that can impact the production chain.

Some of these results coincide with the ﬁndings in the relevant literature on the application of Blockchain technology to the dairy milk supply chain [ 12 , 49 ]. However, concerning the use of Blockchain Technology, it is essential to note that no one of the studies

has mentioned in their ﬁndings the possibility of using a different validation mechanism of transactions with low energy consumption and cost savings. Moreover, as have mentioned before the cost aspect is very important in small production chains like Fontina PDO cheese. Reducing the number of transactions by collecting all the data along the supply chain and sending them only when all the phases are completed is fundamental to no impact with transaction costs of Blockchain Technologies. For this, the proposed platform is suitable in particular for small local productions such as Fontina PDO, in which all the raw materials are produced in the Aosta Valley region and where producers have a certain level of trust. The proposed results offer a new perspective on the use of Blockchain Technologies. Above all, in light of the energy crises in progress [ 56 ], it is essential to use the technology sustainably [ 57 ]. Therefore, third generation Blockchains with low environmental impact must be considered in subsequent studies. However, the most important limitation of this work is that many operators are not digital-oriented. The use of a digital wallet to send a transaction to the Blockchain platform can be complicated.
----

### OBJECTIVE
[027-objective-1|E:E002|P:P027-H2-05-02|F:BACKGROUND|SUPPORTS:OBJECTIVE]
The main objective of the work is to illustrate a traceability platform based on Green Blockchain with low energy consumption, minimum environmental impact, and cost savings applied to the Fontina PDO supply chain. It was chosen to use the Algorand blockchain as it applies a Pure Proof-of-Stake mechanism of validation, which is a new consensus procedure that requires minimal computational power and is highly scalable. Furthermore, the Fontina Consortium aims to promote and guarantee the data collected on the Fontina PDO supply chain, which was proposed as part of the project “Typicalp (https: // (accessed on 30 December 2021))”, funded by the European Union (EU). The rest of the article is structured as follows: the Section 2 provides a literature review regarding the Distributed Ledger Technologies and traceability platforms employed in the Dairy industry. Particularly, different Consensus Mechanism is considered with their strengths and limits. Section 3 presents the research methods employed to analyze the Fontina PDO cheese supply chain and current traceability system. Section 4 offers a detailed description of the proposed Traceability platform based on Green Blockchain. In this section are specified: Back-end framework; Relational Database Management System (RDBMS); Distributed ledger technology (DLT) applied to

the Fontina PDO cheese supply chain. Finally, the paper ends with a discussion of results and a conclusion section.
----

### FUTUREWORK
[STATUS:REDIRECTED|READ:E004]
