# 026.pdf

## Metadata
- Title: Blockchain-Based Traceability and Visibility for Agricultural Products: A Decentralized Way of Ensuring Food Safety in India
- Alternate Title: _Empty_
- Abstract: The globalization of the food supply chain industry has signiﬁcantly emerged today. Due to this, farm-to-fork food safety and quality certiﬁcation have become very important. Increasing threats to food security and contamination have led to the enormous need for a revolutionary traceability system, an important mechanism for quality control that ensures su ﬃ cient food supply chain product safety. In this work, we proposed a blockchain-based solution that removes the need for a secure centralized structure, intermediaries, and exchanges of information, optimizes performance, and complies with a strong level of safety and integrity. Our approach completely relies on the use of smart contracts to monitor and manage all communications and transactions within the supply chain network among all of the stakeholders. Our approach veriﬁes all of the transactions, which are recorded and stored in a centralized interplanetary ﬁle system database. It allows a secure and cost-e ﬀ ective supply chain system for the stakeholders. Thus, our proposed model gives a transparent, accurate, and traceable supply chain system. The proposed solution shows a throughput of 161 transactions per second with a convergence time of 4.82 s, and was found e ﬀ ective in the traceability of the agricultural products.
- Keywords: Ethereum smart contracts, blockchain, traceability, visibility, throughput

## Retrieval Context

### BACKGROUND
[doc026_background_1|E:E001|P:P026-H2-05-01|F:BACKGROUND|SUPPORTS:BACKGROUND]
It is well known that India has a large population and an enormous potential for the growth and success of food companies. India is expected to be the country with the highest GDP very soon. At the same time, however, agriculture, now contributing about 13.7 percent of the GDP in India and contributing 50 percent of the workforce, is gradually declining. Food security concerns have received a great deal of scrutiny lately. Food supply chain is among the high-value businesses globally. However, the scenario states that the supply chain yields some faults. In December 2017, it was claimed by a report that around 65 out of 72 food testing labs of the Food Safety and Standards Authority of India (FSSAI) were illegal . In October 2018, famous food companies like Zomato, Swiggy, and Food Panda removed 10,500 hotels and restaurants from food service, as the food quality in these restaurants and hotels was not up to the mark as per the standard prescribed by the Food Safety and Standards Act of 2006 (FSS Act) . In addition to this, these places did not have the basic food safety controller approvals from the Indian government . The food service industry, such as restaurants

in most of the cities of India, were found serving stale food to the customers. As an example, one of the famous noodle varieties was found to contain lead in the product, which can cause serious health issues ; most recently, a reputed chocolate company found plastic in their chocolate product . The worldwide food recalls are increasing every year, and the cost of recalls is also rising for the suppliers . Since the farm-to-fork traceability is hard, the cost of failure is even harder. Apart from keeping an eye on the ingredients only, it has become the utmost necessity to mitigate and monitor the pockets of the consumers too. The reason for this is process visibility, which plays an important role in food safety. Recent developments in food traceability management (TMS) are expected to allow the quality and safety of food to be tracked throughout the cycle from farming to consumption . Globally, one in five deaths, equivalent to 11 million deaths per year, is associated with poor diet . The conventional and existing processes combined do not give an efficient end-to-end traceability.

Blockchain technology has the potential to solve this problem efficiently. In real time, food can be traced to its origin, thus improving the health of customers significantly. Using blockchain technology, agricultural products, from farmers to dealers, can be tracked and controlled using maximum visibility throughout the entire process in the chain. A seller selling mutton knows exactly when the animal is slaughtered, when the mutton is shipped, how long the mutton is in shipment, and how long it can be used before it gets spoiled. The retailer has this knowledge in his possession and can follow the product on a trip through the supply chain in real time. The risk of food poisoning can also be traced; thereby, knowing the first details of the food product, doctors can quickly determine where the foulness has occurred, thus saving lives and, ultimately, resources. Eventually, traceability means that consumers and their customers who pay more for checked organic and non-genetically modified organism (GMO) products receive quality products in accordance with their standards. Blockchain technology can eliminate the middlemen involved, allowing farmers to function and connect directly with retailers to raise both parties’ sales and profits. This structure can make a huge impact on smaller farms that can serve local sellers. If the seller runs out of potatoes and that void is recognized in the blockchain, then the local farmer can ship potatoes to the seller immediately, filling the gap quickly. Blockchain enables the deal to occur without any telephone call or order form. The farmer notes the shortage of potatoes and updates the blockchain to show that they will fill the order, the blockchain is updated, and the seller is ready to receive the potatoes. New markets can open for small farms, including local firms and marketplaces. Blockchain technology will greatly improve performance by replacing multiple stages in the negotiation phase so that demands are addressed precisely. One of the technologies is actually being used to eliminate the need for a centralized network in the supply chain for livestock, providing full exposure of the market for the goods of the field, and allowing quicker accomplishment and increased sales for both sellers and producers.
----
[doc026_gap_1,doc026_objective_1,doc026_background_2,doc026_objective_2|E:E002|P:P026-H2-05-02|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP,OBJECTIVE]
The food business has been revolutionized in recent years despite several challenges; some of them are the non-transparent and inefficient non-communicating networks formed of processes, products, and data. Lack of transparency makes it difficult to achieve fair pricing and quality of products. The need for data-driven agriculture has resulted from regulating pressure, fraud, and food crisis. Blockchain offers both merchants and customers an open platform to haggle for the best prices for their items. This helps distributors to make payments directly to consumers, avoiding traders and intermediaries. Concerned parties can transfer funds to agri-business partners in other countries without worrying about scamsters. A supply chain is more transparent and visible with blockchain. It will help in food visibility and safety responsiveness, as all details of food origin are at the fingertips. Therefore, this provides the exact information that the consumer is expecting, from digital ID management to payment systems. Blockchain-based solutions push the new era in inclusive growth. Although blockchain technology can solve the major problems in the food and agriculture sector more efficiently, the limitation of this technology is connecting feasible business models and captivating cases. It is believed that in the near future, blockchain technology will play an important role in the agricultural sector.

The main objective of the work suggested in this paper is to enable the real-time monitoring of the supply chain by using blockchain, thus bringing transparency in the food supply industry. The contributions of the proposed approach in this paper are as follows.

- This study explores the design and implementation of a traceability system using blockchain at its core.

- It introduces Ethereum-based smart contracts for the agricultural supply chain.

- It investigates and defines the roles of major contributors involved in the system.

- It analyzes and evaluates the performance of the system based on various factors, such as hardware, block timing, network latency, and bandwidth.

The rest of the paper is organized as follows. Section 2 deals with the related work. Section 3 deals with the prerequisites for designing the system, followed by Section 4, which deals with the system design and architecture. Section 5 deals with the implementation of the system. Section 6 deals with the analysis of the system. Section 7 deals with the results, followed by Section 8, which concludes the paper.
----

### METHODOLOGY
[doc026_methodology_1,doc026_methodology_2|E:E004|P:P026-H3-07-08|F:RELATED_WORK|SUPPORTS:METHODOLOGY]
Our analysis is based on behavior during runtime. We set the default instance types to thirty clients, ten controllers, and thirty validators: t2.small, t2.medium, and t2.2xlarge, respectively. The number of validators is a signiﬁcant feature of our proposed design because it a ﬀ ected the decentralization of the system, which is highly important for the high number of validators, thus achieving the blockchain features. To gain from the blockchain functionality, the number of validators is desired to be as high

as possible.

Thirty clients and ten controllers are used due to time and cost limitations. We used a block time of one second and implemented a latency of 250 ms. This analysis resulted in, on average, 161 tps throughput and an average of 4.82 second ttpt. The latency remained almost constant at the speciﬁed value of 200 ms, and the use of the network bandwidth for both upstream and downstream transmissions remained at around 26 Mbps. The load is sustained, on average, every minute between 20% and 60% per vCPU. Additionally, the load increases gradually over time. Though the behavior is interesting, the increased load decreases the stability, as shown in Figure 8 . The use of memory or RAM, as shown in Figure 9 , is continuously growing. This is anticipated because much of the increasing

the simulation.

Once the supply chain starts, farmers generate the genesis block and add the required information, as deﬁned in Figure 3 . Almost all miners inspect the block in the network before the next block is added to the chain. Every person in the system is identiﬁed with an identiﬁcation number, whereas the batch number indicates the production batch provided by the producer. This is important, as there may be more than one organization delivering the same types of commodities to agricultural producers. The shipper, wholesaler, retail stores, and other individuals adopt this process to include their dealings

into the chain.

A speciﬁc secret key is pre-distributed among all individuals in the system to ensure the secrecy. In general, the wholesalers, packers / distributors, product shippers, factories, and retailers follow this mechanism to incorporate their transactions into the supply chain. Every product can be tracked. Each product is allotted with a UID, and by entering the UID into the system, the customer can see the complete data, as well as their ﬂow and associated information. When the UID is accessed, the seller account is ﬁrst collected by the device. Each contract contains the previous block lot UID and hash value, which are used to trace back all related information and the data ﬂow from the seller to the producer. Since the records of sold products are registered in the blockchain, the same thing cannot be sold again; Figure 10 shows the outcome of the system. The implemented system had an average

ten controllers, and 30 validators combined.
----

### GAP
[doc026_gap_2|E:E003|P:P026-H3-07-02|F:RELATED_WORK|SUPPORTS:GAP]
Smart contracts are a computerized transaction protocol that implements the terms of a contract. Smart contracts are used to convert contractual clauses into code and integrate them into hardware or software so that the code gets implemented by itself. This eliminates the need for trusted intermediaries. Smart contracts are the scripts stored in the blockchain deﬁned by a unique address. Ethereum is the ﬁrst blockchain of its type developed as a smart contract platform. In Ethereum, the Ethereum virtual machine (EVM) executes smart contracts and provides a complete programming language for Turing. A protocol is implemented to restrict the resources that each contract requires, because every single operation is performed by each node in the network. Therefore, each process has a cost calculated in gas, and each gas unit consumed by a transaction is charged in a cryptocurrency called Ether. Gas price refers to how much Ether it costs for each gas unit. Because each block used in the blockchain has a gas cap, in transactions using a lot of gas caps, the amount can be included in a block for such transactions.

Interplanetary File System (IPFS) is a distributed blockchain ﬁle system that stores and shares data in a distributed ﬁle system. It requires an IPFS server. It is possible to duplicate data stored on IPFS automatically or based on user behavior, e.g., data can only be replicated after a user has accessed them. Although storing data in an o ﬀ -chain network lacks a blockchain’s fundamental properties, it is more cost-e ﬀ ective, performs better, and is more versatile than storing data in smart contracts. The downside of using such an o ﬀ -chain storage is that the smart contracts do not directly access the data, making automating processes on the blockchain more di ﬃ cult. Figure 2 shows the illustration of the relationship between smart contracts and IPFS.

Cryptography is an important computer security operation that converts data and information

in an unintelligible form.

There are two major categories to cryptography, i.e., symmetric and

asymmetric encryption. Symmetric encryption is recognized as a single-key cryptography that is used for encryption and decryption. The data encryption standard (DES), advanced encryption standard (AES), and Blowﬁsh are the three most popular symmetric key cryptography algorithms. Asymmetric encryption is known as cryptography with a public key, which uses two keys instead of one, a public key and a private key. The public key is used for encryption and the private key is used for decryption. Bitcoin and Ethereum use public-key cryptography to build wallets and sign transactions. This creates a unique signature when a contract is signed with a private key. When an owner signs a transaction, it is sent to the memory pool, where it remains until miners or validators process it.

There are many sections of a full traceability framework. The uniqueness of this analysis is the use of a blockchain as the base layer. Therefore, choosing which blockchain technology to use and how

to use it is the key to the entire system.

The traceability framework discussed in this paper is for the purpose of verifying the origin and production process of a particular product. Since economic and legal information are processed, the process of consensus is vital. Therefore, blockchain technology plays an important role in maintaining the privacy of this information. In addition, the decentralized public blockchain Ethereum gives the

output for every charged transaction, making it highly economical.

The openness of the consensus algorithm makes it highly vulnerable to attackers. On the other hand, the use of a licensed blockchain gives better preconditions with higher performance, because the fewer validators there are, the higher the performance will be. It does not allow general users to verify and trust the product, which is one of the key reasons for using the blockchain technology. If there are no external validators to track the activities on the blockchain over a certain span of time, then it will be very di ﬃ cult to identify the manipulation done at the backend, maybe by a third-party user or the

authorized party.

The next step is to decide the appropriate consensus algorithm and blockchain framework that can be used. In order to achieve a stable, working, and cheaper blockchain, a Byzantine Fault-Tolerant (BFT)-capable consensus algorithm is proposed, which supports validators e ﬃ ciently to preserve the decentralized blockchain. The Istanbul Byzantine Fault-Tolerant (IBFT) algorithm is the best suited in
----

### OBJECTIVE
[STATUS:REDIRECTED|READ:E002]

### FUTUREWORK
[STATUS:EMPTY]
