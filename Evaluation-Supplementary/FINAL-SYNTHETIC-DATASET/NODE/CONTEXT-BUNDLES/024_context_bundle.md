# 024.pdf

## Metadata
- Title: Prediction of Internal Temperature in Greenhouses Using the Supervised Learning Techniques: Linear and Support Vector Regressions
- Alternate Title: _Empty_
- Abstract: Agricultural greenhouses must accurately predict environmental factors to ensure optimal crop growth and energy management efﬁciency. However, the existing predictors have limitations when dealing with dynamic, non-linear, and massive temporal data. This study proposes four supervised learning techniques focused on linear regression (LR) and Support Vector Regression (SVR) to predict the internal temperature of a greenhouse. A meteorological station is installed in the greenhouse to collect internal data (temperature, humidity, and dew point) and external data (temperature, humidity, and solar radiation). The data comprises a one year, and is divided into seasons for better analysis and modeling of the internal temperature. The study involves sixteen experiments corresponding to the four models and the four seasons and evaluating the models performance using R 2 , RMSE, MAE, and MAPE metrics, considering an acceptability interval of 2 C. The results show that LR models had difﬁculty maintaining the acceptability interval, while the SVR models adapted to temperature outliers, presenting the highest forecast accuracy among the proposed algorithms.
- Keywords: smart agriculture, data science, supervised learning

## Retrieval Context

### BACKGROUND
[024-background-1,024-gap-1,024-objective-1,024-background-2,024-gap-2,024-objective-2|E:E001|P:P024-H2-05-02|F:BACKGROUND|SUPPORTS:BACKGROUND,GAP,OBJECTIVE]
A data-driven model is usually a time series with a daily cyclical pattern . It means that, for most applications, data profiles such as electricity charging, panel voltage, temperature, and wind turbine generation repeat their pattern every 24 h. Although, the drawback of time series analysis is that it can only be applied when a unique period in the time series exists with an adaptive law . Using specific ML algorithms can minimize the disadvantages of time series patterns, such as Autoregressive (AR), Exponential Smoothing (ES), Autoregressive Integrated Moving Average (ARIMA) model, Extreme Gradient Boosting (XGBoost), and Long Short-Term Memory (LSTM). Traditional machine learning methods include Support Vector Machine (SVM), random forest, Back Propagation (BP) neural network, and Linear Regression (LR), whereas deep learning methods include Recurrent Neural Network (RNN) and Convolutional Neural Networks (CNN) .

Climate forecasting in greenhouses to predict microclimate conditions has become highly relevant due to the numerous sensors and systems that allow for accurate measurements and evaluations of the microclimate within seconds . While different techniques have been developed to model temperature behavior inside greenhouses, they often only use variable monitoring instead of forecasts. As a result, automatic control implementation to maintain optimal microclimate conditions during the different crop stages is limited to corrective and non-preventive mitigation actions, which may only partially satisfy the needs of greenhouse growers. However, AI-based algorithms have been developed to act preventively by adjusting heating/cooling systems, ventilation, and carbonic fertilization supply through actuators installed to ensure optimal growth, maintenance, and plague control of crops in greenhouses .

Adding a preventive model to an automatic control integrated into greenhouses systems would make maintaining the optimal temperature for each crop more feasible. Going to extreme temperatures could represent various crop problems like changing the crops’ morphology and physiological processes, such as floral formation, leaf burn, poor fruit quality, excess transpiration, and shortening crop life. Therefore, having the best possible control of the greenhouse microclimate is crucial to prevent developing pathogens and damaging crops growing .

This paper proposes an approach involving supervised learning algorithms on weather data from a controlled greenhouse environment using LR and SVM models, as the literature shows their vast use in time series applications. We aim to obtain a model capable of understanding the data structure to make a precise temperature forecast inside the greenhouse. These models have low computational power compared with more complex models like deep neural networks, so they are suitable for this application. Also, they are appropriate for applications where fast response is required.

The contributions of this paper can be summarized as follows: Use supervised learning algorithms to study weather data from a controlled greenhouse environment. We aim to develop a model that can accurately predict the temperature inside the greenhouse by identifying the trends in the data using different variables. This model will enable the greenhouse control systems to perform precise actions to maintain optimal crop microclimate conditions through the installed actuators, with the minimum possible energy consumption; this can help mitigate the development of crop disease, poor fruit quality, and other problems that may occur because of an unattended microclimate change inside the greenhouse.

The paper is organized as follows: Section 2 presents the existing works in greenhouses focused on smart farming. Section 3 describes the proposed workflow based on a Team Data Science Process (TDSP) methodology and the implementation details to make forecasting in the greenhouse. Section 4 shows the obtained results, while Section 5 presents the discussion. Finally, Section 6 closes with the conclusions.
----

### METHODOLOGY
[024-methodology-1,024-methodology-2|E:E002|P:P024-H3-07-05|F:RELATED_WORK|SUPPORTS:METHODOLOGY]
The RMSE is a derivation of the MSE used to standardize their units of measurement. The MSE evaluates how well a model ﬁts the training data by measuring the variance. The RMSE is useful because it assigns more weight to certain data points, resulting in a greater impact on the overall error if a prediction is incorrect. This is expressed in Equation ( 24 ). MAE evaluates the result regarding distances from the regressor to the real points. MAE does not heavily penalize outliers due to its norm that smooths out all errors, providing a generic and bounded performance measure for the model. This is expressed in Equation ( 25 ) . MAPE is used when variations impact the estimate more than the absolute values. This metric is heavily biased toward low forecasts, so it is not suitable for evaluating tasks where errors of large magnitudes are expected. This is expressed in Equation ( 26 ).

The Development includes the execution of the previous steps of the TDSP methodology. Once the different algorithms and evaluation metrics have been deﬁned, the model experimentation was developed. This study used the following models to forecast the

internal temperature:

• MLR model using OLS.

Multiple regression model using PLS: In the PLS analysis, the elbow method was used

• SVR model using polynomial kernel.

to determine the best number of components using the MSE metric.

SVR model using RBF kernel: It was determined to use a polynomial and RBF kernel due to the non-linear mapping., which provides a different analysis to the MLR model.

In all models, the data set was divided by seasons and included the ﬁve independent variables: external temperature, external humidity, internal humidity, internal dew point, and solar radiation. The dependent variable is the internal temperature. Besides, the data were divided into 80% training and 20% testing. In addition, the K-Folds method performs cross-validation to assess the model’s performance by applying k-10 subsets that work better for our models; this was also useful to detect overﬁtting in the model, which infers that the model is not effectively generalizing patterns and similarities in the new

inputted data.

We used Visual Studio Code editor (1.80.1) software and Python (3.9.5) programming language to execute data modeling algorithms. The data was extracted from the central meteorological system and imported into the software using Pandas for manipulation, analysis, and usage. NumPy was used for executing complex mathematical operations on vectors to optimize computer performance. We also utilized MatPlotLib and Seaborn libraries to represent time series graphically and Sklearn to develop mathematical algorithms

for forecasting internal temperature.
----

### GAP
[STATUS:REDIRECTED|READ:E001]

### OBJECTIVE
[STATUS:REDIRECTED|READ:E001]

### FUTUREWORK
[STATUS:EMPTY]
