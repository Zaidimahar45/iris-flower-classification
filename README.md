# Iris Flower Classification

A machine learning project that predicts the species of an iris flower (Setosa, Versicolor or Virginica) from its sepal and petal measurements.

## Problem Statement
Given four measurements of a flower (sepal length, sepal width, petal length, petal width), classify it into one of three iris species.

## Dataset
The Iris dataset (150 flowers, 4 features, 3 species with 50 flowers each), loaded from the [seaborn-data](https://github.com/mwaskom/seaborn-data) repository. The dataset has no missing values.

## Tools Used
Python, Pandas, Matplotlib, Seaborn, scikit-learn, Streamlit

## Exploratory Data Analysis
Pairplot, boxplots and a correlation heatmap were used to study the data. Petal length and petal width separate the three species best, and Setosa is clearly different from the other two.

![Pairplot](01_pairplot.png)
![Boxplots](02_boxplots.png)
![Correlation heatmap](03_correlation_heatmap.png)

## Models and Results
The data was split 80% training and 20% testing (30 test flowers, stratified).

| Model | Test accuracy | 5-fold CV average |
|---|---|---|
| Logistic Regression | 96.7% (29/30) | 97.3% |
| KNN (k=5) | 100% (30/30) | 97.3% |

![Confusion matrices](04_confusion_matrices.png)

Logistic Regression made one mistake, confusing one Versicolor with Virginica. KNN classified all 30 test flowers correctly. Both models have the same cross-validation average, so they perform equally well overall. The test set is small, so cross-validation is the more reliable measure.

## Web App
A Streamlit app lets the user set the four measurements with sliders and get the predicted species. It uses the trained Logistic Regression model.

To run it:

    pip install -r requirements.txt
    python -m streamlit run app.py

## Files
- `Iris_Flower_Classification.ipynb`: notebook with EDA and models
- `iris.csv`: dataset
- `app.py`: Streamlit app
- `iris_model.pkl`: trained model
- `requirements.txt`: required libraries
- `01_pairplot.png`, `02_boxplots.png`, `03_correlation_heatmap.png`, `04_confusion_matrices.png`: plots used in this report

## Conclusion
Iris species can be predicted with very high accuracy (about 97%) from just four flower measurements.
