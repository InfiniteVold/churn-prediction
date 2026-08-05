# churn-prediction

# Telco Customer Churn Prediction Using Machine Learning

## Overview

This project predicts **customer churn** for a telecommunications company using multiple Machine Learning algorithms. It includes comprehensive data preprocessing, exploratory data analysis (EDA), feature engineering, visualization, model training, and performance comparison across several classification models.

The project aims to identify customers who are likely to discontinue their service, enabling businesses to improve customer retention strategies.

---

## Features

* Data cleaning and preprocessing
* Missing value detection and handling
* Exploratory Data Analysis (EDA)
* Feature encoding and scaling
* Correlation analysis
* Interactive and static visualizations
* Multiple Machine Learning models
* Ensemble Voting Classifier
* Confusion Matrix visualization
* ROC Curve analysis
* Classification reports for all models

---

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Plotly
* Missingno
* XGBoost
* CatBoost

---

## Dataset

The project uses the **IBM Telco Customer Churn Dataset**, which contains customer demographics, subscription details, billing information, and churn status.

Key preprocessing steps include:

* Removing unnecessary columns
* Handling missing values
* Converting data types
* Label Encoding
* Feature Scaling using StandardScaler
* Train/Test Split

---

## Exploratory Data Analysis

The project performs detailed EDA using:

* Missing value visualization
* Donut charts
* Correlation analysis
* Feature distributions
* Customer churn analysis
* Data standardization comparison

---

## Machine Learning Models

The following algorithms are implemented and compared:

* K-Nearest Neighbors (KNN)
* Support Vector Classifier (SVC)
* Logistic Regression
* Decision Tree
* Random Forest
* AdaBoost
* Gradient Boosting
* Voting Classifier (Soft Voting Ensemble)

---

## Workflow

1. Load Telco Customer Churn dataset
2. Clean and preprocess data
3. Handle missing values
4. Encode categorical features
5. Scale numerical features
6. Perform exploratory data analysis
7. Train multiple machine learning models
8. Compare model performance
9. Evaluate using Accuracy, Precision, Recall, F1-Score, ROC Curve, and Confusion Matrix
10. Select the best-performing model

---

## Project Structure

```text
.
├── Proj4.py
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── README.md
├── requirements.txt
└── images/
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/telco-customer-churn-prediction.git
cd telco-customer-churn-prediction
```

Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn plotly missingno xgboost catboost
```

---

## Run the Project

```bash
python Proj4.py
```

---

## Evaluation Metrics

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC Curve
* Confusion Matrix
* Classification Report

---

## Future Improvements

* Hyperparameter tuning using GridSearchCV
* Feature selection techniques
* Explainable AI (SHAP/LIME)
* Cross-validation
* Model deployment using Streamlit or Flask
* Real-time churn prediction dashboard

---

## Author

**Yash Khanduri**

B.Tech Computer Science Student

Interested in Data Analytics, Machine Learning, Predictive Analytics, and Artificial Intelligence.

---

## License

This project is intended for educational and research purposes.
