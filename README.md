Customer Churn Prediction Project
Overview

This project analyzes customer churn data from a telecommunications company and builds a machine learning-ready dataset for predicting whether a customer is likely to leave the service.

The notebook performs:

Data loading and exploration
Missing value detection and handling
Churn distribution analysis
Data preprocessing and encoding
Feature selection
Train-test data splitting
Dataset

The project uses the Telco Customer Churn Dataset (Telco-Customer-Churn.csv).

The dataset contains customer information such as:

Gender
Partner status
Dependents
Phone service
Internet service
Online security
Online backup
Device protection
Tech support
Streaming services
Contract type
Billing information
Total charges
Customer churn status

Target Variable:

Churn
0 = Customer stays
1 = Customer leaves
Technologies Used
Python
NumPy
Pandas
Matplotlib
Seaborn
Scikit-learn
Project Workflow
1. Import Libraries and Load Dataset

The notebook imports the required libraries and loads the customer churn dataset using Pandas.

import numpy as np
import pandas as pd

dataset = pd.read_csv('Telco-Customer-Churn.csv')
2. Data Exploration

Basic dataset inspection is performed:

Checking for missing values
Generating descriptive statistics
Viewing sample records
dataset.head()
dataset.describe()
dataset.isnull().sum()
3. Churn Distribution Analysis

The distribution of churned and non-churned customers is visualized using a count plot.

sns.countplot(x='Churn', data=dataset)

This helps understand class balance within the dataset.

4. Data Cleaning

The TotalCharges column is converted to a numeric data type.

Missing values are replaced using the median value.

dataset['TotalCharges'] = pd.to_numeric(
    dataset['TotalCharges'],
    errors='coerce'
)

dataset['TotalCharges'].fillna(
    dataset['TotalCharges'].median(),
    inplace=True
)
5. Feature Encoding

Categorical variables are transformed into numerical values using LabelEncoder.

from sklearn.preprocessing import LabelEncoder

Encoded columns include:

Gender
Partner
Dependents
PhoneService
MultipleLines
InternetService
OnlineSecurity
OnlineBackup
DeviceProtection
TechSupport
StreamingTV
StreamingMovies
Contract
PaperlessBilling
PaymentMethod
Churn
6. Feature Selection

The customer ID column is removed because it does not contribute to prediction.

X = dataset.drop(['customerID', 'Churn'], axis=1)
y = dataset['Churn']
7. Train-Test Split

The dataset is divided into training and testing sets.

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0
)
Training Set: 80%
Testing Set: 20%
Project Structure
├── churn.ipynb
├── Telco-Customer-Churn.csv
└── README.md
How to Run
Clone the repository.
git clone <repository-url>
Install dependencies.
pip install numpy pandas matplotlib seaborn scikit-learn
Place the dataset file in the project directory.
Telco-Customer-Churn.csv
Launch Jupyter Notebook.
jupyter notebook
Open and run:
churn.ipynb
Future Improvements
Train machine learning models such as:
Logistic Regression
Random Forest
XGBoost
Decision Trees
Evaluate model performance using:
Accuracy
Precision
Recall
F1 Score
ROC-AUC
Perform feature importance analysis
Handle class imbalance using SMOTE or class weighting
Author

Customer Churn Prediction Project using Python, Pandas, Scikit-learn, and Data Visualization techniques for churn analysis and predictive modeling.
