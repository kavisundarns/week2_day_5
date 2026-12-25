# Customer Churn Prediction - Final Report

Author: Kavisundar N S
Week 2 - Day 5 | Machine Learning

## Problem

The objective is to identify telecom customers who
are likely to discontinue their services and support
proactive customer retention strategies.

## Data

Dataset: IBM Telco Customer Churn
Total records: 7043
Training records: 5634
Held-out test records: 1409
Engineered model features: 24

## Method

Five customer features were engineered. Missing values,
numerical scaling and categorical encoding were handled
using ColumnTransformer and Pipeline.

Logistic Regression, Random Forest and XGBoost were
compared using ROC-AUC and F1. The best two baseline
models were tuned using RandomizedSearchCV.

## Results

Selected Model: XGBoost
Decision Threshold: 0.5378
Test Accuracy: 0.7615
Test Precision: 0.5352
Test Recall: 0.7727
Test F1 Score: 0.6324
Test ROC-AUC: 0.8454

Confusion Matrix:
TN: 784 | FP: 251 | FN: 85 | TP: 289

Top Predictive Features:
Contract, tenure, InternetService, OnlineSecurity, MonthlyCharges

## Limitations

The dataset represents historical customer behavior.
Performance may change with new customer populations.
The 75% validation recall target does not guarantee
the same recall on unseen data. Predicted probabilities
may require calibration before operational use.

## Recommendations

Prioritize high-risk customers for retention campaigns.
Investigate important customer attributes and offer
appropriate support or subscription plans.

Monitor model performance, campaign costs and fairness,
and retrain when customer behavior changes.

## Conclusion

A complete machine learning workflow was developed
from raw data to predictions, with reusable preprocessing,
model persistence and individual SHAP explanations.