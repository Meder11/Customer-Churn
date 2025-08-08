# Customer-Churn
Customer Churn Prediction Using Random Forest
This project predicts customer churn using machine learning techniques, demonstrating data preprocessing, model training, evaluation, and visualization. The goal is to identify customers at risk of leaving so businesses can take proactive retention measures.
Project Overview
Objective: Build a classification model to predict whether a customer will churn based on their profile and service usage data.
Approach:
Load and explore dataset
Clean and preprocess data (handle missing values, encode categorical variables, scale features)
Train a Random Forest Classifier
Evaluate performance using accuracy, precision, recall, and F1-score
Visualize results with confusion matrix, heatmaps, and feature importance charts
Dataset
Source: Telco Customer Churn Dataset – Kaggle
Target variable: Churn (1 = churn, 0 = non-churn)
Tools & Libraries Used
Programming Language: Python
Data Manipulation: Pandas, NumPy
Data Visualization: Matplotlib, Seaborn
Machine Learning: Scikit-learn (RandomForestClassifier, train/test split, metrics)
Model Evaluation: Classification report, confusion matrix, feature importance
Environment: Jupyter Notebook / VS Code
Key Results
Achieved 80% accuracy on test data
High precision and recall for non-churn customers
Identified imbalance in churn prediction (lower recall for churn customers)
Feature importance analysis revealed top predictors influencing churn
Visuals
Confusion matrix to assess prediction breakdown
Heatmap of precision, recall, and F1-scores
Feature importance chart showing most influential variables
