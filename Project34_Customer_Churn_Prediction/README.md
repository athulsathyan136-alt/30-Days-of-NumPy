# Project 34 – Customer Churn Prediction Using NumPy

## Overview

This project builds a customer churn prediction model using NumPy and Python's built-in CSV functionality.

The goal is to predict whether a telecom customer is likely to leave the company based on customer information, service usage, contract type, and billing details.

## Objectives

- Load and inspect a real-world customer dataset.
- Handle missing numerical values.
- Encode categorical variables using one-hot encoding.
- Standardize numerical features.
- Split data into training, validation, and testing sets.
- Implement logistic regression from scratch using NumPy.
- Train the model using mini-batch gradient descent and Adam optimization.
- Apply class weighting to address target imbalance.
- Select a classification threshold using validation data.
- Evaluate model performance using classification metrics.

## Dataset

IBM Telco Customer Churn dataset.

Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Download the CSV and place it inside the `data/` directory.

The downloaded dataset is not included in this GitHub repository.

## Technologies

- Python
- NumPy
- CSV module
- pathlib

## Project Structure

```text
Project34_Customer_Churn_Prediction/
├── data/
├── outputs/
├── models/
├── main.py
├── README.md
└── requirements.txt
```

## Installation

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Machine Learning Workflow

1. Data loading
2. Missing-value handling
3. Categorical encoding
4. Numerical feature standardization
5. Stratified dataset splitting
6. Class-weight calculation
7. Logistic regression training
8. Threshold selection
9. Model evaluation
10. Saving predictions and model parameters

## Model

Logistic Regression implemented from scratch using NumPy.

The model uses:
- Sigmoid activation
- Binary cross-entropy
- Mini-batch training
- Adam optimization
- L2 regularization
- Class weighting

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Confusion matrix counts

## Generated Files

The project generates:

- `outputs/training_history.csv`
- `outputs/test_predictions.csv`
- `outputs/evaluation_report.txt`
- `models/customer_churn_model.npz`

## Learning Outcomes

This project demonstrates practical NumPy applications in:

- Data preprocessing
- Feature engineering
- Logistic regression
- Gradient descent
- Model evaluation
- Classification threshold selection
- Handling imbalanced datasets

## Important Note

This is an educational machine learning project. Predictions should not be used as the sole basis for real customer retention decisions.

## Author

Athul Sathyan

GitHub: https://github.com/athulsathyan136-alt
