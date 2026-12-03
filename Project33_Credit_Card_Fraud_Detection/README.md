# Project 33 – Credit Card Fraud Detection Using NumPy

## Overview

A machine-learning classification project that detects potentially fraudulent credit-card transactions using Logistic Regression implemented from scratch with NumPy.

The project uses a real-world imbalanced dataset and focuses on detecting rare fraud cases.

## Objectives

- Load and process credit-card transaction data.
- Perform chronological training, validation, and test splitting.
- Standardize features without data leakage.
- Handle class imbalance using class-weighted loss.
- Implement Logistic Regression using NumPy.
- Train the model using the Adam optimizer.
- Tune the classification threshold.
- Evaluate using precision, recall, F1-score and Average Precision.

## Dataset

Credit Card Fraud Detection dataset:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download `creditcard.csv` and place it inside the `data/` directory.

The dataset is not included in this repository because of its large size.

## Technologies

- Python
- NumPy
- CSV
- pathlib

## Installation

```powershell
python -m pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

## Model

Logistic Regression implemented from scratch using:

- Sigmoid activation
- Weighted Binary Cross-Entropy
- Gradient Descent
- Adam optimizer
- L2 regularization

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Average Precision
- True Positives
- True Negatives
- False Positives
- False Negatives

## Learning Outcomes

- Imbalanced classification
- Class weighting
- Logistic Regression
- Binary cross-entropy
- Adam optimization
- Threshold tuning
- Confusion matrix
- Precision-recall evaluation
- Chronological data splitting

## Important Note

The model is an educational prototype. The selected classification threshold is determined using validation data, and final evaluation is performed on a separate test set.

This project is not a production banking fraud detection system.

## Author

Athul Sathyan

GitHub: https://github.com/athulsathyan136-alt