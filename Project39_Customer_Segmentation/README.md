# Project 39 – Customer Segmentation Using NumPy

## Overview

An unsupervised machine-learning project that groups customers based on age, annual income, spending score, and purchase frequency.

K-Means clustering is implemented from scratch using NumPy without scikit-learn.

## Objectives

- Generate illustrative customer data.
- Load and validate customer records.
- Standardize numerical features.
- Implement K-Means clustering.
- Assign customers to five clusters.
- Calculate cluster centroids.
- Analyze customer spending behavior.
- Calculate clustering inertia.
- Export customer assignments and reports.

## Technologies

- Python
- NumPy
- CSV
- pathlib

## Project Structure

```text
Project39_Customer_Segmentation/
│
├── data/
│   └── customers.csv
│
├── outputs/
│   ├── customer_cluster_assignments.csv
│   ├── cluster_summary.csv
│   └── segmentation_report.txt
│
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

## Algorithm

K-Means clustering:

1. Initialize cluster centroids.
2. Calculate Euclidean distances.
3. Assign observations to their nearest centroid.
4. Update centroid positions.
5. Repeat until convergence or the maximum iteration limit.

## NumPy Concepts Practiced

- Array broadcasting
- Array indexing
- Boolean indexing
- Standardization
- Euclidean distance
- `np.mean()`
- `np.std()`
- `np.sum()`
- `np.argmin()`
- `np.argsort()`
- `np.linalg.norm()`
- `np.newaxis`

## Outputs

- Customer cluster assignments.
- Cluster summary.
- Segmentation report.

## Dataset

The customer dataset is simulated using NumPy for educational purposes. It does not contain real customer records.

## Limitations

- The number of clusters is fixed at five.
- K-Means can depend on initial centroid selection.
- Different runs or initializations can produce different cluster labels.
- Standardization is necessary because features have different scales.
- The model does not establish causal relationships or predict future customer behavior.

## Learning Outcome

This project demonstrates how to implement an unsupervised machine-learning algorithm using NumPy and analyze customer groups without using a machine-learning library.