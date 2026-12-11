
# Project 47: PCA Dimensionality Reduction

## Overview
This project implements Principal Component Analysis (PCA) using NumPy.

PCA is a dimensionality reduction technique that transforms a dataset with many features into fewer features while preserving as much information (variance) as possible.

## Objectives
- Generate a sample dataset with 5 features.
- Standardize the dataset.
- Calculate the covariance matrix.
- Calculate eigenvalues and eigenvectors.
- Select the top 2 principal components.
- Reduce the dataset from 5 dimensions to 2 dimensions.
- Calculate reconstruction error.

## Technologies
- Python
- NumPy

## Project Structure

```text
Project47_PCA_Dimensionality_Reduction/
│
├── data/
│   └── original_dataset.csv
│
├── outputs/
│   ├── reduced_dataset.csv
│   ├── principal_components.csv
│   └── report.txt
│
├── main.py
├── requirements.txt
└── README.md
```

## How to Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

## Expected Result

- Original dataset: 300 rows and 5 features.
- Reduced dataset: 300 rows and 2 principal components.
- PCA explained variance and reconstruction error displayed.

## Key Learning

PCA creates new features called principal components. These components retain as much of the original dataset's variance as possible while reducing dimensionality.

## Author
Athul Sathyan
