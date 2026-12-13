
# Project 49: Optimizer Comparison From Scratch

## Overview

This project implements and compares four machine learning optimization algorithms using NumPy.

The goal is to train a simple linear model to learn the relationship:

y = 3x

The project demonstrates how different optimizers update model weights and minimize Mean Squared Error (MSE).

## Optimizers Implemented

1. Gradient Descent (Batch)
2. Momentum
3. RMSProp
4. Adam

## Technologies Used

- Python
- NumPy
- Matplotlib

## Dataset

The training dataset is generated using NumPy.

- Input: X = [1, 2, 3, ..., 10]
- Target: y = 3 * X
- Initial weight: 0
- Loss function: Mean Squared Error

## Results

| Optimizer | Final Weight | Absolute Error |
|---|---:|---:|
| SGD | 2.999006 | 0.000994 |
| Momentum | 3.015077 | 0.015077 |
| RMSProp | 2.999998 | 0.000002 |
| Adam | 2.943401 | 0.056599 |

Expected weight: 3.0

These results use 100 epochs and the selected hyperparameters in the implementation. They are specific to this experiment.

## Visualization

The project generates a comparison chart:

`outputs/optimizer_comparison.png`

## Project Structure

```text
Project49_Optimizer_Comparison/
│
├── main.py
├── plot_results.py
├── requirements.txt
├── README.md
│
└── outputs/
    └── optimizer_comparison.png
```

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Train and compare optimizers:

```bash
python main.py
```

Generate the visualization:

```bash
python plot_results.py
```

## Learning Outcomes

- Understanding gradient descent
- Understanding Momentum
- Understanding RMSProp
- Understanding Adam
- Implementing optimizers using NumPy
- Comparing optimization performance
- Visualizing machine learning results

## Author

Athul Sathyan

GitHub: https://github.com/athulsathyan136-alt
