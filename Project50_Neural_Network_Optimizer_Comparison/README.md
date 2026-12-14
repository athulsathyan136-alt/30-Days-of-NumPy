
# Project 50: Neural Network Optimizer Comparison

## Overview

This project implements and compares four popular optimization algorithms using a neural network built entirely from scratch with NumPy.

The neural network learns the XOR logical operation. The project demonstrates how different optimizers update weights and biases during neural network training.

## Neural Network Architecture

- Input Layer: 2 neurons
- Hidden Layer: 8 neurons
- Output Layer: 1 neuron
- Activation Function: Sigmoid
- Loss Function: Binary Cross-Entropy
- Training Epochs: 10,000

## Dataset

The project uses the XOR dataset:

| Input 1 | Input 2 | Output |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

## Optimizers Implemented

1. Stochastic Gradient Descent (SGD)
2. Momentum
3. RMSProp
4. Adam

## Experimental Results

All four optimizers achieved 100% classification accuracy.

| Optimizer | Accuracy | Final Loss |
|---|---:|---:|
| SGD | 100% | 0.0129556950 |
| Momentum | 100% | 0.0128499999 |
| RMSProp | 100% | 0.0000000100 |
| Adam | 100% | 0.0000102020 |

**Observation:** RMSProp achieved the lowest final loss in this experiment.

Note: The optimizers use different learning rates, so this is a comparison of the selected configurations rather than a controlled universal ranking.

## Loss Comparison

The following graph compares the training loss of all four optimizers.

![Optimizer Comparison](outputs/optimizer_comparison.png)

## Project Structure

```text
Project50_Neural_Network_Optimizer_Comparison/
│
├── main.py
├── plot_results.py
├── project_report.txt
├── README.md
│
└── outputs/
    ├── optimizer_results.npz
    └── optimizer_comparison.png
```

## Technologies Used

- Python
- NumPy
- Matplotlib

## Installation

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

## Run the Project

Train and compare all four optimizers:

```bash
python main.py
```

Generate the comparison graph:

```bash
python plot_results.py
```

## Key Learning Outcomes

- Neural network architecture
- Forward propagation
- Backpropagation
- Gradient descent
- Momentum-based optimization
- Adaptive learning rates
- RMSProp
- Adam and bias correction
- Loss comparison and visualization
- NumPy-based neural network implementation

## Conclusion

This project provides practical experience implementing four optimization algorithms and understanding their behavior during neural network training.

It demonstrates how optimizer selection and learning-rate configuration influence the training process.

---

**Author:** Athul Sathyan

**Project:** 30 Days of NumPy — Project 50
```

### 3. Create requirements.txt

Run:

```powershell
code requirements.txt
```

Paste:

```text
numpy
matplotlib
```

Save both files.

### 4. Verify your project files

Run:

```powershell
Get-ChildItem -Recurse -File
```

You should see all five project files plus the two output files.

<badge color="success">Project documentation ready</badge>

Send me the output of `Get-ChildItem -Recurse -File`. Next, we'll verify Git status and push Project 50 to GitHub.