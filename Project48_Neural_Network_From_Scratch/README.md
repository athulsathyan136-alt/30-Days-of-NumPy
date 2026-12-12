# Project 48: Neural Network From Scratch

## Overview
A binary classification neural network built entirely from scratch using NumPy. The project solves the XOR problem using forward propagation, backpropagation, and gradient descent.

## Architecture
- Input layer: 2 neurons
- Hidden layer: 8 neurons
- Output layer: 1 neuron
- Hidden activation: Tanh
- Output activation: Sigmoid
- Loss function: Binary Cross-Entropy
- Optimizer: Gradient Descent

## Dataset

| Input 1 | Input 2 | Output |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

## Technologies
- Python
- NumPy

## Training Configuration
- Epochs: 10,000
- Learning rate: 0.1
- Random seed: 42

## Results
- Initial loss: 0.738491
- Final loss: 0.001936
- Training accuracy: 100%

## Project Structure

```text
Project48_Neural_Network_From_Scratch/
├── data/
├── outputs/
│   ├── training_history.csv
│   ├── trained_model.npz
│   └── project_report.txt
├── main.py
├── README.md
└── requirements.txt
```

## How to Run

```bash
python -m pip install -r requirements.txt
python main.py
```

## Key Concepts Learned
1. Neural network architecture
2. Weight and bias initialization
3. Activation functions
4. Forward propagation
5. Binary cross-entropy
6. Backpropagation
7. Gradient descent
8. Model evaluation
9. Saving trained parameters

## Author
Athul Sathyan

GitHub: [athulsathyan136-alt](https://github.com/athulsathyan136-alt)