# Project 48: Neural Network From Scratch
# XOR Classification using NumPy

import numpy as np
import csv
from pathlib import Path


# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# Reproducibility
np.random.seed(42)


# Neural network configuration
INPUT_SIZE = 2
HIDDEN_SIZE = 8
OUTPUT_SIZE = 1

LEARNING_RATE = 0.1
EPOCHS = 10000
# Generate XOR dataset

def create_dataset():

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    y = np.array([
        [0],
        [1],
        [1],
        [0]
    ], dtype=float)

    return X, y


# Load dataset
X, y = create_dataset()

print("Input data:")
print(X)

print("\nExpected output:")
print(y)
# Initialize weights and biases

def initialize_parameters():

    W1 = np.random.randn(INPUT_SIZE, HIDDEN_SIZE) * 0.5
    b1 = np.zeros((1, HIDDEN_SIZE))

    W2 = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE) * 0.5
    b2 = np.zeros((1, OUTPUT_SIZE))

    return W1, b1, W2, b2


# Initialize network parameters
W1, b1, W2, b2 = initialize_parameters()

print("\nWeight and bias shapes:")
print("W1:", W1.shape)
print("b1:", b1.shape)
print("W2:", W2.shape)
print("b2:", b2.shape)
# Activation functions

def tanh(x):
    return np.tanh(x)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Derivatives of activation functions

def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2


def sigmoid_derivative(x):
    return sigmoid(x) * (1 - sigmoid(x))
print("\nActivation function tests:")
print("Tanh:", tanh(np.array([-1, 0, 1])))
print("Sigmoid:", sigmoid(np.array([-1, 0, 1])))
# Forward propagation

def forward_propagation(X, W1, b1, W2, b2):

    Z1 = np.dot(X, W1) + b1
    A1 = tanh(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    return Z1, A1, Z2, A2
# Test forward propagation

Z1, A1, Z2, A2 = forward_propagation(X, W1, b1, W2, b2)

print("\nForward propagation:")
print("Hidden layer output shape:", A1.shape)
print("Prediction shape:", A2.shape)
print("Initial predictions:")
print(A2)
# Binary Cross-Entropy Loss

def calculate_loss(y, A2):

    epsilon = 1e-8

    A2 = np.clip(A2, epsilon, 1 - epsilon)

    loss = -np.mean(
        y * np.log(A2) +
        (1 - y) * np.log(1 - A2)
    )

    return loss
# Test loss calculation

initial_loss = calculate_loss(y, A2)

print("\nInitial loss:")
print(initial_loss)
# Backpropagation

def backward_propagation(X, y, Z1, A1, A2, W2):

    m = X.shape[0]

    # Output layer gradients
    dZ2 = A2 - y

    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    # Hidden layer gradients
    dA1 = np.dot(dZ2, W2.T)

    dZ1 = dA1 * (1 - A1 ** 2)

    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    return dW1, db1, dW2, db2
# Test backpropagation

dW1, db1, dW2, db2 = backward_propagation(
    X, y, Z1, A1, A2, W2
)

print("\nGradient shapes:")
print("dW1:", dW1.shape)
print("db1:", db1.shape)
print("dW2:", dW2.shape)
print("db2:", db2.shape)
# Update network parameters using gradient descent

def update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2):

    W1 = W1 - LEARNING_RATE * dW1
    b1 = b1 - LEARNING_RATE * db1

    W2 = W2 - LEARNING_RATE * dW2
    b2 = b2 - LEARNING_RATE * db2

    return W1, b1, W2, b2
# Test gradient descent update

W1_new, b1_new, W2_new, b2_new = update_parameters(
    W1, b1, W2, b2,
    dW1, db1, dW2, db2
)

print("\nParameter update test:")
print("Old W1 first value:", W1[0, 0])
print("New W1 first value:", W1_new[0, 0])
# Train the neural network

def train_network(X, y, W1, b1, W2, b2):

    loss_history = []

    for epoch in range(EPOCHS):

        # Forward propagation
        Z1, A1, Z2, A2 = forward_propagation(
            X, W1, b1, W2, b2
        )

        # Calculate loss
        loss = calculate_loss(y, A2)

        loss_history.append(loss)

        # Backpropagation
        dW1, db1, dW2, db2 = backward_propagation(
            X, y, Z1, A1, A2, W2
        )

        # Update parameters
        W1, b1, W2, b2 = update_parameters(
            W1, b1, W2, b2,
            dW1, db1, dW2, db2
        )

        # Display training progress
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.6f}")

    return W1, b1, W2, b2, loss_history
# Start neural network training

print("\nStarting training...")

W1, b1, W2, b2, loss_history = train_network(
    X, y, W1, b1, W2, b2
)

print("\nTraining completed!")
print("Initial loss:", loss_history[0])
print("Final loss:", loss_history[-1])
# Make predictions

def predict(X, W1, b1, W2, b2):

    _, _, _, A2 = forward_propagation(
        X, W1, b1, W2, b2
    )

    predictions = (A2 >= 0.5).astype(int)

    return predictions, A2


# Calculate accuracy

def calculate_accuracy(y, predictions):

    accuracy = np.mean(y == predictions) * 100

    return accuracy
# Evaluate trained network

predictions, probabilities = predict(
    X, W1, b1, W2, b2
)

accuracy = calculate_accuracy(y, predictions)

print("\nFinal predictions:")
print(predictions)

print("\nPrediction probabilities:")
print(probabilities)

print("\nActual outputs:")
print(y)

print(f"\nAccuracy: {accuracy:.2f}%")
# Save training history

def save_training_history(loss_history):

    file_path = OUTPUT_DIR / "training_history.csv"

    with open(file_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Epoch", "Loss"])

        for epoch, loss in enumerate(loss_history):
            writer.writerow([epoch + 1, loss])

    print("\nTraining history saved:", file_path)
    # Save training history
save_training_history(loss_history)
# Save trained model

def save_model(W1, b1, W2, b2):

    model_path = OUTPUT_DIR / "trained_model.npz"

    np.savez(
        model_path,
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2
    )

    print("\nTrained model saved:", model_path)
    # Save trained model
save_model(W1, b1, W2, b2)
# Generate final project report

def generate_report(accuracy, initial_loss, final_loss):

    report_path = OUTPUT_DIR / "project_report.txt"

    with open(report_path, "w") as file:

        file.write("NEURAL NETWORK FROM SCRATCH\n")
        file.write("=" * 40 + "\n\n")

        file.write("Project: XOR Classification\n")
        file.write("Library: NumPy\n")
        file.write("Architecture: 2 -> 8 -> 1\n")
        file.write(f"Training epochs: {EPOCHS}\n")
        file.write(f"Learning rate: {LEARNING_RATE}\n\n")

        file.write(f"Initial loss: {initial_loss:.6f}\n")
        file.write(f"Final loss: {final_loss:.6f}\n")
        file.write(f"Accuracy: {accuracy:.2f}%\n\n")

        file.write("Model files:\n")
        file.write("training_history.csv\n")
        file.write("trained_model.npz\n")

    print("\nProject report saved:", report_path)
    # Generate final report

generate_report(
    accuracy,
    loss_history[0],
    loss_history[-1]
)