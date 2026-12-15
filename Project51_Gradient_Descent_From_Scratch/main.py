
import numpy as np
import matplotlib.pyplot as plt
import os

# Dataset: y = 3x + 2
X = np.arange(1, 11, dtype=float)
y = 3 * X + 2

# Initial model parameters
weight = 0.0
bias = 0.0

# Training configuration
learning_rate = 0.01
epochs = 1000

loss_history = []

# Gradient Descent
for epoch in range(epochs):

    predictions = weight * X + bias

    errors = predictions - y

    loss = np.mean(errors ** 2)
    loss_history.append(loss)

    # Calculate gradients
    dw = 2 * np.mean(errors * X)
    db = 2 * np.mean(errors)

    # Update parameters
    weight -= learning_rate * dw
    bias -= learning_rate * db

# Final predictions
final_predictions = weight * X + bias

print("========== GRADIENT DESCENT RESULTS ==========")
print("Final Weight:", weight)
print("Final Bias:", bias)
print("Final Loss:", loss_history[-1])

print("\nActual Values:")
print(y)

print("\nPredicted Values:")
print(np.round(final_predictions, 2))

# Save graph
os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(9, 5))
plt.plot(loss_history)

plt.title("Gradient Descent - Loss Reduction")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.grid(True)

plt.tight_layout()
plt.savefig("outputs/gradient_descent.png", dpi=300)
plt.show()

print("\nGraph saved successfully!")