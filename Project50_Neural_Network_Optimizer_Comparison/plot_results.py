
import numpy as np
import matplotlib.pyplot as plt
import os

# Load saved optimizer results
data = np.load("outputs/optimizer_results.npz")

sgd_loss = data["sgd_loss"]
momentum_loss = data["momentum_loss"]
rmsprop_loss = data["rmsprop_loss"]
adam_loss = data["adam_loss"]

# Create output directory
os.makedirs("outputs", exist_ok=True)

# Plot optimizer loss curves
plt.figure(figsize=(12, 7))

plt.plot(sgd_loss, label="SGD")
plt.plot(momentum_loss, label="Momentum")
plt.plot(rmsprop_loss, label="RMSProp")
plt.plot(adam_loss, label="Adam")

# Log scale helps compare different loss magnitudes
plt.yscale("log")

plt.title("Neural Network Optimizer Comparison")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross-Entropy Loss (Log Scale)")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

# Save graph
plt.savefig(
    "outputs/optimizer_comparison.png",
    dpi=300
)

plt.show()

print("Optimizer comparison graph saved successfully!")
print("File: outputs/optimizer_comparison.png")
