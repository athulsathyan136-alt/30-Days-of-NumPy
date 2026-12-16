
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# PROJECT 52: MULTIPLE LINEAR REGRESSION
# ==========================================

# Reproducibility
np.random.seed(42)

# ==========================================
# 1. CREATE DATASET
# ==========================================

# Features:
# Column 1: House size (1000 sq. ft. units)
# Column 2: Number of bedrooms
# Column 3: House age (years)

X = np.array([
    [1.0, 2, 10],
    [1.5, 3, 8],
    [2.0, 3, 5],
    [2.5, 4, 4],
    [3.0, 4, 2],
    [3.5, 5, 3],
    [4.0, 5, 1],
    [4.5, 6, 2],
    [5.0, 6, 1],
    [5.5, 7, 0],
    [2.2, 3, 7],
    [3.8, 5, 4],
    [4.2, 6, 3],
    [1.8, 2, 9],
    [4.8, 6, 2]
], dtype=float)

# House price in thousands
# Relationship: price = 50*size + 20*bedrooms - 3*age + 100
y = (
    50 * X[:, 0]
    + 20 * X[:, 1]
    - 3 * X[:, 2]
    + 100
).reshape(-1, 1)

print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================================
# 2. FEATURE STANDARDIZATION
# ==========================================

X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)

X_scaled = (X - X_mean) / X_std

# ==========================================
# 3. INITIALIZE PARAMETERS
# ==========================================

number_of_samples = X_scaled.shape[0]
number_of_features = X_scaled.shape[1]

weights = np.zeros((number_of_features, 1))
bias = 0.0

learning_rate = 0.05
epochs = 3000

loss_history = []

print("\nInitial Weights:")
print(weights)

print("\nInitial Bias:", bias)

# ==========================================
# 4. GRADIENT DESCENT TRAINING
# ==========================================

for epoch in range(epochs):

    # Forward propagation
    predictions = np.dot(X_scaled, weights) + bias

    # Calculate error
    errors = predictions - y

    # Mean Squared Error
    loss = np.mean(errors ** 2)
    loss_history.append(loss)

    # Calculate gradients
    dw = (2 / number_of_samples) * np.dot(X_scaled.T, errors)
    db = 2 * np.mean(errors)

    # Update parameters
    weights -= learning_rate * dw
    bias -= learning_rate * db

    if (epoch + 1) % 500 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss:.6f}")

# ==========================================
# 5. FINAL PREDICTIONS
# ==========================================

final_predictions = np.dot(X_scaled, weights) + bias

final_loss = np.mean((final_predictions - y) ** 2)

print("\n========== FINAL RESULTS ==========")

print("\nTrained Weights:")
print(weights)

print("\nTrained Bias:")
print(bias)

print("\nFinal MSE:")
print(final_loss)

print("\nActual House Prices:")
print(y.flatten())

print("\nPredicted House Prices:")
print(np.round(final_predictions.flatten(), 2))

# ==========================================
# 6. MODEL EVALUATION
# ==========================================

mae = np.mean(np.abs(y - final_predictions))
rmse = np.sqrt(final_loss)

ss_total = np.sum((y - np.mean(y)) ** 2)
ss_residual = np.sum((y - final_predictions) ** 2)

r2_score = 1 - (ss_residual / ss_total)

print("\n========== MODEL EVALUATION ==========")
print("MAE:", round(mae, 6))
print("RMSE:", round(rmse, 6))
print("R2 Score:", round(r2_score, 6))

# ==========================================
# 7. SAVE OUTPUTS
# ==========================================

os.makedirs("outputs", exist_ok=True)

# Loss curve
plt.figure(figsize=(9, 5))
plt.plot(loss_history)

plt.title("Multiple Linear Regression - Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.grid(True)

plt.tight_layout()
plt.savefig("outputs/loss_curve.png", dpi=300)
plt.close()

# Actual vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(y, final_predictions)

minimum = min(y.min(), final_predictions.min())
maximum = max(y.max(), final_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Price (Thousands)")
plt.ylabel("Predicted Price (Thousands)")
plt.grid(True)

plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png", dpi=300)
plt.close()

print("\nGraphs saved successfully!")
print("Project completed successfully!")
