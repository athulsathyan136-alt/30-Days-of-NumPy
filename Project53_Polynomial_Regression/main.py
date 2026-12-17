
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# PROJECT 53: POLYNOMIAL REGRESSION
# ==========================================

np.random.seed(42)

# ==========================================
# 1. CREATE NONLINEAR DATASET
# ==========================================

X = np.linspace(-5, 5, 100).reshape(-1, 1)

# Actual relationship: y = 2x² + 3x + 5
noise = np.random.normal(0, 3, size=(100, 1))

y = 2 * X**2 + 3 * X + 5 + noise

print("Original Feature Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================================
# 2. CREATE POLYNOMIAL FEATURES
# ==========================================

# Features: x and x²
X_poly = np.column_stack([
    X.flatten(),
    X.flatten() ** 2
])

print("\nPolynomial Feature Shape:", X_poly.shape)

# ==========================================
# 3. STANDARDIZE FEATURES
# ==========================================

X_mean = np.mean(X_poly, axis=0)
X_std = np.std(X_poly, axis=0)

X_scaled = (X_poly - X_mean) / X_std

# ==========================================
# 4. INITIALIZE PARAMETERS
# ==========================================

number_of_samples = X_scaled.shape[0]
number_of_features = X_scaled.shape[1]

weights = np.zeros((number_of_features, 1))
bias = 0.0

learning_rate = 0.05
epochs = 2000

loss_history = []

print("\nInitial Weights:")
print(weights)

print("Initial Bias:", bias)

# ==========================================
# 5. GRADIENT DESCENT
# ==========================================

for epoch in range(epochs):

    # Forward propagation
    predictions = np.dot(X_scaled, weights) + bias

    # Calculate errors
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

    if (epoch + 1) % 400 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss:.6f}")

# ==========================================
# 6. FINAL PREDICTIONS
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

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

mae = np.mean(np.abs(y - final_predictions))
rmse = np.sqrt(final_loss)

ss_total = np.sum((y - np.mean(y)) ** 2)
ss_residual = np.sum((y - final_predictions) ** 2)

r2_score = 1 - (ss_residual / ss_total)

print("\n========== MODEL EVALUATION ==========")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2_score, 4))

# ==========================================
# 8. SAVE OUTPUT GRAPHS
# ==========================================

os.makedirs("outputs", exist_ok=True)

# Polynomial Regression Curve
plt.figure(figsize=(10, 6))

plt.scatter(
    X.flatten(),
    y.flatten(),
    label="Actual Data"
)

plt.plot(
    X.flatten(),
    final_predictions.flatten(),
    label="Polynomial Regression",
    linewidth=2
)

plt.title("Polynomial Regression from Scratch")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("outputs/polynomial_regression.png", dpi=300)
plt.close()

# Loss Curve
plt.figure(figsize=(10, 5))

plt.plot(loss_history)

plt.title("Polynomial Regression - Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.grid(True)

plt.tight_layout()
plt.savefig("outputs/loss_curve.png", dpi=300)
plt.close()

print("\nGraphs saved successfully!")
print("Project completed successfully!")
