
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# PROJECT 54: LOGISTIC REGRESSION FROM SCRATCH
# ==========================================

np.random.seed(42)

# ==========================================
# 1. CREATE SYNTHETIC DATASET
# ==========================================

number_of_samples = 400

# Feature 1: Study hours per day
study_hours = np.random.uniform(0, 10, number_of_samples)

# Feature 2: Attendance percentage
attendance = np.random.uniform(40, 100, number_of_samples)

X = np.column_stack((study_hours, attendance))

# Generate probabilities using a logistic relationship
logits = -8 + 0.8 * study_hours + 0.07 * attendance

probabilities = 1 / (1 + np.exp(-logits))

# Generate binary labels
y = np.random.binomial(1, probabilities).reshape(-1, 1)

print("========== DATASET INFORMATION ==========")
print("Feature Shape:", X.shape)
print("Target Shape:", y.shape)
print("Passed Students:", np.sum(y == 1))
print("Failed Students:", np.sum(y == 0))

# ==========================================
# 2. TRAIN-TEST SPLIT
# ==========================================

indices = np.random.permutation(number_of_samples)

train_size = int(0.8 * number_of_samples)

train_indices = indices[:train_size]
test_indices = indices[train_size:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# ==========================================
# 3. FEATURE STANDARDIZATION
# ==========================================

X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train, axis=0)

X_train_scaled = (X_train - X_mean) / X_std
X_test_scaled = (X_test - X_mean) / X_std

# ==========================================
# 4. INITIALIZE MODEL PARAMETERS
# ==========================================

number_of_features = X_train_scaled.shape[1]

weights = np.zeros((number_of_features, 1))
bias = 0.0

learning_rate = 0.05
epochs = 3000

loss_history = []

print("\nInitial Weights:")
print(weights)

print("Initial Bias:", bias)

# ==========================================
# 5. SIGMOID FUNCTION
# ==========================================

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


# ==========================================
# 6. BINARY CROSS-ENTROPY LOSS
# ==========================================

def binary_cross_entropy(y_true, predictions):

    epsilon = 1e-9

    predictions = np.clip(
        predictions,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y_true * np.log(predictions)
        + (1 - y_true) * np.log(1 - predictions)
    )

    return loss


# ==========================================
# 7. TRAIN MODEL USING GRADIENT DESCENT
# ==========================================

number_of_samples_train = X_train_scaled.shape[0]

for epoch in range(epochs):

    # Forward propagation
    z = np.dot(X_train_scaled, weights) + bias

    predictions = sigmoid(z)

    # Calculate loss
    loss = binary_cross_entropy(y_train, predictions)

    loss_history.append(loss)

    # Calculate gradients
    errors = predictions - y_train

    dw = np.dot(X_train_scaled.T, errors) / number_of_samples_train

    db = np.mean(errors)

    # Update parameters
    weights -= learning_rate * dw

    bias -= learning_rate * db

    if (epoch + 1) % 500 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Loss: {loss:.6f}"
        )

# ==========================================
# 8. MAKE TEST PREDICTIONS
# ==========================================

test_probabilities = sigmoid(
    np.dot(X_test_scaled, weights) + bias
)

# Classification threshold = 0.5
test_predictions = (test_probabilities >= 0.5).astype(int)

# ==========================================
# 9. MODEL EVALUATION
# ==========================================

accuracy = np.mean(test_predictions == y_test)

true_positive = np.sum(
    (test_predictions == 1) & (y_test == 1)
)

true_negative = np.sum(
    (test_predictions == 0) & (y_test == 0)
)

false_positive = np.sum(
    (test_predictions == 1) & (y_test == 0)
)

false_negative = np.sum(
    (test_predictions == 0) & (y_test == 1)
)

precision = true_positive / max(
    true_positive + false_positive, 1
)

recall = true_positive / max(
    true_positive + false_negative, 1
)

f1_score = (
    2 * precision * recall / max(precision + recall, 1e-9)
)

test_loss = binary_cross_entropy(
    y_test,
    test_probabilities
)

print("\n========== MODEL RESULTS ==========")

print("\nTrained Weights:")
print(weights)

print("\nTrained Bias:")
print(bias)

print("\nTest Loss:", round(test_loss, 4))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1_score, 4))

print("\n========== CONFUSION MATRIX ==========")

print("True Positive:", true_positive)
print("True Negative:", true_negative)
print("False Positive:", false_positive)
print("False Negative:", false_negative)

# ==========================================
# 10. SAVE LOSS CURVE
# ==========================================

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(9, 5))

plt.plot(loss_history)

plt.title("Logistic Regression - Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/loss_curve.png",
    dpi=300
)

plt.close()

# ==========================================
# 11. VISUALIZE DECISION BOUNDARY
# ==========================================

plt.figure(figsize=(9, 6))

plt.scatter(
    X_test[:, 0],
    X_test[:, 1],
    c=y_test.flatten(),
    cmap="coolwarm",
    edgecolors="black",
    label="Actual Test Classes"
)

# Create grid for decision boundary
x_min = X[:, 0].min() - 0.5
x_max = X[:, 0].max() + 0.5

y_min = X[:, 1].min() - 5
y_max = X[:, 1].max() + 5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 150),
    np.linspace(y_min, y_max, 150)
)

grid = np.column_stack((
    xx.ravel(),
    yy.ravel()
))

# Scale grid using training statistics
grid_scaled = (grid - X_mean) / X_std

# Predict probabilities
grid_probabilities = sigmoid(
    np.dot(grid_scaled, weights) + bias
)

grid_probabilities = grid_probabilities.reshape(xx.shape)

# Draw decision boundary at probability 0.5
plt.contour(
    xx,
    yy,
    grid_probabilities,
    levels=[0.5],
    colors="black",
    linewidths=2
)

plt.title("Student Pass/Fail - Decision Boundary")
plt.xlabel("Study Hours Per Day")
plt.ylabel("Attendance Percentage")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/decision_boundary.png",
    dpi=300
)

plt.close()

print("\nGraphs saved successfully!")
print("Project completed successfully!")
