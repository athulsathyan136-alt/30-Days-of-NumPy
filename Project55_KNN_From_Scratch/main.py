
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# PROJECT 55: KNN FROM SCRATCH USING NUMPY
# ==========================================

rng = np.random.default_rng(42)

# ==========================================
# 1. CREATE SYNTHETIC DATASET
# ==========================================

# Two features:
# Feature 1: Petal length
# Feature 2: Petal width

class_0 = rng.normal(
    loc=[2.0, 0.7],
    scale=[0.45, 0.2],
    size=(150, 2)
)

class_1 = rng.normal(
    loc=[4.5, 1.5],
    scale=[0.55, 0.25],
    size=(150, 2)
)

class_2 = rng.normal(
    loc=[6.0, 2.2],
    scale=[0.6, 0.25],
    size=(150, 2)
)

X = np.vstack((class_0, class_1, class_2))

y = np.concatenate((
    np.zeros(150, dtype=int),
    np.ones(150, dtype=int),
    np.full(150, 2, dtype=int)
))

class_names = [
    "Flower A",
    "Flower B",
    "Flower C"
]

print("========== DATASET INFORMATION ==========")
print("Feature Shape:", X.shape)
print("Target Shape:", y.shape)

for class_id, name in enumerate(class_names):
    print(f"{name}: {np.sum(y == class_id)} samples")

# ==========================================
# 2. TRAIN-TEST SPLIT
# ==========================================

indices = rng.permutation(len(X))

train_size = int(0.8 * len(X))

train_indices = indices[:train_size]
test_indices = indices[train_size:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ==========================================
# 3. FEATURE STANDARDIZATION
# ==========================================

X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train, axis=0)

X_train_scaled = (X_train - X_mean) / X_std
X_test_scaled = (X_test - X_mean) / X_std

# ==========================================
# 4. EUCLIDEAN DISTANCE
# ==========================================

def euclidean_distance(point1, point2):

    distance = np.sqrt(
        np.sum((point1 - point2) ** 2)
    )

    return distance


# ==========================================
# 5. KNN CLASSIFIER
# ==========================================

def knn_predict(X_train, y_train, X_test, k):

    predictions = []

    for test_point in X_test:

        # Calculate distance from test point
        # to every training point

        distances = np.sqrt(
            np.sum(
                (X_train - test_point) ** 2,
                axis=1
            )
        )

        # Find indices of k nearest neighbors
        nearest_indices = np.argsort(distances)[:k]

        # Get labels of nearest neighbors
        nearest_labels = y_train[nearest_indices]

        # Majority voting
        votes = np.bincount(
            nearest_labels,
            minlength=3
        )

        predicted_class = np.argmax(votes)

        predictions.append(predicted_class)

    return np.array(predictions)


# ==========================================
# 6. TRAIN AND PREDICT
# ==========================================

K = 5

print("\n========== KNN CONFIGURATION ==========")
print("K Value:", K)
print("Distance Metric: Euclidean Distance")
print("Voting Method: Majority Voting")

test_predictions = knn_predict(
    X_train_scaled,
    y_train,
    X_test_scaled,
    K
)

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

accuracy = np.mean(test_predictions == y_test)

number_of_classes = len(class_names)

confusion_matrix = np.zeros(
    (number_of_classes, number_of_classes),
    dtype=int
)

for actual, predicted in zip(y_test, test_predictions):

    confusion_matrix[actual, predicted] += 1

precision_scores = []
recall_scores = []
f1_scores = []

for class_id in range(number_of_classes):

    true_positive = confusion_matrix[class_id, class_id]

    false_positive = (
        np.sum(confusion_matrix[:, class_id])
        - true_positive
    )

    false_negative = (
        np.sum(confusion_matrix[class_id, :])
        - true_positive
    )

    precision = true_positive / max(
        true_positive + false_positive, 1
    )

    recall = true_positive / max(
        true_positive + false_negative, 1
    )

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-9)
    )

    precision_scores.append(precision)
    recall_scores.append(recall)
    f1_scores.append(f1)

macro_precision = np.mean(precision_scores)
macro_recall = np.mean(recall_scores)
macro_f1 = np.mean(f1_scores)

print("\n========== MODEL RESULTS ==========")

print("K Value:", K)
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro Precision:", round(macro_precision, 4))
print("Macro Recall:", round(macro_recall, 4))
print("Macro F1 Score:", round(macro_f1, 4))

print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix)

# ==========================================
# 8. EXPERIMENT WITH DIFFERENT K VALUES
# ==========================================

print("\n========== K VALUE COMPARISON ==========")

k_values = [1, 3, 5, 7, 9, 11]

k_accuracies = []

for k in k_values:

    predictions = knn_predict(
        X_train_scaled,
        y_train,
        X_test_scaled,
        k
    )

    score = np.mean(predictions == y_test)

    k_accuracies.append(score)

    print(
        f"K = {k}, "
        f"Accuracy = {score * 100:.2f}%"
    )

best_k = k_values[np.argmax(k_accuracies)]

print("\nBest K Value:", best_k)

# ==========================================
# 9. SAVE OUTPUTS
# ==========================================

os.makedirs("outputs", exist_ok=True)

# Confusion matrix visualization

plt.figure(figsize=(7, 6))

plt.imshow(
    confusion_matrix,
    interpolation="nearest"
)

plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(
    range(number_of_classes),
    class_names
)

plt.yticks(
    range(number_of_classes),
    class_names
)

for i in range(number_of_classes):
    for j in range(number_of_classes):

        plt.text(
            j,
            i,
            confusion_matrix[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=300
)

plt.close()

# ==========================================
# 10. DECISION BOUNDARY VISUALIZATION
# ==========================================

x_min = X_train_scaled[:, 0].min() - 0.5
x_max = X_train_scaled[:, 0].max() + 0.5

y_min = X_train_scaled[:, 1].min() - 0.5
y_max = X_train_scaled[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 150),
    np.linspace(y_min, y_max, 150)
)

grid = np.column_stack((
    xx.ravel(),
    yy.ravel()
))

grid_predictions = knn_predict(
    X_train_scaled,
    y_train,
    grid,
    K
)

grid_predictions = grid_predictions.reshape(xx.shape)

plt.figure(figsize=(9, 6))

plt.contourf(
    xx,
    yy,
    grid_predictions,
    alpha=0.3
)

plt.scatter(
    X_train_scaled[:, 0],
    X_train_scaled[:, 1],
    c=y_train,
    edgecolors="black",
    s=20
)

plt.title("KNN Decision Boundary (K=5)")
plt.xlabel("Standardized Petal Length")
plt.ylabel("Standardized Petal Width")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/decision_boundary.png",
    dpi=300
)

plt.close()

# ==========================================
# 11. FINAL OUTPUT
# ==========================================

print("\nGraphs saved successfully!")
print("Project completed successfully!")
