
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# PROJECT 56: NAIVE BAYES FROM SCRATCH
# ==========================================

rng = np.random.default_rng(42)

# ==========================================
# 1. CREATE SYNTHETIC EMAIL DATASET
# ==========================================

number_of_samples = 500

# Features:
# 0: Promotional words
# 1: Number of links
# 2: Capital letters count
# 3: Email length

spam_samples = rng.normal(
    loc=[8, 5, 30, 120],
    scale=[2, 2, 10, 30],
    size=(250, 4)
)

normal_samples = rng.normal(
    loc=[2, 1, 8, 250],
    scale=[1.5, 1, 4, 60],
    size=(250, 4)
)

# Keep feature values non-negative
spam_samples = np.maximum(spam_samples, 0)
normal_samples = np.maximum(normal_samples, 0)

X = np.vstack((spam_samples, normal_samples))

y = np.concatenate((
    np.ones(250, dtype=int),
    np.zeros(250, dtype=int)
))

# Shuffle dataset
indices = rng.permutation(number_of_samples)

X = X[indices]
y = y[indices]

feature_names = [
    "Promotional Words",
    "Number of Links",
    "Capital Letters",
    "Email Length"
]

print("========== DATASET INFORMATION ==========")
print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)
print("Spam Emails:", np.sum(y == 1))
print("Normal Emails:", np.sum(y == 0))

# ==========================================
# 2. TRAIN-TEST SPLIT
# ==========================================

train_size = int(0.8 * number_of_samples)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ==========================================
# 3. GAUSSIAN NAIVE BAYES
# ==========================================

class GaussianNaiveBayes:

    def fit(self, X, y):

        self.classes = np.unique(y)

        self.means = {}
        self.variances = {}
        self.priors = {}

        for class_value in self.classes:

            X_class = X[y == class_value]

            # Calculate feature means
            self.means[class_value] = np.mean(
                X_class,
                axis=0
            )

            # Calculate feature variances
            self.variances[class_value] = np.var(
                X_class,
                axis=0
            ) + 1e-9

            # Calculate prior probability
            self.priors[class_value] = (
                len(X_class) / len(X)
            )

    # ======================================
    # GAUSSIAN LOG LIKELIHOOD
    # ======================================

    def calculate_log_likelihood(self, X, class_value):

        mean = self.means[class_value]

        variance = self.variances[class_value]

        likelihood = -0.5 * np.sum(
            np.log(2 * np.pi * variance)
            + ((X - mean) ** 2) / variance,
            axis=1
        )

        return likelihood

    # ======================================
    # PREDICT
    # ======================================

    def predict(self, X):

        predictions = []

        for sample in X:

            class_scores = []

            for class_value in self.classes:

                # Log prior probability
                log_prior = np.log(
                    self.priors[class_value]
                )

                # Log likelihood
                log_likelihood = (
                    self.calculate_log_likelihood(
                        sample.reshape(1, -1),
                        class_value
                    )[0]
                )

                # Posterior score
                score = log_prior + log_likelihood

                class_scores.append(score)

            predicted_class = self.classes[
                np.argmax(class_scores)
            ]

            predictions.append(predicted_class)

        return np.array(predictions)

# ==========================================
# 4. TRAIN MODEL
# ==========================================

model = GaussianNaiveBayes()

model.fit(X_train, y_train)

print("\nModel trained successfully!")

print("\n========== LEARNED PARAMETERS ==========")

for class_value in model.classes:

    class_name = (
        "Spam" if class_value == 1 else "Normal"
    )

    print(f"\nClass: {class_name}")

    print("Prior Probability:", model.priors[class_value])

    print("Feature Means:")
    print(model.means[class_value])

    print("Feature Variances:")
    print(model.variances[class_value])

# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

predictions = model.predict(X_test)

# ==========================================
# 6. MODEL EVALUATION
# ==========================================

accuracy = np.mean(predictions == y_test)

true_positive = np.sum(
    (predictions == 1) & (y_test == 1)
)

true_negative = np.sum(
    (predictions == 0) & (y_test == 0)
)

false_positive = np.sum(
    (predictions == 1) & (y_test == 0)
)

false_negative = np.sum(
    (predictions == 0) & (y_test == 1)
)

precision = true_positive / max(
    true_positive + false_positive, 1
)

recall = true_positive / max(
    true_positive + false_negative, 1
)

f1_score = (
    2 * precision * recall
    / max(precision + recall, 1e-9)
)

print("\n========== MODEL RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1_score, 4))

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

confusion_matrix = np.zeros((2, 2), dtype=int)

for actual, predicted in zip(y_test, predictions):

    confusion_matrix[actual, predicted] += 1

print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix)

# ==========================================
# 8. SAVE CONFUSION MATRIX GRAPH
# ==========================================

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(7, 6))

plt.imshow(confusion_matrix)

plt.title("Naive Bayes - Confusion Matrix")

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks([0, 1], ["Normal", "Spam"])
plt.yticks([0, 1], ["Normal", "Spam"])

for i in range(2):
    for j in range(2):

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
# 9. FEATURE MEAN VISUALIZATION
# ==========================================

class_0_means = model.means[0]
class_1_means = model.means[1]

positions = np.arange(len(feature_names))

plt.figure(figsize=(10, 6))

plt.bar(
    positions - 0.2,
    class_0_means,
    width=0.4,
    label="Normal"
)

plt.bar(
    positions + 0.2,
    class_1_means,
    width=0.4,
    label="Spam"
)

plt.xticks(
    positions,
    feature_names,
    rotation=20
)

plt.title("Average Feature Values by Email Class")
plt.ylabel("Average Value")
plt.legend()
plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    "outputs/feature_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# 10. TEST CUSTOM EMAIL
# ==========================================

new_email = np.array([[
    9,   # Promotional words
    6,   # Links
    35,  # Capital letters
    100  # Email length
]])

custom_prediction = model.predict(new_email)[0]

print("\n========== CUSTOM EMAIL PREDICTION ==========")

if custom_prediction == 1:
    print("Prediction: SPAM")
else:
    print("Prediction: NORMAL")

print("\nGraphs saved successfully!")
print("Project completed successfully!")
