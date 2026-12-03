
import csv
from pathlib import Path

import numpy as np


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

EPOCHS = 40
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
L2 = 0.0001

np.random.seed(RANDOM_SEED)


# ==================================================
# 2. LOAD DATASET
# ==================================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download creditcard.csv and put it in the data folder."
        )

    print("\nLoading dataset...")

    data = np.loadtxt(
        DATA_PATH,
        delimiter=",",
        skiprows=1,
        dtype=np.float64
    )

    if data.ndim != 2 or data.shape[1] != 31:
        raise ValueError(
            "Expected 31 columns: Time, V1-V28, Amount, Class."
        )

    if not np.all(np.isfinite(data)):
        raise ValueError("Dataset contains invalid numeric values.")

    X = data[:, :-1]
    y = data[:, -1].astype(np.int64)

    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("Class must contain only 0 and 1.")

    print("Dataset loaded.")
    print("Total transactions:", len(data))
    print("Number of features:", X.shape[1])
    print("Legitimate transactions:", np.sum(y == 0))
    print("Fraudulent transactions:", np.sum(y == 1))

    return X, y


# ==================================================
# 3. CHRONOLOGICAL DATA SPLITTING
# ==================================================

def split_dataset(X, y):

    total = len(X)

    train_end = int(total * TRAIN_RATIO)

    validation_end = int(
        total * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:validation_end]
    y_val = y[train_end:validation_end]

    X_test = X[validation_end:]
    y_test = y[validation_end:]

    splits = [
        ("Training", y_train),
        ("Validation", y_val),
        ("Test", y_test)
    ]

    print("\nDataset split:")

    for name, labels in splits:

        fraud_count = int(np.sum(labels == 1))

        print(
            f"{name}: {len(labels)} samples | "
            f"Fraud cases: {fraud_count}"
        )

        if fraud_count == 0:
            raise ValueError(
                f"{name} has no fraud examples. "
                "Review the chronological split."
            )

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    )


# ==================================================
# 4. FEATURE STANDARDIZATION
# ==================================================

def standardize_data(X_train, X_val, X_test):

    # Calculate statistics using training data only.
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)

    # Prevent division by zero.
    std[std == 0] = 1.0

    X_train_scaled = (X_train - mean) / std
    X_val_scaled = (X_val - mean) / std
    X_test_scaled = (X_test - mean) / std

    np.savez(
        MODEL_DIR / "scaler.npz",
        mean=mean,
        std=std
    )

    print("\nFeatures standardized.")

    return X_train_scaled, X_val_scaled, X_test_scaled


# ==================================================
# 5. CLASS WEIGHT CALCULATION
# ==================================================

def calculate_class_weights(y):

    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        raise ValueError("Both classes must exist in training data.")

    total = len(y)

    weight_0 = total / (2 * counts[0])
    weight_1 = total / (2 * counts[1])

    class_weights = np.array([
        weight_0,
        weight_1
    ])

    print("\nClass weights:")
    print("Legitimate:", weight_0)
    print("Fraud:", weight_1)

    return class_weights


# ==================================================
# 6. LOGISTIC REGRESSION MODEL
# ==================================================

class FraudLogisticRegression:

    def __init__(self, number_of_features):

        self.weights = np.zeros(number_of_features)
        self.bias = 0.0

        # Adam optimizer parameters.
        self.m_weights = np.zeros(number_of_features)
        self.v_weights = np.zeros(number_of_features)

        self.m_bias = 0.0
        self.v_bias = 0.0

        self.step = 0

    # ----------------------------------------------
    # Sigmoid activation
    # ----------------------------------------------

    def sigmoid(self, z):

        z = np.clip(z, -40, 40)

        return 1 / (1 + np.exp(-z))

    # ----------------------------------------------
    # Predict probabilities
    # ----------------------------------------------

    def predict_probability(self, X):

        logits = X @ self.weights + self.bias

        return self.sigmoid(logits)

    # ----------------------------------------------
    # Train one batch
    # ----------------------------------------------

    def train_batch(self, X, y, class_weights):

        probabilities = self.predict_probability(X)

        sample_weights = class_weights[y]

        weight_sum = np.sum(sample_weights)

        epsilon = 1e-12

        # Weighted binary cross-entropy.
        loss = -np.sum(
            sample_weights * (
                y * np.log(probabilities + epsilon)
                +
                (1 - y) * np.log(1 - probabilities + epsilon)
            )
        ) / weight_sum

        # Calculate gradients.
        errors = (
            (probabilities - y) * sample_weights
        ) / weight_sum

        gradient_weights = X.T @ errors

        # L2 regularization.
        gradient_weights += L2 * self.weights

        gradient_bias = np.sum(errors)

        # ------------------------------------------
        # Adam optimizer
        # ------------------------------------------

        beta1 = 0.9
        beta2 = 0.999
        epsilon_adam = 1e-8

        self.step += 1

        self.m_weights = (
            beta1 * self.m_weights
            + (1 - beta1) * gradient_weights
        )

        self.v_weights = (
            beta2 * self.v_weights
            + (1 - beta2) * gradient_weights ** 2
        )

        self.m_bias = (
            beta1 * self.m_bias
            + (1 - beta1) * gradient_bias
        )

        self.v_bias = (
            beta2 * self.v_bias
            + (1 - beta2) * gradient_bias ** 2
        )

        # Bias correction.
        m_weights_corrected = (
            self.m_weights / (1 - beta1 ** self.step)
        )

        v_weights_corrected = (
            self.v_weights / (1 - beta2 ** self.step)
        )

        m_bias_corrected = (
            self.m_bias / (1 - beta1 ** self.step)
        )

        v_bias_corrected = (
            self.v_bias / (1 - beta2 ** self.step)
        )

        # Update weights.
        self.weights -= (
            LEARNING_RATE
            * m_weights_corrected
            / (np.sqrt(v_weights_corrected) + epsilon_adam)
        )

        # Update bias.
        self.bias -= (
            LEARNING_RATE
            * m_bias_corrected
            / (np.sqrt(v_bias_corrected) + epsilon_adam)
        )

        return float(loss)


# ==================================================
# 7. LOSS FUNCTION FOR EVALUATION
# ==================================================

def binary_cross_entropy(y_true, probabilities):

    epsilon = 1e-12

    probabilities = np.clip(
        probabilities,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y_true * np.log(probabilities)
        +
        (1 - y_true) * np.log(1 - probabilities)
    )

    return float(loss)


# ==================================================
# 8. TRAINING
# ==================================================

def train_model(
    X_train,
    y_train,
    X_val,
    y_val,
    class_weights
):

    model = FraudLogisticRegression(
        X_train.shape[1]
    )

    number_of_samples = len(X_train)

    history = []

    print("\nStarting model training...\n")

    for epoch in range(EPOCHS):

        # Shuffle training samples.
        indices = np.random.permutation(number_of_samples)

        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        batch_losses = []

        for start in range(
            0,
            number_of_samples,
            BATCH_SIZE
        ):

            end = start + BATCH_SIZE

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            loss = model.train_batch(
                X_batch,
                y_batch,
                class_weights
            )

            batch_losses.append(loss)

        train_loss = float(np.mean(batch_losses))

        val_probabilities = model.predict_probability(X_val)

        val_loss = binary_cross_entropy(
            y_val,
            val_probabilities
        )

        history.append([
            epoch + 1,
            train_loss,
            val_loss
        ])

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Validation Loss: {val_loss:.5f}"
        )

    # Save training history.
    np.savetxt(
        OUTPUT_DIR / "training_history.csv",
        np.array(history),
        delimiter=",",
        header="Epoch,Train_Loss,Validation_Loss",
        comments="",
        fmt="%.8f"
    )

    # Save trained model.
    np.savez(
        MODEL_DIR / "fraud_logistic_model.npz",
        weights=model.weights,
        bias=model.bias
    )

    return model


# ==================================================
# 9. CLASSIFICATION METRICS
# ==================================================

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tp = int(np.sum((y_true == 1) & (predictions == 1)))
    tn = int(np.sum((y_true == 0) & (predictions == 0)))
    fp = int(np.sum((y_true == 0) & (predictions == 1)))
    fn = int(np.sum((y_true == 1) & (predictions == 0)))

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    accuracy = (
        (tp + tn) / len(y_true)
        if len(y_true) else 0.0
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn
    }


# ==================================================
# 10. AVERAGE PRECISION
# ==================================================

def calculate_average_precision(y_true, probabilities):

    total_positives = int(np.sum(y_true == 1))

    if total_positives == 0:
        return 0.0

    order = np.argsort(-probabilities)

    sorted_labels = y_true[order]

    cumulative_tp = np.cumsum(sorted_labels == 1)

    ranks = np.arange(1, len(sorted_labels) + 1)

    precision_at_rank = cumulative_tp / ranks

    positive_positions = sorted_labels == 1

    average_precision = np.sum(
        precision_at_rank[positive_positions]
    ) / total_positives

    return float(average_precision)


# ==================================================
# 11. THRESHOLD TUNING
# ==================================================

def find_best_threshold(y_val, probabilities):

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.linspace(0.01, 0.99, 99):

        metrics = calculate_metrics(
            y_val,
            probabilities,
            threshold
        )

        if metrics["f1_score"] > best_f1:

            best_f1 = metrics["f1_score"]
            best_threshold = threshold

    print("\nThreshold selected using validation data:")
    print("Best threshold:", best_threshold)
    print("Validation F1-score:", best_f1)

    return float(best_threshold)


# ==================================================
# 12. SAVE PREDICTIONS
# ==================================================

def save_predictions(y_test, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    output_path = OUTPUT_DIR / "test_predictions.csv"

    with open(output_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Actual_Class",
            "Fraud_Probability",
            "Predicted_Class",
            "Threshold"
        ])

        for actual, probability, predicted in zip(
            y_test,
            probabilities,
            predictions
        ):

            writer.writerow([
                int(actual),
                float(probability),
                int(predicted),
                threshold
            ])

    print("\nPredictions saved.")


# ==================================================
# 13. SAVE EVALUATION REPORT
# ==================================================

def save_report(metrics, average_precision):

    report_path = OUTPUT_DIR / "evaluation_report.txt"

    with open(report_path, "w") as file:

        file.write("CREDIT CARD FRAUD DETECTION REPORT\n")
        file.write("=" * 45 + "\n\n")

        for name, value in metrics.items():

            file.write(f"{name}: {value}\n")

        file.write(
            f"\nAverage Precision: {average_precision:.6f}\n"
        )

    print("Evaluation report saved.")


# ==================================================
# 14. MAIN PROGRAM
# ==================================================

def main():

    print("=" * 55)
    print("CREDIT CARD FRAUD DETECTION USING NUMPY")
    print("=" * 55)

    # Load dataset.
    X, y = load_dataset()

    # Split chronologically.
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    ) = split_dataset(X, y)

    # Standardize features.
    (
        X_train,
        X_val,
        X_test
    ) = standardize_data(
        X_train,
        X_val,
        X_test
    )

    # Calculate class weights from training data.
    class_weights = calculate_class_weights(y_train)

    # Train model.
    model = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
        class_weights
    )

    # Tune threshold using validation data.
    val_probabilities = model.predict_probability(X_val)

    best_threshold = find_best_threshold(
        y_val,
        val_probabilities
    )

    # Evaluate on test data only once.
    test_probabilities = model.predict_probability(X_test)

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        best_threshold
    )

    average_precision = calculate_average_precision(
        y_test,
        test_probabilities
    )

    # Save results.
    save_predictions(
        y_test,
        test_probabilities,
        best_threshold
    )

    save_report(
        test_metrics,
        average_precision
    )

    # Display results.
    print("\n" + "=" * 45)
    print("FINAL TEST RESULTS")
    print("=" * 45)

    for name, value in test_metrics.items():

        print(f"{name}: {value}")

    print(
        f"Average Precision: {average_precision:.6f}"
    )

    print("\nProject completed successfully.")

    print("Check the outputs and models folders.")


if __name__ == "__main__":
    main()
