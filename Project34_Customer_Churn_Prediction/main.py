
import csv
from pathlib import Path

import numpy as np


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

EPOCHS = 100
BATCH_SIZE = 256
LEARNING_RATE = 0.01
L2_LAMBDA = 0.0001

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    customer_ids = []
    numeric_rows = []
    categorical_rows = []
    targets = []

    with open(DATA_PATH, "r", encoding="utf-8-sig", newline="") as file:

        reader = csv.DictReader(file)

        required_columns = {
            ID_COLUMN,
            TARGET_COLUMN,
            *NUMERIC_COLUMNS,
        }

        if not reader.fieldnames or not required_columns.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError("Dataset columns do not match the expected format.")

        categorical_columns = [
            column
            for column in reader.fieldnames
            if column not in NUMERIC_COLUMNS
            and column not in [ID_COLUMN, TARGET_COLUMN]
        ]

        for row in reader:

            customer_ids.append(row[ID_COLUMN])

            numeric_values = []

            for column in NUMERIC_COLUMNS:

                value = row[column].strip()

                if value == "":
                    numeric_values.append(np.nan)
                else:
                    try:
                        numeric_values.append(float(value))
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid numeric value in {column}: {value}"
                        ) from error

            numeric_rows.append(numeric_values)

            categorical_values = []

            for column in categorical_columns:

                value = row[column].strip()

                if value == "":
                    value = "__MISSING__"

                categorical_values.append(value)

            categorical_rows.append(categorical_values)

            churn = row[TARGET_COLUMN].strip().lower()

            if churn == "yes":
                targets.append(1)
            elif churn == "no":
                targets.append(0)
            else:
                raise ValueError(f"Unexpected churn value: {churn}")

    numeric_data = np.array(numeric_rows, dtype=np.float64)
    categorical_data = np.array(categorical_rows, dtype=str)
    y = np.array(targets, dtype=np.int64)
    customer_ids = np.array(customer_ids, dtype=str)

    if not np.isfinite(numeric_data[~np.isnan(numeric_data)]).all():
        raise ValueError("Dataset contains invalid numerical values.")

    print("\nDATASET LOADED")
    print("-" * 45)
    print("Customers:", len(y))
    print("Numerical features:", len(NUMERIC_COLUMNS))
    print("Categorical features:", len(categorical_columns))
    print("Customers who stayed:", np.sum(y == 0))
    print("Customers who churned:", np.sum(y == 1))

    return (
        customer_ids,
        numeric_data,
        categorical_data,
        y,
        categorical_columns,
    )


# ============================================================
# 3. STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def split_dataset(customer_ids, numeric_data, categorical_data, y):

    rng = np.random.default_rng(RANDOM_SEED)

    train_indices = []
    validation_indices = []
    test_indices = []

    for class_value in [0, 1]:

        class_indices = np.where(y == class_value)[0]
        rng.shuffle(class_indices)

        train_end = int(len(class_indices) * TRAIN_RATIO)

        validation_end = train_end + int(
            len(class_indices) * VALIDATION_RATIO
        )

        train_indices.extend(class_indices[:train_end])

        validation_indices.extend(
            class_indices[train_end:validation_end]
        )

        test_indices.extend(class_indices[validation_end:])

    train_indices = np.array(train_indices, dtype=np.int64)
    validation_indices = np.array(validation_indices, dtype=np.int64)
    test_indices = np.array(test_indices, dtype=np.int64)

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    rng.shuffle(test_indices)

    print("\nDATA SPLIT")
    print("-" * 45)
    print("Training:", len(train_indices))
    print("Validation:", len(validation_indices))
    print("Testing:", len(test_indices))

    return (
        train_indices,
        validation_indices,
        test_indices,
    )


# ============================================================
# 4. PREPROCESSING
# ============================================================

def fit_preprocessor(numeric_train, categorical_train):

    # Calculate missing-value replacement from training data only.
    medians = np.nanmedian(numeric_train, axis=0)

    # Replace missing values with training medians.
    numeric_filled = np.where(
        np.isnan(numeric_train),
        medians,
        numeric_train,
    )

    means = np.mean(numeric_filled, axis=0)
    standard_deviations = np.std(numeric_filled, axis=0)

    standard_deviations = np.where(
        standard_deviations == 0,
        1.0,
        standard_deviations,
    )

    # Learn categorical values from training data only.
    category_values = []

    for column_index in range(categorical_train.shape[1]):

        unique_values = np.unique(
            categorical_train[:, column_index]
        )

        category_values.append(unique_values)

    return medians, means, standard_deviations, category_values


def transform_data(
    numeric_data,
    categorical_data,
    medians,
    means,
    standard_deviations,
    category_values,
):

    numeric_filled = np.where(
        np.isnan(numeric_data),
        medians,
        numeric_data,
    )

    numeric_scaled = (
        numeric_filled - means
    ) / standard_deviations

    encoded_columns = []

    for column_index, categories in enumerate(category_values):

        column_values = categorical_data[:, column_index]

        encoded = (
            column_values[:, np.newaxis] == categories[np.newaxis, :]
        ).astype(np.float64)

        encoded_columns.append(encoded)

    if encoded_columns:
        categorical_encoded = np.concatenate(
            encoded_columns,
            axis=1,
        )
    else:
        categorical_encoded = np.empty(
            (len(numeric_data), 0),
            dtype=np.float64,
        )

    X = np.concatenate(
        [numeric_scaled, categorical_encoded],
        axis=1,
    )

    return X


# ============================================================
# 5. CLASS WEIGHTS
# ============================================================

def calculate_class_weights(y):

    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        raise ValueError("Both target classes must exist in training data.")

    total = len(y)

    weights = total / (2.0 * counts)

    print("\nCLASS WEIGHTS")
    print("-" * 45)
    print("Stayed weight:", round(weights[0], 4))
    print("Churn weight:", round(weights[1], 4))

    return weights


# ============================================================
# 6. LOGISTIC REGRESSION MODEL
# ============================================================

class LogisticRegressionNumPy:

    def __init__(self, number_of_features):

        self.weights = np.zeros(
            number_of_features,
            dtype=np.float64,
        )

        self.bias = 0.0

        self.m_weights = np.zeros_like(self.weights)
        self.v_weights = np.zeros_like(self.weights)

        self.m_bias = 0.0
        self.v_bias = 0.0

        self.step = 0

    def sigmoid(self, z):

        z = np.clip(z, -40, 40)

        return 1.0 / (1.0 + np.exp(-z))

    def predict_probability(self, X):

        z = np.dot(X, self.weights) + self.bias

        return self.sigmoid(z)

    def train_batch(self, X, y, class_weights):

        number_of_samples = len(y)

        probabilities = self.predict_probability(X)

        sample_weights = class_weights[y]

        errors = (
            probabilities - y
        ) * sample_weights

        gradient_weights = (
            np.dot(X.T, errors) / number_of_samples
        )

        gradient_weights += (
            L2_LAMBDA * self.weights
        )

        gradient_bias = np.sum(errors) / number_of_samples

        # Adam optimizer
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8

        self.step += 1

        self.m_weights = (
            beta1 * self.m_weights
            + (1 - beta1) * gradient_weights
        )

        self.v_weights = (
            beta2 * self.v_weights
            + (1 - beta2) * (gradient_weights ** 2)
        )

        self.m_bias = (
            beta1 * self.m_bias
            + (1 - beta1) * gradient_bias
        )

        self.v_bias = (
            beta2 * self.v_bias
            + (1 - beta2) * (gradient_bias ** 2)
        )

        corrected_m_weights = (
            self.m_weights / (1 - beta1 ** self.step)
        )

        corrected_v_weights = (
            self.v_weights / (1 - beta2 ** self.step)
        )

        corrected_m_bias = (
            self.m_bias / (1 - beta1 ** self.step)
        )

        corrected_v_bias = (
            self.v_bias / (1 - beta2 ** self.step)
        )

        self.weights -= (
            LEARNING_RATE
            * corrected_m_weights
            / (np.sqrt(corrected_v_weights) + epsilon)
        )

        self.bias -= (
            LEARNING_RATE
            * corrected_m_bias
            / (np.sqrt(corrected_v_bias) + epsilon)
        )


# ============================================================
# 7. LOSS FUNCTION
# ============================================================

def binary_cross_entropy(y, probabilities):

    probabilities = np.clip(
        probabilities,
        1e-9,
        1 - 1e-9,
    )

    loss = -np.mean(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )

    return loss


# ============================================================
# 8. TRAIN MODEL
# ============================================================

def train_model(model, X_train, y_train, X_validation, y_validation):

    rng = np.random.default_rng(RANDOM_SEED)

    class_weights = calculate_class_weights(y_train)

    history = []

    number_of_samples = len(y_train)

    for epoch in range(EPOCHS):

        indices = rng.permutation(number_of_samples)

        for start in range(0, number_of_samples, BATCH_SIZE):

            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            model.train_batch(
                X_batch,
                y_batch,
                class_weights,
            )

        train_probabilities = model.predict_probability(X_train)

        validation_probabilities = (
            model.predict_probability(X_validation)
        )

        train_loss = binary_cross_entropy(
            y_train,
            train_probabilities,
        )

        validation_loss = binary_cross_entropy(
            y_validation,
            validation_probabilities,
        )

        history.append([
            epoch + 1,
            train_loss,
            validation_loss,
        ])

        if (epoch + 1) % 10 == 0 or epoch == 0:

            print(
                f"Epoch {epoch + 1:3d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Validation Loss: {validation_loss:.4f}"
            )

    history = np.array(history)

    np.savetxt(
        OUTPUT_DIR / "training_history.csv",
        history,
        delimiter=",",
        header="Epoch,Train_Loss,Validation_Loss",
        comments="",
    )

    return model


# ============================================================
# 9. CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    true_positive = np.sum(
        (y_true == 1) & (predictions == 1)
    )

    true_negative = np.sum(
        (y_true == 0) & (predictions == 0)
    )

    false_positive = np.sum(
        (y_true == 0) & (predictions == 1)
    )

    false_negative = np.sum(
        (y_true == 1) & (predictions == 0)
    )

    accuracy = (
        (true_positive + true_negative) / len(y_true)
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    specificity = (
        true_negative / (true_negative + false_positive)
        if true_negative + false_positive > 0
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "specificity": specificity,
        "TP": int(true_positive),
        "TN": int(true_negative),
        "FP": int(false_positive),
        "FN": int(false_negative),
        "predictions": predictions,
    }


# ============================================================
# 10. FIND BEST THRESHOLD USING VALIDATION DATA
# ============================================================

def find_best_threshold(y_validation, probabilities):

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.arange(0.10, 0.91, 0.01):

        metrics = calculate_metrics(
            y_validation,
            probabilities,
            threshold,
        )

        if metrics["f1_score"] > best_f1:

            best_f1 = metrics["f1_score"]
            best_threshold = float(threshold)

    print("\nTHRESHOLD SELECTION")
    print("-" * 45)
    print("Best validation threshold:", round(best_threshold, 2))
    print("Validation F1-score:", round(best_f1, 4))

    return best_threshold


# ============================================================
# 11. SAVE MODEL AND PREPROCESSING INFORMATION
# ============================================================

def save_model(
    model,
    medians,
    means,
    standard_deviations,
    category_values,
):

    model_path = MODEL_DIR / "customer_churn_model.npz"

    model_data = {
        "weights": model.weights,
        "bias": np.array([model.bias]),
        "medians": medians,
        "means": means,
        "standard_deviations": standard_deviations,
    }

    for index, categories in enumerate(category_values):

        model_data[f"categories_{index}"] = categories

    np.savez(model_path, **model_data)

    print("\nModel saved:", model_path)


# ============================================================
# 12. SAVE PREDICTIONS
# ============================================================

def save_predictions(
    customer_ids,
    y_test,
    probabilities,
    predictions,
    threshold,
):

    output_path = OUTPUT_DIR / "test_predictions.csv"

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "customerID",
            "Actual_Churn",
            "Churn_Probability",
            "Predicted_Churn",
            "Threshold",
        ])

        for index in range(len(y_test)):

            writer.writerow([
                customer_ids[index],
                int(y_test[index]),
                round(float(probabilities[index]), 6),
                int(predictions[index]),
                round(threshold, 2),
            ])

    print("Predictions saved:", output_path)


# ============================================================
# 13. SAVE EVALUATION REPORT
# ============================================================

def save_report(metrics, threshold):

    report_path = OUTPUT_DIR / "evaluation_report.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write("CUSTOMER CHURN PREDICTION REPORT\n")
        file.write("=" * 45 + "\n\n")

        file.write(f"Threshold: {threshold:.2f}\n\n")

        file.write(
            f"Accuracy: {metrics['accuracy']:.4f}\n"
        )

        file.write(
            f"Precision: {metrics['precision']:.4f}\n"
        )

        file.write(
            f"Recall: {metrics['recall']:.4f}\n"
        )

        file.write(
            f"F1-score: {metrics['f1_score']:.4f}\n"
        )

        file.write(
            f"Specificity: {metrics['specificity']:.4f}\n\n"
        )

        file.write("CONFUSION MATRIX COUNTS\n")
        file.write("-" * 30 + "\n")

        file.write(f"True Positives: {metrics['TP']}\n")
        file.write(f"True Negatives: {metrics['TN']}\n")
        file.write(f"False Positives: {metrics['FP']}\n")
        file.write(f"False Negatives: {metrics['FN']}\n")

    print("Evaluation report saved:", report_path)


# ============================================================
# 14. MAIN FUNCTION
# ============================================================

def main():

    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    print("=" * 55)
    print("CUSTOMER CHURN PREDICTION USING NUMPY")
    print("=" * 55)

    (
        customer_ids,
        numeric_data,
        categorical_data,
        y,
        categorical_columns,
    ) = load_dataset()

    train_indices, validation_indices, test_indices = (
        split_dataset(
            customer_ids,
            numeric_data,
            categorical_data,
            y,
        )
    )

    # Split original data before fitting preprocessing.
    numeric_train = numeric_data[train_indices]
    numeric_validation = numeric_data[validation_indices]
    numeric_test = numeric_data[test_indices]

    categorical_train = categorical_data[train_indices]
    categorical_validation = categorical_data[validation_indices]
    categorical_test = categorical_data[test_indices]

    y_train = y[train_indices]
    y_validation = y[validation_indices]
    y_test = y[test_indices]

    # Fit preprocessing using training data only.
    (
        medians,
        means,
        standard_deviations,
        category_values,
    ) = fit_preprocessor(
        numeric_train,
        categorical_train,
    )

    X_train = transform_data(
        numeric_train,
        categorical_train,
        medians,
        means,
        standard_deviations,
        category_values,
    )

    X_validation = transform_data(
        numeric_validation,
        categorical_validation,
        medians,
        means,
        standard_deviations,
        category_values,
    )

    X_test = transform_data(
        numeric_test,
        categorical_test,
        medians,
        means,
        standard_deviations,
        category_values,
    )

    print("\nFEATURE ENGINEERING")
    print("-" * 45)
    print("Training matrix:", X_train.shape)
    print("Validation matrix:", X_validation.shape)
    print("Testing matrix:", X_test.shape)

    # Initialize and train model.
    model = LogisticRegressionNumPy(
        number_of_features=X_train.shape[1]
    )

    train_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    # Select threshold on validation set.
    validation_probabilities = (
        model.predict_probability(X_validation)
    )

    best_threshold = find_best_threshold(
        y_validation,
        validation_probabilities,
    )

    # Evaluate the test set only after model selection.
    test_probabilities = model.predict_probability(X_test)

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        best_threshold,
    )

    print("\nFINAL TEST RESULTS")
    print("=" * 55)

    print(f"Accuracy:    {test_metrics['accuracy']:.4f}")
    print(f"Precision:   {test_metrics['precision']:.4f}")
    print(f"Recall:      {test_metrics['recall']:.4f}")
    print(f"F1-score:    {test_metrics['f1_score']:.4f}")
    print(f"Specificity: {test_metrics['specificity']:.4f}")

    print("\nCONFUSION MATRIX COUNTS")
    print("-" * 45)
    print("True Positives:", test_metrics["TP"])
    print("True Negatives:", test_metrics["TN"])
    print("False Positives:", test_metrics["FP"])
    print("False Negatives:", test_metrics["FN"])

    # Save model and artifacts.
    save_model(
        model,
        medians,
        means,
        standard_deviations,
        category_values,
    )

    save_predictions(
        customer_ids[test_indices],
        y_test,
        test_probabilities,
        test_metrics["predictions"],
        best_threshold,
    )

    save_report(
        test_metrics,
        best_threshold,
    )

    print("\nPROJECT COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()
