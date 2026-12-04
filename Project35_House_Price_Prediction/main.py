
import csv
from pathlib import Path

import numpy as np


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Housing.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

EPOCHS = 1000
BATCH_SIZE = 64
LEARNING_RATE = 0.01
L2_LAMBDA = 0.0001
PATIENCE = 40

NUMERIC_COLUMNS = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
]

CATEGORICAL_COLUMNS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus",
]

TARGET_COLUMN = "price"


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    numeric_rows = []
    categorical_rows = []
    prices = []

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required_columns = set(
            NUMERIC_COLUMNS
            + CATEGORICAL_COLUMNS
            + [TARGET_COLUMN]
        )

        if not reader.fieldnames or not required_columns.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                "The dataset does not contain all expected columns."
            )

        for row in reader:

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
                            f"Invalid value in {column}: {value}"
                        ) from error

            categorical_values = []

            for column in CATEGORICAL_COLUMNS:

                value = row[column].strip()

                if value == "":
                    value = "__MISSING__"

                categorical_values.append(value)

            price_value = row[TARGET_COLUMN].strip()

            if price_value == "":
                raise ValueError(
                    "A target price is missing. "
                    "Remove rows without a target price."
                )

            price = float(price_value)

            if not np.isfinite(price) or price <= 0:
                raise ValueError(
                    f"Invalid house price: {price_value}"
                )

            numeric_rows.append(numeric_values)
            categorical_rows.append(categorical_values)
            prices.append(price)

    X_numeric = np.array(
        numeric_rows,
        dtype=np.float64,
    )

    X_categorical = np.array(
        categorical_rows,
        dtype=str,
    )

    y = np.array(
        prices,
        dtype=np.float64,
    )

    if len(y) < 10:
        raise ValueError("Dataset is too small for this project.")

    if not np.isfinite(X_numeric[~np.isnan(X_numeric)]).all():
        raise ValueError("Invalid numerical features detected.")

    print("\nDATASET LOADED")
    print("-" * 50)
    print("Total houses:", len(y))
    print("Numerical features:", len(NUMERIC_COLUMNS))
    print("Categorical features:", len(CATEGORICAL_COLUMNS))
    print("Minimum price:", round(float(np.min(y)), 2))
    print("Maximum price:", round(float(np.max(y)), 2))
    print("Average price:", round(float(np.mean(y)), 2))

    return X_numeric, X_categorical, y


# ============================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def split_dataset(X_numeric, X_categorical, y):

    rng = np.random.default_rng(RANDOM_SEED)

    indices = rng.permutation(len(y))

    train_end = int(len(y) * TRAIN_RATIO)

    validation_end = train_end + int(
        len(y) * VALIDATION_RATIO
    )

    train_indices = indices[:train_end]

    validation_indices = indices[
        train_end:validation_end
    ]

    test_indices = indices[validation_end:]

    print("\nDATA SPLIT")
    print("-" * 50)
    print("Training:", len(train_indices))
    print("Validation:", len(validation_indices))
    print("Testing:", len(test_indices))

    return (
        X_numeric[train_indices],
        X_categorical[train_indices],
        y[train_indices],

        X_numeric[validation_indices],
        X_categorical[validation_indices],
        y[validation_indices],

        X_numeric[test_indices],
        X_categorical[test_indices],
        y[test_indices],
    )


# ============================================================
# 4. FIT PREPROCESSING USING TRAINING DATA
# ============================================================

def fit_preprocessor(X_numeric_train, X_categorical_train):

    # Replace missing numerical values with training medians.
    medians = np.nanmedian(
        X_numeric_train,
        axis=0,
    )

    numeric_filled = np.where(
        np.isnan(X_numeric_train),
        medians,
        X_numeric_train,
    )

    # Calculate scaling values from training data only.
    means = np.mean(
        numeric_filled,
        axis=0,
    )

    standard_deviations = np.std(
        numeric_filled,
        axis=0,
    )

    standard_deviations = np.where(
        standard_deviations == 0,
        1.0,
        standard_deviations,
    )

    # Learn categories from training data only.
    category_values = []

    for column_index in range(
        X_categorical_train.shape[1]
    ):

        categories = np.unique(
            X_categorical_train[:, column_index]
        )

        category_values.append(categories)

    return (
        medians,
        means,
        standard_deviations,
        category_values,
    )


# ============================================================
# 5. TRANSFORM DATA
# ============================================================

def transform_data(
    X_numeric,
    X_categorical,
    medians,
    means,
    standard_deviations,
    category_values,
):

    numeric_filled = np.where(
        np.isnan(X_numeric),
        medians,
        X_numeric,
    )

    numeric_scaled = (
        numeric_filled - means
    ) / standard_deviations

    encoded_columns = []

    for column_index, categories in enumerate(
        category_values
    ):

        values = X_categorical[:, column_index]

        encoded = (
            values[:, np.newaxis]
            == categories[np.newaxis, :]
        ).astype(np.float64)

        # Unseen categories are represented by all zeros
        # for this categorical feature.
        encoded_columns.append(encoded)

    categorical_encoded = np.concatenate(
        encoded_columns,
        axis=1,
    )

    X = np.concatenate(
        [
            numeric_scaled,
            categorical_encoded,
        ],
        axis=1,
    )

    return X


# ============================================================
# 6. SCALE TARGET PRICES
# ============================================================

def scale_target(y_train, y_validation, y_test):

    target_mean = np.mean(y_train)
    target_std = np.std(y_train)

    if target_std == 0:
        target_std = 1.0

    y_train_scaled = (
        y_train - target_mean
    ) / target_std

    y_validation_scaled = (
        y_validation - target_mean
    ) / target_std

    y_test_scaled = (
        y_test - target_mean
    ) / target_std

    return (
        y_train_scaled,
        y_validation_scaled,
        y_test_scaled,
        target_mean,
        target_std,
    )


# ============================================================
# 7. LINEAR REGRESSION MODEL
# ============================================================

class LinearRegressionNumPy:

    def __init__(self, number_of_features):

        self.weights = np.zeros(
            number_of_features,
            dtype=np.float64,
        )

        self.bias = 0.0

        # Adam optimizer state.
        self.m_weights = np.zeros_like(self.weights)
        self.v_weights = np.zeros_like(self.weights)

        self.m_bias = 0.0
        self.v_bias = 0.0

        self.step = 0

    def predict(self, X):

        return (
            np.dot(X, self.weights)
            + self.bias
        )

    def train_batch(self, X, y):

        number_of_samples = len(y)

        predictions = self.predict(X)

        errors = predictions - y

        # Mean squared error gradients.
        gradient_weights = (
            2.0 / number_of_samples
        ) * np.dot(X.T, errors)

        gradient_weights += (
            2 * L2_LAMBDA * self.weights
        )

        gradient_bias = (
            2.0 / number_of_samples
        ) * np.sum(errors)

        # Adam optimizer.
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
# 8. CALCULATE MEAN SQUARED ERROR
# ============================================================

def calculate_mse(y_true, predictions):

    errors = y_true - predictions

    return float(np.mean(errors ** 2))


# ============================================================
# 9. TRAIN MODEL WITH EARLY STOPPING
# ============================================================

def train_model(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
):

    rng = np.random.default_rng(RANDOM_SEED)

    history = []

    best_validation_loss = float("inf")

    best_weights = model.weights.copy()
    best_bias = model.bias

    patience_counter = 0

    for epoch in range(EPOCHS):

        indices = rng.permutation(
            len(y_train)
        )

        for start in range(
            0,
            len(y_train),
            BATCH_SIZE,
        ):

            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            model.train_batch(
                X_batch,
                y_batch,
            )

        train_predictions = model.predict(X_train)

        validation_predictions = model.predict(
            X_validation
        )

        train_loss = calculate_mse(
            y_train,
            train_predictions,
        )

        validation_loss = calculate_mse(
            y_validation,
            validation_predictions,
        )

        history.append([
            epoch + 1,
            train_loss,
            validation_loss,
        ])

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            best_weights = model.weights.copy()
            best_bias = model.bias

            patience_counter = 0

        else:

            patience_counter += 1

        if (epoch + 1) % 50 == 0 or epoch == 0:

            print(
                f"Epoch {epoch + 1:4d}/{EPOCHS} | "
                f"Train MSE: {train_loss:.6f} | "
                f"Validation MSE: {validation_loss:.6f}"
            )

        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch + 1}"
            )

            break

    # Restore the model with the best validation loss.
    model.weights = best_weights
    model.bias = best_bias

    history = np.array(history)

    np.savetxt(
        OUTPUT_DIR / "training_history.csv",
        history,
        delimiter=",",
        header="Epoch,Train_MSE,Validation_MSE",
        comments="",
    )

    return model


# ============================================================
# 10. REGRESSION EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, predictions):

    errors = y_true - predictions

    mae = np.mean(
        np.abs(errors)
    )

    mse = np.mean(
        errors ** 2
    )

    rmse = np.sqrt(mse)

    total_sum_squares = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    residual_sum_squares = np.sum(
        errors ** 2
    )

    if total_sum_squares == 0:
        r2 = 0.0
    else:
        r2 = (
            1 - residual_sum_squares / total_sum_squares
        )

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2),
    }


# ============================================================
# 11. BASELINE MODEL
# ============================================================

def calculate_baseline(y_train, y_test):

    # Predict every test house using the average
    # price in the training dataset.
    baseline_price = np.mean(y_train)

    baseline_predictions = np.full(
        len(y_test),
        baseline_price,
    )

    return baseline_predictions


# ============================================================
# 12. SAVE MODEL AND PREPROCESSING DATA
# ============================================================

def save_model(
    model,
    medians,
    means,
    standard_deviations,
    category_values,
    target_mean,
    target_std,
):

    model_data = {
        "weights": model.weights,
        "bias": np.array([model.bias]),
        "medians": medians,
        "means": means,
        "standard_deviations": standard_deviations,
        "target_mean": np.array([target_mean]),
        "target_std": np.array([target_std]),
    }

    for index, categories in enumerate(category_values):

        model_data[f"categories_{index}"] = categories

    model_path = MODEL_DIR / "house_price_model.npz"

    np.savez(
        model_path,
        **model_data,
    )

    print("\nModel saved:", model_path)


# ============================================================
# 13. SAVE PREDICTIONS
# ============================================================

def save_predictions(y_test, predictions):

    output_path = (
        OUTPUT_DIR / "test_predictions.csv"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Actual_Price",
            "Predicted_Price",
            "Absolute_Error",
        ])

        for actual, predicted in zip(
            y_test,
            predictions,
        ):

            writer.writerow([
                round(float(actual), 2),
                round(float(predicted), 2),
                round(float(abs(actual - predicted)), 2),
            ])

    print("Predictions saved:", output_path)


# ============================================================
# 14. SAVE EVALUATION REPORT
# ============================================================

def save_report(
    model_metrics,
    baseline_metrics,
):

    report_path = (
        OUTPUT_DIR / "evaluation_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "HOUSE PRICE PREDICTION REPORT\n"
        )

        file.write("=" * 50 + "\n\n")

        file.write("NUMPY LINEAR REGRESSION\n")
        file.write("-" * 30 + "\n")

        for metric, value in model_metrics.items():

            file.write(
                f"{metric}: {value:.4f}\n"
            )

        file.write("\nBASELINE MODEL\n")
        file.write("-" * 30 + "\n")

        for metric, value in baseline_metrics.items():

            file.write(
                f"{metric}: {value:.4f}\n"
            )

        file.write("\nMODEL COMPARISON\n")
        file.write("-" * 30 + "\n")

        file.write(
            "A lower MAE and RMSE indicate smaller prediction errors.\n"
        )

        file.write(
            "A higher R2 indicates more variation explained by the model.\n"
        )

    print("Report saved:", report_path)


# ============================================================
# 15. MAIN FUNCTION
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("HOUSE PRICE PREDICTION USING NUMPY")
    print("=" * 60)

    # Load data.
    X_numeric, X_categorical, y = load_dataset()

    # Split data.
    (
        X_numeric_train,
        X_categorical_train,
        y_train,

        X_numeric_validation,
        X_categorical_validation,
        y_validation,

        X_numeric_test,
        X_categorical_test,
        y_test,
    ) = split_dataset(
        X_numeric,
        X_categorical,
        y,
    )

    # Fit preprocessing on training data only.
    (
        medians,
        means,
        standard_deviations,
        category_values,
    ) = fit_preprocessor(
        X_numeric_train,
        X_categorical_train,
    )

    # Transform each split using training parameters.
    X_train = transform_data(
        X_numeric_train,
        X_categorical_train,
        medians,
        means,
        standard_deviations,
        category_values,
    )

    X_validation = transform_data(
        X_numeric_validation,
        X_categorical_validation,
        medians,
        means,
        standard_deviations,
        category_values,
    )

    X_test = transform_data(
        X_numeric_test,
        X_categorical_test,
        medians,
        means,
        standard_deviations,
        category_values,
    )

    print("\nFEATURE ENGINEERING")
    print("-" * 50)
    print("Training shape:", X_train.shape)
    print("Validation shape:", X_validation.shape)
    print("Testing shape:", X_test.shape)

    # Scale target values using training statistics only.
    (
        y_train_scaled,
        y_validation_scaled,
        y_test_scaled,
        target_mean,
        target_std,
    ) = scale_target(
        y_train,
        y_validation,
        y_test,
    )

    # Initialize the model.
    model = LinearRegressionNumPy(
        number_of_features=X_train.shape[1]
    )

    # Train.
    train_model(
        model,
        X_train,
        y_train_scaled,
        X_validation,
        y_validation_scaled,
    )

    # Predict on test data.
    test_predictions_scaled = model.predict(X_test)

    # Convert predictions back into original currency units.
    test_predictions = (
        test_predictions_scaled * target_std
        + target_mean
    )

    # Baseline predictions.
    baseline_predictions = calculate_baseline(
        y_train,
        y_test,
    )

    # Evaluate.
    model_metrics = calculate_metrics(
        y_test,
        test_predictions,
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions,
    )

    print("\nFINAL TEST RESULTS")
    print("=" * 60)

    print("\nNUMPY LINEAR REGRESSION")

    for metric, value in model_metrics.items():

        print(f"{metric}: {value:.4f}")

    print("\nBASELINE MODEL")

    for metric, value in baseline_metrics.items():

        print(f"{metric}: {value:.4f}")

    # Save all artifacts.
    save_model(
        model,
        medians,
        means,
        standard_deviations,
        category_values,
        target_mean,
        target_std,
    )

    save_predictions(
        y_test,
        test_predictions,
    )

    save_report(
        model_metrics,
        baseline_metrics,
    )

    print("\nPROJECT COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
