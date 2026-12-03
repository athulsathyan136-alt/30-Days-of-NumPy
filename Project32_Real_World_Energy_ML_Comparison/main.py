
import csv
import io
import os
import urllib.request
import zipfile
from datetime import datetime, timedelta

import numpy as np


# =====================================================
# 1. CONFIGURATION
# =====================================================

SEED = 42
rng = np.random.default_rng(SEED)

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"

for folder in [DATA_DIR, OUTPUT_DIR, MODEL_DIR]:
    os.makedirs(folder, exist_ok=True)

ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)

RAW_PATH = os.path.join(
    DATA_DIR,
    "household_power_consumption.txt"
)

HOURLY_PATH = os.path.join(
    OUTPUT_DIR,
    "hourly_energy.csv"
)

COMPARISON_PATH = os.path.join(
    OUTPUT_DIR,
    "model_comparison.csv"
)

PREDICTIONS_PATH = os.path.join(
    OUTPUT_DIR,
    "predictions.csv"
)

FORECAST_PATH = os.path.join(
    OUTPUT_DIR,
    "forecast.csv"
)

HISTORY_PATH = os.path.join(
    OUTPUT_DIR,
    "training_history.csv"
)

LINEAR_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "linear_model.npz"
)

NEURAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "neural_network.npz"
)

FEATURE_COUNT = 9

HIDDEN1 = 32
HIDDEN2 = 16

EPOCHS = 60
BATCH_SIZE = 256
LEARNING_RATE = 0.001
PATIENCE = 8


# =====================================================
# 2. DOWNLOAD AND EXTRACT UCI DATASET
# =====================================================

def download_dataset():

    if os.path.exists(RAW_PATH):
        print("Dataset already exists. Skipping download.")
        return

    print("Downloading UCI household electricity dataset...")

    request = urllib.request.Request(
        ZIP_URL,
        headers={"User-Agent": "Python energy forecasting project"}
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        archive_bytes = response.read()

    print("Download completed.")

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:

        candidates = [
            name for name in archive.namelist()
            if name.endswith("household_power_consumption.txt")
        ]

        if not candidates:
            raise FileNotFoundError(
                "Could not find the household data file in the archive."
            )

        with archive.open(candidates[0]) as source:
            with open(RAW_PATH, "wb") as destination:
                destination.write(source.read())

    print("Dataset extracted:", RAW_PATH)


download_dataset()


# =====================================================
# 3. READ AND AGGREGATE MINUTE-LEVEL DATA
# =====================================================

def load_hourly_energy(path):

    hourly_totals = {}
    hourly_counts = {}

    valid_rows = 0
    missing_rows = 0

    print("\nReading minute-level measurements...")

    with open(
        path,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        reader = csv.DictReader(
            file,
            delimiter=";"
        )

        for row in reader:

            date_text = row.get("Date", "")
            time_text = row.get("Time", "")
            power_text = row.get("Global_active_power", "")

            if not date_text or not time_text:
                continue

            if power_text == "?" or not power_text:
                missing_rows += 1
                continue

            try:
                timestamp = datetime.strptime(
                    date_text + " " + time_text,
                    "%d/%m/%Y %H:%M:%S"
                )

                # The original dataset records kW.
                power = float(power_text)

            except ValueError:
                missing_rows += 1
                continue

            hour_timestamp = timestamp.replace(
                minute=0,
                second=0,
                microsecond=0
            )

            hourly_totals[hour_timestamp] = (
                hourly_totals.get(hour_timestamp, 0.0)
                + power
            )

            hourly_counts[hour_timestamp] = (
                hourly_counts.get(hour_timestamp, 0)
                + 1
            )

            valid_rows += 1

    if not hourly_totals:
        raise ValueError("No valid energy measurements were loaded.")

    observed_timestamps = sorted(hourly_totals)

    start = observed_timestamps[0]
    end = observed_timestamps[-1]

    timestamps = []

    current = start

    while current <= end:
        timestamps.append(current)
        current += timedelta(hours=1)

    values = np.full(
        len(timestamps),
        np.nan,
        dtype=np.float64
    )

    timestamp_to_index = {
        timestamp: index
        for index, timestamp in enumerate(timestamps)
    }

    for timestamp, total in hourly_totals.items():

        index = timestamp_to_index[timestamp]

        values[index] = (
            total / hourly_counts[timestamp]
        )

    # Interpolate missing hourly readings.
    missing_hour_mask = np.isnan(values)

    observed_indices = np.flatnonzero(
        ~missing_hour_mask
    )

    missing_count = int(
        np.sum(missing_hour_mask)
    )

    if len(observed_indices) < 2:
        raise ValueError("Not enough hourly observations.")

    values[missing_hour_mask] = np.interp(
        np.flatnonzero(missing_hour_mask),
        observed_indices,
        values[observed_indices]
    )

    print("Valid minute records:", valid_rows)
    print("Missing or invalid minute records:", missing_rows)
    print("Missing hourly readings interpolated:", missing_count)
    print("Hourly observations:", len(values))

    return timestamps, values


timestamps, energy = load_hourly_energy(RAW_PATH)


# =====================================================
# 4. SAVE HOURLY DATA
# =====================================================

with open(
    HOURLY_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "timestamp",
        "global_active_power_kw"
    ])

    for timestamp, value in zip(timestamps, energy):

        writer.writerow([
            timestamp.isoformat(),
            value
        ])


# =====================================================
# 5. FEATURE ENGINEERING
# =====================================================

# Five lag features:
# 1, 2, 3, 24 and 168 hours.

LAGS = [1, 2, 3, 24, 168]


def create_features(index, history, timestamp):

    hour = timestamp.hour
    weekday = timestamp.weekday()

    features = [
        history[-lag]
        for lag in LAGS
    ]

    features.extend([
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),

        np.sin(2 * np.pi * weekday / 7),
        np.cos(2 * np.pi * weekday / 7)
    ])

    return np.asarray(
        features,
        dtype=np.float64
    )


def build_dataset(timestamps, energy):

    X = []
    y = []

    for index in range(max(LAGS), len(energy)):

        history = energy[:index]

        features = create_features(
            index,
            history,
            timestamps[index]
        )

        X.append(features)
        y.append(energy[index])

    return (
        np.asarray(X, dtype=np.float64),
        np.asarray(y, dtype=np.float64)
    )


X, y = build_dataset(timestamps, energy)

print("\nFeature matrix:", X.shape)
print("Target vector:", y.shape)


# =====================================================
# 6. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# =====================================================

sample_count = len(X)

train_end = int(sample_count * 0.70)
validation_end = int(sample_count * 0.85)

X_train = X[:train_end]
y_train = y[:train_end]

X_val = X[train_end:validation_end]
y_val = y[train_end:validation_end]

X_test = X[validation_end:]
y_test = y[validation_end:]

# The matching timestamp for each target.
target_timestamps = timestamps[max(LAGS):]

test_timestamps = target_timestamps[validation_end:]

print("\nData split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# =====================================================
# 7. STANDARDIZATION
# =====================================================

# Fit preprocessing statistics on training data only.

X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train, axis=0)

X_std = np.where(
    X_std < 1e-8,
    1.0,
    X_std
)

y_mean = np.mean(y_train)
y_std = np.std(y_train)

if y_std < 1e-8:
    y_std = 1.0


def scale_X(data):

    return (data - X_mean) / X_std


def scale_y(data):

    return (data - y_mean) / y_std


def inverse_y(data):

    return data * y_std + y_mean


X_train_scaled = scale_X(X_train)
X_val_scaled = scale_X(X_val)
X_test_scaled = scale_X(X_test)

y_train_scaled = scale_y(y_train)
y_val_scaled = scale_y(y_val)


# =====================================================
# 8. PERSISTENCE BASELINE
# =====================================================

# Predict that the next hour will equal the previous hour.

baseline_predictions = X_test[:, 0].copy()


# =====================================================
# 9. NUMPY LINEAR REGRESSION
# =====================================================

# Add an intercept column.
X_train_bias = np.column_stack([
    np.ones(len(X_train_scaled)),
    X_train_scaled
])

X_val_bias = np.column_stack([
    np.ones(len(X_val_scaled)),
    X_val_scaled
])

X_test_bias = np.column_stack([
    np.ones(len(X_test_scaled)),
    X_test_scaled
])

# Ridge stabilization, without penalizing intercept.
regularization = 1e-6

identity = np.eye(
    X_train_bias.shape[1]
)

identity[0, 0] = 0

linear_weights = np.linalg.solve(
    X_train_bias.T @ X_train_bias
    + regularization * identity,
    X_train_bias.T @ y_train_scaled
)

linear_val_predictions = (
    X_val_bias @ linear_weights
)

linear_test_predictions = inverse_y(
    X_test_bias @ linear_weights
)

np.savez(
    LINEAR_MODEL_PATH,
    weights=linear_weights,
    X_mean=X_mean,
    X_std=X_std,
    y_mean=y_mean,
    y_std=y_std
)


# =====================================================
# 10. NEURAL NETWORK INITIALIZATION
# =====================================================

def initialize_parameters():

    params = {}

    params["W1"] = rng.normal(
        0,
        np.sqrt(2 / FEATURE_COUNT),
        (FEATURE_COUNT, HIDDEN1)
    )

    params["b1"] = np.zeros(HIDDEN1)

    params["W2"] = rng.normal(
        0,
        np.sqrt(2 / HIDDEN1),
        (HIDDEN1, HIDDEN2)
    )

    params["b2"] = np.zeros(HIDDEN2)

    params["W3"] = rng.normal(
        0,
        np.sqrt(1 / HIDDEN2),
        (HIDDEN2, 1)
    )

    params["b3"] = np.zeros(1)

    return params


params = initialize_parameters()


# =====================================================
# 11. FORWARD PROPAGATION
# =====================================================

def forward(X, params):

    z1 = X @ params["W1"] + params["b1"]
    h1 = np.maximum(0, z1)

    z2 = h1 @ params["W2"] + params["b2"]
    h2 = np.maximum(0, z2)

    output = h2 @ params["W3"] + params["b3"]

    cache = {
        "X": X,
        "z1": z1,
        "h1": h1,
        "z2": z2,
        "h2": h2
    }

    return output.reshape(-1), cache


# =====================================================
# 12. BACKPROPAGATION
# =====================================================

def backward(predictions, targets, cache, params):

    X_batch = cache["X"]

    z1 = cache["z1"]
    h1 = cache["h1"]

    z2 = cache["z2"]
    h2 = cache["h2"]

    batch_size = len(targets)

    grads = {}

    d_output = (
        2 * (predictions - targets) / batch_size
    ).reshape(-1, 1)

    grads["W3"] = h2.T @ d_output
    grads["b3"] = np.sum(d_output, axis=0)

    dh2 = d_output @ params["W3"].T
    dz2 = dh2 * (z2 > 0)

    grads["W2"] = h1.T @ dz2
    grads["b2"] = np.sum(dz2, axis=0)

    dh1 = dz2 @ params["W2"].T
    dz1 = dh1 * (z1 > 0)

    grads["W1"] = X_batch.T @ dz1
    grads["b1"] = np.sum(dz1, axis=0)

    return grads


# =====================================================
# 13. ADAM OPTIMIZER
# =====================================================

class Adam:

    def __init__(self, params):

        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

        self.m = {
            key: np.zeros_like(value)
            for key, value in params.items()
        }

        self.v = {
            key: np.zeros_like(value)
            for key, value in params.items()
        }

        self.step = 0

    def update(self, params, grads):

        self.step += 1

        for key in params:

            self.m[key] = (
                self.beta1 * self.m[key]
                + (1 - self.beta1) * grads[key]
            )

            self.v[key] = (
                self.beta2 * self.v[key]
                + (1 - self.beta2) * grads[key] ** 2
            )

            m_hat = (
                self.m[key]
                / (1 - self.beta1 ** self.step)
            )

            v_hat = (
                self.v[key]
                / (1 - self.beta2 ** self.step)
            )

            params[key] -= (
                LEARNING_RATE
                * m_hat
                / (np.sqrt(v_hat) + self.epsilon)
            )


optimizer = Adam(params)


# =====================================================
# 14. LOSS AND EVALUATION
# =====================================================

def mse(predictions, targets):

    return np.mean(
        (predictions - targets) ** 2
    )


def evaluate(X_data, y_data, params):

    predictions, _ = forward(
        X_data,
        params
    )

    return mse(
        predictions,
        y_data
    )


# =====================================================
# 15. TRAIN NEURAL NETWORK
# =====================================================

best_val_loss = float("inf")
best_params = None

patience_counter = 0
history = []

for epoch in range(EPOCHS):

    indices = rng.permutation(
        len(X_train_scaled)
    )

    for start in range(
        0,
        len(indices),
        BATCH_SIZE
    ):

        batch_indices = indices[
            start:start + BATCH_SIZE
        ]

        batch_X = X_train_scaled[batch_indices]
        batch_y = y_train_scaled[batch_indices]

        predictions, cache = forward(
            batch_X,
            params
        )

        grads = backward(
            predictions,
            batch_y,
            cache,
            params
        )

        # Gradient clipping
        norm = np.sqrt(
            sum(
                np.sum(gradient ** 2)
                for gradient in grads.values()
            )
        )

        if norm > 1.0:

            for key in grads:
                grads[key] *= 1.0 / norm

        optimizer.update(
            params,
            grads
        )

    train_loss = evaluate(
        X_train_scaled,
        y_train_scaled,
        params
    )

    val_loss = evaluate(
        X_val_scaled,
        y_val_scaled,
        params
    )

    history.append([
        epoch + 1,
        train_loss,
        val_loss
    ])

    print(
        f"Epoch {epoch + 1:03d} | "
        f"Train Loss: {train_loss:.5f} | "
        f"Val Loss: {val_loss:.5f}"
    )

    if val_loss < best_val_loss - 1e-5:

        best_val_loss = val_loss

        best_params = {
            key: value.copy()
            for key, value in params.items()
        }

        patience_counter = 0

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("Early stopping activated.")
        break


if best_params is None:
    raise RuntimeError("No best neural network checkpoint.")

params = best_params


# =====================================================
# 16. NEURAL NETWORK TEST PREDICTIONS
# =====================================================

nn_test_scaled, _ = forward(
    X_test_scaled,
    params
)

nn_test_predictions = inverse_y(
    nn_test_scaled
)


# =====================================================
# 17. METRICS
# =====================================================

def calculate_metrics(actual, predicted):

    errors = actual - predicted

    mae = np.mean(
        np.abs(errors)
    )

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    ss_res = np.sum(
        errors ** 2
    )

    ss_total = np.sum(
        (actual - np.mean(actual)) ** 2
    )

    r2 = (
        1 - ss_res / ss_total
        if ss_total > 1e-12
        else 0.0
    )

    return mae, rmse, r2


models = {
    "Persistence Baseline": baseline_predictions,
    "Linear Regression": linear_test_predictions,
    "NumPy Neural Network": nn_test_predictions
}

comparison = {}

print("\n========== MODEL COMPARISON ==========")

for model_name, predictions in models.items():

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    comparison[model_name] = metrics

    mae, rmse, r2 = metrics

    print(
        f"{model_name:24s} | "
        f"MAE: {mae:.5f} | "
        f"RMSE: {rmse:.5f} | "
        f"R2: {r2:.5f}"
    )


# =====================================================
# 18. SAVE MODEL COMPARISON
# =====================================================

with open(
    COMPARISON_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "model",
        "MAE",
        "RMSE",
        "R2"
    ])

    for name, metrics in comparison.items():

        writer.writerow([
            name,
            *metrics
        ])


# =====================================================
# 19. SAVE TEST PREDICTIONS
# =====================================================

with open(
    PREDICTIONS_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "timestamp",
        "actual_kw",
        "baseline_prediction_kw",
        "linear_prediction_kw",
        "neural_network_prediction_kw"
    ])

    for i in range(len(y_test)):

        writer.writerow([
            test_timestamps[i].isoformat(),
            y_test[i],
            baseline_predictions[i],
            linear_test_predictions[i],
            nn_test_predictions[i]
        ])


# =====================================================
# 20. SAVE TRAINING HISTORY
# =====================================================

with open(
    HISTORY_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "training_loss",
        "validation_loss"
    ])

    writer.writerows(history)


# =====================================================
# 21. SAVE NEURAL NETWORK
# =====================================================

np.savez(
    NEURAL_MODEL_PATH,
    X_mean=X_mean,
    X_std=X_std,
    y_mean=y_mean,
    y_std=y_std,
    **params
)


# =====================================================
# 22. FORECAST NEXT 24 HOURS
# =====================================================

forecast_history = list(energy)

last_timestamp = timestamps[-1]

forecast_rows = []

for step in range(1, 25):

    future_timestamp = (
        last_timestamp + timedelta(hours=step)
    )

    features = create_features(
        len(forecast_history),
        forecast_history,
        future_timestamp
    )

    scaled_features = scale_X(
        features.reshape(1, -1)
    )

    prediction_scaled, _ = forward(
        scaled_features,
        params
    )

    prediction = inverse_y(
        prediction_scaled
    )[0]

    forecast_rows.append([
        future_timestamp,
        prediction
    ])

    forecast_history.append(prediction)


# =====================================================
# 23. SAVE FORECAST
# =====================================================

with open(
    FORECAST_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "timestamp",
        "predicted_global_active_power_kw"
    ])

    for timestamp, prediction in forecast_rows:

        writer.writerow([
            timestamp.isoformat(),
            prediction
        ])


# =====================================================
# 24. FINAL REPORT
# =====================================================

print("\n========== PROJECT 32 COMPLETED ==========")

print("Hourly dataset:", HOURLY_PATH)
print("Comparison:", COMPARISON_PATH)
print("Predictions:", PREDICTIONS_PATH)
print("Forecast:", FORECAST_PATH)
print("Training history:", HISTORY_PATH)

print("\nNext 24-hour forecast:")

for timestamp, prediction in forecast_rows:

    print(
        timestamp.strftime("%Y-%m-%d %H:%M"),
        "=>",
        round(prediction, 4),
        "kW"
    )
