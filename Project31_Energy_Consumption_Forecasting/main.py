
import numpy as np
import csv
import os

# =====================================================
# 1. CONFIGURATION
# =====================================================

SEED = 42
rng = np.random.default_rng(SEED)

DAYS = 90
HOURS = DAYS * 24

INPUT_SIZE = 9
HIDDEN1 = 32
HIDDEN2 = 16

EPOCHS = 150
BATCH_SIZE = 64
LEARNING_RATE = 0.002
PATIENCE = 15
MIN_DELTA = 0.0001

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"

for folder in [DATA_DIR, OUTPUT_DIR, MODEL_DIR]:
    os.makedirs(folder, exist_ok=True)

DATA_PATH = os.path.join(DATA_DIR, "energy_data.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "best_energy_model.npz")

HISTORY_PATH = os.path.join(
    OUTPUT_DIR, "training_history.csv"
)

TEST_PATH = os.path.join(
    OUTPUT_DIR, "test_predictions.csv"
)

FORECAST_PATH = os.path.join(
    OUTPUT_DIR, "24_hour_forecast.csv"
)

SUMMARY_PATH = os.path.join(
    OUTPUT_DIR, "evaluation_summary.txt"
)


# =====================================================
# 2. GENERATE SYNTHETIC ENERGY DATA
# =====================================================

def generate_temperature(hour_index, add_noise=True):

    hour_of_day = hour_index % 24
    day_index = hour_index / 24

    daily_temperature = 7 * np.sin(
        2 * np.pi * (hour_of_day - 8) / 24
    )

    monthly_temperature = 3 * np.sin(
        2 * np.pi * day_index / 30
    )

    temperature = (
        25
        + daily_temperature
        + monthly_temperature
    )

    if add_noise:
        temperature += rng.normal(
            0, 0.8, size=len(hour_index)
        )

    return temperature


def generate_energy_data():

    hour_index = np.arange(HOURS)

    hour_of_day = hour_index % 24
    day_index = hour_index // 24
    weekday = day_index % 7

    temperature = generate_temperature(hour_index)

    daily_pattern = (
        20 * np.sin(
            2 * np.pi * (hour_of_day - 8) / 24
        )
        + 12 * np.sin(
            4 * np.pi * (hour_of_day - 8) / 24
        )
    )

    weekly_pattern = np.where(
        weekday < 5,
        12,
        -10
    )

    temperature_effect = (
        2.5 * np.maximum(temperature - 25, 0)
        + 1.2 * np.maximum(15 - temperature, 0)
    )

    noise = rng.normal(
        0, 5, size=HOURS
    )

    consumption = (
        180
        + daily_pattern
        + weekly_pattern
        + temperature_effect
        + noise
    )

    consumption = np.maximum(
        consumption, 20
    )

    return hour_index, temperature, consumption


hour_index, temperature, consumption = (
    generate_energy_data()
)

print("Energy dataset generated.")
print("Total observations:", len(consumption))


# =====================================================
# 3. SAVE ORIGINAL DATASET
# =====================================================

def save_energy_dataset():

    with open(
        DATA_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "timestamp",
            "consumption_kwh",
            "temperature_c"
        ])

        for i in range(HOURS):

            day = i // 24
            hour = i % 24

            timestamp = (
                f"Day-{day + 1:02d} "
                f"{hour:02d}:00"
            )

            writer.writerow([
                timestamp,
                consumption[i],
                temperature[i]
            ])


save_energy_dataset()


# =====================================================
# 4. FEATURE ENGINEERING
# =====================================================

def create_features(hour, temp, history):

    hour_of_day = hour % 24
    weekday = (hour // 24) % 7

    features = [
        history[-1],
        history[-2],
        history[-3],
        history[-24],

        np.sin(2 * np.pi * hour_of_day / 24),
        np.cos(2 * np.pi * hour_of_day / 24),

        np.sin(2 * np.pi * weekday / 7),
        np.cos(2 * np.pi * weekday / 7),

        temp
    ]

    return np.array(
        features,
        dtype=np.float64
    )


def create_dataset():

    X = []
    y = []

    for i in range(24, HOURS):

        features = create_features(
            hour_index[i],
            temperature[i],
            consumption[:i]
        )

        X.append(features)
        y.append(consumption[i])

    return (
        np.array(X, dtype=np.float64),
        np.array(y, dtype=np.float64)
    )


X, y = create_dataset()

print("Feature matrix shape:", X.shape)
print("Target shape:", y.shape)


# =====================================================
# 5. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# =====================================================

total_samples = len(X)

train_end = int(total_samples * 0.70)
val_end = int(total_samples * 0.85)

X_train = X[:train_end]
y_train = y[:train_end]

X_val = X[train_end:val_end]
y_val = y[train_end:val_end]

X_test = X[val_end:]
y_test = y[val_end:]

print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# =====================================================
# 6. STANDARDIZATION
# =====================================================

# Calculate statistics ONLY from training data.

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


def scale_features(data):

    return (data - X_mean) / X_std


def scale_targets(data):

    return (data - y_mean) / y_std


def inverse_scale_targets(data):

    return data * y_std + y_mean


X_train_scaled = scale_features(X_train)
X_val_scaled = scale_features(X_val)
X_test_scaled = scale_features(X_test)

y_train_scaled = scale_targets(y_train)
y_val_scaled = scale_targets(y_val)


# =====================================================
# 7. INITIALIZE NEURAL NETWORK
# =====================================================

def initialize_parameters():

    params = {}

    params["W1"] = rng.normal(
        0,
        np.sqrt(2 / INPUT_SIZE),
        (INPUT_SIZE, HIDDEN1)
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
# 8. FORWARD PROPAGATION
# =====================================================

def forward(X, params):

    z1 = X @ params["W1"] + params["b1"]

    h1 = np.maximum(
        0,
        z1
    )

    z2 = h1 @ params["W2"] + params["b2"]

    h2 = np.maximum(
        0,
        z2
    )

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
# 9. LOSS FUNCTION
# =====================================================

def calculate_loss(predictions, targets):

    return np.mean(
        (predictions - targets) ** 2
    )


# =====================================================
# 10. BACKPROPAGATION
# =====================================================

def backward(predictions, targets, cache, params):

    X_batch = cache["X"]
    z1 = cache["z1"]
    h1 = cache["h1"]
    z2 = cache["z2"]
    h2 = cache["h2"]

    batch_size = len(targets)

    grads = {}

    # Output gradient
    d_output = (
        2 * (predictions - targets) / batch_size
    ).reshape(-1, 1)

    # Output layer
    grads["W3"] = h2.T @ d_output
    grads["b3"] = np.sum(d_output, axis=0)

    # Second hidden layer
    dh2 = d_output @ params["W3"].T

    dz2 = dh2 * (z2 > 0)

    grads["W2"] = h1.T @ dz2
    grads["b2"] = np.sum(dz2, axis=0)

    # First hidden layer
    dh1 = dz2 @ params["W2"].T

    dz1 = dh1 * (z1 > 0)

    grads["W1"] = X_batch.T @ dz1
    grads["b1"] = np.sum(dz1, axis=0)

    return grads


# =====================================================
# 11. ADAM OPTIMIZER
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
# 12. EVALUATION FUNCTION
# =====================================================

def evaluate(X_data, y_data, params):

    predictions, _ = forward(
        X_data,
        params
    )

    return calculate_loss(
        predictions,
        y_data
    )


# =====================================================
# 13. TRAINING LOOP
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

        gradients = backward(
            predictions,
            batch_y,
            cache,
            params
        )

        # Gradient clipping
        gradient_norm = np.sqrt(
            sum(
                np.sum(gradient ** 2)
                for gradient in gradients.values()
            )
        )

        if gradient_norm > 1.0:

            for key in gradients:
                gradients[key] *= (
                    1.0 / gradient_norm
                )

        optimizer.update(
            params,
            gradients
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
        f"Validation Loss: {val_loss:.5f}"
    )

    if val_loss < best_val_loss - MIN_DELTA:

        best_val_loss = val_loss

        best_params = {
            key: value.copy()
            for key, value in params.items()
        }

        patience_counter = 0

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping activated.")
        break


if best_params is None:
    raise RuntimeError("Training did not produce a checkpoint.")

params = best_params


# =====================================================
# 14. TEST SET PREDICTIONS
# =====================================================

test_predictions_scaled, _ = forward(
    X_test_scaled,
    params
)

test_predictions = inverse_scale_targets(
    test_predictions_scaled
)


# =====================================================
# 15. EVALUATION METRICS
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


mae, rmse, r2 = calculate_metrics(
    y_test,
    test_predictions
)

print("\n========== TEST RESULTS ==========")

print("MAE:", round(mae, 4), "kWh")
print("RMSE:", round(rmse, 4), "kWh")
print("R2:", round(r2, 4))


# =====================================================
# 16. SAVE TEST PREDICTIONS
# =====================================================

with open(
    TEST_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "actual_consumption_kwh",
        "predicted_consumption_kwh",
        "absolute_error"
    ])

    for actual, predicted in zip(
        y_test,
        test_predictions
    ):

        writer.writerow([
            actual,
            predicted,
            abs(actual - predicted)
        ])


# =====================================================
# 17. FORECAST NEXT 24 HOURS
# =====================================================

# Use all known historical observations as initial history.
forecast_history = list(consumption)

future_predictions = []

last_hour = HOURS - 1

for step in range(1, 25):

    future_hour = last_hour + step

    # Future temperature estimate:
    # use the deterministic synthetic temperature pattern.
    future_temp = generate_temperature(
        np.array([future_hour]),
        add_noise=False
    )[0]

    features = create_features(
        future_hour,
        future_temp,
        forecast_history
    )

    scaled_features = scale_features(
        features.reshape(1, -1)
    )

    prediction_scaled, _ = forward(
        scaled_features,
        params
    )

    prediction = inverse_scale_targets(
        prediction_scaled
    )[0]

    future_predictions.append(
        prediction
    )

    # Recursive forecasting:
    # feed each prediction into the next forecast step.
    forecast_history.append(prediction)


# =====================================================
# 18. SAVE FUTURE FORECAST
# =====================================================

with open(
    FORECAST_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "future_hour",
        "predicted_consumption_kwh"
    ])

    for step, prediction in enumerate(
        future_predictions,
        start=1
    ):

        writer.writerow([
            step,
            prediction
        ])


# =====================================================
# 19. SAVE MODEL
# =====================================================

np.savez(
    MODEL_PATH,
    X_mean=X_mean,
    X_std=X_std,
    y_mean=y_mean,
    y_std=y_std,
    **params
)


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
# 21. SAVE EVALUATION SUMMARY
# =====================================================

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write("ENERGY CONSUMPTION FORECASTING RESULTS\n")
    file.write("--------------------------------------\n")
    file.write(f"MAE: {mae:.4f} kWh\n")
    file.write(f"RMSE: {rmse:.4f} kWh\n")
    file.write(f"R2: {r2:.4f}\n")
    file.write(
        f"Best validation loss: {best_val_loss:.6f}\n"
    )

    file.write("\n24-HOUR FORECAST\n")

    for hour, prediction in enumerate(
        future_predictions,
        start=1
    ):

        file.write(
            f"Hour {hour}: {prediction:.2f} kWh\n"
        )


# =====================================================
# 22. FINAL RESULTS
# =====================================================

print("\nPROJECT 31 COMPLETED")

print("Model:", MODEL_PATH)
print("Test predictions:", TEST_PATH)
print("Future forecast:", FORECAST_PATH)
print("Training history:", HISTORY_PATH)
print("Summary:", SUMMARY_PATH)

print("\nNext 24-hour forecast:")

for hour, prediction in enumerate(
    future_predictions,
    start=1
):

    print(
        f"Hour {hour:02d}: {prediction:.2f} kWh"
    )
