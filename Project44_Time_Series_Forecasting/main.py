
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================================
# PROJECT 44: TIME SERIES FORECASTING USING NUMPY
# ==========================================================

RANDOM_SEED = 44
rng = np.random.default_rng(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================================
# 1. GENERATE SYNTHETIC DAILY ENERGY DEMAND DATA
# ==========================================================

print("\nPROJECT 44: TIME SERIES FORECASTING")
print("=" * 55)

days = 365 * 3
day_index = np.arange(days)

dates = (
    np.datetime64("2023-01-01")
    + day_index.astype("timedelta64[D]")
)

# Long-term increasing demand
trend = 0.025 * day_index

# Weekly pattern
weekly_pattern = 12 * np.sin(
    2 * np.pi * day_index / 7
)

# Yearly seasonal pattern
yearly_pattern = 35 * np.sin(
    2 * np.pi * day_index / 365.25
)

# Random variation
noise = rng.normal(0, 8, days)

# Daily energy demand
demand = (
    250
    + trend
    + weekly_pattern
    + yearly_pattern
    + noise
)

# Introduce missing and invalid observations
missing_indices = rng.choice(
    np.arange(10, days),
    size=25,
    replace=False
)

invalid_indices = rng.choice(
    np.setdiff1d(
        np.arange(10, days),
        missing_indices
    ),
    size=5,
    replace=False
)

demand[missing_indices] = np.nan
demand[invalid_indices] = -1

# Save raw data
data = np.column_stack((dates, demand))

np.savetxt(
    DATA_DIR / "energy_demand.csv",
    data,
    delimiter=",",
    fmt=["%s", "%.4f"],
    header="Date,Energy_Demand",
    comments=""
)

print("\n1. DATA GENERATION")
print("-" * 55)
print("Total days:", days)
print("Missing observations:", len(missing_indices))
print("Invalid observations:", len(invalid_indices))


# ==========================================================
# 2. LOAD AND CLEAN DATA
# ==========================================================

loaded_demand = np.genfromtxt(
    DATA_DIR / "energy_demand.csv",
    delimiter=",",
    skip_header=1,
    usecols=1
)

# Convert negative or invalid values to NaN
loaded_demand[loaded_demand <= 0] = np.nan

missing_before = np.isnan(loaded_demand).sum()

# Forward fill: use the previous valid observation
for i in range(1, len(loaded_demand)):
    if np.isnan(loaded_demand[i]):
        loaded_demand[i] = loaded_demand[i - 1]

if np.isnan(loaded_demand[0]):
    raise ValueError("First observation cannot be missing.")

print("\n2. DATA CLEANING")
print("-" * 55)
print("Missing/invalid values:", missing_before)
print("Remaining missing values:", np.isnan(loaded_demand).sum())


# ==========================================================
# 3. CREATE TIME SERIES FEATURES
# ==========================================================

def create_features(series):
    """
    Predict demand at day t using only information
    available before day t.
    """

    X = []
    y = []
    target_days = []

    for t in range(14, len(series)):

        lag_1 = series[t - 1]
        lag_7 = series[t - 7]
        lag_14 = series[t - 14]

        # Average of the previous seven days
        rolling_mean_7 = np.mean(series[t - 7:t])

        # Weekly seasonal features
        weekly_sin = np.sin(
            2 * np.pi * t / 7
        )

        weekly_cos = np.cos(
            2 * np.pi * t / 7
        )

        # Yearly seasonal features
        yearly_sin = np.sin(
            2 * np.pi * t / 365.25
        )

        yearly_cos = np.cos(
            2 * np.pi * t / 365.25
        )

        # Long-term trend
        trend_feature = t

        features = [
            lag_1,
            lag_7,
            lag_14,
            rolling_mean_7,
            weekly_sin,
            weekly_cos,
            yearly_sin,
            yearly_cos,
            trend_feature
        ]

        X.append(features)
        y.append(series[t])
        target_days.append(t)

    return (
        np.array(X, dtype=float),
        np.array(y, dtype=float),
        np.array(target_days)
    )


X, y, target_days = create_features(loaded_demand)

print("\n3. FEATURE ENGINEERING")
print("-" * 55)
print("Feature matrix:", X.shape)
print("Target array:", y.shape)
print("Features:", X.shape[1])


# ==========================================================
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ==========================================================

total_samples = len(X)

train_end = int(total_samples * 0.70)
validation_end = int(total_samples * 0.85)

X_train = X[:train_end]
y_train = y[:train_end]

X_val = X[train_end:validation_end]
y_val = y[train_end:validation_end]

X_test = X[validation_end:]
y_test = y[validation_end:]

test_days = target_days[validation_end:]

print("\n4. DATA SPLITTING")
print("-" * 55)
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# ==========================================================
# 5. STANDARDIZE FEATURES
# ==========================================================

# Calculate statistics using training data only
X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train, axis=0)

# Protect against division by zero
X_std[X_std == 0] = 1

X_train_scaled = (X_train - X_mean) / X_std
X_val_scaled = (X_val - X_mean) / X_std
X_test_scaled = (X_test - X_mean) / X_std

# Add intercept column
X_train_scaled = np.column_stack((
    np.ones(len(X_train_scaled)),
    X_train_scaled
))

X_val_scaled = np.column_stack((
    np.ones(len(X_val_scaled)),
    X_val_scaled
))

X_test_scaled = np.column_stack((
    np.ones(len(X_test_scaled)),
    X_test_scaled
))


# ==========================================================
# 6. LINEAR REGRESSION FROM SCRATCH
# ==========================================================

def predict(X, weights):
    return X @ weights


def calculate_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def train_linear_regression(
    X_train,
    y_train,
    X_val,
    y_val,
    learning_rate=0.01,
    epochs=3000,
    patience=150
):

    weights = np.zeros(X_train.shape[1])

    best_weights = weights.copy()
    best_val_loss = float("inf")

    loss_history = []
    val_loss_history = []

    patience_counter = 0

    for epoch in range(epochs):

        # Forward prediction
        train_predictions = predict(
            X_train,
            weights
        )

        errors = train_predictions - y_train

        # Mean squared error gradient
        gradients = (
            2 / len(y_train)
        ) * (X_train.T @ errors)

        # Gradient descent update
        weights -= learning_rate * gradients

        # Training loss
        train_predictions = predict(
            X_train,
            weights
        )

        train_loss = calculate_mse(
            y_train,
            train_predictions
        )

        # Validation loss
        val_predictions = predict(
            X_val,
            weights
        )

        val_loss = calculate_mse(
            y_val,
            val_predictions
        )

        loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        # Early stopping
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_weights = weights.copy()
            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(
                "\nEarly stopping at epoch:",
                epoch + 1
            )
            break

    return (
        best_weights,
        loss_history,
        val_loss_history
    )


print("\n5. MODEL TRAINING")
print("-" * 55)

weights, train_losses, val_losses = train_linear_regression(
    X_train_scaled,
    y_train,
    X_val_scaled,
    y_val
)

print("Training completed.")
print("Best validation MSE:", round(min(val_losses), 4))


# ==========================================================
# 7. TEST SET PREDICTION
# ==========================================================

predictions = predict(
    X_test_scaled,
    weights
)


# ==========================================================
# 8. BASELINE COMPARISON
# ==========================================================

# Baseline: tomorrow's demand equals today's demand
baseline_predictions = X_test[:, 0]


# ==========================================================
# 9. EVALUATION METRICS
# ==========================================================

def calculate_metrics(y_true, y_pred):

    mae = np.mean(
        np.abs(y_true - y_pred)
    )

    mse = np.mean(
        (y_true - y_pred) ** 2
    )

    rmse = np.sqrt(mse)

    return mae, rmse


model_mae, model_rmse = calculate_metrics(
    y_test,
    predictions
)

baseline_mae, baseline_rmse = calculate_metrics(
    y_test,
    baseline_predictions
)

print("\n6. MODEL EVALUATION")
print("-" * 55)

print("MODEL RESULTS")
print("MAE:", round(model_mae, 4))
print("RMSE:", round(model_rmse, 4))

print("\nBASELINE RESULTS")
print("MAE:", round(baseline_mae, 4))
print("RMSE:", round(baseline_rmse, 4))

if model_mae < baseline_mae:
    print("\nThe model improved on the baseline MAE.")
else:
    print("\nThe model did not improve on baseline MAE.")


# ==========================================================
# 10. SAVE FORECAST RESULTS
# ==========================================================

forecast_results = np.column_stack((
    test_days,
    y_test,
    predictions,
    baseline_predictions
))

np.savetxt(
    OUTPUT_DIR / "forecast_results.csv",
    forecast_results,
    delimiter=",",
    fmt=["%d", "%.4f", "%.4f", "%.4f"],
    header=(
        "Day_Index,Actual_Demand,"
        "Predicted_Demand,Baseline_Prediction"
    ),
    comments=""
)


# ==========================================================
# 11. VISUALIZE DEMAND TREND
# ==========================================================

plt.figure(figsize=(12, 5))

plt.plot(
    day_index,
    loaded_demand,
    label="Daily Energy Demand"
)

plt.title("Daily Energy Demand Over Three Years")
plt.xlabel("Day")
plt.ylabel("Energy Demand")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "demand_trend.png",
    dpi=150
)

plt.close()


# ==========================================================
# 12. ACTUAL VS PREDICTED
# ==========================================================

plt.figure(figsize=(12, 5))

plt.plot(
    y_test,
    label="Actual Demand"
)

plt.plot(
    predictions,
    label="Predicted Demand"
)

plt.title("Actual vs Predicted Energy Demand")
plt.xlabel("Test Sample")
plt.ylabel("Energy Demand")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=150
)

plt.close()


# ==========================================================
# 13. TRAINING LOSS
# ==========================================================

plt.figure(figsize=(10, 5))

plt.plot(
    train_losses,
    label="Training MSE"
)

plt.plot(
    val_losses,
    label="Validation MSE"
)

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_loss.png",
    dpi=150
)

plt.close()


# ==========================================================
# 14. GENERATE REPORT
# ==========================================================

report = f"""
TIME SERIES FORECASTING REPORT
=====================================

Dataset
-------
Total observations: {days}
Training samples: {len(X_train)}
Validation samples: {len(X_val)}
Testing samples: {len(X_test)}

Data Cleaning
-------------
Missing and invalid values handled: {missing_before}
Remaining missing values: {np.isnan(loaded_demand).sum()}

Model
-----
Algorithm: Linear Regression
Implementation: NumPy from scratch
Features: {X.shape[1]}
Learning rate: 0.01
Maximum epochs: 3000
Early stopping patience: 150

Model Performance
-----------------
MAE: {model_mae:.4f}
RMSE: {model_rmse:.4f}

Baseline Performance
--------------------
MAE: {baseline_mae:.4f}
RMSE: {baseline_rmse:.4f}

MAE Improvement
---------------
{baseline_mae - model_mae:.4f}

Conclusion
----------
This project demonstrates time series feature engineering,
chronological data splitting, and forecasting using NumPy.

The dataset is synthetic and results are educational.
They should not be treated as real-world energy forecasts.
"""

with open(
    OUTPUT_DIR / "forecasting_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# ==========================================================
# 15. FINAL SUMMARY
# ==========================================================

print("\n7. OUTPUTS")
print("-" * 55)

print("energy_demand.csv")
print("forecast_results.csv")
print("demand_trend.png")
print("actual_vs_predicted.png")
print("training_loss.png")
print("forecasting_report.txt")

print("\nPROJECT 44 COMPLETED")
print("=" * 55)
