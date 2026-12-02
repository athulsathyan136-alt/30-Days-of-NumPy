
import numpy as np
import csv
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
rng = np.random.default_rng(SEED)

FEATURES = [
    "temperature",
    "vibration",
    "pressure",
    "current",
    "voltage"
]

INPUT_SIZE = 5
HIDDEN1 = 8
LATENT_SIZE = 3
HIDDEN2 = 8

EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.003
PATIENCE = 10

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"

for folder in [DATA_DIR, OUTPUT_DIR, MODEL_DIR]:
    os.makedirs(folder, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, "train_normal.csv")
VAL_PATH = os.path.join(DATA_DIR, "validation_normal.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_mixed.csv")

MODEL_PATH = os.path.join(MODEL_DIR, "best_autoencoder.npz")
PREDICTION_PATH = os.path.join(OUTPUT_DIR, "predictions.csv")
HISTORY_PATH = os.path.join(OUTPUT_DIR, "training_history.csv")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "evaluation_summary.txt")


# ==========================================
# 2. GENERATE NORMAL SENSOR DATA
# ==========================================

def generate_normal_data(number_of_samples):

    latent = rng.normal(
        0,
        1,
        size=(number_of_samples, 2)
    )

    noise = rng.normal(
        0,
        0.15,
        size=(number_of_samples, INPUT_SIZE)
    )

    data = np.column_stack([
        60 + 5 * latent[:, 0],
        2 + 0.4 * latent[:, 1] + 0.08 * latent[:, 0],
        100 + 8 * latent[:, 0] - 3 * latent[:, 1],
        10 + 1.2 * latent[:, 0] + 0.5 * latent[:, 1],
        220 - 1.5 * latent[:, 0] + 0.4 * latent[:, 1]
    ])

    return data + noise


# ==========================================
# 3. GENERATE ANOMALOUS DATA
# ==========================================

def generate_anomalies(number_of_samples):

    anomalies = generate_normal_data(number_of_samples)

    for i in range(number_of_samples):

        anomaly_type = i % 3

        if anomaly_type == 0:

            # Sudden sensor spike
            feature = rng.integers(0, INPUT_SIZE)

            anomalies[i, feature] += rng.choice([-1, 1]) * 5 * (
                [5, 0.4, 8, 1.2, 1.5][feature]
            )

        elif anomaly_type == 1:

            # Unusual multi-sensor drift
            anomalies[i, 0] += 25
            anomalies[i, 2] -= 35
            anomalies[i, 3] += 6

        else:

            # Unusual pressure and voltage combination
            anomalies[i, 2] += 40
            anomalies[i, 4] -= 30

    return anomalies


# ==========================================
# 4. SAVE DATASETS
# ==========================================

train_raw = generate_normal_data(2000)
val_raw = generate_normal_data(500)

test_normal = generate_normal_data(400)
test_anomalies = generate_anomalies(100)

test_raw = np.vstack([
    test_normal,
    test_anomalies
])

test_labels = np.concatenate([
    np.zeros(len(test_normal), dtype=int),
    np.ones(len(test_anomalies), dtype=int)
])

def save_dataset(path, data, labels=None):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        if labels is None:

            writer.writerow(FEATURES)
            writer.writerows(data)

        else:

            writer.writerow(FEATURES + ["label"])

            for row, label in zip(data, labels):
                writer.writerow(list(row) + [label])


save_dataset(TRAIN_PATH, train_raw)
save_dataset(VAL_PATH, val_raw)
save_dataset(TEST_PATH, test_raw, test_labels)

print("Datasets created successfully.")


# ==========================================
# 5. STANDARDIZATION
# ==========================================

# Fit ONLY on training data.
mean = np.mean(train_raw, axis=0)
std = np.std(train_raw, axis=0)

std = np.where(std < 1e-8, 1.0, std)

def standardize(data):

    return (data - mean) / std


X_train = standardize(train_raw)
X_val = standardize(val_raw)
X_test = standardize(test_raw)


# ==========================================
# 6. INITIALIZE AUTOENCODER
# ==========================================

def initialize_parameters():

    parameters = {}

    parameters["W1"] = rng.normal(
        0, np.sqrt(2 / INPUT_SIZE),
        (INPUT_SIZE, HIDDEN1)
    )

    parameters["b1"] = np.zeros(HIDDEN1)

    parameters["W2"] = rng.normal(
        0, np.sqrt(2 / HIDDEN1),
        (HIDDEN1, LATENT_SIZE)
    )

    parameters["b2"] = np.zeros(LATENT_SIZE)

    parameters["W3"] = rng.normal(
        0, np.sqrt(2 / LATENT_SIZE),
        (LATENT_SIZE, HIDDEN2)
    )

    parameters["b3"] = np.zeros(HIDDEN2)

    parameters["W4"] = rng.normal(
        0, np.sqrt(1 / HIDDEN2),
        (HIDDEN2, INPUT_SIZE)
    )

    parameters["b4"] = np.zeros(INPUT_SIZE)

    return parameters


params = initialize_parameters()


# ==========================================
# 7. FORWARD PROPAGATION
# ==========================================

def forward(X, parameters):

    # Encoder layer 1
    z1 = X @ parameters["W1"] + parameters["b1"]
    h1 = np.tanh(z1)

    # Latent representation
    z2 = h1 @ parameters["W2"] + parameters["b2"]
    latent = np.tanh(z2)

    # Decoder layer 1
    z3 = latent @ parameters["W3"] + parameters["b3"]
    h2 = np.tanh(z3)

    # Reconstructed output
    reconstruction = (
        h2 @ parameters["W4"] + parameters["b4"]
    )

    cache = {
        "X": X,
        "h1": h1,
        "latent": latent,
        "h2": h2,
        "reconstruction": reconstruction
    }

    return reconstruction, cache


# ==========================================
# 8. RECONSTRUCTION LOSS
# ==========================================

def calculate_loss(X, reconstruction):

    return np.mean(
        (X - reconstruction) ** 2
    )


def reconstruction_errors(X, parameters):

    reconstruction, _ = forward(X, parameters)

    return np.mean(
        (X - reconstruction) ** 2,
        axis=1
    )


# ==========================================
# 9. BACKPROPAGATION
# ==========================================

def backward(cache, parameters):

    X = cache["X"]
    h1 = cache["h1"]
    latent = cache["latent"]
    h2 = cache["h2"]
    reconstruction = cache["reconstruction"]

    batch_size = len(X)

    grads = {}

    # Output gradient
    d_output = (
        2 * (reconstruction - X)
        / (batch_size * INPUT_SIZE)
    )

    grads["W4"] = h2.T @ d_output
    grads["b4"] = np.sum(d_output, axis=0)

    # Decoder hidden layer
    dh2 = d_output @ parameters["W4"].T

    dz3 = dh2 * (1 - h2 ** 2)

    grads["W3"] = latent.T @ dz3
    grads["b3"] = np.sum(dz3, axis=0)

    # Latent layer
    dlatent = dz3 @ parameters["W3"].T

    dz2 = dlatent * (1 - latent ** 2)

    grads["W2"] = h1.T @ dz2
    grads["b2"] = np.sum(dz2, axis=0)

    # Encoder hidden layer
    dh1 = dz2 @ parameters["W2"].T

    dz1 = dh1 * (1 - h1 ** 2)

    grads["W1"] = X.T @ dz1
    grads["b1"] = np.sum(dz1, axis=0)

    return grads


# ==========================================
# 10. ADAM OPTIMIZER
# ==========================================

class Adam:

    def __init__(self, parameters):

        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

        self.m = {
            key: np.zeros_like(value)
            for key, value in parameters.items()
        }

        self.v = {
            key: np.zeros_like(value)
            for key, value in parameters.items()
        }

        self.step = 0

    def update(self, parameters, grads):

        self.step += 1

        for key in parameters:

            self.m[key] = (
                self.beta1 * self.m[key]
                + (1 - self.beta1) * grads[key]
            )

            self.v[key] = (
                self.beta2 * self.v[key]
                + (1 - self.beta2) * grads[key] ** 2
            )

            m_corrected = (
                self.m[key]
                / (1 - self.beta1 ** self.step)
            )

            v_corrected = (
                self.v[key]
                / (1 - self.beta2 ** self.step)
            )

            parameters[key] -= (
                LEARNING_RATE
                * m_corrected
                / (np.sqrt(v_corrected) + self.epsilon)
            )


optimizer = Adam(params)


# ==========================================
# 11. EVALUATION
# ==========================================

def evaluate(X, parameters):

    total_loss = 0
    total_samples = 0

    for start in range(0, len(X), BATCH_SIZE):

        batch = X[start:start + BATCH_SIZE]

        reconstruction, _ = forward(
            batch,
            parameters
        )

        loss = calculate_loss(batch, reconstruction)

        total_loss += loss * len(batch)
        total_samples += len(batch)

    return total_loss / total_samples


# ==========================================
# 12. TRAINING WITH EARLY STOPPING
# ==========================================

best_val_loss = float("inf")
best_parameters = None
patience_counter = 0

history = []

for epoch in range(EPOCHS):

    indices = rng.permutation(len(X_train))

    for start in range(0, len(indices), BATCH_SIZE):

        batch_indices = indices[start:start + BATCH_SIZE]

        batch = X_train[batch_indices]

        reconstruction, cache = forward(
            batch,
            params
        )

        gradients = backward(
            cache,
            params
        )

        # Gradient clipping
        norm = np.sqrt(
            sum(
                np.sum(gradient ** 2)
                for gradient in gradients.values()
            )
        )

        if norm > 1.0:

            for key in gradients:
                gradients[key] *= 1.0 / norm

        optimizer.update(params, gradients)

    train_loss = evaluate(X_train, params)
    val_loss = evaluate(X_val, params)

    history.append([
        epoch + 1,
        train_loss,
        val_loss
    ])

    print(
        f"Epoch {epoch + 1:03d} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Validation Loss: {val_loss:.6f}"
    )

    if val_loss < best_val_loss - 1e-6:

        best_val_loss = val_loss

        best_parameters = {
            key: value.copy()
            for key, value in params.items()
        }

        patience_counter = 0

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("Early stopping activated.")
        break


if best_parameters is None:
    raise RuntimeError("Model training failed.")

params = best_parameters


# ==========================================
# 13. DETERMINE ANOMALY THRESHOLD
# ==========================================

# Use validation data containing only normal examples.
val_errors = reconstruction_errors(X_val, params)

threshold = np.percentile(val_errors, 99)

print("\nAnomaly threshold:", threshold)


# ==========================================
# 14. TEST MODEL
# ==========================================

test_errors = reconstruction_errors(X_test, params)

predictions = (
    test_errors > threshold
).astype(int)


# ==========================================
# 15. CLASSIFICATION METRICS
# ==========================================

true_positive = np.sum(
    (predictions == 1) & (test_labels == 1)
)

true_negative = np.sum(
    (predictions == 0) & (test_labels == 0)
)

false_positive = np.sum(
    (predictions == 1) & (test_labels == 0)
)

false_negative = np.sum(
    (predictions == 0) & (test_labels == 1)
)

accuracy = (
    true_positive + true_negative
) / len(test_labels)

precision = true_positive / max(
    true_positive + false_positive, 1
)

recall = true_positive / max(
    true_positive + false_negative, 1
)

f1 = (
    2 * precision * recall
    / max(precision + recall, 1e-12)
)

print("\n========== TEST RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nTrue Positive:", true_positive)
print("True Negative:", true_negative)
print("False Positive:", false_positive)
print("False Negative:", false_negative)


# ==========================================
# 16. SAVE MODEL AND PREPROCESSING DATA
# ==========================================

np.savez(
    MODEL_PATH,
    mean=mean,
    std=std,
    threshold=threshold,
    **params
)


# ==========================================
# 17. SAVE TRAINING HISTORY
# ==========================================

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


# ==========================================
# 18. SAVE PREDICTIONS
# ==========================================

with open(
    PREDICTION_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "sample_id",
        "actual_label",
        "reconstruction_error",
        "predicted_label"
    ])

    for i in range(len(test_labels)):

        writer.writerow([
            i,
            test_labels[i],
            test_errors[i],
            predictions[i]
        ])


# ==========================================
# 19. SAVE EVALUATION SUMMARY
# ==========================================

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write("INDUSTRIAL ANOMALY DETECTION RESULTS\n")
    file.write("------------------------------------\n")
    file.write(f"Threshold: {threshold:.6f}\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n")
    file.write(f"True Positive: {true_positive}\n")
    file.write(f"True Negative: {true_negative}\n")
    file.write(f"False Positive: {false_positive}\n")
    file.write(f"False Negative: {false_negative}\n")


# ==========================================
# 20. FINAL RESULT
# ==========================================

print("\nPROJECT 30 COMPLETED")

print("Best model:", MODEL_PATH)
print("Predictions:", PREDICTION_PATH)
print("Training history:", HISTORY_PATH)
print("Evaluation summary:", SUMMARY_PATH)
