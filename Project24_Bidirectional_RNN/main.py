import numpy as np
from pathlib import Path

# =====================================
# 1. Project setup
# =====================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

rng = np.random.default_rng(42)


# =====================================
# 2. Generate dataset
# =====================================

def create_dataset(samples=1000, sequence_length=5):

    X = rng.uniform(
        0,
        1,
        size=(samples, sequence_length, 1)
    )

    averages = X.mean(axis=(1, 2))

    y = (averages >= 0.5).astype(int)

    return X, y


X, y = create_dataset()

indices = rng.permutation(len(X))

X = X[indices]
y = y[indices]

split = int(0.8 * len(X))

X_train = X[:split]
y_train = y[:split]

X_test = X[split:]
y_test = y[split:]

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# =====================================
# 3. Model configuration
# =====================================

input_size = 1
hidden_size = 8
output_size = 2

learning_rate = 0.01
epochs = 100

# Forward network
W_xf = rng.normal(0, 0.1, (hidden_size, input_size))
W_hf = rng.normal(0, 0.1, (hidden_size, hidden_size))
b_f = np.zeros((hidden_size, 1))

# Backward network
W_xb = rng.normal(0, 0.1, (hidden_size, input_size))
W_hb = rng.normal(0, 0.1, (hidden_size, hidden_size))
b_b = np.zeros((hidden_size, 1))

# Combined output layer
W_y = rng.normal(0, 0.1, (output_size, 2 * hidden_size))
b_y = np.zeros((output_size, 1))


# =====================================
# 4. Activation function
# =====================================

def softmax(values):

    values = values - np.max(values)

    exp_values = np.exp(values)

    return exp_values / np.sum(exp_values)


# =====================================
# 5. Forward propagation
# =====================================

def forward(sequence):

    length = len(sequence)

    # Forward direction
    forward_states = [
        np.zeros((hidden_size, 1))
        for _ in range(length + 1)
    ]

    for t in range(length):

        x = np.array([[sequence[t, 0]]])

        forward_states[t + 1] = np.tanh(
            W_xf @ x
            + W_hf @ forward_states[t]
            + b_f
        )

    # Backward direction
    backward_states = [
        np.zeros((hidden_size, 1))
        for _ in range(length + 1)
    ]

    for t in reversed(range(length)):

        x = np.array([[sequence[t, 0]]])

        backward_states[t] = np.tanh(
            W_xb @ x
            + W_hb @ backward_states[t + 1]
            + b_b
        )

    # Combine representations
    combined = np.vstack([
        forward_states[length],
        backward_states[0]
    ])

    logits = W_y @ combined + b_y

    probabilities = softmax(logits)

    cache = {
        "forward_states": forward_states,
        "backward_states": backward_states,
        "combined": combined,
        "sequence": sequence
    }

    return probabilities, cache


# =====================================
# 6. Backpropagation
# =====================================

def backward(probabilities, target, cache):

    forward_states = cache["forward_states"]
    backward_states = cache["backward_states"]
    sequence = cache["sequence"]
    combined = cache["combined"]

    length = len(sequence)

    # Initialize gradients
    gradients = {
        "W_xf": np.zeros_like(W_xf),
        "W_hf": np.zeros_like(W_hf),
        "b_f": np.zeros_like(b_f),

        "W_xb": np.zeros_like(W_xb),
        "W_hb": np.zeros_like(W_hb),
        "b_b": np.zeros_like(b_b),

        "W_y": np.zeros_like(W_y),
        "b_y": np.zeros_like(b_y)
    }

    # Output gradient
    dy = probabilities.copy()
    dy[target, 0] -= 1

    gradients["W_y"] = dy @ combined.T
    gradients["b_y"] = dy

    dh = W_y.T @ dy

    dh_forward = dh[:hidden_size]
    dh_backward = dh[hidden_size:]

    # Backpropagate through forward network
    for t in reversed(range(length)):

        h = forward_states[t + 1]
        previous_h = forward_states[t]

        dtanh = dh_forward * (1 - h ** 2)

        x = np.array([[sequence[t, 0]]])

        gradients["W_xf"] += dtanh @ x.T
        gradients["W_hf"] += dtanh @ previous_h.T
        gradients["b_f"] += dtanh

        dh_forward = W_hf.T @ dtanh

    # Backpropagate through backward network
    for t in range(length):

        h = backward_states[t]
        next_h = backward_states[t + 1]

        dtanh = dh_backward * (1 - h ** 2)

        x = np.array([[sequence[t, 0]]])

        gradients["W_xb"] += dtanh @ x.T
        gradients["W_hb"] += dtanh @ next_h.T
        gradients["b_b"] += dtanh

        dh_backward = W_hb.T @ dtanh

    return gradients


# =====================================
# 7. Training
# =====================================

parameters = {
    "W_xf": W_xf,
    "W_hf": W_hf,
    "b_f": b_f,

    "W_xb": W_xb,
    "W_hb": W_hb,
    "b_b": b_b,

    "W_y": W_y,
    "b_y": b_y
}

loss_history = []

for epoch in range(epochs):

    total_loss = 0

    order = rng.permutation(len(X_train))

    for index in order:

        sequence = X_train[index]
        target = y_train[index]

        probabilities, cache = forward(sequence)

        loss = -np.log(
            probabilities[target, 0] + 1e-12
        )

        total_loss += loss

        gradients = backward(
            probabilities,
            target,
            cache
        )

        # Gradient clipping
        for gradient in gradients.values():

            np.clip(
                gradient,
                -5,
                5,
                out=gradient
            )

        # Update parameters
        for name in parameters:

            parameters[name] -= (
                learning_rate * gradients[name]
            )

    average_loss = total_loss / len(X_train)

    loss_history.append(average_loss)

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"| Loss: {average_loss:.4f}"
        )


# =====================================
# 8. Prediction
# =====================================

def predict(sequence):

    probabilities, _ = forward(sequence)

    predicted_class = int(np.argmax(probabilities))

    return predicted_class, probabilities.flatten()


# =====================================
# 9. Evaluation
# =====================================

predictions = []

for sequence in X_test:

    prediction, probabilities = predict(sequence)

    predictions.append(prediction)

predictions = np.array(predictions)

accuracy = np.mean(predictions == y_test)

print("\nTest accuracy:", round(accuracy * 100, 2), "%")


# =====================================
# 10. Example prediction
# =====================================

example = np.array([
    [0.8],
    [0.9],
    [0.7],
    [0.8],
    [0.9]
])

prediction, probabilities = predict(example)

print("\nExample sequence:", example.flatten())
print("Predicted class:", prediction)
print("Probabilities:", probabilities)


# =====================================
# 11. Save model and results
# =====================================

np.savez(
    OUTPUT_DIR / "birnn_model.npz",
    **parameters
)

np.savetxt(
    OUTPUT_DIR / "training_loss.csv",
    np.array(loss_history),
    delimiter=",",
    header="loss",
    comments=""
)

np.savetxt(
    OUTPUT_DIR / "test_predictions.csv",
    np.column_stack((y_test, predictions)),
    delimiter=",",
    header="actual,predicted",
    comments="",
    fmt="%d"
)

print("\nBiRNN model and results saved successfully.")