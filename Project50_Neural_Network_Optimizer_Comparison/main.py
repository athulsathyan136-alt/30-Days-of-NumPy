
import numpy as np
import os

# ==========================================
# PROJECT 50: NEURAL NETWORK OPTIMIZER COMPARISON
# ==========================================

# Reproducibility
np.random.seed(42)

# XOR dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


# ==========================================
# NEURAL NETWORK CONFIGURATION
# ==========================================

INPUT_SIZE = 2
HIDDEN_SIZE = 8
OUTPUT_SIZE = 1

EPOCHS = 10000

LEARNING_RATE = 0.1

MOMENTUM_BETA = 0.9

RMSPROP_BETA = 0.9
RMSPROP_EPSILON = 1e-8
RMSPROP_LEARNING_RATE = 0.01

ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8
ADAM_LEARNING_RATE = 0.01


# ==========================================
# INITIAL PARAMETERS
# ==========================================

W1 = np.random.randn(INPUT_SIZE, HIDDEN_SIZE) * 0.5
b1 = np.zeros((1, HIDDEN_SIZE))

W2 = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE) * 0.5
b2 = np.zeros((1, OUTPUT_SIZE))

initial_W1 = W1.copy()
initial_b1 = b1.copy()
initial_W2 = W2.copy()
initial_b2 = b2.copy()


# ==========================================
# ACTIVATION FUNCTION
# ==========================================

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


# ==========================================
# FORWARD PROPAGATION
# ==========================================

def forward_propagation(X):
    Z1 = np.dot(X, W1) + b1
    A1 = sigmoid(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    return A1, A2


# ==========================================
# LOSS FUNCTION
# ==========================================

def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-8

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

    return loss


# ==========================================
# BACKPROPAGATION
# ==========================================

def backward_propagation(X, y, A1, A2):

    m = X.shape[0]

    dZ2 = A2 - y
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dZ1 = np.dot(dZ2, W2.T) * A1 * (1 - A1)
    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    return dW1, db1, dW2, db2


# ==========================================
# SGD
# ==========================================

def update_parameters(dW1, db1, dW2, db2):

    global W1, b1, W2, b2

    W1 -= LEARNING_RATE * dW1
    b1 -= LEARNING_RATE * db1

    W2 -= LEARNING_RATE * dW2
    b2 -= LEARNING_RATE * db2


def train_sgd():

    global W1, b1, W2, b2

    W1 = initial_W1.copy()
    b1 = initial_b1.copy()
    W2 = initial_W2.copy()
    b2 = initial_b2.copy()

    loss_history = []

    for epoch in range(EPOCHS):

        A1, A2 = forward_propagation(X)

        loss = binary_cross_entropy(y, A2)
        loss_history.append(loss)

        gradients = backward_propagation(X, y, A1, A2)

        update_parameters(*gradients)

    predictions = (forward_propagation(X)[1] >= 0.5).astype(int)

    return loss_history, predictions, loss_history[-1]


# ==========================================
# MOMENTUM
# ==========================================

def initialize_momentum():

    return {
        "vW1": np.zeros_like(W1),
        "vb1": np.zeros_like(b1),
        "vW2": np.zeros_like(W2),
        "vb2": np.zeros_like(b2)
    }


def update_parameters_momentum(
    dW1, db1, dW2, db2, velocity
):

    global W1, b1, W2, b2

    velocity["vW1"] = (
        MOMENTUM_BETA * velocity["vW1"]
        + (1 - MOMENTUM_BETA) * dW1
    )

    velocity["vb1"] = (
        MOMENTUM_BETA * velocity["vb1"]
        + (1 - MOMENTUM_BETA) * db1
    )

    velocity["vW2"] = (
        MOMENTUM_BETA * velocity["vW2"]
        + (1 - MOMENTUM_BETA) * dW2
    )

    velocity["vb2"] = (
        MOMENTUM_BETA * velocity["vb2"]
        + (1 - MOMENTUM_BETA) * db2
    )

    W1 -= LEARNING_RATE * velocity["vW1"]
    b1 -= LEARNING_RATE * velocity["vb1"]

    W2 -= LEARNING_RATE * velocity["vW2"]
    b2 -= LEARNING_RATE * velocity["vb2"]


def train_momentum():

    global W1, b1, W2, b2

    W1 = initial_W1.copy()
    b1 = initial_b1.copy()
    W2 = initial_W2.copy()
    b2 = initial_b2.copy()

    velocity = initialize_momentum()
    loss_history = []

    for epoch in range(EPOCHS):

        A1, A2 = forward_propagation(X)

        loss = binary_cross_entropy(y, A2)
        loss_history.append(loss)

        gradients = backward_propagation(X, y, A1, A2)

        update_parameters_momentum(
            *gradients,
            velocity
        )

    predictions = (forward_propagation(X)[1] >= 0.5).astype(int)

    return loss_history, predictions, loss_history[-1]


# ==========================================
# RMSPROP
# ==========================================

def initialize_rmsprop():

    return {
        "sW1": np.zeros_like(W1),
        "sb1": np.zeros_like(b1),
        "sW2": np.zeros_like(W2),
        "sb2": np.zeros_like(b2)
    }


def update_parameters_rmsprop(
    dW1, db1, dW2, db2, cache
):

    global W1, b1, W2, b2

    cache["sW1"] = (
        RMSPROP_BETA * cache["sW1"]
        + (1 - RMSPROP_BETA) * dW1**2
    )

    cache["sb1"] = (
        RMSPROP_BETA * cache["sb1"]
        + (1 - RMSPROP_BETA) * db1**2
    )

    cache["sW2"] = (
        RMSPROP_BETA * cache["sW2"]
        + (1 - RMSPROP_BETA) * dW2**2
    )

    cache["sb2"] = (
        RMSPROP_BETA * cache["sb2"]
        + (1 - RMSPROP_BETA) * db2**2
    )

    W1 -= RMSPROP_LEARNING_RATE * dW1 / (
        np.sqrt(cache["sW1"]) + RMSPROP_EPSILON
    )

    b1 -= RMSPROP_LEARNING_RATE * db1 / (
        np.sqrt(cache["sb1"]) + RMSPROP_EPSILON
    )

    W2 -= RMSPROP_LEARNING_RATE * dW2 / (
        np.sqrt(cache["sW2"]) + RMSPROP_EPSILON
    )

    b2 -= RMSPROP_LEARNING_RATE * db2 / (
        np.sqrt(cache["sb2"]) + RMSPROP_EPSILON
    )


def train_rmsprop():

    global W1, b1, W2, b2

    W1 = initial_W1.copy()
    b1 = initial_b1.copy()
    W2 = initial_W2.copy()
    b2 = initial_b2.copy()

    cache = initialize_rmsprop()
    loss_history = []

    for epoch in range(EPOCHS):

        A1, A2 = forward_propagation(X)

        loss = binary_cross_entropy(y, A2)
        loss_history.append(loss)

        gradients = backward_propagation(X, y, A1, A2)

        update_parameters_rmsprop(
            *gradients,
            cache
        )

    predictions = (forward_propagation(X)[1] >= 0.5).astype(int)

    return loss_history, predictions, loss_history[-1]


# ==========================================
# ADAM
# ==========================================

def initialize_adam():

    return {
        "mW1": np.zeros_like(W1),
        "mb1": np.zeros_like(b1),
        "mW2": np.zeros_like(W2),
        "mb2": np.zeros_like(b2),

        "vW1": np.zeros_like(W1),
        "vb1": np.zeros_like(b1),
        "vW2": np.zeros_like(W2),
        "vb2": np.zeros_like(b2)
    }


def update_parameters_adam(
    dW1, db1, dW2, db2, state, t
):

    global W1, b1, W2, b2

    gradients = {
        "W1": dW1,
        "b1": db1,
        "W2": dW2,
        "b2": db2
    }

    for name, grad in gradients.items():

        m_name = "m" + name
        v_name = "v" + name

        state[m_name] = (
            ADAM_BETA1 * state[m_name]
            + (1 - ADAM_BETA1) * grad
        )

        state[v_name] = (
            ADAM_BETA2 * state[v_name]
            + (1 - ADAM_BETA2) * grad**2
        )

        m_corrected = (
            state[m_name] / (1 - ADAM_BETA1**t)
        )

        v_corrected = (
            state[v_name] / (1 - ADAM_BETA2**t)
        )

        update = (
            ADAM_LEARNING_RATE * m_corrected
            / (np.sqrt(v_corrected) + ADAM_EPSILON)
        )

        if name == "W1":
            W1 -= update
        elif name == "b1":
            b1 -= update
        elif name == "W2":
            W2 -= update
        elif name == "b2":
            b2 -= update


def train_adam():

    global W1, b1, W2, b2

    W1 = initial_W1.copy()
    b1 = initial_b1.copy()
    W2 = initial_W2.copy()
    b2 = initial_b2.copy()

    state = initialize_adam()
    loss_history = []

    for epoch in range(EPOCHS):

        A1, A2 = forward_propagation(X)

        loss = binary_cross_entropy(y, A2)
        loss_history.append(loss)

        gradients = backward_propagation(X, y, A1, A2)

        update_parameters_adam(
            *gradients,
            state,
            epoch + 1
        )

    predictions = (forward_propagation(X)[1] >= 0.5).astype(int)

    return loss_history, predictions, loss_history[-1]


# ==========================================
# SAVE RESULTS
# ==========================================

def save_optimizer_results(
    sgd_history,
    momentum_history,
    rmsprop_history,
    adam_history
):

    os.makedirs("outputs", exist_ok=True)

    np.savez(
        "outputs/optimizer_results.npz",
        sgd_loss=np.array(sgd_history),
        momentum_loss=np.array(momentum_history),
        rmsprop_loss=np.array(rmsprop_history),
        adam_loss=np.array(adam_history)
    )

    print("\nOptimizer results saved successfully!")
    print("File: outputs/optimizer_results.npz")


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("\n========== SGD TRAINING ==========")

    sgd_history, sgd_predictions, sgd_loss = train_sgd()

    print("SGD Predictions:")
    print(sgd_predictions)
    print("SGD Accuracy:", np.mean(sgd_predictions == y) * 100, "%")
    print("SGD Final Loss:", sgd_loss)


    print("\n========== MOMENTUM TRAINING ==========")

    momentum_history, momentum_predictions, momentum_loss = train_momentum()

    print("Momentum Predictions:")
    print(momentum_predictions)
    print("Momentum Accuracy:", np.mean(momentum_predictions == y) * 100, "%")
    print("Momentum Final Loss:", momentum_loss)


    print("\n========== RMSPROP TRAINING ==========")

    rmsprop_history, rmsprop_predictions, rmsprop_loss = train_rmsprop()

    print("RMSProp Predictions:")
    print(rmsprop_predictions)
    print("RMSProp Accuracy:", np.mean(rmsprop_predictions == y) * 100, "%")
    print("RMSProp Final Loss:", rmsprop_loss)


    print("\n========== ADAM TRAINING ==========")

    adam_history, adam_predictions, adam_loss = train_adam()

    print("Adam Predictions:")
    print(adam_predictions)
    print("Adam Accuracy:", np.mean(adam_predictions == y) * 100, "%")
    print("Adam Final Loss:", adam_loss)


    print("\n========== OPTIMIZER COMPARISON ==========")

    print(f"{'Optimizer':<15} {'Accuracy':<15} {'Final Loss':<15}")

    print(f"{'SGD':<15} {np.mean(sgd_predictions == y) * 100:<15.2f} {sgd_loss:<15.10f}")
    print(f"{'Momentum':<15} {np.mean(momentum_predictions == y) * 100:<15.2f} {momentum_loss:<15.10f}")
    print(f"{'RMSProp':<15} {np.mean(rmsprop_predictions == y) * 100:<15.2f} {rmsprop_loss:<15.10f}")
    print(f"{'Adam':<15} {np.mean(adam_predictions == y) * 100:<15.2f} {adam_loss:<15.10f}")


    save_optimizer_results(
        sgd_history,
        momentum_history,
        rmsprop_history,
        adam_history
    )
