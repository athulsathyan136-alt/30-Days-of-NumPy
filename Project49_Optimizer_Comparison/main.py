
import numpy as np

# ==================================
# DATASET
# ==================================

X = np.arange(1, 11, dtype=float)
y = 3 * X

print("Training Inputs:", X)
print("Actual Outputs:", y)


# ==================================
# INITIAL LOSS AND GRADIENT
# ==================================

w = 0.0

predictions = w * X
loss = np.mean((y - predictions) ** 2)
gradient = 2 * np.mean((predictions - y) * X)

print("\n--- Initial Model ---")
print("Initial Weight:", w)
print("Initial Predictions:", predictions)
print("Initial Loss:", loss)
print("Initial Gradient:", gradient)


# ==================================
# 1. SGD OPTIMIZER
# ==================================

w = 0.0
learning_rate = 0.001
epochs = 100

print("\n--- SGD Training ---")

for epoch in range(epochs):

    predictions = w * X
    gradient = 2 * np.mean((predictions - y) * X)

    w = w - learning_rate * gradient

    if (epoch + 1) % 10 == 0:
        loss = np.mean((y - w * X) ** 2)
        print(f"Epoch {epoch + 1}, Loss: {loss:.4f}, Weight: {w:.4f}")

sgd_final_weight = w
print("\nFinal SGD Weight:", sgd_final_weight)


# ==================================
# 2. MOMENTUM OPTIMIZER
# ==================================

w = 0.0
velocity = 0.0

momentum = 0.9
momentum_epochs = 100

print("\n--- Momentum Training ---")

for epoch in range(momentum_epochs):

    predictions = w * X
    gradient = 2 * np.mean((predictions - y) * X)

    velocity = momentum * velocity + gradient
    w = w - learning_rate * velocity

    if (epoch + 1) % 10 == 0:
        loss = np.mean((y - w * X) ** 2)
        print(f"Epoch {epoch + 1}, Loss: {loss:.4f}, Weight: {w:.4f}")

momentum_final_weight = w
print("\nFinal Momentum Weight:", momentum_final_weight)


# ==================================
# 3. RMSPROP OPTIMIZER
# ==================================

w = 0.0
squared_gradient = 0.0

rmsprop_learning_rate = 0.05
beta = 0.9
epsilon = 1e-8
rmsprop_epochs = 100

print("\n--- RMSProp Training ---")

for epoch in range(rmsprop_epochs):

    predictions = w * X
    gradient = 2 * np.mean((predictions - y) * X)

    squared_gradient = (
        beta * squared_gradient
        + (1 - beta) * gradient ** 2
    )

    w = w - (
        rmsprop_learning_rate * gradient
        / (np.sqrt(squared_gradient) + epsilon)
    )

    if (epoch + 1) % 10 == 0:
        loss = np.mean((y - w * X) ** 2)
        print(f"Epoch {epoch + 1}, Loss: {loss:.4f}, Weight: {w:.4f}")

rmsprop_final_weight = w
print("\nFinal RMSProp Weight:", rmsprop_final_weight)


# ==================================
# 4. ADAM OPTIMIZER
# ==================================

w = 0.0

m = 0.0
v = 0.0

adam_learning_rate = 0.05
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8

adam_epochs = 100

print("\n--- Adam Training ---")

for epoch in range(adam_epochs):

    predictions = w * X
    gradient = 2 * np.mean((predictions - y) * X)

    # First moment estimate
    m = beta1 * m + (1 - beta1) * gradient

    # Second moment estimate
    v = beta2 * v + (1 - beta2) * gradient ** 2

    # Bias correction
    t = epoch + 1

    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)

    # Update weight
    w = w - (
        adam_learning_rate * m_hat
        / (np.sqrt(v_hat) + epsilon)
    )

    if (epoch + 1) % 10 == 0:
        loss = np.mean((y - w * X) ** 2)
        print(f"Epoch {epoch + 1}, Loss: {loss:.4f}, Weight: {w:.4f}")

adam_final_weight = w
print("\nFinal Adam Weight:", adam_final_weight)


# ==================================
# 5. FINAL OPTIMIZER COMPARISON
# ==================================

print("\n=================================")
print("FINAL OPTIMIZER COMPARISON")
print("=================================")

print(f"{'Optimizer':<15} {'Final Weight':<15} {'Error':<15}")
print("-" * 45)

results = {
    "SGD": sgd_final_weight,
    "Momentum": momentum_final_weight,
    "RMSProp": rmsprop_final_weight,
    "Adam": adam_final_weight
}

for optimizer, final_weight in results.items():

    error = abs(3.0 - final_weight)

    print(
        f"{optimizer:<15} "
        f"{final_weight:<15.6f} "
        f"{error:<15.6f}"
    )

print("-" * 45)
print("Expected Weight: 3.000000")
