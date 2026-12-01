
import numpy as np
import csv
import os
import copy

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
CONTEXT_LENGTH = 12
EMBEDDING_SIZE = 16
HIDDEN_SIZE = 64

BATCH_SIZE = 32
EPOCHS = 80

LEARNING_RATE = 0.003
MIN_LEARNING_RATE = 0.0003
DROPOUT_RATE = 0.20

PATIENCE = 8
MIN_DELTA = 0.0001

rng = np.random.default_rng(SEED)

DATA_PATH = "data/data.txt"
MODEL_PATH = "models/best_model.npz"
HISTORY_PATH = "outputs/training_history.csv"
GENERATED_PATH = "outputs/generated_text.txt"


# ==========================================
# 2. LOAD DATA
# ==========================================

with open(DATA_PATH, "r", encoding="utf-8") as file:
    text = file.read()

if len(text) <= CONTEXT_LENGTH * 2:
    raise ValueError("Dataset is too small.")

# Build character vocabulary.
characters = sorted(set(text))

char_to_id = {
    char: index
    for index, char in enumerate(characters)
}

id_to_char = {
    index: char
    for char, index in char_to_id.items()
}

VOCAB_SIZE = len(characters)

encoded = np.array(
    [char_to_id[char] for char in text],
    dtype=np.int64
)

print("Total characters:", len(text))
print("Vocabulary size:", VOCAB_SIZE)


# ==========================================
# 3. CHRONOLOGICAL TRAIN / VALIDATION SPLIT
# ==========================================

split_index = int(len(encoded) * 0.80)

train_data = encoded[:split_index]
val_data = encoded[split_index:]

def create_windows(data):
    inputs = []
    targets = []

    for i in range(len(data) - CONTEXT_LENGTH):
        inputs.append(data[i:i + CONTEXT_LENGTH])
        targets.append(data[i + CONTEXT_LENGTH])

    return (
        np.array(inputs, dtype=np.int64),
        np.array(targets, dtype=np.int64)
    )

X_train, y_train = create_windows(train_data)
X_val, y_val = create_windows(val_data)

if len(X_train) == 0 or len(X_val) == 0:
    raise ValueError("Not enough data for training and validation.")

print("Training examples:", len(X_train))
print("Validation examples:", len(X_val))


# ==========================================
# 4. INITIALIZE MODEL PARAMETERS
# ==========================================

def initialize_parameters():

    params = {}

    params["E"] = (
        rng.normal(0, 0.1, (VOCAB_SIZE, EMBEDDING_SIZE))
    )

    params["P"] = (
        rng.normal(0, 0.1, (CONTEXT_LENGTH, EMBEDDING_SIZE))
    )

    input_size = CONTEXT_LENGTH * EMBEDDING_SIZE

    params["W1"] = (
        rng.normal(
            0,
            np.sqrt(2 / input_size),
            (input_size, HIDDEN_SIZE)
        )
    )

    params["b1"] = np.zeros(HIDDEN_SIZE)

    params["W2"] = (
        rng.normal(
            0,
            np.sqrt(1 / HIDDEN_SIZE),
            (HIDDEN_SIZE, VOCAB_SIZE)
        )
    )

    params["b2"] = np.zeros(VOCAB_SIZE)

    return params


params = initialize_parameters()


# ==========================================
# 5. SOFTMAX AND CROSS-ENTROPY
# ==========================================

def softmax(logits):

    shifted = logits - np.max(
        logits,
        axis=1,
        keepdims=True
    )

    exp_values = np.exp(shifted)

    return exp_values / np.sum(
        exp_values,
        axis=1,
        keepdims=True
    )


def calculate_loss(probabilities, targets):

    correct_probabilities = probabilities[
        np.arange(len(targets)),
        targets
    ]

    return -np.mean(
        np.log(correct_probabilities + 1e-12)
    )


# ==========================================
# 6. FORWARD PROPAGATION
# ==========================================

def forward(x, parameters, training=False):

    # Character embeddings
    embeddings = parameters["E"][x]

    # Add positional embeddings
    embeddings = embeddings + parameters["P"]

    # Flatten context
    flat = embeddings.reshape(len(x), -1)

    # Hidden layer
    z1 = flat @ parameters["W1"] + parameters["b1"]

    hidden = np.tanh(z1)

    # Dropout
    if training:
        dropout_mask = (
            rng.random(hidden.shape) >= DROPOUT_RATE
        ) / (1 - DROPOUT_RATE)
    else:
        dropout_mask = np.ones_like(hidden)

    hidden_after_dropout = hidden * dropout_mask

    # Output layer
    logits = (
        hidden_after_dropout @ parameters["W2"]
        + parameters["b2"]
    )

    probabilities = softmax(logits)

    cache = {
        "x": x,
        "flat": flat,
        "hidden": hidden,
        "dropout_mask": dropout_mask,
        "hidden_after_dropout": hidden_after_dropout,
        "probabilities": probabilities
    }

    return probabilities, cache


# ==========================================
# 7. BACKPROPAGATION
# ==========================================

def backward(targets, parameters, cache):

    x = cache["x"]
    flat = cache["flat"]
    hidden = cache["hidden"]

    dropout_mask = cache["dropout_mask"]
    hidden_after_dropout = cache["hidden_after_dropout"]

    probabilities = cache["probabilities"]

    batch_size = len(targets)

    grads = {}

    # Output layer gradient
    dlogits = probabilities.copy()

    dlogits[np.arange(batch_size), targets] -= 1
    dlogits /= batch_size

    grads["W2"] = (
        hidden_after_dropout.T @ dlogits
    )

    grads["b2"] = np.sum(dlogits, axis=0)

    # Backpropagate through output layer
    dhidden_dropout = dlogits @ parameters["W2"].T

    # Backpropagate through dropout
    dhidden = dhidden_dropout * dropout_mask

    # Backpropagate through tanh
    dz1 = dhidden * (1 - hidden ** 2)

    grads["W1"] = flat.T @ dz1
    grads["b1"] = np.sum(dz1, axis=0)

    # Backpropagate to embeddings
    dflat = dz1 @ parameters["W1"].T

    dembeddings = dflat.reshape(
        batch_size,
        CONTEXT_LENGTH,
        EMBEDDING_SIZE
    )

    grads["E"] = np.zeros_like(parameters["E"])
    grads["P"] = np.zeros_like(parameters["P"])

    # Accumulate gradients for repeated characters
    np.add.at(
        grads["E"],
        x.reshape(-1),
        dembeddings.reshape(-1, EMBEDDING_SIZE)
    )

    grads["P"] = np.sum(dembeddings, axis=0)

    return grads


# ==========================================
# 8. ADAM OPTIMIZER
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

    def update(self, parameters, gradients, learning_rate):

        self.step += 1

        for key in parameters:

            self.m[key] = (
                self.beta1 * self.m[key]
                + (1 - self.beta1) * gradients[key]
            )

            self.v[key] = (
                self.beta2 * self.v[key]
                + (1 - self.beta2) * gradients[key] ** 2
            )

            m_corrected = (
                self.m[key] / (1 - self.beta1 ** self.step)
            )

            v_corrected = (
                self.v[key] / (1 - self.beta2 ** self.step)
            )

            parameters[key] -= (
                learning_rate
                * m_corrected
                / (np.sqrt(v_corrected) + self.epsilon)
            )


optimizer = Adam(params)


# ==========================================
# 9. LEARNING-RATE SCHEDULER
# ==========================================

def get_learning_rate(step, total_steps):

    warmup_steps = max(1, int(total_steps * 0.05))

    if step < warmup_steps:

        return LEARNING_RATE * (
            (step + 1) / warmup_steps
        )

    progress = (
        (step - warmup_steps)
        / max(1, total_steps - warmup_steps)
    )

    progress = min(progress, 1.0)

    cosine_value = 0.5 * (
        1 + np.cos(np.pi * progress)
    )

    return (
        MIN_LEARNING_RATE
        + (LEARNING_RATE - MIN_LEARNING_RATE)
        * cosine_value
    )


# ==========================================
# 10. EVALUATION
# ==========================================

def evaluate(X, y, parameters):

    total_loss = 0
    total_examples = 0

    for start in range(0, len(X), BATCH_SIZE):

        end = start + BATCH_SIZE

        batch_x = X[start:end]
        batch_y = y[start:end]

        probabilities, _ = forward(
            batch_x,
            parameters,
            training=False
        )

        batch_loss = calculate_loss(
            probabilities,
            batch_y
        )

        total_loss += batch_loss * len(batch_y)
        total_examples += len(batch_y)

    return total_loss / total_examples


# ==========================================
# 11. TRAINING LOOP
# ==========================================

total_steps = (
    EPOCHS * int(np.ceil(len(X_train) / BATCH_SIZE))
)

global_step = 0

best_val_loss = float("inf")
best_parameters = None
patience_counter = 0

history = []

for epoch in range(EPOCHS):

    indices = rng.permutation(len(X_train))

    for start in range(0, len(indices), BATCH_SIZE):

        batch_indices = indices[start:start + BATCH_SIZE]

        batch_x = X_train[batch_indices]
        batch_y = y_train[batch_indices]

        probabilities, cache = forward(
            batch_x,
            params,
            training=True
        )

        gradients = backward(
            batch_y,
            params,
            cache
        )

        # Gradient clipping
        total_norm = np.sqrt(
            sum(
                np.sum(gradient ** 2)
                for gradient in gradients.values()
            )
        )

        if total_norm > 1.0:

            scale = 1.0 / total_norm

            for key in gradients:
                gradients[key] *= scale

        learning_rate = get_learning_rate(
            global_step,
            total_steps
        )

        optimizer.update(
            params,
            gradients,
            learning_rate
        )

        global_step += 1

    # Evaluate without dropout
    train_loss = evaluate(
        X_train,
        y_train,
        params
    )

    val_loss = evaluate(
        X_val,
        y_val,
        params
    )

    train_perplexity = np.exp(
        min(train_loss, 20)
    )

    val_perplexity = np.exp(
        min(val_loss, 20)
    )

    history.append([
        epoch + 1,
        train_loss,
        val_loss,
        train_perplexity,
        val_perplexity,
        learning_rate
    ])

    print(
        f"Epoch {epoch + 1:03d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Perplexity: {val_perplexity:.2f} | "
        f"LR: {learning_rate:.6f}"
    )

    # Early stopping and best checkpoint
    if val_loss < best_val_loss - MIN_DELTA:

        best_val_loss = val_loss

        best_parameters = {
            key: value.copy()
            for key, value in params.items()
        }

        patience_counter = 0

        np.savez(
            MODEL_PATH,
            **best_parameters
        )

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("Early stopping triggered.")
        break


# ==========================================
# 12. RESTORE BEST MODEL
# ==========================================

if best_parameters is None:
    raise RuntimeError("No model checkpoint was saved.")

params = best_parameters

print("\nBest validation loss:", best_val_loss)


# ==========================================
# 13. SAVE TRAINING HISTORY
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
        "train_loss",
        "validation_loss",
        "train_perplexity",
        "validation_perplexity",
        "learning_rate"
    ])

    writer.writerows(history)


# ==========================================
# 14. TEXT GENERATION
# ==========================================

def generate_text(prompt, length=300):

    if len(prompt) < CONTEXT_LENGTH:
        raise ValueError(
            f"Prompt must contain at least {CONTEXT_LENGTH} characters."
        )

    if any(char not in char_to_id for char in prompt):
        raise ValueError("Prompt contains an unknown character.")

    generated = list(prompt)

    for _ in range(length):

        context = generated[-CONTEXT_LENGTH:]

        x = np.array(
            [[char_to_id[char] for char in context]],
            dtype=np.int64
        )

        probabilities, _ = forward(
            x,
            params,
            training=False
        )

        next_id = rng.choice(
            VOCAB_SIZE,
            p=probabilities[0]
        )

        generated.append(id_to_char[next_id])

    return "".join(generated)


prompt = train_text[-CONTEXT_LENGTH:]

generated_text = generate_text(
    prompt,
    length=300
)

with open(
    GENERATED_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write(generated_text)


# ==========================================
# 15. FINAL RESULTS
# ==========================================

print("\nPROJECT COMPLETED")

print("Best model:", MODEL_PATH)
print("Training history:", HISTORY_PATH)
print("Generated text:", GENERATED_PATH)

print("\nGenerated output:\n")
print(generated_text)
