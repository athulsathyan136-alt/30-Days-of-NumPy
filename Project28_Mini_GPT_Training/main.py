
import numpy as np
import csv
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

rng = np.random.default_rng(42)

CONTEXT_LENGTH = 16
D_MODEL = 32
D_FF = 64

EPOCHS = 100
LEARNING_RATE = 0.003

BETA1 = 0.9
BETA2 = 0.999
EPSILON = 1e-8

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD AND TOKENIZE DATA
# ==========================================

text = Path("data.txt").read_text(
    encoding="utf-8"
)

if len(text) <= CONTEXT_LENGTH:
    raise ValueError(
        "data.txt must contain more than 16 characters."
    )

vocabulary = sorted(set(text))

token_to_id = {
    character: index
    for index, character in enumerate(vocabulary)
}

id_to_token = {
    index: character
    for character, index in token_to_id.items()
}

VOCAB_SIZE = len(vocabulary)

data = np.array([
    token_to_id[character]
    for character in text
])

print("Vocabulary size:", VOCAB_SIZE)
print("Characters:", vocabulary)


# ==========================================
# 3. INITIALIZE PARAMETERS
# ==========================================

def random_matrix(rows, columns):
    return rng.normal(
        0,
        1 / np.sqrt(columns),
        size=(rows, columns)
    )


def initialize_parameters():

    return {
        # Embeddings
        "embedding": random_matrix(
            VOCAB_SIZE, D_MODEL
        ),

        "position": random_matrix(
            CONTEXT_LENGTH, D_MODEL
        ),

        # Self-attention
        "Wq": random_matrix(D_MODEL, D_MODEL),
        "Wk": random_matrix(D_MODEL, D_MODEL),
        "Wv": random_matrix(D_MODEL, D_MODEL),
        "Wo": random_matrix(D_MODEL, D_MODEL),

        # First layer normalization
        "gamma1": np.ones(D_MODEL),
        "beta1": np.zeros(D_MODEL),

        # Feed-forward network
        "W1": random_matrix(D_MODEL, D_FF),
        "b1": np.zeros(D_FF),

        "W2": random_matrix(D_FF, D_MODEL),
        "b2": np.zeros(D_MODEL),

        # Second layer normalization
        "gamma2": np.ones(D_MODEL),
        "beta2": np.zeros(D_MODEL),

        # Output projection
        "Wout": random_matrix(D_MODEL, VOCAB_SIZE),
        "bout": np.zeros(VOCAB_SIZE)
    }


parameters = initialize_parameters()


# ==========================================
# 4. SOFTMAX
# ==========================================

def softmax(values, axis=-1):

    shifted = values - np.max(
        values,
        axis=axis,
        keepdims=True
    )

    exp_values = np.exp(shifted)

    return exp_values / np.sum(
        exp_values,
        axis=axis,
        keepdims=True
    )


# ==========================================
# 5. LAYER NORMALIZATION
# ==========================================

def layer_norm(x, gamma, beta):

    mean = np.mean(
        x,
        axis=1,
        keepdims=True
    )

    variance = np.var(
        x,
        axis=1,
        keepdims=True
    )

    inverse_std = 1.0 / np.sqrt(
        variance + 1e-5
    )

    normalized = (
        (x - mean) * inverse_std
    )

    output = gamma * normalized + beta

    cache = (
        normalized,
        inverse_std,
        gamma
    )

    return output, cache


def layer_norm_backward(gradient, cache):

    normalized, inverse_std, gamma = cache

    feature_count = gradient.shape[1]

    gamma_gradient = np.sum(
        gradient * normalized,
        axis=0
    )

    beta_gradient = np.sum(
        gradient,
        axis=0
    )

    normalized_gradient = gradient * gamma

    input_gradient = (
        inverse_std / feature_count
    ) * (
        feature_count * normalized_gradient
        - np.sum(
            normalized_gradient,
            axis=1,
            keepdims=True
        )
        - normalized * np.sum(
            normalized_gradient * normalized,
            axis=1,
            keepdims=True
        )
    )

    return (
        input_gradient,
        gamma_gradient,
        beta_gradient
    )


# ==========================================
# 6. TRANSFORMER FORWARD PASS
# ==========================================

def forward(input_ids, params):

    sequence_length = len(input_ids)

    # Token and positional embeddings
    x = (
        params["embedding"][input_ids]
        + params["position"][:sequence_length]
    )

    # First normalization
    normalized1, norm1_cache = layer_norm(
        x,
        params["gamma1"],
        params["beta1"]
    )

    # Query, Key and Value
    q = normalized1 @ params["Wq"]
    k = normalized1 @ params["Wk"]
    v = normalized1 @ params["Wv"]

    # Scaled dot-product attention
    scores = (
        q @ k.T
    ) / np.sqrt(D_MODEL)

    # Causal mask: block future positions
    mask = np.triu(
        np.ones(
            (sequence_length, sequence_length),
            dtype=bool
        ),
        k=1
    )

    scores = np.where(
        mask,
        -1e9,
        scores
    )

    attention_weights = softmax(
        scores,
        axis=1
    )

    context = attention_weights @ v

    attention_output = (
        context @ params["Wo"]
    )

    # First residual connection
    x2 = x + attention_output

    # Second normalization
    normalized2, norm2_cache = layer_norm(
        x2,
        params["gamma2"],
        params["beta2"]
    )

    # Feed-forward network
    ff_pre = (
        normalized2 @ params["W1"]
        + params["b1"]
    )

    ff_relu = np.maximum(
        0,
        ff_pre
    )

    ff_output = (
        ff_relu @ params["W2"]
        + params["b2"]
    )

    # Second residual connection
    hidden = x2 + ff_output

    # Output vocabulary probabilities
    logits = (
        hidden @ params["Wout"]
        + params["bout"]
    )

    probabilities = softmax(
        logits,
        axis=1
    )

    cache = {
        "input_ids": input_ids,
        "x": x,
        "normalized1": normalized1,
        "norm1_cache": norm1_cache,
        "q": q,
        "k": k,
        "v": v,
        "attention_weights": attention_weights,
        "context": context,
        "x2": x2,
        "normalized2": normalized2,
        "norm2_cache": norm2_cache,
        "ff_pre": ff_pre,
        "ff_relu": ff_relu,
        "hidden": hidden,
        "probabilities": probabilities
    }

    return probabilities, cache


# ==========================================
# 7. CROSS-ENTROPY LOSS
# ==========================================

def calculate_loss(probabilities, targets):

    selected = probabilities[
        np.arange(len(targets)),
        targets
    ]

    return -np.mean(
        np.log(selected + 1e-12)
    )


# ==========================================
# 8. TRANSFORMER BACKPROPAGATION
# ==========================================

def backward(targets, cache, params):

    input_ids = cache["input_ids"]
    probabilities = cache["probabilities"]

    normalized1 = cache["normalized1"]
    normalized2 = cache["normalized2"]

    q = cache["q"]
    k = cache["k"]
    v = cache["v"]

    attention_weights = cache["attention_weights"]
    context = cache["context"]

    ff_relu = cache["ff_relu"]
    ff_pre = cache["ff_pre"]

    hidden = cache["hidden"]

    sequence_length = len(targets)

    gradients = {
        key: np.zeros_like(value)
        for key, value in params.items()
    }

    # --------------------------------------
    # Output layer
    # --------------------------------------

    dlogits = probabilities.copy()

    dlogits[
        np.arange(sequence_length),
        targets
    ] -= 1.0

    dlogits /= sequence_length

    gradients["Wout"] = (
        hidden.T @ dlogits
    )

    gradients["bout"] = np.sum(
        dlogits,
        axis=0
    )

    dhidden = (
        dlogits @ params["Wout"].T
    )

    # --------------------------------------
    # Feed-forward network
    # --------------------------------------

    gradients["W2"] = (
        ff_relu.T @ dhidden
    )

    gradients["b2"] = np.sum(
        dhidden,
        axis=0
    )

    drelu = (
        dhidden @ params["W2"].T
    )

    dpre = drelu * (ff_pre > 0)

    gradients["W1"] = (
        normalized2.T @ dpre
    )

    gradients["b1"] = np.sum(
        dpre,
        axis=0
    )

    dnormalized2 = (
        dpre @ params["W1"].T
    )

    (
        dnorm_input2,
        gradients["gamma2"],
        gradients["beta2"]
    ) = layer_norm_backward(
        dnormalized2,
        cache["norm2_cache"]
    )

    # Residual connection
    dx2 = dhidden + dnorm_input2

    # --------------------------------------
    # Attention output projection
    # --------------------------------------

    gradients["Wo"] = (
        context.T @ dx2
    )

    dcontext = (
        dx2 @ params["Wo"].T
    )

    # --------------------------------------
    # Attention weights and values
    # --------------------------------------

    dweights = (
        dcontext @ v.T
    )

    dv = (
        attention_weights.T @ dcontext
    )

    # Softmax backward
    dscores = attention_weights * (
        dweights
        - np.sum(
            dweights * attention_weights,
            axis=1,
            keepdims=True
        )
    )

    dq = (
        dscores @ k
    ) / np.sqrt(D_MODEL)

    dk = (
        dscores.T @ q
    ) / np.sqrt(D_MODEL)

    # --------------------------------------
    # Query, Key and Value projections
    # --------------------------------------

    gradients["Wq"] = (
        normalized1.T @ dq
    )

    gradients["Wk"] = (
        normalized1.T @ dk
    )

    gradients["Wv"] = (
        normalized1.T @ dv
    )

    dnormalized1 = (
        dq @ params["Wq"].T
        + dk @ params["Wk"].T
        + dv @ params["Wv"].T
    )

    (
        dnorm_input1,
        gradients["gamma1"],
        gradients["beta1"]
    ) = layer_norm_backward(
        dnormalized1,
        cache["norm1_cache"]
    )

    # First residual connection
    dx = dx2 + dnorm_input1

    # --------------------------------------
    # Embedding gradients
    # --------------------------------------

    np.add.at(
        gradients["embedding"],
        input_ids,
        dx
    )

    gradients["position"][:sequence_length] += dx

    return gradients


# ==========================================
# 9. ADAM OPTIMIZER
# ==========================================

adam_m = {
    key: np.zeros_like(value)
    for key, value in parameters.items()
}

adam_v = {
    key: np.zeros_like(value)
    for key, value in parameters.items()
}

adam_step = 0


def adam_update(params, gradients):

    global adam_step

    adam_step += 1

    # Global gradient clipping
    total_norm = np.sqrt(
        sum(
            np.sum(gradient ** 2)
            for gradient in gradients.values()
        )
    )

    clip_limit = 1.0

    if total_norm > clip_limit:

        factor = clip_limit / (
            total_norm + 1e-12
        )

        for key in gradients:
            gradients[key] *= factor

    for key in params:

        adam_m[key] = (
            BETA1 * adam_m[key]
            + (1 - BETA1) * gradients[key]
        )

        adam_v[key] = (
            BETA2 * adam_v[key]
            + (1 - BETA2) * gradients[key] ** 2
        )

        corrected_m = (
            adam_m[key]
            / (1 - BETA1 ** adam_step)
        )

        corrected_v = (
            adam_v[key]
            / (1 - BETA2 ** adam_step)
        )

        params[key] -= (
            LEARNING_RATE
            * corrected_m
            / (np.sqrt(corrected_v) + EPSILON)
        )


# ==========================================
# 10. CREATE TRAINING WINDOWS
# ==========================================

windows = list(
    range(
        len(data) - CONTEXT_LENGTH
    )
)

print("Training windows:", len(windows))


# ==========================================
# 11. TRAINING LOOP
# ==========================================

training_history = []

print("\nStarting Mini GPT training...")

for epoch in range(EPOCHS):

    shuffled_windows = rng.permutation(
        windows
    )

    epoch_loss = 0.0

    for start in shuffled_windows:

        input_ids = data[
            start:start + CONTEXT_LENGTH
        ]

        targets = data[
            start + 1:start + CONTEXT_LENGTH + 1
        ]

        probabilities, cache = forward(
            input_ids,
            parameters
        )

        loss = calculate_loss(
            probabilities,
            targets
        )

        gradients = backward(
            targets,
            cache,
            parameters
        )

        adam_update(
            parameters,
            gradients
        )

        epoch_loss += loss

    average_loss = (
        epoch_loss / len(windows)
    )

    training_history.append(
        average_loss
    )

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f}"
        )


# ==========================================
# 12. GENERATE TEXT
# ==========================================

def generate_text(
    prompt,
    number_of_characters=200,
    temperature=0.8
):

    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    if temperature <= 0:
        raise ValueError(
            "Temperature must be greater than zero."
        )

    unknown = [
        character
        for character in prompt
        if character not in token_to_id
    ]

    if unknown:
        raise ValueError(
            f"Prompt contains unknown characters: {unknown}"
        )

    generated = [
        token_to_id[character]
        for character in prompt
    ]

    for _ in range(number_of_characters):

        context = generated[
            -CONTEXT_LENGTH:
        ]

        probabilities, _ = forward(
            np.array(context),
            parameters
        )

        next_logits = np.log(
            probabilities[-1] + 1e-12
        ) / temperature

        next_probabilities = softmax(
            next_logits
        )

        next_id = int(
            rng.choice(
                VOCAB_SIZE,
                p=next_probabilities
            )
        )

        generated.append(next_id)

    return "".join(
        id_to_token[index]
        for index in generated
    )


generated_text = generate_text(
    prompt="the ",
    number_of_characters=200,
    temperature=0.8
)

print("\nGenerated text:")
print(generated_text)


# ==========================================
# 13. SAVE TRAINING HISTORY
# ==========================================

with open(
    OUTPUT_DIR / "training_loss.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Epoch",
        "Average_Loss"
    ])

    for epoch, loss in enumerate(
        training_history,
        start=1
    ):

        writer.writerow([
            epoch,
            loss
        ])


# ==========================================
# 14. SAVE GENERATED TEXT
# ==========================================

(
    OUTPUT_DIR / "generated_text.txt"
).write_text(
    generated_text,
    encoding="utf-8"
)


# ==========================================
# 15. SAVE TRAINED PARAMETERS
# ==========================================

np.savez(
    OUTPUT_DIR / "mini_gpt_model.npz",
    **parameters
)


# ==========================================
# 16. FINAL SUMMARY
# ==========================================

print("\nTraining complete.")

print(
    "Initial loss:",
    round(training_history[0], 4)
)

print(
    "Final loss:",
    round(training_history[-1], 4)
)

print(
    "Model vocabulary size:",
    VOCAB_SIZE
)

print("\nSaved files:")
print("outputs/training_loss.csv")
print("outputs/generated_text.txt")
print("outputs/mini_gpt_model.npz")
