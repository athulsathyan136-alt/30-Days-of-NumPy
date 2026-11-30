
import numpy as np
import csv
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

rng = np.random.default_rng(42)

D_MODEL = 16
NUM_HEADS = 4
D_K = D_MODEL // NUM_HEADS
D_FF = 32
NUM_LAYERS = 2

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. SAMPLE TEXT AND TOKENIZATION
# ==========================================

text = "the cat sat on mat the dog sat on rug"

tokens = text.lower().split()

vocabulary = sorted(set(tokens))

token_to_id = {
    token: index
    for index, token in enumerate(vocabulary)
}

id_to_token = {
    index: token
    for token, index in token_to_id.items()
}

token_ids = np.array([
    token_to_id[token]
    for token in tokens
])

VOCAB_SIZE = len(vocabulary)
SEQ_LENGTH = len(token_ids)

print("Vocabulary:", vocabulary)
print("Token IDs:", token_ids)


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

    params = {
        "embedding": random_matrix(
            VOCAB_SIZE, D_MODEL
        ),
        "output_weight": random_matrix(
            D_MODEL, VOCAB_SIZE
        ),
        "output_bias": np.zeros((1, VOCAB_SIZE))
    }

    for layer in range(NUM_LAYERS):

        prefix = f"layer_{layer}"

        # Multi-head attention projections
        params[f"{prefix}_Wq"] = random_matrix(
            D_MODEL, D_MODEL
        )

        params[f"{prefix}_Wk"] = random_matrix(
            D_MODEL, D_MODEL
        )

        params[f"{prefix}_Wv"] = random_matrix(
            D_MODEL, D_MODEL
        )

        params[f"{prefix}_Wo"] = random_matrix(
            D_MODEL, D_MODEL
        )

        # Attention LayerNorm
        params[f"{prefix}_gamma1"] = np.ones(
            (1, D_MODEL)
        )

        params[f"{prefix}_beta1"] = np.zeros(
            (1, D_MODEL)
        )

        # Feed-forward network
        params[f"{prefix}_W1"] = random_matrix(
            D_MODEL, D_FF
        )

        params[f"{prefix}_b1"] = np.zeros(
            (1, D_FF)
        )

        params[f"{prefix}_W2"] = random_matrix(
            D_FF, D_MODEL
        )

        params[f"{prefix}_b2"] = np.zeros(
            (1, D_MODEL)
        )

        # Feed-forward LayerNorm
        params[f"{prefix}_gamma2"] = np.ones(
            (1, D_MODEL)
        )

        params[f"{prefix}_beta2"] = np.zeros(
            (1, D_MODEL)
        )

    return params


parameters = initialize_parameters()


# ==========================================
# 4. POSITIONAL ENCODING
# ==========================================

def positional_encoding(sequence_length, d_model):

    position = np.arange(
        sequence_length
    )[:, np.newaxis]

    dimensions = np.arange(
        d_model
    )[np.newaxis, :]

    angle_rates = 1 / np.power(
        10000,
        (2 * (dimensions // 2)) / d_model
    )

    angles = position * angle_rates

    encoding = np.zeros(
        (sequence_length, d_model)
    )

    encoding[:, 0::2] = np.sin(
        angles[:, 0::2]
    )

    encoding[:, 1::2] = np.cos(
        angles[:, 1::2]
    )

    return encoding


# ==========================================
# 5. SOFTMAX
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
# 6. LAYER NORMALIZATION
# ==========================================

def layer_norm(x, gamma, beta):

    mean = np.mean(
        x,
        axis=-1,
        keepdims=True
    )

    variance = np.var(
        x,
        axis=-1,
        keepdims=True
    )

    normalized = (
        (x - mean)
        / np.sqrt(variance + 1e-5)
    )

    return gamma * normalized + beta


# ==========================================
# 7. CAUSAL MASK
# ==========================================

def create_causal_mask(sequence_length):

    # True means the position is in the future.
    return np.triu(
        np.ones(
            (sequence_length, sequence_length),
            dtype=bool
        ),
        k=1
    )


# ==========================================
# 8. MULTI-HEAD SELF-ATTENTION
# ==========================================

def multi_head_attention(x, params, prefix, mask):

    sequence_length = x.shape[0]

    # Query, Key and Value projections
    Q = x @ params[f"{prefix}_Wq"]
    K = x @ params[f"{prefix}_Wk"]
    V = x @ params[f"{prefix}_Wv"]

    # Split into separate heads
    Q = Q.reshape(
        sequence_length, NUM_HEADS, D_K
    ).transpose(1, 0, 2)

    K = K.reshape(
        sequence_length, NUM_HEADS, D_K
    ).transpose(1, 0, 2)

    V = V.reshape(
        sequence_length, NUM_HEADS, D_K
    ).transpose(1, 0, 2)

    # Scaled dot-product attention scores
    scores = (
        Q @ K.transpose(0, 2, 1)
    ) / np.sqrt(D_K)

    # Prevent attention to future tokens
    scores = np.where(
        mask[np.newaxis, :, :],
        -1e9,
        scores
    )

    attention_weights = softmax(
        scores,
        axis=-1
    )

    # Weighted sum of values
    context = attention_weights @ V

    # Combine attention heads
    context = context.transpose(
        1, 0, 2
    ).reshape(
        sequence_length, D_MODEL
    )

    output = (
        context @ params[f"{prefix}_Wo"]
    )

    return output, attention_weights


# ==========================================
# 9. FEED-FORWARD NETWORK
# ==========================================

def feed_forward(x, params, prefix):

    hidden = (
        x @ params[f"{prefix}_W1"]
        + params[f"{prefix}_b1"]
    )

    # ReLU activation
    hidden = np.maximum(0, hidden)

    output = (
        hidden @ params[f"{prefix}_W2"]
        + params[f"{prefix}_b2"]
    )

    return output


# ==========================================
# 10. TRANSFORMER DECODER BLOCK
# ==========================================

def transformer_block(x, params, prefix, mask):

    # Multi-head self-attention
    attention_output, attention_weights = (
        multi_head_attention(
            x, params, prefix, mask
        )
    )

    # Residual connection + LayerNorm
    x = layer_norm(
        x + attention_output,
        params[f"{prefix}_gamma1"],
        params[f"{prefix}_beta1"]
    )

    # Feed-forward network
    ff_output = feed_forward(
        x, params, prefix
    )

    # Residual connection + LayerNorm
    x = layer_norm(
        x + ff_output,
        params[f"{prefix}_gamma2"],
        params[f"{prefix}_beta2"]
    )

    return x, attention_weights


# ==========================================
# 11. COMPLETE TRANSFORMER FORWARD PASS
# ==========================================

def transformer_forward(token_ids, params):

    sequence_length = len(token_ids)

    # Token embeddings
    x = params["embedding"][token_ids]

    # Positional encoding
    position = positional_encoding(
        sequence_length,
        D_MODEL
    )

    x = x + position

    # Causal attention mask
    mask = create_causal_mask(
        sequence_length
    )

    all_attention_weights = []

    # Pass through Transformer blocks
    for layer in range(NUM_LAYERS):

        prefix = f"layer_{layer}"

        x, weights = transformer_block(
            x,
            params,
            prefix,
            mask
        )

        all_attention_weights.append(weights)

    # Vocabulary projection
    logits = (
        x @ params["output_weight"]
        + params["output_bias"]
    )

    probabilities = softmax(
        logits,
        axis=-1
    )

    return (
        x,
        logits,
        probabilities,
        all_attention_weights
    )


# ==========================================
# 12. RUN THE MODEL
# ==========================================

hidden_states, logits, probabilities, attention = (
    transformer_forward(
        token_ids,
        parameters
    )
)

print("\nTransformer completed.")

print("Input shape:", (SEQ_LENGTH, D_MODEL))
print("Hidden state shape:", hidden_states.shape)
print("Logits shape:", logits.shape)
print("Probability shape:", probabilities.shape)


# ==========================================
# 13. CHECK ATTENTION WEIGHTS
# ==========================================

print("\nAttention analysis:")

for layer_index, layer_weights in enumerate(
    attention
):

    print(
        f"\nTransformer layer {layer_index + 1}"
    )

    for head_index in range(NUM_HEADS):

        weights = layer_weights[head_index]

        row_sums = np.sum(
            weights,
            axis=1
        )

        print(
            f"Head {head_index + 1} "
            f"| Shape: {weights.shape} "
            f"| Row sums: {np.round(row_sums, 4)}"
        )

        future_attention = np.triu(
            weights,
            k=1
        )

        assert np.allclose(
            future_attention,
            0,
            atol=1e-8
        )


# ==========================================
# 14. NEXT-TOKEN PROBABILITIES
# ==========================================

prediction_rows = []

print("\nNext-token predictions:")

for position in range(SEQ_LENGTH - 1):

    next_token_probabilities = probabilities[
        position
    ]

    predicted_id = int(
        np.argmax(next_token_probabilities)
    )

    predicted_token = id_to_token[
        predicted_id
    ]

    actual_next_token = tokens[
        position + 1
    ]

    print(
        f"Current: {tokens[position]:5s} "
        f"| Predicted: {predicted_token:5s} "
        f"| Actual: {actual_next_token}"
    )

    prediction_rows.append([
        position,
        tokens[position],
        predicted_token,
        actual_next_token,
        float(np.max(next_token_probabilities))
    ])


# ==========================================
# 15. SAVE ATTENTION WEIGHTS
# ==========================================

with open(
    OUTPUT_DIR / "attention_weights.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Layer",
        "Head",
        "Query_Position",
        "Key_Position",
        "Attention_Weight"
    ])

    for layer_index, layer_weights in enumerate(
        attention
    ):

        for head_index in range(NUM_HEADS):

            weights = layer_weights[head_index]

            for query_position in range(SEQ_LENGTH):

                for key_position in range(SEQ_LENGTH):

                    writer.writerow([
                        layer_index + 1,
                        head_index + 1,
                        query_position,
                        key_position,
                        weights[
                            query_position,
                            key_position
                        ]
                    ])


# ==========================================
# 16. SAVE PREDICTIONS
# ==========================================

with open(
    OUTPUT_DIR / "token_predictions.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Position",
        "Current_Token",
        "Predicted_Next_Token",
        "Actual_Next_Token",
        "Maximum_Probability"
    ])

    writer.writerows(prediction_rows)


# ==========================================
# 17. SAVE PARAMETERS
# ==========================================

np.savez(
    OUTPUT_DIR / "transformer_model.npz",
    **parameters
)


# ==========================================
# 18. FINAL CHECKS
# ==========================================

assert hidden_states.shape == (
    SEQ_LENGTH, D_MODEL
)

assert probabilities.shape == (
    SEQ_LENGTH, VOCAB_SIZE
)

assert np.allclose(
    np.sum(probabilities, axis=1),
    1.0
)

print("\nAll shape and probability checks passed.")
print("All future-token attention checks passed.")
print("Project 27 completed.")
