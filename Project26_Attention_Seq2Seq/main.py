
import numpy as np
import csv
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

rng = np.random.default_rng(42)

VOCAB = ["A", "B", "C", "D"]
VOCAB_SIZE = len(VOCAB)
TOKEN_TO_ID = {token: i for i, token in enumerate(VOCAB)}

SEQUENCE_LENGTH = 4
HIDDEN_SIZE = 16
ATTENTION_SIZE = 16

TRAIN_SAMPLES = 500
TEST_SAMPLES = 200
EPOCHS = 250
LEARNING_RATE = 0.03

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def one_hot(index, size):
    result = np.zeros((size, 1))
    result[index, 0] = 1.0
    return result


def softmax(values):
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values)


def create_dataset(number_of_samples):
    inputs = rng.integers(
        0,
        VOCAB_SIZE,
        size=(number_of_samples, SEQUENCE_LENGTH)
    )

    targets = inputs[:, ::-1].copy()

    return inputs, targets


# ==========================================
# 3. DATASET
# ==========================================

X_train, y_train = create_dataset(TRAIN_SAMPLES)
X_test, y_test = create_dataset(TEST_SAMPLES)


# ==========================================
# 4. PARAMETER INITIALIZATION
# ==========================================

def initialize_parameters():
    scale = 0.1

    return {
        # Encoder RNN
        "W_xe": rng.normal(
            0, scale, (HIDDEN_SIZE, VOCAB_SIZE)
        ),
        "W_he": rng.normal(
            0, scale, (HIDDEN_SIZE, HIDDEN_SIZE)
        ),
        "b_e": np.zeros((HIDDEN_SIZE, 1)),

        # Decoder RNN
        "W_xd": rng.normal(
            0, scale, (HIDDEN_SIZE, VOCAB_SIZE)
        ),
        "W_sd": rng.normal(
            0, scale, (HIDDEN_SIZE, HIDDEN_SIZE)
        ),
        "b_d": np.zeros((HIDDEN_SIZE, 1)),

        # Additive attention
        "W_h": rng.normal(
            0, scale, (ATTENTION_SIZE, HIDDEN_SIZE)
        ),
        "W_s": rng.normal(
            0, scale, (ATTENTION_SIZE, HIDDEN_SIZE)
        ),
        "b_a": np.zeros((ATTENTION_SIZE, 1)),
        "v_a": rng.normal(
            0, scale, (1, ATTENTION_SIZE)
        ),

        # Output layer: context + decoder state
        "W_y": rng.normal(
            0, scale, (VOCAB_SIZE, 2 * HIDDEN_SIZE)
        ),
        "b_y": np.zeros((VOCAB_SIZE, 1))
    }


parameters = initialize_parameters()


# ==========================================
# 5. ENCODER FORWARD PASS
# ==========================================

def encoder_forward(sequence, params):
    hidden = np.zeros((HIDDEN_SIZE, 1))
    states = []

    for token_id in sequence:
        x = one_hot(token_id, VOCAB_SIZE)

        previous_hidden = hidden

        hidden = np.tanh(
            params["W_xe"] @ x
            + params["W_he"] @ previous_hidden
            + params["b_e"]
        )

        states.append((x, previous_hidden, hidden))

    # Every encoder hidden state is retained for attention.
    encoder_outputs = np.hstack([
        item[2] for item in states
    ])

    return hidden, states, encoder_outputs


# ==========================================
# 6. ADDITIVE ATTENTION
# ==========================================

def attention_forward(encoder_outputs, decoder_hidden, params):

    projected_encoder = (
        params["W_h"] @ encoder_outputs
    )

    projected_decoder = (
        params["W_s"] @ decoder_hidden
    )

    combined = np.tanh(
        projected_encoder
        + projected_decoder
        + params["b_a"]
    )

    scores = params["v_a"] @ combined

    weights = softmax(scores)

    context = encoder_outputs @ weights.T

    cache = (
        encoder_outputs,
        decoder_hidden,
        combined,
        weights,
        context
    )

    return context, weights, cache


# ==========================================
# 7. DECODER FORWARD PASS
# ==========================================

def decoder_forward(
    encoder_outputs,
    target_sequence,
    initial_hidden,
    params
):
    hidden = initial_hidden.copy()

    decoder_cache = []
    attention_cache = []

    total_loss = 0.0

    for t in range(len(target_sequence)):

        # Teacher forcing:
        # Feed SOS at first step.
        # Then feed the previous correct output token.
        if t == 0:
            decoder_input_id = TOKEN_TO_ID["A"]
        else:
            decoder_input_id = target_sequence[t - 1]

        x = one_hot(decoder_input_id, VOCAB_SIZE)

        previous_hidden = hidden

        hidden = np.tanh(
            params["W_xd"] @ x
            + params["W_sd"] @ previous_hidden
            + params["b_d"]
        )

        context, weights, attention_cache_item = (
            attention_forward(
                encoder_outputs,
                hidden,
                params
            )
        )

        combined = np.vstack((context, hidden))

        logits = params["W_y"] @ combined + params["b_y"]

        probabilities = softmax(logits)

        target_id = target_sequence[t]

        total_loss -= np.log(
            probabilities[target_id, 0] + 1e-12
        )

        decoder_cache.append(
            (
                x,
                previous_hidden,
                hidden,
                combined,
                probabilities
            )
        )

        attention_cache.append(attention_cache_item)

    average_loss = total_loss / len(target_sequence)

    return average_loss, decoder_cache, attention_cache


# ==========================================
# 8. BACKPROPAGATION THROUGH ATTENTION
# ==========================================

def attention_backward(
    context_gradient,
    cache,
    params,
    gradients,
    encoder_state_gradients
):
    (
        encoder_outputs,
        decoder_hidden,
        combined,
        weights,
        context
    ) = cache

    # Gradient of context = encoder_outputs @ weights
    weight_gradient = (
        context_gradient.T @ encoder_outputs
    )

    encoder_state_gradients += (
        context_gradient @ weights
    )

    # Backpropagation through softmax.
    score_gradient = weights * (
        weight_gradient
        - np.sum(weight_gradient * weights)
    )

    # Backpropagation through additive scoring.
    gradients["v_a"] += (
        score_gradient @ combined.T
    )

    combined_gradient = (
        params["v_a"].T @ score_gradient
    )

    pre_activation_gradient = (
        combined_gradient * (1.0 - combined ** 2)
    )

    gradients["W_h"] += (
        pre_activation_gradient @ encoder_outputs.T
    )

    gradients["W_s"] += (
        pre_activation_gradient @ decoder_hidden.T
    )

    gradients["b_a"] += np.sum(
        pre_activation_gradient,
        axis=1,
        keepdims=True
    )

    # Gradients from attention scoring to encoder states.
    encoder_state_gradients += (
        params["W_h"].T @ pre_activation_gradient
    )

    # Gradient from attention scoring to decoder state.
    decoder_hidden_gradient = (
        params["W_s"].T
        @ np.sum(
            pre_activation_gradient,
            axis=1,
            keepdims=True
        )
    )

    return decoder_hidden_gradient


# ==========================================
# 9. COMPLETE BACKPROPAGATION
# ==========================================

def calculate_gradients(
    encoder_cache,
    decoder_cache,
    attention_cache,
    target_sequence,
    params
):
    gradients = {
        key: np.zeros_like(value)
        for key, value in params.items()
    }

    encoder_state_gradients = np.zeros(
        (HIDDEN_SIZE, SEQUENCE_LENGTH)
    )

    dh_next = np.zeros((HIDDEN_SIZE, 1))

    sequence_length = len(target_sequence)

    # --------------------------------------
    # Decoder BPTT
    # --------------------------------------

    for t in reversed(range(sequence_length)):

        (
            x,
            previous_hidden,
            hidden,
            combined,
            probabilities
        ) = decoder_cache[t]

        dy = probabilities.copy()
        dy[target_sequence[t], 0] -= 1.0
        dy /= sequence_length

        gradients["W_y"] += dy @ combined.T
        gradients["b_y"] += dy

        combined_gradient = params["W_y"].T @ dy

        context_gradient = combined_gradient[
            :HIDDEN_SIZE, :
        ]

        decoder_output_gradient = combined_gradient[
            HIDDEN_SIZE:, :
        ]

        attention_gradient = attention_backward(
            context_gradient,
            attention_cache[t],
            params,
            gradients,
            encoder_state_gradients
        )

        dh = (
            decoder_output_gradient
            + attention_gradient
            + dh_next
        )

        da = dh * (1.0 - hidden ** 2)

        gradients["W_xd"] += da @ x.T
        gradients["W_sd"] += da @ previous_hidden.T
        gradients["b_d"] += da

        dh_next = params["W_sd"].T @ da

    # Decoder starts from final encoder state.
    encoder_state_gradients[:, -1:] += dh_next

    # --------------------------------------
    # Encoder BPTT
    # --------------------------------------

    dh_encoder_next = np.zeros((HIDDEN_SIZE, 1))

    for t in reversed(range(sequence_length)):

        x, previous_hidden, hidden = encoder_cache[t]

        dh = (
            encoder_state_gradients[:, t:t + 1]
            + dh_encoder_next
        )

        da = dh * (1.0 - hidden ** 2)

        gradients["W_xe"] += da @ x.T
        gradients["W_he"] += da @ previous_hidden.T
        gradients["b_e"] += da

        dh_encoder_next = params["W_he"].T @ da

    return gradients


# ==========================================
# 10. GRADIENT CLIPPING AND UPDATE
# ==========================================

def update_parameters(params, gradients):

    total_norm = np.sqrt(
        sum(
            np.sum(gradient ** 2)
            for gradient in gradients.values()
        )
    )

    clip_limit = 5.0

    if total_norm > clip_limit:
        factor = clip_limit / (total_norm + 1e-12)

        for key in gradients:
            gradients[key] *= factor

    for key in params:
        params[key] -= LEARNING_RATE * gradients[key]


# ==========================================
# 11. TRAINING
# ==========================================

training_history = []

print("Starting attention-based Seq2Seq training...")

for epoch in range(EPOCHS):

    indices = rng.permutation(TRAIN_SAMPLES)
    epoch_loss = 0.0

    for index in indices:

        input_sequence = X_train[index]
        target_sequence = y_train[index]

        encoder_final, encoder_cache, encoder_outputs = (
            encoder_forward(input_sequence, parameters)
        )

        loss, decoder_cache, attention_cache = (
            decoder_forward(
                encoder_outputs,
                target_sequence,
                encoder_final,
                parameters
            )
        )

        gradients = calculate_gradients(
            encoder_cache,
            decoder_cache,
            attention_cache,
            target_sequence,
            parameters
        )

        update_parameters(parameters, gradients)

        epoch_loss += loss

    average_loss = epoch_loss / TRAIN_SAMPLES
    training_history.append(average_loss)

    if (epoch + 1) % 25 == 0:
        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f}"
        )


# ==========================================
# 12. AUTOREGRESSIVE INFERENCE
# ==========================================

def predict_sequence(input_sequence, params):

    encoder_final, _, encoder_outputs = encoder_forward(
        input_sequence,
        params
    )

    hidden = encoder_final.copy()

    # First decoder input for this toy task.
    # A dedicated SOS token is a recommended extension.
    decoder_input_id = TOKEN_TO_ID["A"]

    predictions = []
    all_attention_weights = []

    for _ in range(len(input_sequence)):

        x = one_hot(decoder_input_id, VOCAB_SIZE)

        hidden = np.tanh(
            params["W_xd"] @ x
            + params["W_sd"] @ hidden
            + params["b_d"]
        )

        context, weights, _ = attention_forward(
            encoder_outputs,
            hidden,
            params
        )

        combined = np.vstack((context, hidden))

        logits = params["W_y"] @ combined + params["b_y"]

        probabilities = softmax(logits)

        predicted_id = int(np.argmax(probabilities))

        predictions.append(predicted_id)
        all_attention_weights.append(weights.flatten())

        decoder_input_id = predicted_id

    return np.array(predictions), np.array(all_attention_weights)


# ==========================================
# 13. EVALUATION
# ==========================================

correct = 0
prediction_rows = []
attention_rows = []

for sample_id, (input_sequence, target_sequence) in enumerate(
    zip(X_test, y_test)
):

    prediction, weights = predict_sequence(
        input_sequence,
        parameters
    )

    exact_match = np.array_equal(
        prediction,
        target_sequence
    )

    if exact_match:
        correct += 1

    source_text = " ".join(
        VOCAB[i] for i in input_sequence
    )

    expected_text = " ".join(
        VOCAB[i] for i in target_sequence
    )

    predicted_text = " ".join(
        VOCAB[i] for i in prediction
    )

    prediction_rows.append([
        sample_id,
        source_text,
        expected_text,
        predicted_text,
        exact_match
    ])

    for output_position, row_weights in enumerate(weights):

        attention_rows.append([
            sample_id,
            output_position + 1,
            *row_weights.tolist()
        ])

accuracy = correct / TEST_SAMPLES * 100

print("\nEvaluation complete.")
print(f"Exact sequence accuracy: {accuracy:.2f}%")


# ==========================================
# 14. SAVE TRAINING LOSS
# ==========================================

with open(
    OUTPUT_DIR / "training_loss.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)
    writer.writerow(["Epoch", "Average_Loss"])

    for epoch, loss in enumerate(training_history, 1):
        writer.writerow([epoch, loss])


# ==========================================
# 15. SAVE PREDICTIONS
# ==========================================

with open(
    OUTPUT_DIR / "predictions.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Sample_ID",
        "Input",
        "Expected",
        "Predicted",
        "Exact_Match"
    ])

    writer.writerows(prediction_rows)


# ==========================================
# 16. SAVE ATTENTION WEIGHTS
# ==========================================

with open(
    OUTPUT_DIR / "attention_weights.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Sample_ID",
        "Output_Position",
        "Input_Position_1",
        "Input_Position_2",
        "Input_Position_3",
        "Input_Position_4"
    ])

    writer.writerows(attention_rows)


# ==========================================
# 17. SAVE MODEL
# ==========================================

np.savez(
    OUTPUT_DIR / "attention_seq2seq_model.npz",
    **parameters
)


# ==========================================
# 18. DISPLAY EXAMPLES
# ==========================================

print("\nSample predictions:")

for row in prediction_rows[:10]:

    print(
        f"Input: {row[1]:8s} | "
        f"Expected: {row[2]:8s} | "
        f"Predicted: {row[3]:8s} | "
        f"Correct: {row[4]}"
    )

print("\nProject completed.")
