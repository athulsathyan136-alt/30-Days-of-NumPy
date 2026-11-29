
import numpy as np
import csv
from pathlib import Path

# ----------------------------------
# 1. Configuration
# ----------------------------------

rng = np.random.default_rng(42)

VOCAB = ["A", "B", "C", "D"]
TOKEN_TO_ID = {token: i for i, token in enumerate(VOCAB)}

VOCAB_SIZE = len(VOCAB)
SOS_ID = VOCAB_SIZE
DECODER_INPUT_SIZE = VOCAB_SIZE + 1

SEQUENCE_LENGTH = 4
HIDDEN_SIZE = 16

EPOCHS = 250
TRAIN_SAMPLES = 500
TEST_SAMPLES = 200
LEARNING_RATE = 0.03

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ----------------------------------
# 2. Utility functions
# ----------------------------------

def one_hot(index, size):
    vector = np.zeros((size, 1))
    vector[index, 0] = 1.0
    return vector


def softmax(values):
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values)


def create_dataset(number_of_samples):
    inputs = rng.integers(
        0, VOCAB_SIZE,
        size=(number_of_samples, SEQUENCE_LENGTH)
    )

    targets = inputs[:, ::-1].copy()

    return inputs, targets


# ----------------------------------
# 3. Create training and test data
# ----------------------------------

X_train, y_train = create_dataset(TRAIN_SAMPLES)
X_test, y_test = create_dataset(TEST_SAMPLES)


# ----------------------------------
# 4. Initialize model parameters
# ----------------------------------

def initialize_parameters():
    scale = 0.1

    parameters = {
        # Encoder
        "W_xe": rng.normal(
            0, scale, (HIDDEN_SIZE, VOCAB_SIZE)
        ),
        "W_he": rng.normal(
            0, scale, (HIDDEN_SIZE, HIDDEN_SIZE)
        ),
        "b_e": np.zeros((HIDDEN_SIZE, 1)),

        # Decoder
        "W_xd": rng.normal(
            0, scale, (HIDDEN_SIZE, DECODER_INPUT_SIZE)
        ),
        "W_hd": rng.normal(
            0, scale, (HIDDEN_SIZE, HIDDEN_SIZE)
        ),
        "b_d": np.zeros((HIDDEN_SIZE, 1)),

        # Output layer
        "W_y": rng.normal(
            0, scale, (VOCAB_SIZE, HIDDEN_SIZE)
        ),
        "b_y": np.zeros((VOCAB_SIZE, 1))
    }

    return parameters


parameters = initialize_parameters()


# ----------------------------------
# 5. Encoder forward pass
# ----------------------------------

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

    return hidden, states


# ----------------------------------
# 6. Decoder training forward pass
# ----------------------------------

def decoder_training_forward(
    encoder_final_hidden,
    target_sequence,
    params
):
    hidden = encoder_final_hidden.copy()

    decoder_cache = []
    total_loss = 0.0

    for t in range(len(target_sequence)):

        # Teacher forcing:
        # Feed the correct previous token.
        if t == 0:
            decoder_input_id = SOS_ID
        else:
            decoder_input_id = target_sequence[t - 1]

        x = one_hot(
            decoder_input_id,
            DECODER_INPUT_SIZE
        )

        previous_hidden = hidden

        hidden = np.tanh(
            params["W_xd"] @ x
            + params["W_hd"] @ previous_hidden
            + params["b_d"]
        )

        logits = params["W_y"] @ hidden + params["b_y"]
        probabilities = softmax(logits)

        target_id = target_sequence[t]

        total_loss -= np.log(
            probabilities[target_id, 0] + 1e-12
        )

        decoder_cache.append(
            (x, previous_hidden, hidden, probabilities)
        )

    average_loss = total_loss / len(target_sequence)

    return average_loss, decoder_cache


# ----------------------------------
# 7. Backpropagation through decoder
# ----------------------------------

def calculate_gradients(
    encoder_cache,
    decoder_cache,
    target_sequence,
    params
):
    gradients = {
        key: np.zeros_like(value)
        for key, value in params.items()
    }

    dh_next = np.zeros((HIDDEN_SIZE, 1))

    sequence_length = len(target_sequence)

    # Decoder BPTT: move backward through output steps.
    for t in reversed(range(sequence_length)):

        x, previous_hidden, hidden, probabilities = (
            decoder_cache[t]
        )

        dy = probabilities.copy()
        dy[target_sequence[t], 0] -= 1.0
        dy /= sequence_length

        gradients["W_y"] += dy @ hidden.T
        gradients["b_y"] += dy

        dh = params["W_y"].T @ dy + dh_next

        da = dh * (1.0 - hidden ** 2)

        gradients["W_xd"] += da @ x.T
        gradients["W_hd"] += da @ previous_hidden.T
        gradients["b_d"] += da

        dh_next = params["W_hd"].T @ da

    # Gradient passed from decoder to encoder.
    dh_encoder = dh_next

    # Encoder BPTT.
    for x, previous_hidden, hidden in reversed(encoder_cache):

        da = dh_encoder * (1.0 - hidden ** 2)

        gradients["W_xe"] += da @ x.T
        gradients["W_he"] += da @ previous_hidden.T
        gradients["b_e"] += da

        dh_encoder = params["W_he"].T @ da

    return gradients


# ----------------------------------
# 8. Gradient clipping and update
# ----------------------------------

def update_parameters(params, gradients):
    total_norm = np.sqrt(
        sum(np.sum(gradient ** 2)
            for gradient in gradients.values())
    )

    clip_limit = 5.0

    if total_norm > clip_limit:
        factor = clip_limit / (total_norm + 1e-12)

        for key in gradients:
            gradients[key] *= factor

    for key in params:
        params[key] -= LEARNING_RATE * gradients[key]


# ----------------------------------
# 9. Training loop
# ----------------------------------

training_history = []

print("Starting Seq2Seq training...")

for epoch in range(EPOCHS):

    indices = rng.permutation(TRAIN_SAMPLES)
    epoch_loss = 0.0

    for index in indices:

        input_sequence = X_train[index]
        target_sequence = y_train[index]

        encoder_final, encoder_cache = encoder_forward(
            input_sequence,
            parameters
        )

        loss, decoder_cache = decoder_training_forward(
            encoder_final,
            target_sequence,
            parameters
        )

        gradients = calculate_gradients(
            encoder_cache,
            decoder_cache,
            target_sequence,
            parameters
        )

        update_parameters(parameters, gradients)

        epoch_loss += loss

    average_epoch_loss = epoch_loss / TRAIN_SAMPLES
    training_history.append(average_epoch_loss)

    if (epoch + 1) % 25 == 0:
        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_epoch_loss:.4f}"
        )


# ----------------------------------
# 10. Autoregressive inference
# ----------------------------------

def predict_sequence(input_sequence, params):
    encoder_final, _ = encoder_forward(
        input_sequence,
        params
    )

    hidden = encoder_final.copy()
    decoder_input_id = SOS_ID

    predictions = []

    for _ in range(len(input_sequence)):

        x = one_hot(
            decoder_input_id,
            DECODER_INPUT_SIZE
        )

        hidden = np.tanh(
            params["W_xd"] @ x
            + params["W_hd"] @ hidden
            + params["b_d"]
        )

        logits = params["W_y"] @ hidden + params["b_y"]
        probabilities = softmax(logits)

        predicted_id = int(np.argmax(probabilities))

        predictions.append(predicted_id)

        # Feed the model's own prediction next.
        decoder_input_id = predicted_id

    return np.array(predictions)


# ----------------------------------
# 11. Evaluation
# ----------------------------------

correct = 0
prediction_rows = []

for input_sequence, target_sequence in zip(X_test, y_test):

    prediction = predict_sequence(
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
        source_text,
        expected_text,
        predicted_text,
        exact_match
    ])

accuracy = correct / TEST_SAMPLES * 100

print("\nEvaluation complete.")
print(f"Exact sequence accuracy: {accuracy:.2f}%")


# ----------------------------------
# 12. Save training history
# ----------------------------------

with open(
    OUTPUT_DIR / "training_loss.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(["Epoch", "Average_Loss"])

    for epoch, loss in enumerate(training_history, 1):
        writer.writerow([epoch, loss])


# ----------------------------------
# 13. Save predictions
# ----------------------------------

with open(
    OUTPUT_DIR / "predictions.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Input",
        "Expected_Output",
        "Predicted_Output",
        "Exact_Match"
    ])

    writer.writerows(prediction_rows)


# ----------------------------------
# 14. Save model parameters
# ----------------------------------

np.savez(
    OUTPUT_DIR / "seq2seq_model.npz",
    **parameters
)


# ----------------------------------
# 15. Display sample predictions
# ----------------------------------

print("\nSample predictions:")

for row in prediction_rows[:10]:
    print(
        f"Input: {row[0]:8s} | "
        f"Expected: {row[1]:8s} | "
        f"Predicted: {row[2]:8s} | "
        f"Correct: {row[3]}"
    )

print("\nProject completed.")
