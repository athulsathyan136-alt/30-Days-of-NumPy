# Project 25 – Sequence-to-Sequence Encoder–Decoder Using NumPy

## Overview
A small Sequence-to-Sequence (Seq2Seq) model implemented from scratch using NumPy. The model learns to reverse sequences of letters using an Encoder RNN and a Decoder RNN.

## Example
- Input: A B C D
- Expected output: D C B A

## Concepts
- Encoder–Decoder architecture
- Recurrent Neural Networks
- Context vector
- Start-of-Sequence (SOS) token
- Teacher forcing
- Autoregressive inference
- One-hot encoding
- Softmax and cross-entropy loss
- Backpropagation Through Time (BPTT)
- Gradient clipping

## Architecture
1. The encoder reads the input sequence.
2. Its final hidden state initializes the decoder.
3. The decoder predicts one output token at a time.
4. During training, teacher forcing supplies the previous correct token.
5. During inference, the decoder uses its own previous prediction.

## Technologies
- Python
- NumPy
- CSV
- pathlib

## Run
```bash
python -m pip install -r requirements.txt
python main.py
```

## Outputs
- `outputs/training_loss.csv`
- `outputs/predictions.csv`
- `outputs/seq2seq_model.npz`

## Limitations
This is an educational fixed-length sequence-reversal task. It does not include attention, padding, variable-length batching, or production translation capabilities. Its test examples are sampled from the same small synthetic sequence domain.

## Learning objective
Understand how an encoder passes information to a decoder and how gradients flow through both recurrent networks.

## Author
Athul Sathyan