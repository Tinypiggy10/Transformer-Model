import torch
import os
import csv
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
import tokenizers
from transformer import Transformer
import gen_vocab
import time
import sys
import select
import signal

def load_model(model, path):
    checkpoint = torch.load(path, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


def load_tokenizer(tokenizer_name):
    tokenizer_path = f'tokenizers/{tokenizer_name}'
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Tokenizer file not found at {tokenizer_path}")
    tokenizer = tokenizers.Tokenizer.from_file(tokenizer_path)
    return tokenizer


def sample_token(logits, k=5, temp=1.0):
    top_k_logits, top_k_indices = torch.topk(logits, k) # Get top-K logits and their indices
    scaled_logits = top_k_logits / temp # Scale logits by temperature
    probabilities = torch.softmax(scaled_logits, dim=-1) # Convert scaled logits to probabilities
    sampled_index = torch.multinomial(probabilities, num_samples=1).item() # Sample from top-K probabilities
    selected_token = top_k_indices[0][sampled_index]  # Add [0] to index first dimension
    return selected_token.unsqueeze(0)  # Return the selected token index as a single-element tensor


def generate_text(model, tokenizer, prompt, max_length=100, k=5, temp=1.0):
    model.eval()  # Set the model to evaluation mode
    input_ids = tokenizer.encode(prompt).ids  # Encode the prompt to input IDs
    input_tensor = torch.tensor(input_ids).unsqueeze(0)  # Add batch dimension

    with torch.no_grad():  # Disable gradient calculation
        for _ in range(max_length):
            outputs = model(input_tensor)  # Forward pass through the model
            logits = outputs[:, -1, :]  # Get logits for the last token
            next_token = sample_token(logits, k=k, temp=temp)  # Sample the next token
            input_tensor = torch.cat((input_tensor, next_token.unsqueeze(0)), dim=1)  # Append the sampled token
            if next_token.item() == tokenizer.token_to_id('</s>'):
                break
    generated_text = tokenizer.decode(input_tensor[0].tolist())  # Decode the generated IDs to text
    return generated_text  # Return the generated text


def main():
    model_name = input("Enter the model name to load (default 'main_model'): ")
    if not model_name:
        model_name = 'main_model'
    if not model_name.endswith('.pt'):
        model_name += '.pt'
    model = Transformer(vocab_size=50257, d_model=1024, max_len=2048, num_heads=16, num_layers=12)
    model = load_model(model, f'saved_models/{model_name}')
    tokenizer_name = input("Enter name of the tokenizer file (default 'bpe_tokenizer'): ")
    if not tokenizer_name:
        tokenizer_name = 'bpe_tokenizer.json'
    if not tokenizer_name.endswith('.json'):
        tokenizer_name += '.json'
    tokenizer = load_tokenizer(tokenizer_name)
    prompt = input("Enter a prompt to start generation: ")
    while prompt != "":
        print("Generating text...")
        output = generate_text(model, tokenizer, prompt, max_length=100, k=5, temp=1.0)
        print("Generated text:")
        print(output)
        prompt = input("Press Enter to exit or type a new prompt to generate more text: ")

if __name__ == "__main__":
    main()