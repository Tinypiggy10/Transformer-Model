import torch
import tokenizers
import os


def load_model(model):
    model_path = "equipped/model.pt"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    checkpoint = torch.load(model_path, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


def load_tokenizer():
    tokenizer_path = f'equipped/bpe_tokenizer.json'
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

def trim_to_max_length(input_ids, context_window):
    if len(input_ids) > context_window:
        return input_ids[-context_window:]
    return input_ids

def generate_text(model, tokenizer, prompt, context_window=1000, max_output=100, k=5, temp=1.0):
    model.eval()  # Set the model to evaluation mode
    input_ids = tokenizer.encode(prompt).ids  # Encode the prompt to input IDs
    print("Tokens submitted:",str(len(input_ids)))
    input_ids = trim_to_max_length(input_ids, context_window)  # Trim input IDs to context_window
    input_tensor = torch.tensor(input_ids).unsqueeze(0)  # Add batch dimension
    generated_tokens = []

    with torch.no_grad():  # Disable gradient calculation
        for _ in range(max_output):
            outputs = model(input_tensor)  # Forward pass through the model
            logits = outputs[:, -1, :]  # Get logits for the last token
            next_token = sample_token(logits, k=k, temp=temp)  # Sample the next token
            generated_tokens.append(next_token.item()) # Store the generated token
            input_tensor = torch.cat((input_tensor, next_token.unsqueeze(0)), dim=1)  # Append the sampled token
            input_tensor = input_tensor[:, -context_window:]
            if next_token.item() == tokenizer.token_to_id('</s>') or next_token.item() == tokenizer.token_to_id('<speaker1>'):
                break
    generated_text = tokenizer.decode(generated_tokens)
    return generated_text  # Return the generated text
