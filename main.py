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

#parameters
vocab_size = 50257
d_model = 1024
max_len = 2048
num_heads = 16
num_layers = 12

class CustomDataLoader:
    def __init__(self, data: list, batch_size: int = 32, max_len: int = 2048):
        if not data:
            raise ValueError("Empty dataset provided")
        self.data = [item for item in data if item[0] and len(item[0]) > 0]
        if not self.data:
            raise ValueError("No valid sequences in dataset after filtering")
        self.batch_size = batch_size
        self.max_len = max_len
        self.num_batches = math.ceil(len(data) / batch_size)

    def pad_sequence(self, sequence, max_len):
        if len(sequence) > max_len:
            return sequence[:max_len]
        return sequence + [0] * (max_len - len(sequence))

    def __iter__(self):
        for i in range(self.num_batches):
            try:
                batch = self.data[i * self.batch_size:(i + 1) * self.batch_size]
                
                # Find max length in this batch (but not exceeding max_len)
                max_len = min(max(len(item[0]) for item in batch), self.max_len)
                
                # Pad sequences in this batch
                padded_inputs = [self.pad_sequence(item[0], max_len) for item in batch]
                padded_targets = [self.pad_sequence(item[1], max_len) for item in batch]
                
                inputs = torch.tensor(padded_inputs, dtype=torch.long)
                targets = torch.tensor(padded_targets, dtype=torch.long)
                
                if inputs.size(0) == 0:
                    print(f"Skipping empty batch at index {i}")
                    continue
                    
                yield inputs, targets
            except Exception as e:
                print(f"Error processing batch {i}: {e}")
                continue

    def __len__(self):
        return self.num_batches
    

def load_tokenizer(path):
    path = os.path.join('tokenizers', path)  # Ensure the path is correct
    print(f"Loading tokenizer from {path}...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Tokenizer file not found at {path}")
    else:
        print("Tokenizer loaded successfully!")
        return tokenizers.Tokenizer.from_file(path)
        


def datasetget():
    corpus = []
    datasets_path = 'datasets'
    
    # Create necessary directories if they don't exist
    os.makedirs(datasets_path, exist_ok=True)
    
    # Check if directory contains any CSV files
    if not any(file.endswith('.csv') for file in os.listdir(datasets_path)):
        raise FileNotFoundError("No CSV files found in datasets directory")
        
    for file in os.listdir(os.path.join(datasets_path)):
        if file.endswith('.csv'):
            csvfile = os.path.join(datasets_path, file)
            with open(csvfile, 'r') as csvfile:
                reader = csv.reader(csvfile)
                rows = list(reader)  # Store all rows in a list
                lines = len(rows)  # Count the number of rows
                print(str(lines) + " rows in " + str(file))
                limit_percentage = input("Portion of dataset to use (<= 1.0): ")
                try:
                    limit = int(lines * float(limit_percentage))  # Calculate the limit based on the percentage
                except ValueError:
                    print("Invalid input for limit percentage. Using 100% of the dataset.")
                    limit = lines
                cols = input("Useful Rows for " + file + " (1,2,5...): ")
                for counter, row in enumerate(rows):  # Iterate over the stored rows
                    if counter >= limit:
                        break
                    try:
                        for col in cols.split(','):
                            corpus.append(row[int(col)])  # Flatten rows into strings and add to corpus
                    except ValueError:
                        print("ValueError: Row " + str(counter) + " does not have enough columns.")
                        continue
                    except IndexError:
                        print("IndexError: Row " + str(counter) + "does not have enough columns.")
                        continue
    return corpus


def format_time(seconds):
    """Convert seconds to days, hours, minutes, seconds"""
    days = int(seconds // (24 * 3600))
    seconds = seconds % (24 * 3600)
    hours = int(seconds // 3600)
    seconds %= 3600
    minutes = int(seconds // 60)
    seconds %= 60
    
    parts = []
    if days > 0:
        parts.append(f"{days} d")
    if hours > 0:
        parts.append(f"{hours} hr")
    if minutes > 0:
        parts.append(f"{minutes} min")
    parts.append(f"{seconds:.1f} sec")
    
    return ", ".join(parts)

def train(model, dataloader, optimizer, criterion, device, epochs=10):
    model.train()
    training_start_time = time.time()
    print("\nTraining Started!")
    for epoch in range(epochs):
        total_loss = 0
        epoch_start_time = time.time()
        for batch_idx, batch in enumerate(dataloader):
            batch_start_time = time.time()
            inputs, targets = batch
            if inputs.size(0) == 0 or inputs.size(1) == 0:
                print(f"Skipping empty batch {batch_idx}")
                continue
                
            #print(f"Batch {batch_idx} shapes - inputs: {inputs.shape}, targets: {targets.shape}")
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            try:
                # Forward pass
                outputs = model(inputs)  # Output shape: [batch_size, seq_len, vocab_size]

                # Reshape outputs and targets for loss calculation
                outputs = outputs.view(-1, outputs.size(-1))  # Shape: [batch_size * seq_len, vocab_size]
                targets = targets.view(-1)  # Shape: [batch_size * seq_len]

                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

                print(f"\n\nCurrent Epoch: [{epoch + 1}/{epochs}]")
                print(f"Batches Completed: [{batch_idx + 1}/{len(dataloader)}]")
                print("Batch Loss:", loss.item())
                print("Running Epoch Loss:", total_loss)
                print(f"Batch Time: {format_time(time.time() - batch_start_time)}")
                print(f"Running Epoch Time: {format_time(time.time() - epoch_start_time)}")
                print(f"Running Training Time: {format_time(time.time() - training_start_time)}")

            except Exception as e:
                print(f"ERROR OCCURED: Batch {batch_idx} shapes - outputs: {outputs.shape}, targets: {targets.shape}")
                print(f"Error in batch {batch_idx}: {e}")
                continue

        avg_loss = total_loss / len(dataloader)
        print(f'\n\n\nEpoch [{epoch + 1}/{epochs}]')
        print(f'Average Loss: {avg_loss:.4f}')
        print(f'Epoch Time: {format_time(time.time() - epoch_start_time)}')
        print(f'Total Training Time: {format_time(time.time() - training_start_time)}')
        print('-' * 50)



def sample_token(logits, k=5, temp=1.0):
    top_k_logits, top_k_indices = torch.topk(logits, k)  # Get top-K logits and their indices
    scaled_logits = top_k_logits / temp  # Scale logits by temperature
    probabilities = torch.softmax(scaled_logits, dim=-1)  # Convert scaled logits to probabilities
    sampled_index = torch.multinomial(probabilities, num_samples=1).item()  # Sample from top-K probabilities
    return top_k_indices[sampled_index]  # Return the index of the sampled token


def save_model(model, path):
    torch.save({
        'model_state_dict': model.state_dict(),
    }, path)


def load_model(model, path):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


def main():
    # Model loading/creation logic
    load_choice = input("Would you like to load an existing model? (y/n): ").lower()
    model = None
    
    if load_choice == 'n':
        print("Generating a new model with default parameters...")
        model = Transformer(vocab_size, d_model, max_len, num_heads, num_layers)
        print("New model created!")
    else:   
        while True:
            model_name = input("Enter the model name (or GEN_NEW to create new): ")
            if model_name == "GEN_NEW":
                print("Generating a new model with default parameters...")
                model = Transformer(vocab_size, d_model, max_len, num_heads, num_layers)
                break
            try:
                model = Transformer(vocab_size, d_model, max_len, num_heads, num_layers)
                model = load_model(model, f'saved_models/{model_name}.pt')
                break
            except FileNotFoundError:
                print(f"Model {model_name} not found. Please try again.")

    data = datasetget()
    
    try:
        tokenizer = load_tokenizer('bpe_tokenizer.json')
    except FileNotFoundError:
        print("Tokenizer not found. Generating new tokeniser...")
        gen_vocab.main()
        tokenizer = load_tokenizer('bpe_tokenizer.json')

    print("Tokenizing data...")
    tokenized_data = []
    for text in data:
        if not text or len(text.strip()) == 0:
            continue
        try:
            encoded = tokenizer.encode(text)
            if len(encoded.ids) > 0:
                tokenized_data.append((encoded.ids, encoded.ids[1:] + [tokenizer.token_to_id("</s>")]))
        except Exception as e:
            print(f"Error tokenizing text: {e}")
            continue
    
    if not tokenized_data:
        raise ValueError("No valid tokenized sequences generated")
    
    print("Data tokenization complete! Number of samples:", len(tokenized_data))
    
    print("Batching Data...")
    # Set a reasonable max_len based on your data
    dataloader = CustomDataLoader(tokenized_data, batch_size=32, max_len=2048)
    print(f"Data batching complete! Number of batches: {len(dataloader)}, Samples Per Batch: {dataloader.batch_size}")
    print("Intiating optimizer and loss function...")
    optimiser = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    print("Optimizer and loss function initialized!")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model.to(device)
    #ask how maby epochs to train
    epochs = input("How many epochs to train? (default 10): ")
    try:
        epochs = int(epochs)
    except ValueError:
        print("Invalid input, using default 10 epochs...")
        epochs = 10  
    print("Starting training...")
    train(model, dataloader, optimiser, criterion, device, epochs)

    # Save model
    save_model(model, 'saved_models/transformer_model.pt')
    

if __name__ == "__main__":
    main()

