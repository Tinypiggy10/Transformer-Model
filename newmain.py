import torch
import os
import csv
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
from transformer import Transformer

#parameters
vocab_size = 50257
d_model = 1024
max_len = 2048
num_heads = 16

class CustomDataLoader:
    def __init__(self, data = list, batch_size=32):
        self.data = data
        self.batch_size = batch_size
        self.num_batches = math.ceil(len(data) / batch_size)

    def __iter__(self):
        for i in range(self.num_batches):
            batch = self.data[i * self.batch_size:(i + 1) * self.batch_size]
            inputs = torch.tensor([item[0] for item in batch], dtype=torch.long)
            targets = torch.tensor([item[1] for item in batch], dtype=torch.long)
            yield inputs, targets

    def __len__(self):
        return self.num_batches
    

def datasetget():
    corpus = []
    datasets_path = 'datasets'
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
                cols = input("Useful Rows for " + file + " (x,y,z): ")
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


def train(model, dataloader, optimizer, criterion, device, epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            inputs, targets = batch
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f'Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(dataloader)}')


def sample_token(logits, k=5, temp=1.0):
    top_k_logits, top_k_indices = torch.topk(logits, k)  # Get top-K logits and their indices
    scaled_logits = top_k_logits / temp  # Scale logits by temperature
    probabilities = torch.softmax(scaled_logits, dim=-1)  # Convert scaled logits to probabilities
    sampled_index = torch.multinomial(probabilities, num_samples=1).item()  # Sample from top-K probabilities
    return top_k_indices[sampled_index]  # Return the index of the sampled token


def main():
    # Example usage
    model = Transformer(vocab_size, d_model, max_len, num_heads)
    data = datasetget()
    dataloader = CustomDataLoader(data, batch_size=32)
    optimiser = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(model, dataloader, optimiser, criterion, device, epochs=10)

if __name__ == "__main__":
    main()