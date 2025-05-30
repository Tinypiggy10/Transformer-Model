import torch, os
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
import matplotlib as plt
from torch.utils.data import DataLoader

#parameters
vocab_size = 50257
d_model = 1024
max_len = 2048
num_heads = 16

class Embedding(nn.Module):  # Correct inheritance
    def __init__(self, vocab_size=50257, d_model=1024):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x)

class Positional_Encoding(nn.Module):  # Correct inheritance
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        self.encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        self.encoding[:, 0::2] = torch.sin(position * div_term)
        self.encoding[:, 1::2] = torch.cos(position * div_term)
        self.encoding = self.encoding.unsqueeze(0)

    def forward(self, x):
        return x + self.encoding[:, :x.size(1)]

class Multi_Head_Attention(nn.Module):  # Correct inheritance
    def __init__(self, d_model, num_heads=16):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        self.qkv_linear = nn.Linear(d_model, d_model * 3)
        self.out_linear = nn.Linear(d_model, d_model)  # Maps concatenated heads back to d_model
    
    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        qkv = self.qkv_linear(x)  # Shape: (batch_size, seq_len, d_model * 3)
        q, k, v = torch.chunk(qkv, 3, dim=-1)  # Split into query, key, value tensors

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # Shape: (batch_size, num_heads, seq_len, head_dim)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # Shape: (batch_size, num_heads, seq_len, seq_len)
        attention = torch.softmax(scores, dim=-1)
        weighted_values = torch.matmul(attention, v)  # Shape: (batch_size, num_heads, seq_len, head_dim)

        # Concatenate heads and project back to d_model
        weighted_values = weighted_values.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)  # Shape: (batch_size, seq_len, d_model)
        return self.out_linear(weighted_values)  # Shape: (batch_size, seq_len, d_model)

class Transformer_Block(nn.Module):  # Correct inheritance
    def __init__(self, d_model=1024, num_heads=16):
        super().__init__()
        self.attention = Multi_Head_Attention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, x):
        attn_output = self.attention(x)
        x = self.norm1(x + attn_output)  # Residual connection and layer normalization
        ffn_output = self.ffn(x)
        return self.norm2(x + ffn_output)  # Another residual connection and layer normalization

class Transformer(nn.Module):  # Correct inheritance
    def __init__(self, vocab_size=50257, d_model=1024, max_len=2048, num_heads=16, num_layers=12):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.positional_encoding = Positional_Encoding(d_model, max_len)
        self.transformer_blocks = nn.ModuleList([Transformer_Block(d_model, num_heads) for _ in range(num_layers)])
        self.output_layer = nn.Linear(d_model, vocab_size)  # Projects final token to vocab size

    def forward(self, x):
        x = self.embedding(x)
        x = self.positional_encoding(x)
        for block in self.transformer_blocks:
            x = block(x)
        return self.output_layer(x[:, -1, :])  # Project only the last vector (final token) to vocab size

def sample_token(logits, k=5, temp=1.0):  # Renamed for clarity
    top_k_logits, top_k_indices = torch.topk(logits, k)  # Get top-K logits and their indices
    scaled_logits = top_k_logits / temp  # Scale logits by temperature
    probabilities = torch.softmax(scaled_logits, dim=-1)  # Convert scaled logits to probabilities
    sampled_index = torch.multinomial(probabilities, num_samples=1).item()  # Sample from top-K probabilities
    return top_k_indices[sampled_index]  # Return the index of the sampled token

class CustomDataLoader:
    def __init__(self, data, batch_size=32):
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

def main():
    # Example usage
    model = Transformer(vocab_size, d_model, max_len, num_heads)
    data = [(np.random.randint(0, vocab_size, max_len), np.random.randint(0, vocab_size, max_len)) for _ in range(1000)]
    dataloader = CustomDataLoader(data, batch_size=32)
    optimiser = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(model, dataloader, optimiser, criterion, device, epochs=10)

if __name__ == "__main__":
    main()