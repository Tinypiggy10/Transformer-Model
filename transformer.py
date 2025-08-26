import torch
import torch.nn as nn
import math

class Embedding(nn.Module):  # Correct inheritance
    def __init__(self, vocab_size=50257, d_model=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x)

class Positional_Encoding(nn.Module):  # Correct inheritance
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term)
        encoding = encoding.unsqueeze(0)

        self.register_buffer('encoding', encoding)

    def forward(self, x):
        return x + self.encoding[:, :x.size(1)]

class Multi_Head_Attention(nn.Module):  # Correct inheritance
    def __init__(self, d_model=256, num_heads=8, max_len=2048, dropout=0.1):
        super().__init__()
        print(f"123789 params, d_model, num_head, max_len, dropout:{d_model, num_heads, max_len, dropout}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        self.qkv_linear = nn.Linear(d_model, d_model * 3)
        self.out_linear = nn.Linear(d_model, d_model)  # Maps concatenated heads back to d_model

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

        causal_mask = torch.tril(torch.ones(max_len, max_len))
        self.register_buffer('causal_mask', causal_mask)
    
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
        mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(mask == 0, float('-inf'))
        attention = torch.softmax(scores, dim=-1)
        attention = self.attention_dropout(attention)  # Apply dropout to attention weights
        weighted_values = torch.matmul(attention, v)  # Shape: (batch_size, num_heads, seq_len, head_dim)

        # Concatenate heads and project back to d_model
        weighted_values = weighted_values.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)  # Shape: (batch_size, seq_len, d_model)
        linear_out = self.out_linear(weighted_values)
        return self.output_dropout(linear_out)

class Transformer_Block(nn.Module):  # Correct inheritance
    def __init__(self, d_model=256,num_heads=8, max_len=2048, dropout=0.1):
        super().__init__()
        self.attention = Multi_Head_Attention(d_model, num_heads, max_len, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        attn_output = self.attention(x)
        x = self.norm1(x + attn_output)  # Residual connection and layer normalization
        ffn_output = self.ffn(x)
        return self.norm2(x + ffn_output)  # Another residual connection and layer normalization

class Transformer(nn.Module):  # Correct inheritance
    def __init__(self, vocab_size=50257, d_model=256, max_len=2048, num_heads=8, num_layers=8, dropout=0.1):
        super().__init__()
        print("initializing embedding table...")
        self.embedding = Embedding(vocab_size, d_model)
        print("initializing positional encoding...")
        self.positional_encoding = Positional_Encoding(d_model, max_len)
        print("initializing transformer blocks...")
        self.transformer_blocks = nn.ModuleList([Transformer_Block(d_model, num_heads, max_len, dropout) for _ in range(num_layers)])
        print("initializing output layer...")
        self.output_layer = nn.Linear(d_model, vocab_size)  # Projects a token to vocab size

    def forward(self, x):
        x = self.embedding(x)
        x = self.positional_encoding(x)
        for block in self.transformer_blocks:
            x = block(x)
        return self.output_layer(x)  # Project to vocab size
        #return self.output_layer(x[:, -1, :])  # Project only the last vector (final token) to vocab size