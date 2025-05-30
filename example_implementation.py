import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
from torch.utils.data import DataLoader

class PositionalEncoding(nn.Module):
    """
    Adds positional encoding to the input embeddings to give the model
    information about the sequence order.
    """
    def __init__(self, d_model, max_seq_length=4096):
        super().__init__()

        # Create positional encoding matrix
        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1) #unsqueezed to make same shape to allow for tensor multiplication?
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        """
        WHEN INDEXING TENSORS:
        tensor[1d_start:1d_end:1d_step, 2d_start:2d_end:2d_step, ...]

        IN THIS CASE:
        pe = [[7,8,9]
              [4,5,6]  
              [1,2,3]]

        torch.flatten(pe[:,1:2]) = [8,5,2]
        pe[:3,::2] = [[7,9]
                      [4,6]]
        """
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add batch dimension and register as buffer
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [batch_size, seq_length, d_model]
        Returns:
            Output tensor with positional encoding added
        """
        return x + self.pe[:, :x.size(1)]

class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism allowing the model to jointly attend to
    information from different representation subspaces.
    """
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear layers for Q, K, V projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Compute scaled dot-product attention.
        
        Args:
            Q, K, V: Query, Key, and Value matrices
            mask: Optional mask to prevent attention to certain positions
        """
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
            
        attn_probs = torch.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, V)
        return output
        
    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        
        # Linear projections and reshape for multi-head attention
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply scaled dot-product attention
        output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Reshape and apply output projection
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(output)

class TransformerBlock(nn.Module):
    """
    A single transformer block containing self-attention, feed-forward network,
    layer normalization, and residual connections.
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Self-attention with residual connection and layer norm
        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection and layer norm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x

class Transformer(nn.Module):
    """
    Complete transformer model for sequence-to-sequence tasks.
    """
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_seq_length, dropout=0.1):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length)
        
        # Stack of transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.output_layer = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Embed and add positional encoding
        x = self.embedding(x)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        
        # Pass through transformer blocks
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, mask)
            
        # Project to vocabulary size
        output = self.output_layer(x)
        return output

def train_transformer(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
    """
    Training loop for the transformer model.
    
    Args:
        model: Transformer model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        criterion: Loss function
        optimizer: Optimizer
        num_epochs: Number of training epochs
        device: Device to train on (cuda/cpu)
    """
    model.train()
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        total_train_loss = 0
        
        # Training phase
        for batch_idx, (input_seq, target_seq) in enumerate(train_loader):
            input_seq, target_seq = input_seq.to(device), target_seq.to(device)
            
            optimizer.zero_grad()
            output = model(input_seq)
            
            # Reshape output and target for loss calculation
            output = output.view(-1, output.size(-1))
            target_seq = target_seq.view(-1)
            
            loss = criterion(output, target_seq)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            total_train_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch: {epoch+1}, Batch: {batch_idx}, Loss: {loss.item():.4f}')
        
        avg_train_loss = total_train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for input_seq, target_seq in val_loader:
                input_seq, target_seq = input_seq.to(device), target_seq.to(device)
                output = model(input_seq)
                
                output = output.view(-1, output.size(-1))
                target_seq = target_seq.view(-1)
                
                loss = criterion(output, target_seq)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        
        print(f'Epoch {epoch+1} complete!')
        print(f'Average training loss: {avg_train_loss:.4f}')
        print(f'Average validation loss: {avg_val_loss:.4f}')
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_transformer.pth')
        
        model.train()

def test_transformer(model, test_loader, criterion, device):
    """
    Testing function for the transformer model.
    
    Args:
        model: Trained transformer model
        test_loader: DataLoader for test data
        criterion: Loss function
        device: Device to test on (cuda/cpu)
    """
    model.eval()
    total_test_loss = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for input_seq, target_seq in test_loader:
            input_seq, target_seq = input_seq.to(device), target_seq.to(device)
            output = model(input_seq)
            
            # Get predictions
            predictions = torch.argmax(output, dim=-1)
            
            # Calculate loss
            output = output.view(-1, output.size(-1))
            target_seq = target_seq.view(-1)
            loss = criterion(output, target_seq)
            
            total_test_loss += loss.item()
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(target_seq.cpu().numpy())
    
    avg_test_loss = total_test_loss / len(test_loader)
    accuracy = np.mean(np.array(all_predictions) == np.array(all_targets))
    
    print(f'Test Results:')
    print(f'Average test loss: {avg_test_loss:.4f}')
    print(f'Accuracy: {accuracy:.4f}')
    
    return avg_test_loss, accuracy

# Example usage:
def main():
    # Model hyperparameters
    vocab_size = 10000
    d_model = 512
    num_heads = 8
    num_layers = 6
    d_ff = 2048
    max_seq_length = 100
    dropout = 0.1
    
    # Training hyperparameters
    batch_size = 32
    num_epochs = 10
    learning_rate = 0.0001
    
    # Initialize model and move to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Transformer(vocab_size, d_model, num_heads, num_layers, d_ff, max_seq_length, dropout).to(device)
    
    # Initialize loss function and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 0 is padding token
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9)
    
    # Create dummy data loaders (replace with your actual data)
    train_loader = DataLoader([], batch_size=batch_size)
    val_loader = DataLoader([], batch_size=batch_size)
    test_loader = DataLoader([], batch_size=batch_size)
    
    # Train the model
    train_transformer(model, train_loader, val_loader, criterion, optimizer, num_epochs, device)
    
    # Test the model
    test_transformer(model, test_loader, criterion, device)

if __name__ == "__main__":
    main()
