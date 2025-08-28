import torch
import os
import csv
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import math
import tokenizers
from transformer import Transformer
import gen_vocab
import time
import sys
import select
import signal
import shutil


class TextDataset:
    def __init__(self, data, tokenizer, max_len=2048):
        self.data = [text for text in data if text and len(text.strip()) > 0]
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.eos_token_id = tokenizer.token_to_id("</s>") #specify end of sequence token

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]
        try:
            encoded = self.tokenizer.encode(text) #turn text int tokens
            if len(encoded.ids) == 0:
                raise ValueError("Empty encoding")
            tokens = encoded.ids[:self.max_len-1] + [self.eos_token_id] #cut down to max length and add eos token
            input_ids = tokens[:-1]
            target_ids = tokens[1:]
            return input_ids, target_ids
        except Exception as e:
            #Return a dummy sequence if error
            print("Error encoding text at index", idx, ":", e)
            return [0]*self.max_len, [0]*self.max_len
    

def load_tokenizer(path):
    path = os.path.join('tokenizers', path)  #Join given path to directory
    print(f"Loading tokenizer from {path}...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Tokenizer file not found at {path}")
    else:
        print("Tokenizer loaded successfully!")
        return tokenizers.Tokenizer.from_file(path)
    

def datasetget():
    corpus = []
    datasets_path = 'datasets'
    
    #Create directory if it don't exist
    os.makedirs(datasets_path, exist_ok=True)
    
    #Check if directory contains any CSV files
    if not any(file.endswith('.csv') for file in os.listdir(datasets_path)):
        print("\nNo CSV files found in datasets directory. Ensure dataset files are in the correct folder.")
        sys.exit(1)

    for file in os.listdir(os.path.join(datasets_path)):
        if file.endswith('.csv'):
            csvfile = os.path.join(datasets_path, file)
            print(f"Loading {file}...")
            with open(csvfile, 'r') as csvfile:
                reader = csv.reader(csvfile) #Divide CSV file into rows
                rows = list(reader)  #Store all rows in a list
                lines = len(rows)  #Count the number of rows
                print(str(lines) + " rows in " + str(file))
                limit_percentage = input("Portion of dataset to use (<= 1.0): ")
                try:
                    limit = int(lines * float(limit_percentage))  #Convert percentage to value
                except ValueError:
                    print("Invalid input for limit percentage. Skipping Dataset...") #Skip if invalid input
                    limit = 0
                if limit > 0:
                    cols = input("Useful Columns for " + file + " (1,2,5...): ")
                    for counter, row in enumerate(rows):  #for each row...
                        if counter >= limit:
                            break
                        try:
                            for col in cols.split(','):
                                corpus.append(row[int(col)])  #Flatten rows into strings and add to corpus
                        except ValueError:
                            print("ValueError: Row " + str(counter) + " does not have enough columns.")
                            continue
                        except IndexError:
                            print("IndexError: Row " + str(counter) + "does not have enough columns.")
                            continue
    return corpus


def collate_fn(batch):
    #Filter out dummy sequences
    batch = [item for item in batch if item[0] and len(item[0]) > 0]
    if not batch:
        return torch.empty(0), torch.empty(0)
    max_len = min(max(len(item[0]) for item in batch), 1024)
    padded_inputs = [item[0][:max_len] + [0]*(max_len - len(item[0])) for item in batch]
    padded_targets = [item[1][:max_len] + [0]*(max_len - len(item[1])) for item in batch]
    inputs = torch.tensor(padded_inputs, dtype=torch.long)
    targets = torch.tensor(padded_targets, dtype=torch.long)
    return inputs, targets


def format_time(seconds):
    #Convert seconds to days, hours, minutes, seconds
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

def get_adaptive_lr(current_loss, base_lr=0.001, min_lr=1e-5, max_lr=1e-2):
    #Calculate adaptive learning rate based on current loss.
    #Uses sigmoid to ensure smooth transitions and bound the output.

    #Scale loss using log
    scaled_loss = math.log1p(current_loss)
    #Inverse relationship: higher loss = lower learning rate
    lr = base_lr / (1 + scaled_loss)
    #Enforce boundaries to prevent exploding learning rate
    return max(min_lr, min(lr, max_lr))


def check_for_interrupt():
    if select.select([sys.stdin], [], [], 0.0)[0]:
        command = sys.stdin.readline().strip() #read for user input
        if command == "PAUSE": #if user typed PAUSE:
            pausetime = time.time()
            input("\n\nTraining paused. Press Enter to continue...")
            pause_duration = time.time() - pausetime
            return False, pause_duration
        elif command == "BREAK": #if usper typed BREAK
            print("Break command received. Stopping training...") 
            return True, 0
    return False, None

def autosave(model, optimizer, model_name):
    yr,mon,day,hr,min,sec,_,_,_ = time.localtime()
    save_dir = os.path.join('saved_models', f'a_save_{model_name}')
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'({day}-{mon}-{yr}_{hr}-{min}-{sec}).pt')
    save_model(model, optimizer, save_path)
    print(f'\nAutosave completed to: {save_path}')

def train(model, dataloader, optimizer, criterion, device, epochs=10, model_name='new_model'):
    model.train()
    training_start_time = time.time()
    last_autosave_time = time.time()
    autosave_interval = 300  #Autosave every 300 seconds (5min)
    total_pause_time = 0
    print("\nTraining Started!")
    print(f"Autosaving every {format_time(autosave_interval)}")
    print("Type 'BREAK' to stop training or 'PAUSE' to pause training.")

    #Track best loss for learning rate adaptation
    best_loss = float('inf')
    current_lr = 0.001  #Initial learning rate
    sys.stdin.flush()
    try:
        for epoch in range(epochs):
            total_loss = 0
            epoch_start_time = time.time() #track epoch time
            
            for batch_idx, batch in enumerate(dataloader):
                current_time = time.time()
                if current_time - last_autosave_time >= autosave_interval:
                    autosave(model, optimizer, model_name)
                    last_autosave_time = current_time

                #Check for break or pause commands
                should_break, pause_duration = check_for_interrupt()
                if pause_duration is not None:
                    print(f"\nTraining paused for {format_time(pause_duration)}")
                    total_pause_time += pause_duration
                if should_break:
                    print("\nBreaking from training loop...")
                    return
                sys.stdin.flush()   
                    
                batch_start_time = time.time()
                inputs, targets = batch
                if inputs.size(0) == 0 or inputs.size(1) == 0:
                    print(f"Skipping empty batch {batch_idx}")
                    continue
                
                inputs, targets = inputs.to(device), targets.to(device)

                optimizer.zero_grad()
        
                try:
                    #Forward pass
                    outputs = model(inputs)  #Output shape - [batch_size, seq_len, vocab_size]

                    #Reshape outputs and targets for loss calculation
                    outputs = outputs.view(-1, outputs.size(-1))  #Shape - [batch_size * seq_len, vocab_size]
                    targets = targets.view(-1)  #Shape - [batch_size * seq_len]

                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

                    #Batch Summary prints
                    print(f"\n\nCurrent Epoch: [{epoch + 1}/{epochs}]")
                    print(f"Batches Completed: [{batch_idx + 1}/{len(dataloader)}]")
                    print("Batch Loss:", loss.item())
                    print(f"Average Batch Loss: {total_loss / (batch_idx + 1):.4f}")
                    print(f"Batch Time: {format_time(time.time() - batch_start_time)}")
                    
                    #Calculate active training time (excluding pauses) for this epoch and total
                    active_epoch_time = time.time() - epoch_start_time - total_pause_time
                    active_total_time = time.time() - training_start_time - total_pause_time
                    
                    #Calculate rates based on active time only
                    avg_batch_time = active_epoch_time / (batch_idx + 1)
                    avg_total_batch_time = active_total_time / (epoch * len(dataloader) + batch_idx + 1)
                    
                    #print running and projected times
                    print(f"Average Batch Time: {format_time(avg_batch_time)}")
                    print(f"Running Epoch Time: {format_time(active_epoch_time)}")
                    print(f"Projected Epoch Time Remaining: {format_time(avg_batch_time * (len(dataloader) - batch_idx - 1))}")
                    print(f"Running Training Time: {format_time(active_total_time)}")
                    print(f'Projected Total Time Remaining: {format_time(avg_total_batch_time * (epochs * len(dataloader) - (epoch * len(dataloader) + batch_idx + 1)))}')
                    print(f"Current Learning Rate: {current_lr:.6f}")
        

                except Exception as e:
                    print(f"ERROR OCCURED: Batch {batch_idx} shapes - outputs: {outputs.shape}, targets: {targets.shape}")
                    print(f"Error in batch {batch_idx}: {e}")
                    continue

            #Calculate average loss for the epoch
            avg_loss = total_loss / len(dataloader)
            
            #Update learning rate based on average epoch loss
            current_lr = get_adaptive_lr(avg_loss)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
                
            #Epoch summary prints
            print(f'\n\n\nEpoch [{epoch + 1}/{epochs}]')
            print(f'Average Loss: {avg_loss:.4f}')
            print(f'Next Learning Rate: {current_lr:.6f}')
            print(f'Epoch Time: {format_time(time.time() - epoch_start_time - total_pause_time)}')
            print(f'Average Batch Time: {format_time((time.time() - epoch_start_time - total_pause_time) / len(dataloader))}')
            print(f'Average epoch time: {format_time((time.time() - training_start_time - total_pause_time) / (epoch + 1))}')
            print(f'Running Training Time: {format_time(time.time() - training_start_time - total_pause_time)}')
            print("Type 'BREAK' to stop training and save the model")
            print('-' * 50)
    #catch exceptions
    except Exception as e:
        print("Error during training:",e)
        print("Initiating emergency exit...")
        emergency_exit(None,None,model,optimizer,manual=True)




def sample_token(logits, k=5, temp=1.0):
    top_k_logits, top_k_indices = torch.topk(logits, k)  #Get top k logits and their indices
    scaled_logits = top_k_logits / temp  #Scale logits by temperature
    probabilities = torch.softmax(scaled_logits, dim=-1)  #Convert logits to probabilities
    sampled_index = torch.multinomial(probabilities, num_samples=1).item()  #Sample from probabilities
    return top_k_indices[sampled_index]  #Return the index of the token


def save_model(model, optimizer, path):
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)


def load_model(model, optimizer, path):
    checkpoint = torch.load(path, weights_only=True) #load model given shape and file
    model.load_state_dict(checkpoint['model_state_dict'])
    if 'optimizer_state_dict' in checkpoint: #check for optimizer state
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("Optimizer state loaded successfully!")
        except Exception as e:
            print(f"Warning: Could not load optimizer state: {e}")
            print("Continuing with fresh optimizer...")
    else:
        print("No optimizer state found in checkpoint. Using fresh optimizer...")
    return model, optimizer


def emergency_exit(sig, frame, model, optimiser, manual=False):
    try:
        if manual == False:
            print(f'\nReceived signal {sig}. Saving model before exit...')
        yr,mon,day,hr,min,sec,_,_,_ = time.localtime()
        datetime = str(f"{day}-{mon}-{yr}_{hr}-{min}-{sec}")
        save_path = os.path.join('saved_models','e_saves', 'e_save'+datetime+'.pt')
        os.makedirs('saved_models/e_saves', exist_ok=True)
        save_model(model, optimiser, save_path)
        print(f'Emergency save completed to: {save_path}')
        sys.exit(0)
    except Exception as e:
        print("Error during emergency save:", e)


def main():
    #model parameters
    vocab_size = 50257
    d_model = 256
    max_len = 1024
    num_heads = 8
    num_layers = 8
    max_len = 2048

    #choose new or load model
    load_choice = input("Would you like to load an existing model? (y/n): ").lower()
    model = None
    optimiser = None
    
    if load_choice == 'n':
        #load new model
        print("Generating a new model with default parameters...")
        model = Transformer(vocab_size, d_model, max_len, num_heads, num_layers)
        print("New model created!")
        model_name = 'new_model'
    else:   
        while True:
            model_name = input("Enter the model name (Default 'main_model', GEN_NEW for new): ") #get user input for model name
            if not model_name: #if empty, default to 'main_model'
                model_name = 'main_model'
            if model_name == "GEN_NEW":
                print("Generating a new model with default parameters...")
                model = Transformer(vocab_size, d_model, max_len, num_heads, num_layers)
                model_name = 'new_model'
                print("New model created!")
                break
            try:
                model = Transformer(vocab_size, d_model, max_len, num_heads, num_layers) #define model shape
                optimiser = optim.Adam(model.parameters(), lr=0.001)
                if not model_name.endswith('.pt'):
                    model_name += '.pt'
                model, optimiser = load_model(model, optimiser, f'saved_models/{model_name}')
                break
            except FileNotFoundError:
                print(f"Model {model_name} not found. Please try again.")
            except Exception as e:
                print(f"Error loading model: {e}")
                continue

    #Initialize optimizer if none
    if optimiser is None:
        print("Initializing new optimizer...")
        optimiser = optim.Adam(model.parameters(), lr=0.001)

    data = datasetget()
    tokenizer_name = input("Enter the tokenizer name (default 'bpe_tokenizer): ") #user input for tokenizer
    if tokenizer_name == "": #default to 'bpe_tokenizer'
        tokenizer_name = 'bpe_tokenizer'
    try:
        if not tokenizer_name.endswith('.json'):
            tokenizer_name = tokenizer_name+".json"
        tokenizer = load_tokenizer(tokenizer_name)
    except FileNotFoundError:
        print("Tokenizer not found. Generating new tokenizer...")
        tokenizer_name = gen_vocab.main()
        tokenizer = load_tokenizer(tokenizer_name)

    print("Preparing dataset...")
    dataset = TextDataset(data, tokenizer, max_len=max_len)
    
    try:
        if len(dataset) == 0:
            raise ValueError("Dataset is empty. Please check your data files")
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
        print(f"Data batching complete! Number of batches: {len(dataloader)}, Samples Per Batch: {dataloader.batch_size}")
        print("Intiating optimizer and loss function...")
    except Exception as e:
        print("Error creating data loader:", e)
        sys.exit(1)

    optimiser = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    print("Optimizer and loss function initialized!")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model.to(device)
    #ask how many epochs to train
    epochs = input("How many epochs to train? (default 10): ")
    try:
        epochs = int(epochs)
    except ValueError:
        print("Invalid input, using default 10 epochs...")
        epochs = 10  
    #Register signal handlers with bound arguments
    signal.signal(signal.SIGINT, lambda sig, frame: emergency_exit(sig, frame, model, optimiser))
    signal.signal(signal.SIGTERM, lambda sig, frame: emergency_exit(sig, frame, model, optimiser))
    signal.signal(signal.SIGABRT, lambda sig, frame: emergency_exit(sig, frame, model, optimiser))
    signal.signal(signal.SIGQUIT, lambda sig, frame: emergency_exit(sig, frame, model, optimiser))
    print("Starting training...")
    train(model, dataloader, optimiser, criterion, device, epochs, model_name=model_name)

    #Save the model
    print("\n\nTraining complete! Would you like to save the model? (y/n): ")
    save_choice = input().lower()
    if save_choice != 'n':
        model_name = input("Enter a name for the saved model (default: main_model): ").strip()
        if not model_name:
            model_name = 'main_model'
        if not model_name.endswith('.pt'):
            model_name += '.pt'
        
        save_path = os.path.join('saved_models', model_name)
        #Ensure the directory exists
        os.makedirs('saved_models', exist_ok=True)
        print(f"Saving model and optimizer state to {save_path}...")
        save_model(model, optimiser, save_path)
        print(f"Model and optimizer state saved as: {save_path}")
    else:
        print("Model not saved.")

if __name__ == "__main__":
    main()

