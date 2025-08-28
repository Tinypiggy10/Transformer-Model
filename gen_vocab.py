import tokenizers
import os
import csv
import random
#from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors

class BPE:
    def __init__(self, vocab_size=50257, min_frequency=5):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE())
        self.special_tokens=["<unk>", "<pad>", "<s>", "</s>", "<mask>", #general tokens
        '|<summarize>|', '|</summarize>|', #summary tokens
        "<speaker1>", "<speaker2>", #speaker tokens
        "<neutral>", "<happy>", "<sad>", "<angry>", "<afraid>", "<confused>", "<surprised>", "<disgusted>", #emotion tokens
        "<hopeful>", "<guilty>", "<ashamed>", "<proud>", "<grateful>", "<frustrated>", "<jealous>",
        "<anxious>", "<excited>", "<lonely>", "<hurt>", "<embarrassed>", "<calm>", "<sympathetic>", "<comforting>",
        "<empathetic>", "<encouraging>", "<loving>", "<bored>", "<overwhelmed>", "<dismissive>", "<playful>",
        "<sarcastic>", "<curious>", "<confident>", "<optimistic>", "<pessimistic>", "<indifferent>", "<nostalgic>"
        ]
        self.trainer = tokenizers.trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            special_tokens=self.special_tokens
        )
        self.tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
        self.tokenizer.post_processor = tokenizers.processors.ByteLevel()
        self.tokenizer.enable_padding()

def main():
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
                cols = input("Useful Columns for " + file + " (x,y,z): ")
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

    BPE_tokenizer = BPE()
    BPE_tokenizer.tokenizer.train_from_iterator(corpus, trainer=BPE_tokenizer.trainer)
    print("Vocabulary size:", BPE_tokenizer.tokenizer.get_vocab_size())
    for item in BPE_tokenizer.tokenizer.get_vocab().items():
        if random.randint(0,1000) == 333:
            print(item)
    for special_token in BPE_tokenizer.special_tokens:
        encoded = BPE_tokenizer.tokenizer.encode(special_token)
        print(f"{special_token}: {encoded.tokens}")
    # Save the tokenizer to a file
    filename = input("Enter Save File Name (default 'bpe_tokenizer'): ")
    if not filename:
        filename = "bpe_tokenizer"
    if not filename.endswith('.json'):
        filename = filename+".json"
    save_path = f'tokenizers/{filename}'
    save_dir = os.path.dirname(save_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)  # Create the directory if it doesn't exist
    BPE_tokenizer.tokenizer.save(save_path)  # Save the tokenizer to the specified path
    return filename


if __name__ == "__main__":
    main()


