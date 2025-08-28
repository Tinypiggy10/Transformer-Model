import json

def find_longest_items(json_path, x):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    vocab = data['model']['vocab']
    # Get items as (token, length) tuples
    items = [(token, len(token)) for token in vocab.keys()]
    # Sort by length descending
    items.sort(key=lambda t: t[1], reverse=True)
    # Return the top x
    return items[:x]

# Example usage:
longest = find_longest_items('tokenizers/bpe_tokenizer.json', 100)
for token, length in longest:
    #print(f"'{token}': {length}")
    print(length, end=', ')
