import os
import pandas as pd

def preprocess_llm_dataset(csv_file, replacements):
    # Load the CSV file
    df = pd.read_csv(csv_file)

    # Iteratively replace terms as specified in replacements
    for old, new in replacements:
        df = df.applymap(lambda x: str(x).replace(old, new))

    # Overwrite the original file
    df.to_csv(csv_file, index=False)
    print(f"Processed file saved as {csv_file}")

if __name__ == "__main__":
    # Prompt for filename and ensure it's in the datasets folder with .csv suffix
    filename = input("Enter the CSV filename (without or with .csv): ").strip()
    if not filename.endswith('.csv'):
        filename += '.csv'
    csv_file = os.path.join('datasets', filename)

    # Collect replacement pairs
    replacements = []
    while True:
        old = input("Enter the term to replace (leave blank to finish): ").strip()
        if not old:
            break
        new = input(f"Enter the replacement for '{old}': ").strip()
        replacements.append((old, new))

    if replacements:
        preprocess_llm_dataset(csv_file, replacements)
    else:
        print("No replacements specified. Exiting.")