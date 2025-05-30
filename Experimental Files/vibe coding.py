import os

# Construct the file path
file_path = os.path.join('Experimental Files','datasets', 'hugface.csv')

# Open the file and print the first 10 lines
with open(file_path, 'r') as file:
    for i, line in enumerate(file):
        if i >= 10:  # Stop after printing 10 lines
            break
        print(line.strip())
        print(len(line))
        print('')