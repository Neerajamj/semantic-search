import os

def load_dataset(path):

    docs = []

    for root, dirs, files in os.walk(path):
        for file in files:

            file_path = os.path.join(root, file)

            with open(file_path, 'r', errors='ignore') as f:
                text = f.read()

                docs.append(text)

    return docs