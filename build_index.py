from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from dataset_loader import load_dataset

docs = load_dataset("20_newsgroups")

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(docs)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))

faiss.write_index(index, "news.index")

np.save("documents.npy", docs)

print("Vector DB built!")