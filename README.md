# Semantic Search System - 20 Newsgroups

## Architecture

Embedding model: sentence-transformers (MiniLM)

Vector database: FAISS

Clustering: Gaussian Mixture Models

Cache: Custom semantic cache using cosine similarity

API: FastAPI


## Running the Project

Create environment

python -m venv venv

Install dependencies

pip install -r requirements.txt

Run API

python -m uvicorn main:app --reload