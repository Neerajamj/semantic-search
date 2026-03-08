from fastapi import FastAPI
from pydantic import BaseModel

from semantic_cache import SemanticCache

app = FastAPI()

cache = SemanticCache()


class Query(BaseModel):

    query: str


@app.post("/query")

def search(query: Query):

    hit, match, score = cache.search(query.query)

    if hit:

        return {
            "query": query.query,
            "cache_hit": True,
            "matched_query": match["query"],
            "similarity_score": score,
            "result": match["result"],
            "dominant_cluster": match["cluster"]
        }

    result = "Example semantic search result"

    cluster = 0

    cache.add(query.query, result, cluster)

    return {
        "query": query.query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": score,
        "result": result,
        "dominant_cluster": cluster
    }


@app.get("/cache/stats")

def stats():

    return cache.stats()


@app.delete("/cache")

def clear():

    cache.clear()

    return {"message": "Cache cleared"}