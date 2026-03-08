from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticCache:

    def __init__(self, threshold=0.85):

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.cache = []

        self.threshold = threshold

        self.hit = 0
        self.miss = 0


    def search(self, query):

        q_embed = self.model.encode([query])

        best_score = 0
        best_match = None

        for entry in self.cache:

            score = cosine_similarity(q_embed, entry["embedding"])[0][0]

            if score > best_score:

                best_score = score
                best_match = entry

        if best_score >= self.threshold:

            self.hit += 1

            return True, best_match, best_score

        self.miss += 1

        return False, None, best_score


    def add(self, query, result, cluster):

        emb = self.model.encode([query])

        self.cache.append({
            "query": query,
            "embedding": emb,
            "result": result,
            "cluster": cluster
        })


    def stats(self):

        total = self.hit + self.miss

        return {
            "total_entries": len(self.cache),
            "hit_count": self.hit,
            "miss_count": self.miss,
            "hit_rate": self.hit / total if total else 0
        }


    def clear(self):

        self.cache = []

        self.hit = 0
        self.miss = 0