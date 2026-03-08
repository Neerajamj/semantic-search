from sklearn.mixture import GaussianMixture
import numpy as np

embeddings = np.load("embeddings.npy")

clusters = 12

gmm = GaussianMixture(
    n_components=clusters,
    random_state=42
)

gmm.fit(embeddings)

probs = gmm.predict_proba(embeddings)

np.save("cluster_probs.npy", probs)

print("Fuzzy clustering complete")