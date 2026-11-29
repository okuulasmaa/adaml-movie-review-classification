from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import umap
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

ds = load_dataset("PolyAI/banking77")
names = ds["train"].features["label"].names
df = ds["train"].to_pandas()
df["intent"] = df["label"].map(lambda i: names[i])

counts = df["intent"].value_counts()

df["n_words"] = df["text"].str.split().str.len()
model = SentenceTransformer("all-MiniLM-L6-v2")
X = model.encode(df["text"].tolist(), batch_size=128, show_progress_bar=True)

emb = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(X)

fig, ax = plt.subplots(figsize=(12, 10))
ax.scatter(emb[:, 0], emb[:, 1], c=df["label"], cmap="nipy_spectral", s=4)

for i, n in enumerate(names):
    cx, cy = emb[df["label"] == i].mean(axis=0)
    ax.text(cx, cy, n, fontsize=6, ha="center")

fig.tight_layout()
plt.show()

# histogram
plt.figure(figsize=(8, 4))
df["n_words"].plot.hist(bins=40)
plt.xlabel("Words per query")
plt.tight_layout()
plt.show()

