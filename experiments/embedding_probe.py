"""Compare frozen CUDA MiniLM text features with the lexical text branch."""

import csv
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from experiments.train_recurrence import build, key, split_map

rows = build()
assignment = split_map(rows)
train = [row for row in rows if assignment[row["source"], row["identity"]] == "train"]
validation = [
    row for row in rows if assignment[row["source"], row["identity"]] == "validation"
]
sample_path = Path("prototype/sample_labels.csv")
with sample_path.open(newline="", encoding="utf-8-sig") as source:
    labels = {key(row["merchant"]): row["recurring"] for row in csv.DictReader(source)}
names = sorted({row["description"] for row in train + validation} | set(labels))
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
matrix = encoder.encode(
    names, batch_size=256, show_progress_bar=False, normalize_embeddings=True
)
vectors = dict(zip(names, matrix))
model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(
    [vectors[row["description"]] for row in train], [row["label"] for row in train]
)
for source in ("household", "misata"):
    subset = [row for row in validation if row["source"] == source]
    probabilities = model.predict_proba(
        [vectors[row["description"]] for row in subset]
    )[:, 1]
    print(
        source,
        "positive mean",
        round(probabilities[[r["label"] == 1 for r in subset]].mean(), 3),
        "negative mean",
        round(probabilities[[r["label"] == 0 for r in subset]].mean(), 3),
    )
for merchant, label in labels.items():
    probability = model.predict_proba([vectors[merchant]])[0, 1]
    print(merchant, label, round(float(probability), 3))
