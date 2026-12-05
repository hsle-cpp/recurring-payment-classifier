"""Probe whether merchant text alone transfers beyond the training generators."""

import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.train_recurrence import build, key, split_map

rows = build()
assignment = split_map(rows)
train = [row for row in rows if assignment[row["source"], row["identity"]] == "train"]
validation = [
    row for row in rows if assignment[row["source"], row["identity"]] == "validation"
]
vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3)
x_train = vectorizer.fit_transform(row["description"] for row in train)
model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(x_train, [row["label"] for row in train])

for source in ("household", "misata"):
    subset = [row for row in validation if row["source"] == source]
    probabilities = model.predict_proba(
        vectorizer.transform(row["description"] for row in subset)
    )[:, 1]
    print(
        source,
        "positive mean",
        probabilities[[r["label"] == 1 for r in subset]].mean(),
        "negative mean",
        probabilities[[r["label"] == 0 for r in subset]].mean(),
    )

sample = Path("prototype/sample_labels.csv")
with sample.open(newline="", encoding="utf-8-sig") as source:
    labels = {key(row["merchant"]): row["recurring"] for row in csv.DictReader(source)}
probabilities = model.predict_proba(vectorizer.transform(labels))[:, 1]
for merchant, probability in zip(labels, probabilities):
    print(merchant, labels[merchant], round(float(probability), 3))
