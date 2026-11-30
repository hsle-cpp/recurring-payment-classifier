"""Train and evaluate an account-disjoint, description-grouped recurrence model."""

import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import median

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from recurring.embeddings import MODEL_ID, MODEL_REVISION, encoder

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
FEATURES = ["count", "span", "median_gap", "gap_mad", "gap_max_deviation",
            "amount_cv", "amount_range", "day_spread", "text_length"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def key(text):
    return " ".join(re.findall(r"[a-z]+", text.casefold()))


def split_map(rows):
    mapping = {}
    for source in ("household", "misata"):
        identities = sorted({row["identity"] for row in rows if row["source"] == source},
                            key=lambda value: hashlib.sha256((source + ":" + value).encode()).hexdigest())
        n = len(identities)
        for index, identity in enumerate(identities):
            mapping[source, identity] = "train" if index < int(.7 * n) else "validation" if index < int(.85 * n) else "test"
    return mapping


def windows(rows, source):
    by_account = defaultdict(list)
    for row in rows:
        by_account[row[0]].append(row)
    for account, items in by_account.items():
        start = min(row[1] for row in items)
        for row in items:
            index = (row[1] - start).days // 120
            yield (source, account, index, row)


def input_rows():
    base = RAW / "household_budget_tiny"
    labels = {r["txn_id"]: r["rec_id"] for r in read(base / "ground_truth/transaction_labels.csv")}
    household = []
    for row in read(base / "data/transactions.csv"):
        amount = float(row["amount"])
        if amount < 0:
            household.append((row["account_id"], date.fromisoformat(row["posted_date"]),
                              row["descriptor"], -amount, labels[row["txn_id"]], row["user_id"]))
    yield from windows(household, "household")

    base = RAW / "misata_preview/us-bank-transactions-preview"
    misata = []
    for row in read(base / "transactions.csv"):
        amount = float(row["amount"])
        if amount < 0:
            misata.append((row["account_id"], date.fromisoformat(row["posted_date"]),
                           row["description"], -amount, row["stream_id"], row["customer_id"]))
    yield from windows(misata, "misata")


def features(items):
    ordered = sorted(items, key=lambda item: item[1])
    days = [item[1] for item in ordered]
    amounts = [item[3] for item in ordered]
    gaps = [(b - a).days for a, b in zip(days, days[1:])]
    typical_gap = median(gaps) if gaps else 0
    typical_amount = median(amounts)
    return [len(items), (days[-1] - days[0]).days, typical_gap,
            median(abs(g - typical_gap) for g in gaps) if gaps else 0,
            max((abs(g - typical_gap) for g in gaps), default=0),
            float(np.std(amounts)) / typical_amount if typical_amount else 0,
            (max(amounts) - min(amounts)) / typical_amount if typical_amount else 0,
            float(np.std([day.day for day in days])),
            len(key(items[0][2]))]


def build():
    groups = defaultdict(list)
    for source, account, window, row in input_rows():
        groups[(source, account, window, key(row[2]))].append(row)
    result = []
    for (source, account, window, description), items in groups.items():
        if not description:
            continue
        positive = sum(bool(item[4]) for item in items)
        result.append({"source": source, "account": account, "identity": items[0][5], "window": window,
                       "description": description, "items": items,
                       "features": features(items), "label": int(positive > len(items) / 2)})
    return result


def metrics(rows, probabilities, threshold):
    tp = fp = fn = tn = 0
    for row, probability in zip(rows, probabilities):
        predicted = probability >= threshold
        for item in row["items"]:
            actual = bool(item[4])
            tp += predicted and actual
            fp += predicted and not actual
            fn += not predicted and actual
            tn += not predicted and not actual
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": round(tp / (tp + fp), 4) if tp + fp else 0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0}


def ece(rows, probabilities):
    bins = defaultdict(list)
    for row, probability in zip(rows, probabilities):
        bins[min(int(probability * 10), 9)].append((row["label"], probability))
    return round(sum(len(pairs) / len(rows) * abs(
        np.mean([label for label, _ in pairs]) - np.mean([p for _, p in pairs]))
        for pairs in bins.values()), 4)


def raw_probabilities(rows, numeric_model, text_model, vectors):
    numeric = numeric_model.predict_proba([row["features"] for row in rows])[:, 1]
    text = text_model.predict_proba([vectors[row["description"]] for row in rows])[:, 1]
    return (numeric + text) / 2


def main():
    rows = build()
    assignment = split_map(rows)
    partitions = {name: [row for row in rows if assignment[row["source"], row["identity"]] == name]
                  for name in ("train", "validation", "test")}
    train = partitions["train"]
    model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, min_samples_leaf=25,
                                           random_state=42)
    model.fit([row["features"] for row in train], [row["label"] for row in train])
    names = sorted({row["description"] for row in rows})
    text_encoder = encoder()
    vectors = dict(zip(names, text_encoder.encode(names, batch_size=256,
                                                 show_progress_bar=False, normalize_embeddings=True)))
    text_model = LogisticRegression(max_iter=500, class_weight="balanced")
    text_model.fit([vectors[row["description"]] for row in train],
                   [row["label"] for row in train])
    validation = partitions["validation"]
    raw_validation = raw_probabilities(validation, model, text_model, vectors)
    calibration = IsotonicRegression(out_of_bounds="clip")
    calibration.fit(raw_validation, [row["label"] for row in validation])
    calibrated_validation = calibration.predict(raw_validation)
    eligible = [(t, metrics(validation, calibrated_validation, t)) for t in np.arange(.2, .91, .05)]
    acceptable = [(t, result) for t, result in eligible if result["precision"] >= .95]
    threshold = max(acceptable, key=lambda pair: pair[1]["recall"])[0] if acceptable else .9
    report = {"features": FEATURES, "model": "mean of numeric gradient boosting and frozen MiniLM embedding logistic probabilities",
              "embedding_model": MODEL_ID, "embedding_revision": MODEL_REVISION,
              "embedding_device": str(text_encoder.device),
              "split": "sha256-ranked customer/user identities, 70/15/15 per source",
              "window_days": 120, "validation_precision_floor": .95,
              "threshold": round(float(threshold), 3),
              "identities": {name: {source: len({r["identity"] for r in part if r["source"] == source})
                                    for source in ("household", "misata")}
                             for name, part in partitions.items()},
              "counts": {name: {source: sum(r["source"] == source for r in part)
                                for source in ("household", "misata")}
                         for name, part in partitions.items()}, "validation": {}}
    report["validation"] = metrics(validation, calibrated_validation, threshold)
    for source in ("household", "misata"):
        test = [row for row in partitions["test"] if row["source"] == source]
        probabilities = calibration.predict(raw_probabilities(test, model, text_model, vectors))
        report[source] = {**metrics(test, probabilities, threshold), "ece": ece(test, probabilities),
                          "groups": len(test), "positive_groups": sum(row["label"] for row in test)}
    (ROOT / "experiments/model_report.json").write_text(json.dumps(report, indent=2) + "\n")
    joblib.dump({"model": model, "text_model": text_model,
                 "calibration": calibration, "threshold": threshold,
                 "features": FEATURES}, ROOT / "experiments/recurrence_model.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
