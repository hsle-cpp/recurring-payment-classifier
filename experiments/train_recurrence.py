"""Train and evaluate an account-disjoint, description-grouped recurrence model."""

import csv
import hashlib
import itertools
import json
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
from recurring.features import FEATURES, features, key, payment_description
from recurring.scoring import (
    combine_probabilities,
    eligible_candidate,
    numeric_probabilities,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
SOURCES = ("household", "misata", "synthetic_bank")
RECURRING_SUBCATEGORIES = {
    "rent",
    "loyer",
    "auto_loan",
    "mortgage",
    "credit_immobilier",
    "credit_auto",
    "consumer_loan",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def split_map(rows):
    """Keep every account for one identity in the same deterministic split."""
    mapping = {}
    for source in SOURCES:
        identities = sorted(
            {row["identity"] for row in rows if row["source"] == source},
            key=lambda value: hashlib.sha256(
                (source + ":" + value).encode()
            ).hexdigest(),
        )
        n = len(identities)
        for index, identity in enumerate(identities):
            if index < int(0.7 * n):
                partition = "train"
            elif index < int(0.85 * n):
                partition = "validation"
            else:
                partition = "test"
            mapping[source, identity] = partition
    return mapping


def windows(rows, source):
    """Group each account into consecutive 120-day training windows."""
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
    labels = {
        r["txn_id"]: r["rec_id"]
        for r in read(base / "ground_truth/transaction_labels.csv")
    }
    household = []
    for row in read(base / "data/transactions.csv"):
        amount = float(row["amount"])
        if amount < 0 and payment_description(row["descriptor"]):
            household.append(
                (
                    row["account_id"],
                    date.fromisoformat(row["posted_date"]),
                    row["descriptor"],
                    -amount,
                    labels[row["txn_id"]],
                    row["user_id"],
                )
            )
    yield from windows(household, "household")

    base = RAW / "misata_preview/us-bank-transactions-preview"
    misata = []
    for row in read(base / "transactions.csv"):
        amount = float(row["amount"])
        if amount < 0 and payment_description(row["description"]):
            misata.append(
                (
                    row["account_id"],
                    date.fromisoformat(row["posted_date"]),
                    row["description"],
                    -amount,
                    row["stream_id"],
                    row["customer_id"],
                )
            )
    yield from windows(misata, "misata")

    bank = []
    source = (
        RAW / "external_confirmation/synthetic_bank/training_output/transactions.csv"
    )
    for row in read(source):
        amount = float(row["amount"])
        if amount < 0 and payment_description(row["label"]):
            recurring = (
                row["is_subscription"] == "True"
                or row["subcategory"] in RECURRING_SUBCATEGORIES
            )
            bank.append(
                (
                    row["account_id"],
                    date.fromisoformat(row["timestamp"][:10]),
                    row["label"],
                    -amount,
                    row["merchant_name"] if recurring else "",
                    row["customer_id"],
                )
            )
    yield from windows(bank, "synthetic_bank")


def build():
    groups = defaultdict(list)
    for source, account, window, row in input_rows():
        groups[(source, account, window, key(row[2]))].append(row)
    result = []
    for (source, account, window, description), items in groups.items():
        if not description:
            continue
        # Mixed merchant groups use the majority transaction label.
        positive = sum(bool(item[4]) for item in items)
        result.append(
            {
                "source": source,
                "account": account,
                "identity": items[0][5],
                "window": window,
                "description": description,
                "items": items,
                "features": features(items),
                "label": int(positive > len(items) / 2),
            }
        )
    return result


def metrics(rows, probabilities, threshold):
    tp = fp = fn = tn = 0
    for row, probability in zip(rows, probabilities):
        predicted = eligible_candidate(row["items"]) and probability >= threshold
        for item in row["items"]:
            actual = bool(item[4])
            tp += predicted and actual
            fp += predicted and not actual
            fn += not predicted and actual
            tn += not predicted and not actual
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0,
    }


def ece(rows, probabilities):
    bins = defaultdict(list)
    for row, probability in zip(rows, probabilities):
        bins[min(int(probability * 10), 9)].append((row["label"], probability))
    return round(
        sum(
            len(pairs)
            / len(rows)
            * abs(
                np.mean([label for label, _ in pairs]) - np.mean([p for _, p in pairs])
            )
            for pairs in bins.values()
        ),
        4,
    )


def predicted_cadence(gap):
    if 6 <= gap <= 8:
        return "weekly"
    if 12 <= gap <= 17:
        return "biweekly"
    if 25 <= gap <= 35:
        return "monthly"
    if 80 <= gap <= 100:
        return "quarterly"
    return "other"


def series_metrics(rows, probabilities, threshold, dates_by_series, cadence_by_series):
    true_series = {
        (row["account"], row["window"], item[4])
        for row in rows
        for item in row["items"]
        if item[4]
    }
    detected = set()
    predicted_groups = matched_groups = cadence_correct = cadence_count = 0
    date_errors = []
    for row, probability in zip(rows, probabilities):
        if not eligible_candidate(row["items"]) or probability < threshold:
            continue
        predicted_groups += 1
        streams = {item[4] for item in row["items"] if item[4]}
        if not streams:
            continue
        matched_groups += 1
        detected.update((row["account"], row["window"], stream) for stream in streams)
        if len(streams) != 1 or len(row["items"]) < 2:
            continue
        stream = next(iter(streams))
        days = sorted(item[1] for item in row["items"])
        gap = median((b - a).days for a, b in itertools.pairwise(days))
        expected_cadence = cadence_by_series.get(stream, "other")
        if expected_cadence in {"weekly", "biweekly", "monthly", "quarterly"}:
            cadence_count += 1
            cadence_correct += predicted_cadence(gap) == expected_cadence
        future = [
            day for day in dates_by_series[row["account"], stream] if day > days[-1]
        ]
        if future:
            date_errors.append(
                abs((days[-1] + timedelta(days=round(gap)) - min(future)).days)
            )
    return {
        "labeled_account_window_series": len(true_series),
        "detected_series": len(detected & true_series),
        "series_recall": round(len(detected & true_series) / len(true_series), 4)
        if true_series
        else 0,
        "predicted_groups": predicted_groups,
        "groups_matching_a_labeled_series": matched_groups,
        "group_precision": round(matched_groups / predicted_groups, 4)
        if predicted_groups
        else 0,
        "cadence_correct": cadence_correct,
        "cadence_evaluated": cadence_count,
        "cadence_accuracy": round(cadence_correct / cadence_count, 4)
        if cadence_count
        else None,
        "next_observed_date_evaluated": len(date_errors),
        "next_observed_date_median_absolute_error_days": median(date_errors)
        if date_errors
        else None,
    }


def raw_probabilities(rows, numeric_model, text_model, vectors):
    numeric = numeric_probabilities(numeric_model, [row["items"] for row in rows])
    text = text_model.predict_proba([vectors[row["description"]] for row in rows])[:, 1]
    return combine_probabilities(numeric, text, [row["items"] for row in rows])


def main():
    rows = build()
    assignment = split_map(rows)
    partitions = {
        name: [
            row for row in rows if assignment[row["source"], row["identity"]] == name
        ]
        for name in ("train", "validation", "test")
    }
    train = partitions["train"]
    model = HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=15, min_samples_leaf=25, random_state=42
    )
    model.fit([row["features"] for row in train], [row["label"] for row in train])
    names = sorted({row["description"] for row in rows})
    text_encoder = encoder()
    vectors = dict(
        zip(
            names,
            text_encoder.encode(
                names,
                batch_size=256,
                show_progress_bar=False,
                normalize_embeddings=True,
            ),
        )
    )
    text_model = LogisticRegression(max_iter=500, class_weight="balanced")
    text_model.fit(
        [vectors[row["description"]] for row in train], [row["label"] for row in train]
    )
    validation = partitions["validation"]
    raw_validation = raw_probabilities(validation, model, text_model, vectors)
    candidate_indices = [
        index
        for index, row in enumerate(validation)
        if eligible_candidate(row["items"])
    ]
    # Calibration sees the same candidate rule used by the CLI at inference time.
    calibration = IsotonicRegression(out_of_bounds="clip")
    calibration.fit(
        raw_validation[candidate_indices],
        [validation[index]["label"] for index in candidate_indices],
    )
    calibrated_validation = calibration.predict(raw_validation)
    eligible = [
        (t, metrics(validation, calibrated_validation, t))
        for t in np.arange(0.2, 0.91, 0.05)
    ]
    acceptable = [(t, result) for t, result in eligible if result["precision"] >= 0.95]
    threshold = (
        max(acceptable, key=lambda pair: pair[1]["recall"])[0] if acceptable else 0.9
    )
    report = {
        "features": FEATURES,
        "model": "mean of numeric gradient boosting and frozen MiniLM embedding logistic probabilities",
        "embedding_model": MODEL_ID,
        "embedding_revision": MODEL_REVISION,
        "embedding_device": str(text_encoder.device),
        "synthetic_bank_training_source": "mbazouz/synthetic-bank-dataset@7418fa18ebc261c81a0133ead633d63e84a03cf9, seed 4402, 500 customers",
        "split": "sha256-ranked customer/user identities, 70/15/15 per source",
        "window_days": 120,
        "validation_precision_floor": 0.95,
        "threshold": round(float(threshold), 3),
        "identities": {
            name: {
                source: len({r["identity"] for r in part if r["source"] == source})
                for source in SOURCES
            }
            for name, part in partitions.items()
        },
        "counts": {
            name: {
                source: sum(r["source"] == source for r in part) for source in SOURCES
            }
            for name, part in partitions.items()
        },
        "validation": {},
    }
    report["validation"] = metrics(validation, calibrated_validation, threshold)
    cadence_by_source = {
        "household": {
            r["rec_id"]: r["cadence"].casefold()
            for r in read(
                RAW / "household_budget_tiny/ground_truth/recurring_series.csv"
            )
        },
        "misata": {
            r["stream_id"]: r["frequency"].casefold()
            for r in read(
                RAW
                / "misata_preview/us-bank-transactions-preview/recurring_streams.csv"
            )
        },
    }
    dates_by_source = {source: defaultdict(list) for source in SOURCES}
    for row in rows:
        for item in row["items"]:
            if item[4]:
                dates_by_source[row["source"]][row["account"], item[4]].append(item[1])
    for source in ("household", "misata"):
        test = [row for row in partitions["test"] if row["source"] == source]
        probabilities = calibration.predict(
            raw_probabilities(test, model, text_model, vectors)
        )
        candidates = [
            (row, probability)
            for row, probability in zip(test, probabilities)
            if eligible_candidate(row["items"])
        ]
        report[source] = {
            **metrics(test, probabilities, threshold),
            "ece": ece([row for row, _ in candidates], [p for _, p in candidates]),
            "groups": len(test),
            "positive_groups": sum(row["label"] for row in test),
            "series": series_metrics(
                test,
                probabilities,
                threshold,
                dates_by_source[source],
                cadence_by_source[source],
            ),
        }
    (ROOT / "experiments/model_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    joblib.dump(
        {
            "model": model,
            "text_model": text_model,
            "calibration": calibration,
            "threshold": threshold,
            "features": FEATURES,
        },
        ROOT / "experiments/recurrence_model.joblib",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
