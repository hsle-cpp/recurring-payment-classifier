"""Calibration summaries for labeled candidate groups."""

from collections import defaultdict


def candidate_calibration(scores, labels):
    bins = defaultdict(list)
    for row in scores:
        group = (row["account"], row["merchant"])
        truth = int(sum(labels[group]) > len(labels[group]) / 2)
        probability = row["confidence"]
        bins[min(int(probability * 10), 9)].append((truth, probability))
    total = sum(len(values) for values in bins.values())
    if not total:
        return {
            "candidates": 0,
            "positive_candidates": 0,
            "ece": None,
            "brier": None,
            "reliability_bins": [],
        }
    ece = sum(
        len(values)
        / total
        * abs(
            sum(truth for truth, _ in values) / len(values)
            - sum(probability for _, probability in values) / len(values)
        )
        for values in bins.values()
    )
    brier = (
        sum(
            (truth - probability) ** 2
            for values in bins.values()
            for truth, probability in values
        )
        / total
    )
    reliability = [
        {
            "bin": index,
            "count": len(values),
            "mean_confidence": round(sum(p for _, p in values) / len(values), 4),
            "observed_positive_rate": round(sum(t for t, _ in values) / len(values), 4),
        }
        for index, values in sorted(bins.items())
    ]
    return {
        "candidates": total,
        "positive_candidates": sum(
            truth for values in bins.values() for truth, _ in values
        ),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "reliability_bins": reliability,
    }
