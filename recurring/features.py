"""Statement-only merchant normalization and recurrence features."""

import re
from statistics import median

import numpy as np

FEATURES = ["count", "span", "median_gap", "gap_mad", "gap_max_deviation",
            "amount_cv", "amount_range", "day_spread", "text_length"]
NOISE_TOKENS = {"com", "membership", "usa", "sg", "inc", "llc", "web", "id"}


def key(text):
    tokens = re.findall(r"[a-z]+", text.casefold())
    retained = [token for token in tokens if token not in NOISE_TOKENS]
    return " ".join(retained or tokens)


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
            float(np.std([day.day for day in days])), len(key(items[0][2]))]
