"""Statement-only merchant normalization and recurrence features."""

import itertools
import re
from statistics import median

import numpy as np

FEATURES = [
    "count",
    "span",
    "median_gap",
    "gap_mad",
    "gap_max_deviation",
    "amount_cv",
    "amount_range",
    "intro_price",
    "day_spread",
    "text_length",
]
NOISE_TOKENS = {"com", "membership", "usa", "sg", "inc", "llc", "web", "id"}
NONPAYMENT_PREFIXES = (
    "overdraft fee",
    "overdraft interest",
    "nsf fee",
    "unpaid dd",
    "frais agios",
    "frais rejet",
    "xfer to",
    "xfer from",
    "tfr to",
    "tfr from",
    "vir recu",
    "vir interne",
    "cash withdrawal",
    "atm withdrawal",
    "retrait dab",
)


def payment_description(text):
    normalized = " ".join(re.findall(r"[a-z0-9]+", text.casefold()))
    return not normalized.startswith(NONPAYMENT_PREFIXES)


def key(text):
    chunks = re.findall(r"[a-z0-9]+", text.casefold())
    # Reference IDs vary between charges and would split one merchant into many groups.
    chunks = [
        chunk
        for chunk in chunks
        if not (
            len(chunk) >= 5
            and any(char.isalpha() for char in chunk)
            and any(char.isdigit() for char in chunk)
        )
    ]
    tokens = re.findall(r"[a-z]+", " ".join(chunks))
    retained = [token for token in tokens if token not in NOISE_TOKENS]
    return " ".join(retained or tokens)


def features(items):
    """Return features in the order stored with the trained model."""
    ordered = sorted(items, key=lambda item: item[1])
    days = [item[1] for item in ordered]
    amounts = [item[3] for item in ordered]
    intro_price = (
        len(amounts) >= 4
        and amounts[0] <= 0.25 * median(amounts[1:])
        and max(amounts[1:]) - min(amounts[1:]) <= 0.30 * median(amounts[1:])
    )
    regular_amounts = amounts[1:] if intro_price else amounts
    gaps = [(b - a).days for a, b in itertools.pairwise(days)]
    typical_gap = median(gaps) if gaps else 0
    typical_amount = median(regular_amounts)
    return [
        len(items),
        (days[-1] - days[0]).days,
        typical_gap,
        median(abs(g - typical_gap) for g in gaps) if gaps else 0,
        max((abs(g - typical_gap) for g in gaps), default=0),
        float(np.std(regular_amounts)) / typical_amount if typical_amount else 0,
        (max(regular_amounts) - min(regular_amounts)) / typical_amount
        if typical_amount
        else 0,
        int(intro_price),
        float(np.std([day.day for day in days])),
        len(key(items[0][2])),
    ]
