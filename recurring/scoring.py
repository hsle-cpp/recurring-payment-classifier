"""Score recurrence timing, allowing an introductory charge to precede a stable series."""

from recurring.features import features


def eligible_candidate(items):
    if len(items) < 2:
        return False
    if len(items) > 2:
        return True
    gap = abs((items[1][1] - items[0][1]).days)
    return any(
        low <= gap <= high for low, high in ((6, 8), (12, 17), (25, 35), (80, 100))
    )


def numeric_probabilities(model, item_groups):
    feature_rows = [features(items) for items in item_groups]
    probabilities = model.predict_proba(feature_rows)[:, 1]
    for index, (items, values) in enumerate(zip(item_groups, feature_rows)):
        if values[7]:  # Introductory price followed by at least three stable payments.
            regular = sorted(items, key=lambda item: item[1])[1:]
            probabilities[index] = max(
                probabilities[index], model.predict_proba([features(regular)])[0, 1]
            )
    return probabilities


def combine_probabilities(numeric, text, item_groups):
    return 0.5 * numeric + 0.5 * text
