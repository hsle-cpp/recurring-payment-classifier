"""Score recurrence timing, allowing an introductory charge to precede a stable series."""

import numpy as np

from recurring.features import features


def numeric_probabilities(model, item_groups):
    feature_rows = [features(items) for items in item_groups]
    probabilities = model.predict_proba(feature_rows)[:, 1]
    for index, (items, values) in enumerate(zip(item_groups, feature_rows)):
        if values[7]:  # Introductory price followed by at least three stable payments.
            regular = sorted(items, key=lambda item: item[1])[1:]
            probabilities[index] = max(probabilities[index],
                                       model.predict_proba([features(regular)])[0, 1])
    return probabilities


def combine_probabilities(numeric, text, item_groups):
    intro = np.array([features(items)[7] for items in item_groups], dtype=bool)
    text_weight = np.where(intro, .8, .5)
    return (1 - text_weight) * numeric + text_weight * text
