"""Extract date/description/debit/credit rows from selectable-text PDF tables."""

import re
from datetime import datetime

MONEY = re.compile(r"[\d,]+\.\d{2}")
DATE = re.compile(r"\d{1,2}[-/]\d{1,2}[-/]\d{4}")


def extract_page(page, date_format=None):
    # Large text blocks often contain unrelated headers or summaries.
    oversized_blocks = {
        block[5] for block in page.get_text("blocks") if block[3] - block[1] > 45
    }
    words = [word for word in page.get_text("words") if word[5] not in oversized_blocks]
    date_headers = [word for word in words if word[4].upper() == "DATE"]
    if not date_headers:
        return []
    header_y = date_headers[-1][1]
    headers = {
        word[4].upper(): word
        for word in words
        if abs(word[1] - header_y) < 5
        and word[4].upper()
        in {
            "DATE",
            "DESCRIPTION",
            "DEPOSIT",
            "WITHDRAWAL",
            "DEBIT",
            "CREDIT",
            "BALANCE",
        }
    }
    if not {"DATE", "DESCRIPTION", "BALANCE"} <= headers.keys():
        return []
    deposit = headers.get("DEPOSIT") or headers.get("CREDIT")
    withdrawal = headers.get("WITHDRAWAL") or headers.get("DEBIT")
    if not deposit or not withdrawal:
        return []
    date_x = headers["DATE"][0]
    description_x = headers["DESCRIPTION"][0]
    money_x = min(deposit[0], withdrawal[0])
    balance_x = headers["BALANCE"][0]
    anchors = sorted(
        (
            word
            for word in words
            if DATE.fullmatch(word[4])
            and word[1] > header_y + 5
            and abs(word[0] - date_x) < 20
        ),
        key=lambda word: word[1],
    )
    rows = []
    for index, anchor in enumerate(anchors):
        upper_y = (
            min(anchor[1] + 35, anchors[index + 1][1] - 10)
            if index + 1 < len(anchors)
            else anchor[1] + 35
        )
        row_words = [word for word in words if anchor[1] - 10 <= word[1] < upper_y]
        descriptions = sorted(
            (word for word in row_words if description_x - 3 <= word[0] < money_x - 5),
            key=lambda word: (round(word[1] / 5), word[0]),
        )
        amounts = [
            word
            for word in row_words
            if money_x - 5 <= word[0] < balance_x and MONEY.fullmatch(word[4])
        ]
        if not descriptions or len(amounts) != 1:
            raise ValueError(
                f"Cannot unambiguously parse PDF transaction on {anchor[4]}"
            )
        amount_word = amounts[0]
        deposit_distance = abs(amount_word[2] - deposit[2])
        withdrawal_distance = abs(amount_word[2] - withdrawal[2])
        sign = 1 if deposit_distance < withdrawal_distance else -1
        fmt = date_format or ("%d-%m-%Y" if "-" in anchor[4] else None)
        if fmt is None:
            raise ValueError("Ambiguous PDF slash date; pass --date-format")
        rows.append(
            (
                "statement",
                datetime.strptime(anchor[4], fmt).date(),
                " ".join(word[4] for word in descriptions),
                sign * float(amount_word[4].replace(",", "")),
            )
        )
    return rows
