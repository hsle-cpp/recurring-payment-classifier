"""Extract date/description/debit/credit rows from selectable-text PDF tables."""

import re
from datetime import datetime

MONEY = re.compile(r"[\d,]+\.\d{2}")
DATE = re.compile(r"\d{2}-\d{2}-\d{4}")


def extract_page(page):
    oversized_blocks = {block[5] for block in page.get_text("blocks")
                        if block[3] - block[1] > 45}
    words = [word for word in page.get_text("words") if word[5] not in oversized_blocks]
    date_headers = [word for word in words if word[4].upper() == "DATE"]
    if not date_headers:
        return []
    header_y = date_headers[-1][1]
    headers = {word[4].upper(): word for word in words if abs(word[1] - header_y) < 5
               and word[4].upper() in {"DATE", "DESCRIPTION", "DEPOSIT", "WITHDRAWAL", "BALANCE"}}
    if not {"DATE", "DESCRIPTION", "DEPOSIT", "WITHDRAWAL", "BALANCE"} <= headers.keys():
        return []
    date_x = headers["DATE"][0]
    description_x = headers["DESCRIPTION"][0]
    money_x = min(headers["DEPOSIT"][0], headers["WITHDRAWAL"][0])
    balance_x = headers["BALANCE"][0]
    anchors = sorted((word for word in words if DATE.fullmatch(word[4])
                      and word[1] > header_y + 5 and abs(word[0] - date_x) < 20),
                     key=lambda word: word[1])
    rows = []
    for index, anchor in enumerate(anchors):
        upper_y = min(anchor[1] + 35, anchors[index + 1][1] - 10) if index + 1 < len(anchors) else anchor[1] + 35
        row_words = [word for word in words if anchor[1] - 10 <= word[1] < upper_y]
        descriptions = sorted((word for word in row_words if description_x - 3 <= word[0] < money_x - 5),
                              key=lambda word: (round(word[1] / 5), word[0]))
        amounts = [word for word in row_words if money_x - 5 <= word[0] < balance_x
                   and MONEY.fullmatch(word[4])]
        if not descriptions or len(amounts) != 1:
            raise ValueError(f"Cannot unambiguously parse PDF transaction on {anchor[4]}")
        amount_word = amounts[0]
        deposit_distance = abs(amount_word[2] - headers["DEPOSIT"][2])
        withdrawal_distance = abs(amount_word[2] - headers["WITHDRAWAL"][2])
        sign = 1 if deposit_distance < withdrawal_distance else -1
        rows.append(("statement", datetime.strptime(anchor[4], "%d-%m-%Y").date(),
                     " ".join(word[4] for word in descriptions),
                     sign * float(amount_word[4].replace(",", ""))))
    return rows
