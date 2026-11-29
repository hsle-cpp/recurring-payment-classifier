# Recurring Payment Detection and Analysis

Jayson Le · CS4210 Applied Project

## Goal

Identify recurring expense series in roughly six months of bank or credit-card transactions, then report the merchant, category, billing cadence, and estimated next payment date. The research question is whether transaction-description embeddings improve detection over timing and amount features alone. Variable merchant descriptions, skipped charges, date shifts, and changing amounts make this more difficult than finding identical transactions at fixed intervals.

## Current implementation

The Python command-line prototype reads a CSV with `date`, `description`, and positive `amount` columns. It normalizes descriptions, assigns categories through a small fixed merchant lookup, and groups transactions by merchant and category. Its rule-based baseline requires at least three payments, gaps within three days of the median gap, and an amount range no greater than 30% of the median amount. It predicts the next date by adding the rounded median gap to the latest payment date.

Run it with the included synthetic sample:

```sh
python3 prototype/recurring_payments.py prototype/sample_statement.csv --labels prototype/sample_labels.csv
```

The 21-transaction, eight-merchant sample yields precision, recall, and F1 of 0.75 each at the merchant level. It is a smoke test, not evidence of generalization. The baseline misses Mobile Net because it has only two payments and incorrectly flags Office Supply because separate purchases occur at regular intervals. The prototype does not yet implement learned merchant matching, a trained recurrence classifier, PDF import, or a user interface.

## Data collected and reviewed

The repository records source details in `data/source_catalog.json`, download URLs and hashes in `data/download_manifest.json`, and structural checks in `data/quality_audit.json`. Raw downloads are excluded from Git. Restore and audit them with:

```sh
python3 data/download_datasets.py
python3 data/audit_datasets.py
```

| Source | Available data | Intended use and limits |
| --- | --- | --- |
| Misata preview | 148,936 synthetic transactions, 325 accounts, 1,466 labeled series | Candidate for development after stream and account semantics review. Expense series are predominantly monthly; some stream references cross accounts within a customer. |
| Household Budget tiny | 15,000 synthetic transactions, 96 accounts, 298 labeled series | Secondary development set. No biweekly or semimonthly series in this sample. |
| MoneyVis repository copy | 6,567 transactions from one reported real-history account | Potential qualitative review set. It has no recurrence labels; license scope and equivalence to the published deposit require confirmation. Exclude account identifiers from features and examples. |

These checks establish basic structure, not realistic behavior or label correctness. Neither synthetic source currently covers all desired expense cadences well enough to serve as a comprehensive benchmark. Do not use provided merchant, category, stream, or ground-truth fields as model inputs when evaluating detection from raw statement fields.

## Planned method

1. Build reproducible six-month account histories with transaction IDs, account IDs, dates, raw descriptions, and amounts. Store merchant identity, recurring-series ID, cadence, and next scheduled date in a separate label file. Include weekly, biweekly, and monthly expenses; one-time purchases; irregular purchases; aliases; similar merchant names; skipped cycles; and date and amount changes.
2. Normalize variable references and spacing in descriptions. Test a pretrained Sentence Transformer, such as [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), for alias matching by cosine similarity. Tune the threshold on labeled description pairs, including confusing names, and group matches within accounts.
3. Compare the current rules with a timing-and-amount classifier and a hybrid classifier. The proposed hybrid combines a series-level description embedding with payment count, median gap, gap variability, and relative amount variability in a small PyTorch binary classifier. Estimate cadence and next date for detected series. This pipeline has not been implemented or trained.
4. Add text-based PDF statement import and a review interface after the core evaluation. Scanned-PDF OCR remains a stretch goal.

## Evaluation plan

Split histories by account before training and testing, and reserve some merchant names and aliases to test unfamiliar descriptions. Keep labels and generator-only fields out of inputs. Evaluate merchant matching with pairwise precision and recall. On the same held-out histories, compare recurrence precision, recall, F1, and confusion matrices for the rules, timing-and-amount model, and hybrid model. Report false positives explicitly. For correctly detected series, measure absolute next-date error in days against the scheduled date. Report cadence-specific results and dataset composition so sparse classes are visible. Synthetic results alone cannot establish performance on real statements.

## Prior external-data ideas

The original progress report proposed exploring [Plaid Sandbox transactions](https://plaid.com/docs/sandbox/test-users/) as a synthetic integration check and the [Berka / PKDD 1999 financial data](https://sorry.vse.cz/~berka/challenge/pkdd1999.html) for timing-pattern research. Neither source is part of the recorded downloads or current evaluation. Standing-order links would need verification before treating them as recurrence labels.

## Next steps

Review the collected datasets' series and account semantics; build a labeled generator and merchant-alias pairs; implement matching and the two learned comparators; then run account-disjoint evaluation. Only after those results should the project claim an improvement over the baseline.
