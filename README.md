# Recurring Payment Classifier

See [Project documentation](PROJECT.md) for the project goal, current results,
dataset assessment, proposed method, and evaluation plan.

CS4210 project investigating how to detect recurring expense series and classify
their billing cycles from six months of bank or credit-card transactions.

## Current status

The working prototype imports CSV transactions, normalizes supported merchant
names, detects recurrence with timing and amount rules, and estimates the next
payment date. Model training and transformer integration are planned.

Run the baseline using Python 3:

```sh
python3 prototype/recurring_payments.py prototype/sample_statement.csv --labels prototype/sample_labels.csv
```

The small synthetic sample has 21 transactions across eight merchants. Baseline
precision, recall, and F1 are each 0.75; these are smoke-test results, not a
generalization benchmark.

## Dataset research

- `data/source_catalog.json`: dataset creators, sources, licenses, and limitations.
- `data/download_manifest.json`: download URLs and SHA-256 checksums.
- `data/quality_audit.json`: basic checks of the downloaded datasets.

Raw data is excluded from Git. Restore the recorded downloads and repeat the audit:

```sh
python3 data/download_datasets.py
python3 data/audit_datasets.py
```

The gathered sources include two labeled synthetic datasets and an unlabeled
real-history candidate. Account/stream semantics, sparse expense cadences, and
the MoneyVis copy's licensing provenance require further review before training.
Structural checks do not establish real-world accuracy or correct labels.

## Repository history

The initial commits were reconstructed on December 4, 2026 from existing project
files, with timestamps distributed over the preceding two weeks. These timestamps
do not document when the original development occurred. Source acquisition dates
are recorded separately in the dataset manifest.
