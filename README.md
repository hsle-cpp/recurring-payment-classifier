# Recurring Payment Classifier

See [Project documentation](PROJECT.md) for the project goal, current results,
dataset assessment, proposed method, and evaluation plan.

CS4210 project investigating how to detect recurring expense series and classify
their billing cycles from six months of bank or credit-card transactions.

## Current status

An experimental trained model accepts CSV and supported selectable-text PDF
statements with at least three calendar months per account. It returns likely recurring
expenses with estimated cadence, next date, and a calibrated model score.
The model was trained on synthetic data. With the model and threshold frozen, two
new synthetic holdouts met the user-authorized acceptance gate: mixed-country bank
transactions reached 0.948 precision and 0.878 recall, and an independent
household generator reached 0.974 precision and 0.994 recall. Candidate-group
calibration error was 0.0034 and 0.0371, respectively. These scores have not been
validated on arbitrary real statements or PDF layouts. See [Project documentation](PROJECT.md)
for the acceptance gate, provenance, and limitations.

Use Python 3.12 and install the pinned dependencies:

```sh
python -m venv .venv
```

On a supported NVIDIA system, install the CUDA build of PyTorch first:

```sh
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

Then install the remaining dependencies and run the analyzer:

```sh
python -m pip install -r requirements.txt
python -m recurring.analyze prototype/sample_statement.csv
```

The frozen MiniLM encoder downloads on first use. Training and inference use
CUDA when PyTorch reports an available GPU, otherwise CPU.

Pass one file or several monthly files. Files without an account identifier are
treated as the same account; include an `account_id` column in CSV exports when
combining accounts. The result reports month coverage per account and skips any
account with fewer than three calendar months.
When files overlap, identical rows are counted up to the greatest number of
copies present in one file. This preserves two genuinely identical same-day
charges recorded together while avoiding double counting repeated exports.

For CSV, provide a date, description, and amount column (or a debit column).
Common names such as `posted_date`, `descriptor`, and `account_id` are accepted,
along with selected Portuguese headers. The importer handles comma, semicolon,
tab, or pipe delimiters, short preambles, UTF-8 or Windows-1252 text, and common
decimal-comma amounts.
For exports with `Amount` and `Dr / Cr`, debit and credit direction is read from
that column even if the header appears again for the balance. A preamble account
number is used to separate files from different accounts. Timestamped dates and
an unambiguous statement period can resolve day/month order.
For a single signed amount column containing both charges and credits, specify
`--expense-sign negative` or `--expense-sign positive`. Slash dates with
ambiguous day and month order require `--date-format`; the same applies to dash dates. Otherwise the importer
infers order from unambiguous dates in the file. Selectable-text PDFs support
one date-description-amount transaction per line and tables with `DATE`,
`DESCRIPTION`, `DEPOSIT`, `WITHDRAWAL`, and `BALANCE` columns as in the
[public synthetic PDF fixtures](https://github.com/AyonPal/bank-statement-pdf-parser/tree/c781b5fd41126dedc124dd9e5bc80016038bea5b/samples).
They also support `DATE`, `DESCRIPTION`, `DEBIT`, `CREDIT`, and `BALANCE`
tables with day/month/year dates as in this [second synthetic fixture](https://github.com/abhiminav/personal-finance-intelligence/tree/5cd7c8200dabaafa1d4956e90c20e9306b48efa5/data/sample).
The deposit/withdrawal fixtures use `ACCOUNT NUMBER` on the cover to separate accounts.
For supported PDF tables, debit and credit columns determine expense direction
automatically.
Scanned PDFs and other layouts require conversion to CSV first. The analyzer uses the most
recent 120 days per account. Load only the model file included with this
repository, because joblib model files can execute code when loaded.
When a PDF mixes a supported table with a page containing multiple unrecognized
transaction rows, the importer reports the unsupported page instead of silently
using a partial statement.
The output counts merchant groups seen only once as insufficient evidence;
annual charges cannot be established from a single observation in this window.
Two charges at an unrecognized interval also remain insufficient evidence.
The current 120-day model does not infer annual cadence from older charges in
longer statements.
For longer inputs, `history_span_days_by_account` and
`older_expenses_outside_window_by_account` show the observed history and how
many expense rows the model did not score.

The earlier rule-based prototype remains available:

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
