# Recurring Payment Detection and Analysis

Jayson Le · CS4210 Applied Project

## Goal

Identify recurring expense series in roughly six months of bank or credit-card transactions, then report the merchant, category, billing cadence, and estimated next payment date. The research question is whether transaction-description embeddings improve detection over timing and amount features alone. Variable merchant descriptions, skipped charges, date shifts, and changing amounts make this more difficult than finding identical transactions at fixed intervals.

## Implementation acceptance gate (set before model training)

The implementation target is a command-line statement analyzer that accepts at least three months of transactions, emits expense series with merchant, cadence, next expected date, and a calibrated confidence from 0 to 1, and explains rejected or unsupported inputs. It must accept common CSV column names and text-based PDF statements with extractable date, description, and amount rows. Scanned PDFs require OCR and are outside this initial gate; annual and other cadences with fewer than two observed charges must be marked insufficient evidence.

Before test evaluation, split labeled synthetic accounts by customer or user (70% train, 15% validation, 15% untouched test), select all thresholds on validation only, and freeze the pipeline. On each of the Misata preview and Household Budget tiny untouched test sets, require transaction-level precision >= 0.90 and recall >= 0.80 for recurring debits on windows of at least three months, plus expected calibration error <= 0.10 over candidate probabilities. Also require a parser and end-to-end smoke test on independent three-month CSV and text-PDF fixtures. Report series-level matching, cadence accuracy, next-date error, unsupported formats, and all class counts even if the gate passes. Passing synthetic tests does not imply accuracy on arbitrary real banks; a real labeled multi-account validation set is required before such a claim.

## Current implementation

The Python command-line prototype reads a CSV with `date`, `description`, and positive `amount` columns. It normalizes descriptions, assigns categories through a small fixed merchant lookup, and groups transactions by merchant and category. Its rule-based baseline requires at least three payments, gaps within three days of the median gap, and an amount range no greater than 30% of the median amount. It predicts the next date by adding the rounded median gap to the latest payment date.

An experimental [statement analyzer](recurring/analyze.py) now reads several CSV layouts and supported selectable-text PDF tables, accepts multiple files, groups normalized descriptions within accounts, and combines a trained numeric classifier with a text classifier over frozen MiniLM embeddings. Isotonic calibration maps the combined score to a candidate-group probability. It requires three calendar months per account, analyzes the latest 120 days per eligible account, and emits confidence, cadence, and next date. The numeric classifier runs on CPU; the MiniLM encoder ran on the local NVIDIA GPU through CUDA. The model and [training script](experiments/train_recurrence.py) are included.

Run it with the included synthetic sample:

```sh
python3 prototype/recurring_payments.py prototype/sample_statement.csv --labels prototype/sample_labels.csv
```

The 21-transaction, eight-merchant sample yields precision, recall, and F1 of 0.75 each for the original rules at the merchant level. The current combined model identifies all four labeled recurring merchants and none of the four nonrecurring merchants. This tiny sample is a smoke test, not a generalization estimate. The original rules miss Mobile Net because it has only two payments and incorrectly flag Office Supply because separate purchases occur at regular intervals. A robust merchant matcher, general PDF import, and a user interface remain unimplemented.

## Trained-model checkpoint

The numeric branch uses transaction count, span, gap statistics, amount variability, day-of-month spread, and normalized description length. A logistic text branch uses frozen `all-MiniLM-L6-v2` embeddings at a pinned model revision. The branches' probabilities are averaged before calibration; for an introductory first price, the numeric branch also scores the stable later payments. Training uses labeled debit groups from Household Budget tiny, Misata preview, and the independent synthetic bank generator in 120-day windows; only account-scoped statement descriptions, dates, and amounts become features. Customer/user identities are hashed into 70/15/15 partitions per source, keeping all of a person's accounts together. Isotonic calibration and the decision threshold use validation groups with at least two observations, matching the CLI's candidate rule. The threshold selected with a validation precision floor of 0.95 is 0.60. Reproduce with `python -m experiments.train_recurrence` after restoring the downloads and generating the third source as described below. The MiniLM encoder used `cuda:0` on the local NVIDIA GPU. See [model report](experiments/model_report.json).

| Dataset | Test identities | Precision | Recall | Candidate-group ECE |
| --- | ---: | ---: | ---: | ---: |
| Household Budget tiny | 6 | .967 | .967 | .010 |
| Misata preview | 15 | .940 | .923 | .009 |

At the account-window series level, the model detects 101/116 Household series and 911/1,033 Misata series. Among matched groups with a supported cadence label, cadence accuracy is 101/101 and 887/903 respectively. Median absolute error against the next **observed** occurrence is one day for 67 Household cases and two days for 775 Misata cases; this is not an evaluation against a contractual scheduled date, and cases without a later occurrence are excluded.

The public [Subscription Leak Finder synthetic sample](https://github.com/Calebshuen/bank_statement_leak_finder/blob/main/sample_statement.csv) supplied a separate development check (SHA-256 `de077fc0d16ca03c5f6bfd2a2567e6f47d015af081b39a164f188d5a8f6626e8`). The frozen model found four recurring merchant groups, but split `NETFLIX.COM` from `NETFLIX *MEMBERSHIP`, making the reported Netflix cadence about 46 days. A noise-token grouping change merged them without increasing merchant-ID collision groups in either training source: Household remained 0/3,774 and Misata remained 689/32,781. The rerun reports four monthly groups. This public sample is now development data and cannot serve as fresh confirmation.

A later check used the public [Ghostsubs synthetic examples](https://github.com/vinimabreu/ghostsubs/tree/96f16489ac38a4272574ac657f2ba33f7486e1a5/examples). On its US card sample, the committed candidate detected monthly charges but missed an Audible trial whose descriptor contained a changing alphanumeric code. Removing long mixed-letter-and-digit reference tokens reduced fragmented labeled series from 29 to 16 in Household and 151 to 110 in Misata, without adding merchant-ID collision groups. Trial-aware scoring then recovered Audible on the development sample. The same source's semicolon Portuguese, Windows-1252 tab, and debit/credit CSV exports now parse with an explicit expense-sign setting where needed. Its planted truth omits a clearly periodic utility bill, so it cannot directly supply an exhaustive recurring-expense precision score for this project's scope. Annual charges, stopped series, and arbitrary PDF layouts remain open cases.

The [public synthetic PDF fixtures](https://github.com/AyonPal/bank-statement-pdf-parser/tree/c781b5fd41126dedc124dd9e5bc80016038bea5b/samples) provide another parser development check. The table extractor matched date, full description, and signed amount for all 54 rows across three PDFs against that source's parsed CSV snapshots (10/10, 20/20, 24/24). The [audit script](experiments/pdf_parsing_audit.py) and [hash-pinned report](experiments/pdf_report.json) reproduce this comparison. The three PDFs represent different accounts with one, two, and three observed calendar months, respectively, so their months cannot be pooled to establish coverage. The parser handles this specific table layout; the snapshots are parser references, not independent recurrence labels.

The Northstar three-month PDF has only two observed payroll debits about 55 days apart. The current model reports them as recurring at 0.938 confidence even though that cadence has weak evidence. This is a known false-positive risk for sparse series; confidence must not be interpreted as a guaranteed probability on a new statement. It needs a fresh labeled confirmation set and a tested sparse-series policy before the acceptance gate can pass.

An untouched external audit used the [mbazouz synthetic bank generator](https://github.com/mbazouz/synthetic-bank-dataset/tree/7418fa18ebc261c81a0133ead633d63e84a03cf9), which is distributed under PolyForm Noncommercial 1.0.0. We generated 100 customers with seed 7719, mixed US/UK/French locales, and January–June 2025 transactions, then evaluated the original frozen model without retraining. Only `account_id`, date, statement label, and amount were passed to the analyzer. The reference label marks debit transactions as recurring when the generator sets `is_subscription` or assigns a rent/loan subcategory. On 160 eligible accounts and 30,709 debit transactions in the per-account 120-day windows, transaction precision was **0.497** (1,099 true positives, 1,114 false positives) and recall was **0.555** (882 false negatives). The [reproducible audit](experiments/external_bank_audit.py) and [original aggregate report](experiments/external_bank_report.json) record source commit, output hash, class counts, and country breakdown. Overdraft fees and internal transfers accounted for many false positives; mobile charges and rent accounted for many misses. There were 105 merchant groups containing both recurring and nonrecurring transactions.

The failed audit became development data. We excluded explicit nonpayment debits such as overdraft fees, transfers, and cash withdrawals, aligned calibration and test scoring with the CLI's two-observation candidate minimum, and added a separate 500-customer run from the same generator (seed 4402) to training. The [development rerun](experiments/external_bank_development_report.json) reached 0.944 precision and 0.878 recall. An intermediate frozen candidate reached 0.943 precision and 0.886 recall on a [new 200-customer seed 8821](experiments/external_bank_holdout_report.json), but it failed an existing Audible introductory-price regression test. We corrected the branch weighting, reran the regression suite, and froze the current model before a second new seed. The [final holdout report](experiments/external_bank_final_holdout_report.json) for 200 customers, seed 9937, records 89,351 source rows, 318 eligible accounts, 54,741 evaluated debits, 3,268 true positives, 175 false positives, and 354 false negatives: **0.949 precision and 0.902 recall**. Each US, UK, and French subset exceeds 0.93 precision and 0.87 recall. Both seeds are fresh from training, but share the training generator's mechanisms, so they do not establish performance on an independent generator or arbitrary real statements.

To reproduce the third source, clone the pinned generator into `data/raw/external_confirmation/synthetic_bank`, install its requirements, and run `python -m bank_gen.main --country mix --customers 500 --seed 4402 --start 2025-01-01 --end 2025-06-30 --format csv --output ./training_output` in that checkout. Use the same dates and `--customers 200 --seed 9937 --output ./final_holdout_output` to reproduce the final holdout. The reports include output SHA-256 values. Raw outputs remain excluded from Git.

The numeric thresholds are met on the recorded synthetic sets, but **the full gate is not yet satisfied**: earlier models and thresholds were evaluated on the same Household and Misata test identities, so those results cannot be called untouched confirmation for those sources. The new bank seed is held out from training, but comes from a generator now used in training. Candidate-group calibration does not establish reliable confidence on real statements. The separate generator check below supplies independent synthetic confirmation; it does not reset the original test identities or establish arbitrary statement-format support.

A separate, untrained [Household Spend Intelligence generator](https://github.com/ReethuVennam/household-spend-intelligence/tree/5d479d334edfa341c4825574ddff535ece610c7c) supplied another fresh synthetic confirmation. With its `starter` scale, seed 6307, and 100 profiles, the frozen analyzer received only account, date, descriptor, and amount from 50,000 generated rows. The [audit script](experiments/household_spend_audit.py) joined the separate transaction-level recurrence labels only after inference. Its [aggregate report](experiments/household_spend_report.json) records 227 eligible accounts, 16,203 evaluated debits, 1,485 true positives, four false positives, and 15 false negatives: **0.997 precision and 0.990 recall**. The generator has no mixed-truth merchant groups in this window. Its checkout contained no license file, so raw generated records remain local and only aggregate results are committed. This independent synthetic confirmation strengthens the supported-format result, while arbitrary real-statement accuracy and confidence calibration remain unverified.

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

## Exploratory experiments (December 2026)

The reproducible [rule sweep](experiments/baseline_sweep.py) reads the checksum-pinned Household Budget tiny files. It evaluates debit transactions in January–June and July–December 2026 separately. Each unit is an account plus a merchant or descriptor group; a group is positive if any of its transactions has a recurring-series label. This is exploratory model selection, not a held-out test: the windows share accounts and the rules were inspected against both. The `oracle_merchant` condition groups with ground-truth merchant IDs to isolate timing and amount behavior. The descriptor conditions group by exact raw text or lowercase alphabetic tokens; neither is a validated merchant-matching system. Full counts are in [first-half results](experiments/household_jan_jun.json) and [second-half results](experiments/household_jul_dec.json).

| Grouping and rule | Jan–Jun precision / recall / F1 | Jul–Dec precision / recall / F1 |
| --- | --- | --- |
| Oracle merchant, current rule (3 payments, ±3 days, 30% amount range) | .979 / .585 / .732 | .978 / .763 / .857 |
| Oracle merchant, allow 2 payments | .686 / .665 / .675 | .717 / .839 / .773 |
| Oracle merchant, allow ±7 days | .970 / .691 / .807 | .979 / .775 / .865 |
| Oracle merchant, remove amount cap | .840 / .712 / .771 | .878 / .856 / .867 |
| Exact descriptor, current rule | .891 / .589 / .709 | .938 / .767 / .844 |
| Normalized descriptor, current rule | .903 / .589 / .713 | .924 / .767 / .838 |

The current rule misses 98 of 236 positive oracle groups in the first half: 21 have fewer than three observations, 47 fail the gap test, and 30 fail only the amount test. In the second half, the corresponding counts are 56 misses: 24, 10, and 22. Dropping to two payments produces 72 and 78 false positives, versus 3 and 4 for the current oracle rule. Widening the gap to seven days gives a useful first-half gain with only two additional false positives, but little second-half gain. Removing the amount cap gives more recall at 32 and 28 false positives. These results favor investigating calendar-aware gaps and amount variability by cadence rather than simply lowering the observation minimum or removing safeguards.

Simple descriptor normalization does not consistently improve F1 over exact descriptions here. Group counts change substantially (3,668 exact versus 2,358 normalized in the first half), so group-level scores alone cannot establish matching quality; merges can also hide errors. A transformer has no measured benefit yet. Measure alias-pair precision and recall and end-to-end series detection before choosing embeddings.

Limitations: this is one synthetic generator, with some merchant groups mixing recurring and discretionary purchases. The ground-truth merchant experiment leaks identity into grouping by design and cannot represent deployable performance. The positive-if-any group label can reward a detector that captures only part of a mixed series. The two windows are not independent account-disjoint samples. No next-date accuracy, cadence accuracy, calibration, or real-statement accuracy was measured.

## Implementation plan and decision gates

1. **Define the evaluation contract.** Fix an expense-only, account-scoped series definition; decide how mixed merchant histories and fewer-than-three-payment cases are labeled; and create transaction, series, merchant-pair, cadence, and next-date metrics. Establish account-disjoint train, validation, and untouched test splits. Keep all ground-truth merchant, category, stream, and generator fields outside inputs. Record coverage and class counts by cadence.
2. **Build a trustworthy baseline.** Adapt CSV import to an explicit account/transaction schema and debit convention. Implement simple descriptor normalization and candidate grouping. Compare fixed-day gaps with calendar-aware weekly, biweekly, and monthly rules, and test robust amount variation on validation accounts. Retain the three-observation rule as the default until a lower threshold is supported by evidence. Report errors on the untouched test accounts only after choices are frozen.
3. **Test merchant matching separately.** Assemble labeled same/different alias pairs with similar-name negatives and held-out merchants. Compare exact text, token normalization, and a lightweight string similarity method. Try a pretrained Sentence Transformer only if those baselines leave meaningful errors; choose its threshold on validation pairs. Then measure whether better pair matching improves full series detection without excessive false merges.
4. **Test learned recurrence only after grouping is credible.** Compare a timing-and-amount model with the rules on identical candidate groups and splits. Add description embeddings only as an ablation and retain the hybrid if it improves the predeclared primary metric and false-positive rate on untouched accounts. A small PyTorch model is a candidate, not a requirement.
5. **Expand the product after the evidence gate.** Implement next-date and cadence estimates, then text-based PDF import and a review interface. Treat scanned-PDF OCR as optional. Before real-data claims, verify MoneyVis provenance and license, annotate a suitable multi-account real sample, and evaluate account-disjoint generalization.

This section records the original plan before the experimental trained model. Its proposed evaluation improvements and held-out confirmation still apply; the earlier decision about whether to try embeddings has already been superseded by the trained-model checkpoint above.

## Prior external-data ideas

The original progress report proposed exploring [Plaid Sandbox transactions](https://plaid.com/docs/sandbox/test-users/) as a synthetic integration check and the [Berka / PKDD 1999 financial data](https://sorry.vse.cz/~berka/challenge/pkdd1999.html) for timing-pattern research. Neither source is part of the recorded downloads or current evaluation. Standing-order links would need verification before treating them as recurrence labels.
