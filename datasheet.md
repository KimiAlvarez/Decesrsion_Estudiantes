# Datasheet: Student Dropout & Academic Success (12k) 2026

## Motivation

**What is this dataset for?**
Practicing classification, regression and exploratory analysis on a university cohort across 8 programs. Primary target `dropout`; secondary target `final_gpa`.

**Why was it created?**
Many public tabular datasets lack a clean target or are full of missing values. This one is complete, documented and leakage-aware.

## Composition

**What do the instances represent?**
Each row is one synthetic university student. No real entities are described.

**How many instances?** 12,000

**What data does each instance consist of?**
23 columns: identifiers (student_id), features, outcome columns (final_gpa, dropout).

**Is there a label or target?**
Yes. `dropout` is binary (22.0% positive); `final_gpa` is continuous and right-skewed (log-transform recommended).

**Missing data?** None.

**Recommended splits:** random stratified split on `dropout`; rows are independent.

## Collection Process

**How was the data created?**
Synthetically generated with NumPy/pandas (seed 2501). A latent quality variable and context variables drive the features; outcomes are derived with logistic / log-normal links plus noise. `dropout` = 1 if the student left before graduating (about 22%).

## Preprocessing

None. Data is generated in its final format.

## Uses

**Suitable:** teaching, benchmarking, notebooks, EDA practice, evaluating leakage-awareness.
**Not suitable:** drawing conclusions about real students, real-world forecasting, or commercial decisions.

## Limitations

Relationships are programmatic and cleaner than real-world data. Names are random and not real. Outcome columns are deterministic-ish functions of the latent variables, so do not use them as features for `dropout`.

## Distribution and License

CC0 Public Domain.

## Maintenance

Maintained by the author on Kaggle (vedauv).
