# Documentation

New to `proxyscore`? Read [Getting started](getting-started.md) first. The other guides stand
alone, so go straight to the one you need.

## Start here

- **[Getting started](getting-started.md):** run an audit, read the verdict and each check, then
  use your own data.
- **[A practitioner's guide to proxy metrics](proxy-metrics-guide.md):** the ideas behind the tool,
  from choosing indicators to deciding what a score is good enough for.
- **[Command-line interface](cli.md):** run audits, comparisons, and monitoring without writing
  Python.
- **[Reference](reference.md):** every public function and class, and all default thresholds.

## Prepare data

- **[Time-window alignment](time-window-alignment.md):** match score snapshots with outcomes that
  happened later.
- **[Business recipes and data adapters](business-recipes.md):** prepare customer-health,
  lead-quality, and account-risk data from CSV, Parquet, or SQL.

## Validate and decide

- **[Operating-threshold and action analysis](action-analysis.md):** compare cutoffs by workload,
  error rates, and cost.
- **[Probability calibration](calibration.md):** turn a score into a probability and test it.
- **[Multi-outcome validation](multi-outcome-validation.md):** check a score against several
  outcomes without averaging them.
- **[Comparing score versions](score-comparison.md):** see whether a new version is better and which
  records it affects.

## Monitor and report

- **[Repeatable batch monitoring](monitoring.md):** compare each new batch with an approved baseline.
- **[PCA loading-drift monitoring](pca-loading-drift.md):** detect changes in how indicators combine
  in a PCA score.
- **[Standalone HTML reports](html-reports.md):** share results with people who don't use Python.
- **[Governance and reproducibility manifests](governance.md):** record ownership, permitted uses,
  and data versions.

## Advanced statistics

- **[Survival-style validation](survival-validation.md):** test scores when some records haven't been
  followed long enough to see the event.
- **[Multi-construct validity](construct-validity.md):** check whether survey-style constructs are
  distinct from each other.
- **[Measurement invariance](measurement-invariance.md):** test whether constructs are measured the
  same way in every segment.

See the [changelog](../CHANGELOG.md) for what changed in each release and the
[examples](../examples/README.md) for a runnable script and CLI configs.
