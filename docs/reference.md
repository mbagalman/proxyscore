# Reference

Every public function and class, plus every default threshold. Import the names on this page from
`proxyscore` unless noted. For parameters and return values, run `help(name)` in Python, such as
`help(proxyscore.compare_scores)`.

- [Run an audit](#run-an-audit)
- [Run one check](#run-one-check)
- [Build a score](#build-a-score)
- [Prepare data](#prepare-data)
- [Choose cutoffs and compare versions](#choose-cutoffs-and-compare-versions)
- [Validate further](#validate-further)
- [Monitor](#monitor)
- [Record governance details](#record-governance-details)
- [Synthetic data](#synthetic-data)
- [Audit thresholds](#audit-thresholds)
- [Monitoring limits](#monitoring-limits)

## Run an audit

See [Getting started](getting-started.md) for a full example.

| Name | Purpose |
| --- | --- |
| `ProxyAudit` | Set up an audit from indicators and optional score, outcome, segments, and period. Call `.run()` to get an `AuditReport`. |
| `AuditReport` | The verdict, its reason, and all check results. Index it by check name, such as `report["downstream"]`. Export with `summary()`, `to_markdown()`, `to_html()`, or `write_html()`. Add cutoff results with `attach_action_analysis()`. |
| `Verdict` | `DECISION_GRADE`, `DIRECTIONAL`, or `NOT_VALIDATED`. |
| `CheckResult` | One check's `status`, `summary`, `metrics`, `details` table, and `notes`. |
| `Status` | `PASS`, `WARN`, `FAIL`, or `SKIP`. |
| `Thresholds` | The cutoffs used by the checks. See [Audit thresholds](#audit-thresholds). |

## Run one check

Each check in the audit is also a function you can call alone. The `check_*` functions return a
`CheckResult`; the others return the underlying numbers.

```python
from proxyscore import check_stability, lift_table
from proxyscore.datasets import make_customer_health

df = make_customer_health(n=3000, seed=7)

result = check_stability(df["health_score"], df["month"])
print(result.status, result.metrics)

# Band 1 holds the lowest health scores, where churn is highest
print(lift_table(df["health_score"], df["churned"], n_bands=10, ascending=True))
```

| Name | Purpose |
| --- | --- |
| `check_indicators` | Check missing data, constant columns, reliability, redundancy, and dominance by one indicator. |
| `check_stability` | Compare the score distribution in each period with a baseline period. |
| `check_downstream` | Check whether the score predicts the outcome. |
| `check_leakage` | Flag indicators that look like they contain the outcome. |
| `check_segments` | Compare score levels and predictive strength across segments. |
| `indicator_summary` | Quality table with one row per indicator. |
| `cronbach_alpha` | Internal consistency of a set of indicators. |
| `vif` | Variance inflation factor for each indicator. |
| `redundant_pairs` | Pairs of indicators with a correlation at or above a threshold. |
| `psi` | Population Stability Index between two samples. |
| `psi_over_time` | Population Stability Index for each period against a baseline period. |
| `downstream_validity` | AUC or rank correlation between a score and an outcome. |
| `lift_table` | Outcome rate and lift for each score band. |
| `leakage_scan` | Leakage results with one row per indicator. |
| `segment_summary` | Score and outcome statistics with one row per segment. |

## Build a score

See [Don't have a score yet?](getting-started.md#dont-have-a-score-yet) for examples.

| Name | Purpose |
| --- | --- |
| `CompositeScore` | Weighted average of scaled indicators. `scaling` is `"zscore"` (default), `"minmax"`, or `"rank"`. A row scores `NaN` when the indicators present carry less than `min_coverage` of the total weight (default `0.5`). |
| `PCAScore` | First principal component of the standardized indicators. A row with any missing indicator scores `NaN`. |

## Prepare data

See [Time-window alignment](time-window-alignment.md) and
[Business recipes and data adapters](business-recipes.md).

| Name | Purpose |
| --- | --- |
| `align_delayed_outcomes` | Match each score snapshot with outcomes that happened after it. |
| `AlignmentResult` | The aligned rows. `audit_inputs()` returns the arguments for `ProxyAudit`. |
| `AlignmentDiagnostics` | Counts of matched, unmatched, censored, and invalid rows, plus time lags. |
| `customer_health_recipe` | Recipe for customer-health scores checked against churn. |
| `lead_quality_recipe` | Recipe for lead scores checked against conversion. |
| `account_risk_recipe` | Recipe for risk scores checked against default. |
| `get_business_recipe` | Get a built-in recipe by name. |
| `list_business_recipes` | List the built-in recipes. |
| `BusinessRecipe` | A recipe's expected columns, horizon, and `prepare()` method. |
| `RecipeResult` | Prepared rows and row counts from a recipe. |
| `LocalCSVAdapter` | Load named tables from CSV files. |
| `LocalParquetAdapter` | Load named tables from Parquet files. |
| `TabularAdapter` | The interface to implement for your own data source. |
| `TabularData` | Loaded tables and their provenance. |
| `AdapterProvenance` | Where and when a set of tables was loaded. |
| `TableProvenance` | Source, format, row count, and columns for one table. |

## Choose cutoffs and compare versions

See [Operating-threshold and action analysis](action-analysis.md) and
[Comparing score versions](score-comparison.md).

| Name | Purpose |
| --- | --- |
| `analyze_actions` | Evaluate cutoffs, percentages, or fixed capacities, with optional costs and benefits. |
| `ActionAnalysis` | Results for each policy. Call `recommend()` to pick a candidate. |
| `ActionRecommendation` | One candidate policy with its objective and constraints. |
| `compare_scores` | Compare two score versions on the same records. |
| `ScoreComparison` | Tables covering performance, rank changes, segments, stability, and actions. |
| `ComparisonCoverage` | Which records were compared and which were excluded. |

## Validate further

See [Calibration](calibration.md), [Multi-outcome validation](multi-outcome-validation.md),
[Survival-style validation](survival-validation.md),
[Multi-construct validity](construct-validity.md), and
[Measurement invariance](measurement-invariance.md).

| Name | Purpose |
| --- | --- |
| `fit_and_assess_calibration` | Turn a score into a probability and test it on held-out rows. |
| `fit_calibrator` | Fit the probability mapping on its own. |
| `assess_calibration` | Test a mapping or existing probabilities on a separate sample. |
| `CalibrationModel` | A fitted mapping you can save and reuse. |
| `CalibrationAssessment` | Calibration metrics, curve, and warnings. |
| `validate_outcomes` | Check a score against several outcomes separately. |
| `compare_outcomes` | Compare two score versions against several outcomes. Accepts the optional arguments of `compare_scores`. |
| `OutcomeSpec` | One outcome's values, type, expected direction, window, and importance. |
| `OutcomeType` | Type alias: `"binary"` or `"continuous"`. |
| `OutcomePolarity` | Type alias: `"auto"`, `"positive"`, or `"negative"`. |
| `OutcomeImportance` | Type alias: `"required"` or `"supporting"`. |
| `OutcomeValidation` | Results for one outcome. |
| `MultiOutcomeReport` | Results for all outcomes and an overall verdict. |
| `MultiOutcomeComparison` | Version comparisons for all outcomes. |
| `assess_survival_validation` | Test a risk score when some records haven't been followed to the event. Needs the `survival` extra. |
| `SurvivalValidationAssessment` | Ranking and optional probability results at each horizon. |
| `assess_construct_validity` | Check whether survey-style constructs hold together and differ from each other. |
| `ConstructValidityAssessment` | AVE, HTMT+, loading, and polarity tables. |
| `assess_measurement_invariance` | Test whether constructs are measured the same way in each segment. |
| `MeasurementInvarianceAssessment` | Fit results for each level and the highest level supported. |

## Monitor

See [Repeatable batch monitoring](monitoring.md) and
[PCA loading-drift monitoring](pca-loading-drift.md).

| Name | Purpose |
| --- | --- |
| `create_monitoring_baseline` | Save an approved sample as the reference for later batches. |
| `MonitoringBaseline` | The saved reference. Use `save()` and `load()`. |
| `monitor_batch` | Compare a new batch with the baseline. |
| `MonitoringResult` | Alert state, exit code, checks, and exports for one batch. |
| `MonitoringCheck` | One monitoring check's status and metrics. |
| `MonitorStatus` | `INFORMATIONAL`, `WARNING`, `FAILURE`, or `NOT_ASSESSABLE`. |
| `MonitoringLimits` | The alert limits for monitoring. See [Monitoring limits](#monitoring-limits). |
| `ArtifactVersionError` | Raised when this version can't read a saved baseline. |
| `assess_pca_loading_drift` | Compare the structure of a new sample with a fitted `PCAScore`. |
| `PCALoadingDriftAssessment` | Similarity, loading changes, and intervals. |

## Record governance details

See [Governance and reproducibility manifests](governance.md).

| Name | Purpose |
| --- | --- |
| `GovernanceContext` | Owner, permitted uses, population, and data windows for a score. |
| `GovernanceManifest` | The saved record attached to reports and monitoring results. |
| `create_governance_manifest` | Build a manifest directly. |
| `configuration_fingerprint` | Repeatable fingerprint of a configuration. |
| `redact_secrets` | Replace values whose keys look like credentials. |
| `GOVERNANCE_SCHEMA_VERSION` | Current manifest schema version. |
| `GovernanceVersionError` | Raised when a manifest uses an unsupported schema version. |

## Synthetic data

`make_customer_health` is imported from `proxyscore.datasets`. It creates account-month rows with
five indicators, a health score, and a churn outcome.

| Argument | Default | Meaning |
| --- | ---: | --- |
| `n` | `2000` | Number of rows. |
| `n_months` | `6` | Number of months, starting at `"2025-01"`. |
| `seed` | `0` | Random seed. |
| `include_leak` | `False` | Add an indicator that leaks the outcome. |
| `drift` | `0.0` | Amount the underlying health shifts in later months. About `1.0` triggers stability alerts. |

## Audit thresholds

Pass a `Thresholds` object to `ProxyAudit` or a `check_*` function. On the command line, use
`--threshold NAME=VALUE`. The defaults are common rules of thumb, so adjust them to your use case.

```python
from proxyscore import ProxyAudit, Thresholds

report = ProxyAudit(
    indicators=df[["logins", "feature_depth", "nps"]],
    score=df["health_score"],
    outcome=df["churned"],
    thresholds=Thresholds(min_auc_strong=0.75, psi_unstable=0.2),
).run()
```

| Threshold | Default | Effect |
| --- | ---: | --- |
| `min_audit_rows` | `100` | Warn when the audit has fewer rows. |
| `max_audit_rows` | `500000` | Audit a random sample of this size when there are more rows. `None` uses every row. |
| `max_missing_rate` | `0.2` | Warn when an indicator is missing in a larger share of rows. Monitoring fails above it. |
| `min_item_rest_corr` | `0.1` | Warn when an indicator's absolute correlation with the others is lower. Applies to reflective constructs. |
| `min_cronbach_alpha` | `0.7` | Warn when Cronbach's alpha is lower. Applies to reflective constructs. |
| `max_pairwise_corr` | `0.9` | Warn when two indicators have an absolute correlation this high. |
| `max_vif` | `10.0` | Warn when an indicator's variance inflation factor is higher. |
| `max_score_indicator_corr` | `0.95` | Warn when one indicator's absolute correlation with the score is this high. |
| `psi_stable` | `0.1` | Warn when the Population Stability Index is this high. |
| `psi_unstable` | `0.25` | Fail when the Population Stability Index is this high. |
| `min_period_rows` | `50` | Don't grade periods with fewer rows. |
| `min_auc_strong` | `0.65` | Binary outcomes: pass when the oriented AUC is this high. |
| `min_auc_weak` | `0.55` | Binary outcomes: fail when the oriented AUC is lower. |
| `min_corr_strong` | `0.3` | Continuous outcomes: pass when the absolute rank correlation is this high. |
| `min_corr_weak` | `0.1` | Continuous outcomes: fail when the absolute rank correlation is lower. |
| `min_class_count` | `10` | Binary outcomes: skip validation when either class has fewer rows. |
| `max_segment_smd` | `0.5` | Warn when a segment's standardized score gap is larger. |
| `max_segment_auc_gap` | `0.1` | Binary outcomes: warn when AUC varies more than this across segments. |
| `max_segment_corr_gap` | `0.2` | Continuous outcomes: warn when rank correlation varies more than this across segments. |
| `min_segment_size` | `30` | Don't grade segments with fewer rows. |
| `leak_auc` | `0.9` | Binary outcomes: fail when a single indicator's oriented AUC is this high. |
| `leak_corr` | `0.8` | Continuous outcomes: fail when a single indicator's absolute rank correlation is this high. |
| `min_leak_rows` | `10` | Report indicators with fewer usable rows as not assessed. |

`leak_name_patterns` is the list of words that make an indicator's name look like an outcome:
`churn`, `renew`, `cancel`, `terminat`, `outcome`, `target`, `label`, `won`, `lost`, `converted`,
and `closed`. See [Tightening the thresholds](getting-started.md#tightening-the-thresholds) to add
to it or replace it.

## Monitoring limits

Pass a `MonitoringLimits` object to `create_monitoring_baseline`. On the command line, use
`--limit NAME=VALUE` with `proxyscore baseline`. The limits are saved with the baseline.

| Limit | Default | Effect |
| --- | ---: | --- |
| `missing_rate_warning_delta` | `0.05` | Warn when an indicator's missing rate rises by this much. |
| `volume_warning_low` | `0.5` | Warn when rows fall below this multiple of the baseline. |
| `volume_warning_high` | `2.0` | Warn when rows exceed this multiple of the baseline. |
| `volume_failure_low` | `0.1` | Fail when rows fall below this multiple of the baseline. |
| `volume_failure_high` | `10.0` | Fail when rows exceed this multiple of the baseline. |
| `performance_warning_drop` | `0.05` | Warn when AUC or rank correlation drops by this much. |
| `performance_failure_drop` | `0.1` | Fail when AUC or rank correlation drops by this much. |
| `pca_cosine_warning_below` | `0.98` | Warn when loading similarity is lower. |
| `pca_cosine_failure_below` | `0.95` | Fail when loading similarity is lower. |
| `pca_loading_delta_warning` | `0.1` | Warn when any loading changes by this much. |
| `pca_loading_delta_failure` | `0.2` | Fail when any loading changes by this much. |
| `pca_explained_variance_drop_warning` | `0.05` | Warn when explained variance drops by this much. |
| `pca_explained_variance_drop_failure` | `0.1` | Fail when explained variance drops by this much. |
| `pca_min_complete_rows` | `100` | Complete rows needed to check loading drift. |
| `pca_bootstrap_samples` | `200` | Bootstrap samples used for loading-drift intervals. |

Monitoring also uses the audit thresholds. Performance below the "strong" level triggers a warning
and performance below the "weak" level triggers a failure, even without a drop from the baseline.
