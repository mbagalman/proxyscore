# proxyscore

**Construct, validate, and monitor proxy scores for latent business constructs.**

*For when the business needs a number for something it cannot directly observe.*

[![CI](https://github.com/mbagalman/proxyscore/actions/workflows/ci.yml/badge.svg)](https://github.com/mbagalman/proxyscore/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/mbagalman/proxyscore/blob/main/LICENSE)

Customer health, lead quality, engagement, account risk, brand strength, demand — businesses
constantly need numbers for things nobody can measure directly. Analysts answer with proxy
scores: weighted composites of observable indicators. What's usually missing is any rigorous
answer to the question that follows: **is this score real, or are we just compounding noise?**

`proxyscore` is a validation toolkit for exactly that question. It audits a proxy score for:

| Check | Question it answers |
| --- | --- |
| **indicators** | Are the inputs healthy? Missingness, dead columns, weak items, reliability (Cronbach's alpha), redundancy (correlation pairs, VIF), single-indicator dominance. |
| **stability** | Does the score distribution hold still over time? Population Stability Index per period with the standard 0.10 / 0.25 bands. |
| **downstream** | Does the score predict a *delayed hard outcome* it should predict (renewal, churn, conversion)? AUC / rank correlation, lift and capture by score band, automatic polarity detection. |
| **leakage** | Is the score secretly built from the outcome? Flags indicators with implausibly strong standalone association with the outcome, and leak-suggestive column names. |
| **segments** | Does the score mean the same thing for every segment? Score-level gaps on one pooled within-segment standardized scale and per-segment validity divergence. |

The audit ends in one of three verdicts:

- **`decision_grade`**: strong signal and no problems in any check you supplied. The score is a
  strong *candidate* for automated per-record decisions, not an automatic green light.
- **`directional`**: moderate signal, or something unresolved. Use it for dashboards, trends, and
  human-reviewed triage, not for automated action.
- **`not_validated`**: a check failed, or there was no usable outcome to test against. The score is
  an untested hypothesis, not a measurement.

[Reading the verdict](https://github.com/mbagalman/proxyscore/blob/main/docs/getting-started.md#2-reading-the-verdict) explains what each verdict does
and doesn't establish.

## Install

Requires Python 3.10 or later.

```bash
python -m pip install proxyscore
```

Two optional extras are available:

```bash
python -m pip install "proxyscore[parquet]"   # read Parquet files
python -m pip install "proxyscore[survival]"  # validate time-to-event outcomes
```

## Quick start

This example uses a synthetic dataset included with the package.

```python
from proxyscore import ProxyAudit
from proxyscore.datasets import make_customer_health

df = make_customer_health(n=3000, seed=7)
report = ProxyAudit(
    indicators=df[["logins", "feature_depth", "support_tickets", "nps", "payment_delay_days"]],
    score=df["health_score"],  # optional: omit to have one built for you
    outcome=df["churned"],     # what the score should predict, observed later
    segments=df["segment"],    # optional
    period=df["month"],        # optional
).run()

print(report.verdict)
print(report.summary()[["check", "status"]].to_string(index=False))
```

```text
Verdict.DIRECTIONAL
     check status
indicators   warn
 stability   pass
downstream   pass
   leakage   pass
  segments   pass
```

The score predicts churn well (AUC 0.784), but the indicator check raised a reliability warning, so
the verdict is `directional`. To see why, and whether that warning matters, read the report:

```python
print(report.to_markdown())            # full report as text
report.write_html("proxy-audit.html")  # the same report as a file to share
```

**Next:** [Getting started](https://github.com/mbagalman/proxyscore/blob/main/docs/getting-started.md) explains each result and shows how to use your own
data. With your own data, make sure every outcome was observed *after* the indicators were measured.

## What do you want to do?

| I want to… | Guide |
| --- | --- |
| Learn with a full example | [Getting started](https://github.com/mbagalman/proxyscore/blob/main/docs/getting-started.md) |
| Build a score from indicators | [Build a score](https://github.com/mbagalman/proxyscore/blob/main/docs/getting-started.md#dont-have-a-score-yet) |
| Match scores with later outcomes | [Time-window alignment](https://github.com/mbagalman/proxyscore/blob/main/docs/time-window-alignment.md), [Business recipes](https://github.com/mbagalman/proxyscore/blob/main/docs/business-recipes.md) |
| Choose a cutoff | [Action analysis](https://github.com/mbagalman/proxyscore/blob/main/docs/action-analysis.md) |
| Turn a score into a probability | [Probability calibration](https://github.com/mbagalman/proxyscore/blob/main/docs/calibration.md) |
| Test against several outcomes, or time until an event | [Multi-outcome validation](https://github.com/mbagalman/proxyscore/blob/main/docs/multi-outcome-validation.md), [Survival-style validation](https://github.com/mbagalman/proxyscore/blob/main/docs/survival-validation.md) |
| Compare two versions of a score | [Comparing score versions](https://github.com/mbagalman/proxyscore/blob/main/docs/score-comparison.md) |
| Monitor new batches of scores | [Batch monitoring](https://github.com/mbagalman/proxyscore/blob/main/docs/monitoring.md), [PCA loading drift](https://github.com/mbagalman/proxyscore/blob/main/docs/pca-loading-drift.md) |
| Check survey-style constructs | [Construct validity](https://github.com/mbagalman/proxyscore/blob/main/docs/construct-validity.md), [Measurement invariance](https://github.com/mbagalman/proxyscore/blob/main/docs/measurement-invariance.md) |
| Share results or document approval | [HTML reports](https://github.com/mbagalman/proxyscore/blob/main/docs/html-reports.md), [Governance](https://github.com/mbagalman/proxyscore/blob/main/docs/governance.md) |
| Work from the command line | [Command-line interface](https://github.com/mbagalman/proxyscore/blob/main/docs/cli.md) |
| Look up functions and default thresholds | [Reference](https://github.com/mbagalman/proxyscore/blob/main/docs/reference.md) |

All guides are listed in the [documentation index](https://github.com/mbagalman/proxyscore/blob/main/docs/README.md).

## Why the outcome matters

You can't check a proxy score against the hidden concept itself, only against observable results the
concept should drive. That's why no score gets past `not_validated` without a later, real-world
outcome: a score that has never been confronted with reality is an opinion with units.

[A practitioner's guide to proxy metrics](https://github.com/mbagalman/proxyscore/blob/main/docs/proxy-metrics-guide.md) covers the ideas in depth,
including types of construct, validity, leakage, drift, and Goodhart's Law.

## What this library is not

- **Not a structural equation modeling (SEM) package.** For full SEM on survey data, use `semopy` or
  `lavaan`. `proxyscore` is built for messy behavioral and transactional data.
- **Not an ML observability platform.** Tools like Evidently monitor model inputs and outputs.
  `proxyscore` tests whether a score measures the *hidden concept* it claims to.
- **Not a guarantee.** Leakage and bias checks are heuristics. The only firm protection against
  leakage is to capture indicators before the outcome window opens.

## Roadmap

Planned improvements:

- Support for pandas 4, which drops lowercase day units in durations such as `horizon="10d"`
- A way to declare reverse-oriented indicators once, so reliability checks no longer need them
  flipped by hand
- Faster redundancy checks for very wide indicator sets

See the [changelog](https://github.com/mbagalman/proxyscore/blob/main/CHANGELOG.md) for what each release added.

Contributions and issue reports are welcome. See
[CONTRIBUTING](https://github.com/mbagalman/proxyscore/blob/main/CONTRIBUTING.md) to get started.

## License

[MIT](https://github.com/mbagalman/proxyscore/blob/main/LICENSE)
