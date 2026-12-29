"""The decision-grade audit: run every applicable check, grade the proxy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from ._utils import aligned_series, as_indicator_frame, check_unique_index, validate_score
from .bias import check_segments
from .config import Thresholds
from .construct import CompositeScore
from .governance import GovernanceContext, GovernanceManifest, create_governance_manifest
from .indicators import check_indicators
from .leakage import check_leakage
from .results import CheckResult, Status
from .stability import check_stability
from .validation import check_downstream

if TYPE_CHECKING:
    from .actions import ActionAnalysis


class Verdict(str, Enum):
    """Overall grade of the proxy score.

    - ``decision_grade``: strong signal against a delayed hard outcome
      and all checks within the supplied scope passed. Evidence for
      evaluating potential per-record use.
    - ``directional``: no failed checks, but signal is moderate or some
      evidence is missing - usable for dashboards and trend reading,
      not for automated per-record action.
    - ``not_validated``: at least one failed check, or no outcome
      provided - the score is an untested hypothesis, not a measurement.
    """

    DECISION_GRADE = "decision_grade"
    DIRECTIONAL = "directional"
    NOT_VALIDATED = "not_validated"


@dataclass
class AuditReport:
    """Container for all check results plus the overall verdict."""

    verdict: Verdict
    verdict_reason: str
    results: list[CheckResult] = field(default_factory=list)
    scope: dict[str, Any] = field(default_factory=dict)
    action_analysis: ActionAnalysis | None = None
    governance_manifest: GovernanceManifest | None = None

    def __getitem__(self, name: str) -> CheckResult:
        for r in self.results:
            if r.name == name:
                return r
        raise KeyError(name)

    def summary(self) -> pd.DataFrame:
        """One row per check: name, status, summary text."""
        return pd.DataFrame(
            (
                {"check": r.name, "status": r.status.value, "summary": r.summary}
                for r in self.results
            ),
            columns=["check", "status", "summary"],
        )

    def to_markdown(self) -> str:
        """Full report as a markdown document."""
        lines = [
            "# Proxy score audit",
            "",
            f"**Verdict: `{self.verdict.value}`** - {self.verdict_reason}",
            "",
            "| Check | Status | Summary |",
            "| --- | --- | --- |",
        ]
        for r in self.results:
            summary = r.summary.replace("|", "\\|")
            lines.append(f"| {r.name} | {r.status.symbol} | {summary} |")
        if self.governance_manifest is not None:
            manifest = self.governance_manifest
            lines += [
                "",
                "## Governance manifest",
                "",
                f"- schema_version: {manifest.schema_version}",
                f"- generated_at: {manifest.generated_at}",
                f"- package_version: {manifest.package_version}",
                f"- configuration_fingerprint: {manifest.configuration_fingerprint}",
            ]
            context = {
                key: value
                for key, value in manifest.context.items()
                if value not in (None, [], {})
            }
            if context:
                lines += ["", "Governance context:", ""]
                for key, value in context.items():
                    lines.append(f"- {key}: {value}")
            if manifest.row_counts:
                lines += ["", "Row counts:", ""]
                for key, value in manifest.row_counts.items():
                    lines.append(f"- {key}: {value}")
            for warning in manifest.warnings:
                lines += ["", f"> {warning}"]
        for r in self.results:
            lines += ["", f"## {r.name}", ""]
            lines.append(f"**{r.status.symbol}** {r.summary}")
            if r.metrics:
                lines += ["", "Metrics:", ""]
                for k, v in r.metrics.items():
                    if isinstance(v, float):
                        lines.append(f"- {k}: {v:.4g}")
                    else:
                        lines.append(f"- {k}: {v}")
            if r.details is not None and len(r.details) > 0:
                try:
                    table = r.details.to_markdown(index=False, floatfmt=".3f")
                except ImportError:  # tabulate not installed
                    table = "```\n" + r.details.to_string(index=False) + "\n```"
                lines += ["", table]
            for n in r.notes:
                lines += ["", f"> {n}"]
        lines.append("")
        return "\n".join(lines)

    def attach_action_analysis(self, analysis: ActionAnalysis) -> AuditReport:
        """Attach ``analyze_actions`` output for inclusion in rich report formats."""
        from .actions import ActionAnalysis

        if not isinstance(analysis, ActionAnalysis):
            raise TypeError("analysis must be an ActionAnalysis")
        self.action_analysis = analysis
        return self

    def to_html(
        self,
        *,
        title: str = "Proxy score audit",
        metadata: Mapping[str, Any] | None = None,
        max_detail_rows: int | None = 100,
        generated_at: datetime | None = None,
    ) -> str:
        """Return a self-contained, accessible HTML audit report."""
        from .html_report import render_audit_html

        return render_audit_html(
            self,
            title=title,
            metadata=metadata,
            max_detail_rows=max_detail_rows,
            generated_at=generated_at,
        )

    def write_html(
        self,
        path: str | Path,
        *,
        title: str = "Proxy score audit",
        metadata: Mapping[str, Any] | None = None,
        max_detail_rows: int | None = 100,
        generated_at: datetime | None = None,
    ) -> Path:
        """Write a self-contained HTML audit report and return its path."""
        from .html_report import write_audit_html

        return write_audit_html(
            self,
            path,
            title=title,
            metadata=metadata,
            max_detail_rows=max_detail_rows,
            generated_at=generated_at,
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        checks = ", ".join(f"{r.name}={r.status.value}" for r in self.results)
        return f"AuditReport(verdict={self.verdict.value!r}, {checks})"


class ProxyAudit:
    """Audit a proxy score for a latent business construct.

    Parameters
    ----------
    indicators:
        DataFrame of numeric indicator columns (one row per entity, or per
        entity-period).
    score:
        The proxy score to audit. If omitted, an equal-weight z-score
        composite of the indicators is built and audited (and the report
        notes this).
    outcome:
        Optional delayed hard outcome (binary or continuous) used for
        downstream validation, segment-validity, and leakage checks.
        Must be observed *after* the score window.
    segments:
        Optional categorical segment labels (plan tier, region, ...).
    period:
        Optional period labels (months, quarters, ...) for stability
        monitoring. Any sortable values work.
    thresholds:
        Optional :class:`proxyscore.Thresholds` overriding the defaults.

    Examples
    --------
    >>> from proxyscore import ProxyAudit
    >>> from proxyscore.datasets import make_customer_health
    >>> df = make_customer_health()
    >>> indicator_cols = ["logins", "feature_depth", "support_tickets", "nps", "payment_delay_days"]
    >>> report = ProxyAudit(
    ...     indicators=df[indicator_cols],
    ...     score=df["health_score"],
    ...     outcome=df["churned"],
    ...     segments=df["segment"],
    ...     period=df["month"],
    ... ).run()
    >>> report.verdict  # doctest: +SKIP
    <Verdict.DECISION_GRADE: 'decision_grade'>
    """

    def __init__(
        self,
        indicators: pd.DataFrame,
        score: Any = None,
        outcome: Any = None,
        segments: Any = None,
        period: Any = None,
        thresholds: Thresholds | None = None,
        governance: GovernanceContext | Mapping[str, Any] | None = None,
        governance_strict: bool = False,
    ):
        self.thresholds = thresholds or Thresholds()
        self.governance = governance
        self.governance_strict = governance_strict

        self.indicators = as_indicator_frame(indicators)
        check_unique_index(self.indicators.index, "indicators")
        idx = self.indicators.index

        self.score_provided = score is not None
        if score is None:
            self.score = CompositeScore().fit_transform(self.indicators)
        else:
            self.score = aligned_series(score, "proxy_score", idx)
            validate_score(self.score)
        self.outcome = aligned_series(outcome, "outcome", idx) if outcome is not None else None
        self.segments = aligned_series(segments, "segment", idx) if segments is not None else None
        self.period = aligned_series(period, "period", idx) if period is not None else None

        n_initial = len(self.indicators)
        max_audit_rows = self.thresholds.max_audit_rows
        self._audit_rows: int | None = None
        self._downsampled_from: int | None
        if max_audit_rows is not None and n_initial > max_audit_rows:
            self._downsampled_from = n_initial
            self._audit_rows = max_audit_rows
            sample_idx = self.indicators.sample(n=max_audit_rows, random_state=42).index
            self.indicators = self.indicators.loc[sample_idx]
            self.score = self.score.loc[sample_idx]
            if self.outcome is not None:
                self.outcome = self.outcome.loc[sample_idx]
            if self.segments is not None:
                self.segments = self.segments.loc[sample_idx]
            if self.period is not None:
                self.period = self.period.loc[sample_idx]
        else:
            self._downsampled_from = None

    def run(self) -> AuditReport:
        """Run all applicable checks and grade the score."""
        t = self.thresholds
        results: list[CheckResult] = []

        n_rows = len(self.indicators)
        if self._downsampled_from is not None:
            assert self._audit_rows is not None
            results.append(
                CheckResult(
                    "sample_size",
                    Status.PASS,
                    f"Audit randomly downsampled {self._downsampled_from} rows "
                    f"to {self._audit_rows} for performance. This preserves "
                    "statistical precision while saving memory.",
                    metrics={
                        "original_rows": self._downsampled_from,
                        "audit_rows": self._audit_rows,
                    },
                )
            )
        elif n_rows < t.min_audit_rows:
            results.append(
                CheckResult(
                    "sample_size",
                    Status.WARN,
                    f"Audit run on {n_rows} row(s), which is fewer than the "
                    f"recommended minimum of {t.min_audit_rows}. "
                    "Metrics may be noisy and validity conclusions may not generalize.",
                    metrics={"n_rows": n_rows, "min_audit_rows": t.min_audit_rows},
                )
            )

        ind = check_indicators(self.indicators, self.score, t)
        if not self.score_provided:
            ind.notes.insert(
                0,
                "No score was provided; an equal-weight z-score composite of the "
                "indicators was built and audited instead.",
            )
        results.append(ind)

        if self.period is not None:
            results.append(check_stability(self.score, self.period, thresholds=t))
        else:
            results.append(
                CheckResult(
                    "stability", Status.SKIP, "No period provided - stability not assessed."
                )
            )

        if self.outcome is not None:
            results.append(check_downstream(self.score, self.outcome, t))
            results.append(check_leakage(self.indicators, self.outcome, t))
        else:
            results.append(
                CheckResult(
                    "downstream",
                    Status.SKIP,
                    "No outcome provided - the score has not been validated against "
                    "any observable consequence of the construct.",
                )
            )
            results.append(
                CheckResult(
                    "leakage", Status.SKIP, "No outcome provided - leakage not assessed."
                )
            )

        if self.segments is not None:
            results.append(check_segments(self.score, self.segments, self.outcome, t))
        else:
            results.append(
                CheckResult(
                    "segments", Status.SKIP, "No segments provided - bias not assessed."
                )
            )

        verdict, reason = self._grade(results)
        original_rows = self._downsampled_from or n_rows
        audit_rows = n_rows
        indicator_count = self.indicators.shape[1]
        scope = {
            "original_rows": original_rows,
            "audit_rows": audit_rows,
            "indicator_count": indicator_count,
            "indicator_columns": list(self.indicators.columns),
            "score_supplied": self.score_provided,
            "outcome_supplied": self.outcome is not None,
            "segments_supplied": self.segments is not None,
            "period_supplied": self.period is not None,
        }
        manifest = create_governance_manifest(
            self.governance,
            row_counts={
                "original_rows": original_rows,
                "audit_rows": audit_rows,
                "indicator_columns": indicator_count,
                "outcome_rows": int(self.outcome.notna().sum()) if self.outcome is not None else 0,
                "segment_rows": (
                    int(self.segments.notna().sum()) if self.segments is not None else 0
                ),
                "period_rows": int(self.period.notna().sum()) if self.period is not None else 0,
            },
            checks={
                result.name: {
                    "status": result.status.value,
                    "metrics": result.metrics,
                }
                for result in results
            },
            thresholds=asdict(t),
            configuration=scope,
            strict=self.governance_strict,
        )
        return AuditReport(verdict, reason, results, scope=scope, governance_manifest=manifest)

    def _find_unassessable_checks(self, results: list[CheckResult]) -> list[str]:
        """Find checks that were skipped despite having their required inputs supplied.

        A SKIP on a check whose input was never supplied (e.g. no segments provided)
        means "not applicable". However, a SKIP *despite* a supplied input means evidence
        was insufficient inside the claimed validation scope (e.g. segments were provided,
        but they were all too small to evaluate). This must not be hidden behind a
        decision-grade verdict.

        'downstream' is excluded here because a skipped downstream check is a fatal
        error that downgrades the verdict to NOT_VALIDATED immediately in `_grade`.
        """
        supplied = {
            "stability": self.period is not None,
            "downstream": self.outcome is not None,
            "leakage": self.outcome is not None,
            "segments": self.segments is not None,
        }
        return [
            r.name
            for r in results
            if r.status is Status.SKIP and supplied.get(r.name, False) and r.name != "downstream"
        ]

    def _grade(self, results: list[CheckResult]) -> tuple[Verdict, str]:
        by_name = {r.name: r for r in results}
        fails = [r.name for r in results if r.status is Status.FAIL]
        warns = [r.name for r in results if r.status is Status.WARN]
        unassessable = self._find_unassessable_checks(results)

        if fails:
            return (
                Verdict.NOT_VALIDATED,
                f"failed check(s): {', '.join(fails)}. Fix these before relying on the score.",
            )
        downstream = by_name["downstream"]
        if downstream.status is Status.SKIP:
            return (
                Verdict.NOT_VALIDATED,
                "no downstream validation was possible (no outcome, or too little "
                "overlapping data). Without it the score is an untested hypothesis - "
                "collect a delayed hard outcome and re-audit.",
            )
        if downstream.status is Status.PASS:
            issues = []
            if warns:
                issues.append(f"warnings ({', '.join(warns)})")
            if unassessable:
                issues.append(
                    f"checks that could not be assessed despite supplied inputs "
                    f"({', '.join(unassessable)})"
                )
            if not issues:
                passed = ", ".join(r.name for r in results if r.status is Status.PASS)
                reason = (
                    "Strong downstream signal and all checks within the supplied scope passed. "
                    f"Passed checks include {passed}."
                )
                if self.period is None:
                    reason += " Stability was not assessed because no period was supplied."
                if self.segments is None:
                    reason += " Segments were not assessed because no segment labels were supplied."
                return Verdict.DECISION_GRADE, reason
            return (
                Verdict.DIRECTIONAL,
                f"strong downstream signal, but with {' and '.join(issues)}. "
                f"Suitable for dashboards and human-reviewed triage; resolve these "
                f"before automating decisions on it.",
            )
        return (
            Verdict.DIRECTIONAL,
            "moderate downstream signal. Suitable for directional dashboards and "
            "trend reading; not sharp enough for automated per-record decisions.",
        )
