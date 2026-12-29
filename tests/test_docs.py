"""Guards that keep the documentation honest.

These run under the normal pytest suite (and therefore in CI), so the
numbers, statuses, and links shown in the docs cannot silently drift away
from the implementation without a test failing.

Covers:
- the canonical metrics/statuses quoted in docs/getting-started.md,
- that every ```python fence in the public docs is at least syntactically valid,
- that every relative Markdown link in the public docs resolves to a real file,
- that the README quick start and the reference examples run,
- that the reference page lists every public name and the real defaults,
- that internal ticket IDs and planning files stay out of user-facing text.
"""

from __future__ import annotations

import contextlib
import io
import re
from dataclasses import asdict
from pathlib import Path

import pytest

import proxyscore
from proxyscore import MonitoringLimits, ProxyAudit, Status, Thresholds, Verdict, lift_table
from proxyscore.datasets import make_customer_health

REPO = Path(__file__).resolve().parent.parent
PUBLIC_DOCS = [
    REPO / "README.md",
    REPO / "CONTRIBUTING.md",
    REPO / "examples" / "README.md",
    REPO / "docs" / "README.md",
    REPO / "docs" / "getting-started.md",
    REPO / "docs" / "reference.md",
    REPO / "docs" / "proxy-metrics-guide.md",
    REPO / "docs" / "time-window-alignment.md",
    REPO / "docs" / "action-analysis.md",
    REPO / "docs" / "html-reports.md",
    REPO / "docs" / "score-comparison.md",
    REPO / "docs" / "monitoring.md",
    REPO / "docs" / "pca-loading-drift.md",
    REPO / "docs" / "cli.md",
    REPO / "docs" / "calibration.md",
    REPO / "docs" / "governance.md",
    REPO / "docs" / "multi-outcome-validation.md",
    REPO / "docs" / "business-recipes.md",
    REPO / "docs" / "construct-validity.md",
    REPO / "docs" / "measurement-invariance.md",
    REPO / "docs" / "survival-validation.md",
]
USER_FACING = [
    *(doc for doc in PUBLIC_DOCS if doc.name != "CONTRIBUTING.md"),
    REPO / "CHANGELOG.md",
    *sorted((REPO / "src" / "proxyscore").glob("*.py")),
]
IND = ["logins", "feature_depth", "support_tickets", "nps", "payment_delay_days"]


# --- the numbers the tutorial quotes -----------------------------------------


def test_healthy_audit_matches_docs():
    df = make_customer_health(n=3000, seed=7)
    report = ProxyAudit(
        indicators=df[IND],
        score=df["health_score"],
        outcome=df["churned"],
        segments=df["segment"],
        period=df["month"],
    ).run()

    assert report.verdict is Verdict.DIRECTIONAL
    assert report["indicators"].status is Status.WARN
    assert report["stability"].status is Status.PASS
    assert report["downstream"].status is Status.PASS
    assert report["leakage"].status is Status.PASS
    assert report["segments"].status is Status.PASS

    m = report["downstream"].metrics
    assert m["polarity"] == -1
    assert m["n_pos"] == 989
    assert m["n_neg"] == 2011
    assert round(m["auc_oriented"], 3) == 0.784
    assert round(m["spearman"], 3) == -0.462
    assert round(m["base_rate"], 3) == 0.330
    assert round(report["stability"].metrics["max_psi"], 3) == 0.023


def test_lift_table_band1_matches_docs():
    df = make_customer_health(n=3000, seed=7)
    lt = lift_table(df["health_score"], df["churned"], n_bands=10, ascending=True)
    assert round(lt.iloc[0]["outcome_rate"], 2) == 0.77
    assert round(lt.iloc[0]["lift"], 1) == 2.3


def test_leakage_failure_matches_docs():
    leak = make_customer_health(n=3000, seed=8, include_leak=True)
    report = ProxyAudit(
        indicators=leak[IND + ["renewal_meeting_declined"]],
        score=leak["health_score"],
        outcome=leak["churned"],
    ).run()
    assert report.verdict is Verdict.NOT_VALIDATED
    assert report["leakage"].status is Status.FAIL
    table = report["leakage"].details.set_index("indicator")
    assert round(table.loc["renewal_meeting_declined", "association"], 2) == 0.97


def test_drift_failure_matches_docs():
    drift = make_customer_health(n=4000, seed=9, drift=2.0)
    report = ProxyAudit(
        indicators=drift[IND],
        score=drift["health_score"],
        outcome=drift["churned"],
        period=drift["month"],
    ).run()
    assert report.verdict is Verdict.NOT_VALIDATED
    assert report["stability"].status is Status.FAIL
    assert round(report["stability"].metrics["max_psi"], 3) == 2.665


def test_no_outcome_skips_match_docs():
    df = make_customer_health(n=3000, seed=7)
    report = ProxyAudit(indicators=df[IND], score=df["health_score"]).run()
    assert report.verdict is Verdict.NOT_VALIDATED
    assert report["downstream"].status is Status.SKIP
    assert report["stability"].status is Status.SKIP
    assert report["segments"].status is Status.SKIP
    assert report["indicators"].status is Status.WARN  # indicator check still runs


# --- structural guards on the docs themselves --------------------------------


def _python_fences(text: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


@pytest.mark.parametrize("doc", PUBLIC_DOCS, ids=lambda p: p.name)
def test_python_fences_are_syntactically_valid(doc):
    """Every ```python block must parse (templates with placeholders are fine —
    compile() checks syntax, not undefined names)."""
    for i, code in enumerate(_python_fences(doc.read_text(encoding="utf-8"))):
        compile(code, f"{doc.name}#py{i}", "exec")


_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


@pytest.mark.parametrize("doc", PUBLIC_DOCS, ids=lambda p: p.name)
def test_relative_links_resolve(doc):
    text = doc.read_text(encoding="utf-8")
    for target in _LINK.findall(text):
        if doc == REPO / "README.md":
            assert target.startswith(("https://", "#")), f"Relative link on PyPI: {target}"
            target = target.removeprefix("https://github.com/mbagalman/proxyscore/blob/main/")
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path_part = target.split("#", 1)[0]
        if not path_part:
            continue
        resolved = (doc.parent / path_part).resolve()
        assert resolved.exists(), f"{doc.name}: broken link -> {target}"


_INTERNAL = re.compile(r"\bBR-\d+|business-readiness-backlog|docs/internal|`internal/`|\bdev/")


@pytest.mark.parametrize("path", USER_FACING, ids=lambda p: p.relative_to(REPO).as_posix())
def test_no_internal_references(path):
    """Ticket IDs and planning files belong in dev/, not in user-facing text."""
    found = _INTERNAL.findall(path.read_text(encoding="utf-8"))
    assert not found, f"{path.name}: internal references {found}"


def test_readme_quick_start_runs_and_matches_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = (REPO / "README.md").read_text(encoding="utf-8")
    shown = re.search(r"```text\n(.*?)```", text, flags=re.DOTALL)
    assert shown is not None
    namespace: dict = {}
    outputs = []
    for code in _python_fences(text):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(code, namespace)
        outputs.append(out.getvalue())
    assert outputs[0].split() == shown.group(1).split()


def test_reference_examples_run():
    text = (REPO / "docs" / "reference.md").read_text(encoding="utf-8")
    namespace: dict = {}
    for code in _python_fences(text):
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, namespace)


def test_reference_lists_every_public_name():
    text = (REPO / "docs" / "reference.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"^\| `(\w+)` \|", text, flags=re.MULTILINE))
    assert set(proxyscore.__all__) - listed == set()


@pytest.mark.parametrize(
    "config", [Thresholds(), MonitoringLimits()], ids=lambda c: type(c).__name__
)
def test_reference_defaults_match_code(config):
    text = (REPO / "docs" / "reference.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| `(\w+)` \| `([^`]+)` \|", text, flags=re.MULTILINE))
    for name, value in asdict(config).items():
        if name == "leak_name_patterns":
            continue
        assert rows.get(name) == str(value), f"{name}: documented {rows.get(name)}, actual {value}"
