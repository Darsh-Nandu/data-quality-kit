"""Turning results into a web page or Markdown."""

from __future__ import annotations

import json
from importlib import resources
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dqk.scoring.scorer import QualityReport

_SLOT = '<script id="dqk-boot" type="application/json">null</script>'


def render_html(**boot: Any) -> str:
    """The app as one HTML file, with ``boot`` embedded as its data.

    The same file is the saved report, the local app and the online demo. It makes no network
    requests, so a saved report also works offline and years from now.
    """
    page = resources.files("dqk").joinpath("_web/app.html").read_text(encoding="utf-8")
    if _SLOT not in page:
        raise RuntimeError("The web app is missing or out of date. Run: cd web && npm run build")
    # '<' is escaped so that a cell containing '</script>' cannot break out of the data block.
    data = json.dumps(boot, default=str, ensure_ascii=False).replace("<", "\\u003c")
    return page.replace(_SLOT, _SLOT.replace("null", data, 1), 1)


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").replace("<", "&lt;")


def render_markdown(report: QualityReport) -> str:
    """A short summary for pull requests and CI logs."""
    verdict = "✅ Passed" if report.passed else "❌ Blocked"
    lines = [
        f"### {verdict}: {_cell(report.dataset_source)} scored {report.score.overall:g}/100",
        "",
        f"{report.n_rows:,} rows, {report.n_cols} columns.",
    ]
    lines += [f"- {_cell(reason)}" for reason in report.gate.reasons]
    serious = [i for i in report.issues if i.severity.value in ("fail", "warn")]
    if serious:
        lines += ["", "| | Problem | Suggested fix |", "|---|---|---|"]
        lines += [
            f"| {'🔴' if i.severity.value == 'fail' else '🟡'} | {_cell(i.message)} "
            f"| {_cell(i.fix)} |"
            for i in serious[:25]
        ]
        if len(serious) > 25:
            lines.append(f"\n{len(serious) - 25} more not shown.")
    return "\n".join(lines) + "\n"
