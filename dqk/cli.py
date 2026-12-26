"""The ``dqk`` command. Exit codes: 0 passed, 1 blocked by the gate, 2 could not run."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from dqk import __version__
from dqk.checks.registry import load_plugins, registry
from dqk.core.contract import Contract, ContractError
from dqk.core.dataset import DQKDataset
from dqk.core.loader import LoadError
from dqk.drift import DriftReport, compare_datasets
from dqk.scoring.scorer import QualityReport

app = typer.Typer(
    name="dqk",
    help="Find out what is wrong with a dataset before your model does.",
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
out = Console()
err = Console(stderr=True)

DEFAULT_CONTRACT = Path("dqk.yaml")
_COLOR = {"pass": "green", "info": "blue", "warn": "yellow", "fail": "red", "skip": "dim"}
_MARK = {"pass": "✓", "info": "·", "warn": "!", "fail": "✗", "skip": "-"}
_DRIFT_COLOR = {"none": "green", "moderate": "yellow", "severe": "red"}


class FailOn(str, Enum):
    fail = "fail"
    warn = "warn"
    never = "never"


class DriftFailOn(str, Enum):
    severe = "severe"
    moderate = "moderate"
    never = "never"


FormatOpt = Annotated[
    str | None, typer.Option("--format", "-f", help="csv, tsv, json, parquet, sql or hf.")
]
ContractOpt = Annotated[
    Path | None,
    typer.Option("--contract", help="Contract to apply. ./dqk.yaml is used when it exists."),
]
OutputOpt = Annotated[
    list[Path] | None,
    typer.Option("--output", "-o", help="Save the report. Can be given more than once."),
]


@contextmanager
def _clean_errors() -> Iterator[None]:
    """Show problems with the input as one line, not as a traceback."""
    try:
        yield
    except (LoadError, ContractError, KeyError, ValueError) as e:
        message = e.args[0] if isinstance(e, KeyError) and e.args else e
        err.print(f"[red]Error:[/red] {escape(str(message))}")
        raise typer.Exit(2) from e


def _read_contract(path: Path | None) -> Contract:
    if path is None:
        if not DEFAULT_CONTRACT.exists():
            return Contract()
        path = DEFAULT_CONTRACT
        err.print(f"[dim]Using contract {path}[/dim]")
    contract = Contract.load(path)
    load_plugins(contract.plugins, base=path.parent)
    return contract


def _names(text: str | None) -> list[str] | None:
    return [n.strip() for n in text.split(",") if n.strip()] if text else None


def _save(report: QualityReport | DriftReport, paths: list[Path] | None) -> None:
    for path in paths or []:
        report.save(path)
        out.print(f"[dim]Saved {escape(str(path))}[/dim]")


@app.command()
def check(
    source: Annotated[str, typer.Argument(help="File, URL, database URL or hf://dataset.")],
    format: FormatOpt = None,
    contract: ContractOpt = None,
    checks: Annotated[
        str | None, typer.Option("--checks", "-c", help="Only run these, comma separated.")
    ] = None,
    label: Annotated[str | None, typer.Option(help="Name of the label column.")] = None,
    min_score: Annotated[
        float | None, typer.Option("--min-score", "--fail-under", help="Block below this score.")
    ] = None,
    fail_on: Annotated[
        FailOn | None, typer.Option(help="Block on failed checks, on warnings too, or never.")
    ] = None,
    output: OutputOpt = None,
    hide_values: Annotated[
        bool, typer.Option("--hide-values", help="Leave cell values out of the saved report.")
    ] = False,
    track: Annotated[
        bool, typer.Option("--track", help="Add this run to the history shown in 'dqk ui'.")
    ] = False,
    query: Annotated[
        str, typer.Option(help="Query to run when the source is a database.")
    ] = "SELECT * FROM data",
    split: Annotated[str, typer.Option(help="Hugging Face split.")] = "train",
) -> None:
    """Check one dataset and exit with 1 if it should not be used."""
    with _clean_errors():
        rules = _read_contract(contract)
        if min_score is not None:
            rules.gate.min_score = min_score
        if fail_on is not None:
            rules.gate.fail_on = fail_on.value
        # Assigning skips validation, so check the final rules once more.
        rules = Contract.model_validate(rules.model_dump())
        with err.status("Checking..."):
            dataset = DQKDataset.load(
                source, format=format, split=split, sql_query=query, contract=rules
            )
            report = dataset.run_checks(checks=_names(checks), label_col=label)
        _print_report(report)
        shared = report.without_samples() if hide_values else report
        _save(shared, output)
        if track:
            from dqk.history import History

            History().add(shared.to_dict())
    if not report.passed:
        raise typer.Exit(1)


def _print_report(report: QualityReport) -> None:
    source = escape(report.dataset_source)
    out.print(f"\n[bold]{source}[/bold]  {report.n_rows:,} rows, {report.n_cols} columns\n")

    table = Table(box=None, padding=(0, 2, 0, 0), header_style="dim")
    for name, side in (("", "left"), ("Check", "left"), ("Score", "right"), ("Issues", "right")):
        table.add_column(name, justify=side)  # type: ignore[arg-type]
    for r in report.results:
        level = r.severity.value
        skipped = level == "skip"
        table.add_row(
            f"[{_COLOR[level]}]{_MARK[level]}[/]",
            r.check_name,
            "[dim]skipped[/dim]" if skipped else f"{r.score * 100:.0f}",
            "" if skipped else str(r.n_issues),
        )
    out.print(table)

    if report.issues:
        out.print()
    for i in report.issues:
        level = i.severity.value
        out.print(f"[{_COLOR[level]}]{_MARK[level]}[/] {escape(i.message)}", highlight=False)
        if level in ("fail", "warn") and i.fix:
            out.print(f"  [dim]{escape(i.fix)}[/dim]", highlight=False)
    if report.waived:
        out.print(f"\n[dim]{len(report.waived)} accepted in the contract and not counted.[/dim]")

    score = report.score
    note = f" [dim](capped from {score.capped_from:g})[/dim]" if score.capped_from else ""
    verdict = "[green]Passed[/green]" if report.passed else "[red]Blocked[/red]"
    out.print(f"\n[bold]{verdict}[/bold]  {score.overall:g}/100, grade {score.grade}{note}")
    for reason in report.gate.reasons:
        out.print(f"  {escape(reason)}", highlight=False)


@app.command()
def compare(
    reference: Annotated[str, typer.Argument(help="Baseline, usually the training data.")],
    current: Annotated[str, typer.Argument(help="New data, usually a production batch.")],
    contract: ContractOpt = None,
    columns: Annotated[
        str | None, typer.Option("--columns", "-c", help="Only compare these, comma separated.")
    ] = None,
    fail_on: Annotated[
        DriftFailOn | None, typer.Option(help="Drift level that blocks (default: severe).")
    ] = None,
    output: OutputOpt = None,
    ref_format: Annotated[str | None, typer.Option(help="Format of the reference.")] = None,
    cur_format: Annotated[str | None, typer.Option(help="Format of the new data.")] = None,
) -> None:
    """Compare new data with the training data and exit with 1 if it has drifted."""
    with _clean_errors():
        rules = _read_contract(contract)
        if fail_on is not None:
            rules.drift.fail_on = fail_on.value
        with err.status("Comparing..."):
            report = compare_datasets(
                DQKDataset.load(reference, format=ref_format, contract=rules),
                DQKDataset.load(current, format=cur_format, contract=rules),
                columns=_names(columns),
            )
        _print_drift(report)
        _save(report, output)
    if not report.passed:
        raise typer.Exit(1)


def _print_drift(report: DriftReport) -> None:
    names = f"{escape(report.reference_source)} → {escape(report.current_source)}"
    out.print(f"\n[bold]{names}[/bold]  {report.n_ref_rows:,} → {report.n_cur_rows:,} rows\n")
    diff = report.schema_diff
    for col in diff["removed"]:
        out.print(f"[red]✗[/red] Column '{escape(col)}' is gone.")
    for col, change in diff["type_changed"].items():
        out.print(f"[red]✗[/red] '{escape(col)}' changed: {change['from']} → {change['to']}.")
    for col in diff["added"]:
        out.print(f"[blue]·[/blue] New column '{escape(col)}'.")

    table = Table(box=None, padding=(0, 2, 0, 0), header_style="dim")
    table.add_column("Column")
    table.add_column("Drift")
    table.add_column("Size", justify="right")
    table.add_column("What changed", overflow="fold")
    for r in report.column_results:
        level = r.severity.value
        size = r.psi if r.psi is not None else r.js_distance
        table.add_row(
            escape(r.column),
            f"[{_DRIFT_COLOR[level]}]{level}[/]",
            "" if size is None else f"{size:.3f}",
            escape(r.note),
        )
    out.print(table)
    if report.skipped:
        out.print(f"[dim]Not compared: {escape(', '.join(report.skipped))}[/dim]")
    verdict = "[green]Passed[/green]" if report.passed else "[red]Blocked[/red]"
    n, total = len(report.drifted_columns), len(report.column_results)
    out.print(
        f"\n[bold]{verdict}[/bold]  {report.overall_severity.value} drift, "
        f"{n} of {total} columns changed"
    )


@app.command()
def init(
    source: Annotated[str, typer.Argument(help="A dataset you trust.")],
    output: Annotated[Path, typer.Option("--output", "-o")] = DEFAULT_CONTRACT,
    format: FormatOpt = None,
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Draft a contract from good data. Review it before you rely on it."""
    with _clean_errors():
        if output.exists() and not force:
            raise ContractError(f"{output} already exists. Use --force to overwrite it.")
        dataset = DQKDataset.load(source, format=format)
        contract = Contract.infer(dataset)
        output.write_text(
            f"# Drafted from {dataset.schema.source}. Tighten these rules to what you know.\n"
            + contract.to_yaml(),
            encoding="utf-8",
        )
    out.print(f"Wrote {escape(str(output))} with rules for {len(contract.columns)} columns.")
    out.print(f"Next: dqk check {escape(source)} --contract {escape(str(output))}")


@app.command()
def schema(
    source: Annotated[str, typer.Argument(help="File, URL, database URL or hf://dataset.")],
    format: FormatOpt = None,
) -> None:
    """Show the type and role inferred for each column."""
    with _clean_errors():
        dataset = DQKDataset.load(source, format=format)
    table = Table(box=None, padding=(0, 2, 0, 0), header_style="dim")
    for name in ("Column", "Type", "Role"):
        table.add_column(name)
    table.add_column("Missing", justify="right")
    table.add_column("Unique", justify="right")
    for c in dataset.schema.columns:
        table.add_row(
            escape(c.name),
            c.dtype.value,
            c.role.value,
            f"{c.missing_rate or 0:.1%}",
            "" if c.n_unique is None else f"{c.n_unique:,}",
        )
    out.print(table)


@app.command()
def sample(
    name: Annotated[str, typer.Argument(help="Sample to write. Leave out to list them.")] = "",
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Write a sample file with planted faults, to try the tool on."""
    from dqk.samples import SAMPLES

    if not name:
        for key, s in SAMPLES.items():
            out.print(f"[bold]{key}[/bold]  {s.about}")
        return
    with _clean_errors():
        if name not in SAMPLES:
            raise LoadError(f"No sample called '{name}'. Choose from: {', '.join(SAMPLES)}")
        path = Path(SAMPLES[name].file)
        if path.exists() and not force:
            raise LoadError(f"{path} already exists. Use --force to overwrite it.")
        SAMPLES[name].make().to_csv(path, index=False)
    out.print(f"Wrote {path}. Next: dqk check {path}")


@app.command("list-checks")
def list_checks(contract: ContractOpt = None) -> None:
    """List the available checks, including those from plugins."""
    with _clean_errors():
        _read_contract(contract)
    table = Table(box=None, padding=(0, 2, 0, 0), header_style="dim")
    table.add_column("Check")
    table.add_column("Weight", justify="right")
    table.add_column("Looks for")
    for name, cls in registry().items():
        table.add_row(name, f"{cls.weight:g}", cls.description)
    out.print(table)


@app.command()
def ui(
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8787,
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    allow_host: Annotated[
        list[str] | None, typer.Option(help="Extra host name that may reach the app.")
    ] = None,
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
) -> None:
    """Open the web app on this machine."""
    try:
        import uvicorn

        from dqk.server import create_app
    except ImportError as e:
        err.print(
            "[red]Error:[/red] The web app needs an extra: pip install 'dataqualitykit\\[ui]'"
        )
        raise typer.Exit(2) from e

    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
    out.print(f"DataQualityKit is running at [bold]{url}[/bold]  [dim](Ctrl+C to stop)[/dim]")
    if host not in ("127.0.0.1", "localhost", "::1"):
        err.print("[yellow]Anyone on your network can reach this. There is no login.[/yellow]")
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(0.8, webbrowser.open, [url]).start()
    app_: Any = create_app(allowed_hosts={host, *(allow_host or [])})
    uvicorn.run(app_, host=host, port=port, log_level="warning")


def _version(show: bool) -> None:
    if show:
        out.print(__version__)
        raise typer.Exit


@app.callback()
def _main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    pass


if __name__ == "__main__":
    app()
