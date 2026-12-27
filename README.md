<img alt="DataQualityKit. Find bad data before your model does." src="docs/images/banner.svg" width="100%">

<div align="center">

<br>

<a href="https://github.com/Darsh-Nandu/data-quality-kit/actions/workflows/ci.yml"><img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/Darsh-Nandu/data-quality-kit/ci.yml?branch=main&style=flat-square&label=tests"></a>
<img alt="Python 3.10+" src="https://img.shields.io/badge/Python_3.10+-3776AB?style=flat-square&logo=python&logoColor=white">
<a href="LICENSE.md"><img alt="License MIT" src="https://img.shields.io/badge/License_MIT-1d5fc4?style=flat-square"></a>

<img alt="pandas" src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white">
<img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white">
<img alt="SciPy" src="https://img.shields.io/badge/SciPy-0C55A5?style=flat-square&logo=scipy&logoColor=white">
<img alt="Pydantic" src="https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white">
<img alt="React" src="https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB">
<img alt="Pyodide" src="https://img.shields.io/badge/Pyodide-3776AB?style=flat-square">
<img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white">

**[Live demo](https://darsh-nandu.github.io/data-quality-kit/)** &nbsp;|&nbsp; **[Quick start](#quick-start)** &nbsp;|&nbsp; **[How it works](#how-it-works)** &nbsp;|&nbsp; **[How well it works](#how-well-it-works)** &nbsp;|&nbsp; **[Reference](#reference)**

</div>

## Overview

DataQualityKit checks a table before you train on it or use it. It shows which rows are at fault, says what to do about
them, and stops your pipeline when the data should not be used. It also tells you when new data no longer looks like the
data you trained on.

A summary such as "3% missing" hides what happened. The same 3% can be spread over the whole file, or come from one
import that broke. So the report draws a map of the file, and **you see where each problem starts and ends**.

It works without any setup, on your own computer, from the command line, from Python or in a web app.
**[Try the live demo](https://darsh-nandu.github.io/data-quality-kit/)** with a sample, such as
[shop orders](https://darsh-nandu.github.io/data-quality-kit/#/sample/orders), or with a file of your own. It runs the
real Python package inside the browser tab, so your files are not uploaded.

### Features

| Feature | What it means |
|:--|:--|
| **Seven kinds of checks** | Missing and wrong values, mixed formats, repeats, extreme values, texts and labels. |
| **Fault map** | One line per column, from the first row to the last. A broken import shows up as a block. |
| **The rows, not only a count** | Findings come with row numbers, example values and what to do. |
| **Contracts** | A short file with what you know about your data. Draft it with one command, or fill in a form. |
| **A gate for pipelines** | Exit code 1 when the data should not be used. There is a GitHub Action too. |
| **Drift** | Compares new data with your training data, and judges by the size of the change. |
| **Reports to share** | One web page that works offline, JSON or Markdown, with or without the values. |
| **Private** | Your data stays on your machine. |

## A check, step by step

<table>
<tr>
<td width="42%" valign="top"><h3>1. Get a plain answer</h3><p>Open a file, or one of the samples. You see whether it is ready to use, and which of the checks it did not pass.</p></td>
<td width="58%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/step-open-dark.png"><img alt="Not ready to use. Fix 6 problems first. 14 out of 100, with a score for each check" src="docs/images/step-open-light.png" width="480"></picture></td>
</tr>
<tr>
<td width="42%" valign="top"><h3>2. See where it went wrong</h3><p>Each line is a column. Here an import broke around row 900, a survey was switched off near row 2,300, and a job added its last rows twice.</p></td>
<td width="58%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/step-map-dark.png"><img alt="The fault map, with coloured blocks where values are missing, invalid, repeated or extreme" src="docs/images/step-map-light.png" width="480"></picture></td>
</tr>
<tr>
<td width="42%" valign="top"><h3>3. Find the rows</h3><p>Open a problem for its row numbers, the values found there and what to do. If it is not a problem for you, accept it with one click.</p></td>
<td width="58%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/step-rows-dark.png"><img alt="A finding with the row numbers of missing values and advice" src="docs/images/step-rows-light.png" width="480"></picture></td>
</tr>
<tr>
<td width="42%" valign="top"><h3>4. Say what you expect</h3><p>No check can know that your customers are adults. Fill in what you know, and save it as a contract for the next file.</p></td>
<td width="58%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/step-rules-dark.png"><img alt="A form with the type, limits and allowed values of each column" src="docs/images/step-rules-light.png" width="480"></picture></td>
</tr>
<tr>
<td width="42%" valign="top"><h3>5. Compare the next batch</h3><p>Months later, check whether new data still looks like the data your model learned from.</p></td>
<td width="58%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/step-drift-dark.png"><img alt="The new data looks different. The share of customers from Brazil went from 16 to 38 percent" src="docs/images/step-drift-light.png" width="480"></picture></td>
</tr>
</table>

## Quick start

**1. Install it** with Python 3.10 or newer.

```bash
pip install "dataqualitykit[ui] @ git+https://github.com/Darsh-Nandu/data-quality-kit"
```

**2. Check a file.** If you have none at hand, `dqk sample orders` writes `orders.csv` for you.

```bash
dqk check orders.csv
```

**3. Open the web app** at http://localhost:8787.

```bash
dqk ui
```

| To | Run |
|:--|:--|
| Save the report as one web page | `dqk check train.csv -o report.html` |
| Leave the values out of it | `dqk check train.csv -o report.html --hide-values` |
| Compare new data with your training data | `dqk compare train.csv new_batch.csv` |
| Draft a contract from data you trust | `dqk init good.csv` |
| Read from a database | `dqk check postgresql://... --query "SELECT * FROM orders"` |
| Read from Hugging Face | `dqk check hf://name` |

Files can be CSV, TSV, JSON or Parquet.

### In Python

```python
from dqk import DQKDataset, compare_datasets

report = DQKDataset.load("train.csv", contract="dqk.yaml").run_checks()
if not report.passed:
    raise SystemExit(report.gate.reasons)

for issue in report.issues:
    print(issue.severity.value, issue.message, [s.row for s in issue.samples])

drift = compare_datasets(DQKDataset.load("train.csv"), DQKDataset.load("new_batch.csv"))
print(drift.passed, [c.column for c in drift.drifted_columns])
```

`DQKDataset.load` also takes a pandas or polars dataframe.

### In a GitHub workflow

```yaml
- uses: Darsh-Nandu/data-quality-kit@main
  with:
    source: data/train.csv
    contract: dqk.yaml
```

The job fails when the data is blocked. With `reference: data/old.csv`, it compares the two files instead.

## How it works

The file is read, checked and scored. Then the gate decides.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/check-dark.svg"><img alt="Your data goes through the checks, the score and the gate, and then passes with exit code 0 or is blocked with exit code 1. A contract adds rules to the checks and the gate. The checks also draw the fault map." src="docs/images/check-light.svg" width="100%"></picture>

### 1. Checks

First it works out the type of each column and what it is for, such as an ID, a date, a text or a label. A column in which
most values are numbers counts as a number, so the few that are not get reported.

| Check | Looks for |
|:--|:--|
| `completeness` | Missing values, empty columns, and stand-ins such as `?` and `-999` |
| `validity` | Wrong types, broken contract rules, one value spelled several ways, constant columns |
| `consistency` | Mixed units and formats, misspellings, broken characters, columns that contradict each other |
| `uniqueness` | Repeated rows, reused IDs, near-duplicate texts (optional) |
| `distribution` | Extreme values, strong skew, rare categories |
| `text_quality` | Blank, very short, very long, all-caps and repeated texts, mixed languages (optional) |
| `label_quality` | Missing labels, imbalance, the same input with different labels, features that give the label away |

### 2. Score

The score starts at 100 and falls with every problem, faster when a problem touches more rows. Below 60 there is something
to fix, and a file with ten failures scores lower than one with five.

| A finding is | What it does |
|:--|:--|
| `fail` | Puts the score below 60, and blocks the data |
| `warn` | Lowers the score. It only blocks if you ask for that |
| `info` | Nothing. It is worth knowing |

### 3. Contract

Without a contract, the checks look for what is wrong in almost every dataset. A contract adds what only you know about
yours:

```yaml
version: 1
columns:
  customer_id:   {type: string, unique: true, max_missing: 0}
  age:           {type: integer, min: 18, max: 100, max_missing: 0.02}
  plan:          {type: string, allowed: [basic, plus, pro]}
  churned:       {type: integer, role: label, allowed: [0, 1]}
gate:
  min_score: 85
  ignore: [age.outliers]      # accepted, and listed as such in the report
drift:
  fail_on: severe
```

`dqk check` uses `dqk.yaml` in the current folder when there is one. All settings are in the [reference](#contract-settings).

### 4. Gate

```mermaid
sequenceDiagram
    participant J as Pipeline
    participant D as dqk check
    participant C as dqk.yaml
    participant T as Training

    J->>D: train.csv
    D->>C: Read the rules
    C-->>D: age 18 to 100, min_score 85
    D->>D: Run the checks, work out the score
    alt Good enough
        D-->>J: Exit code 0
        J->>T: Train the model
    else Blocked
        D-->>J: Exit code 1, with the reasons
        Note over J,T: Training never starts
    end
```

### 5. Drift

```mermaid
flowchart LR
    new[New column<br>values] --> noise{Could it be<br>chance?}
    noise -- yes --> none[No drift]
    noise -- no --> size{How big is<br>the change?}
    size -- small --> none
    size -- medium --> moderate[Moderate]
    size -- large --> severe[Severe,<br>blocked]
```

With enough rows every change is significant, so a p-value alone would always raise the alarm. Here it only rules out
chance, and the size of the change decides:

| Compared | Measure | Moderate from | Severe from |
|:--|:--|:--|:--|
| Numbers | Population stability index (PSI) | 0.10 | 0.25 |
| Categories | Jensen-Shannon distance | 0.10 | 0.20 |
| Missing values | Rise or fall of their share | 5 points | 20 points |

New categories count as well, and a missing column or a changed type is always severe. IDs, dates and free text are left
out, because they are new in every batch.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/drift-dark.png"><img alt="Drift between training and production data, with before and after charts for country, plan, monthly spend and satisfaction" src="docs/images/drift-light.png"></picture>

## What you get

This is the end of `dqk check orders.csv`, for the sample that `dqk sample orders` writes:

```
! 'country' spells the same category in different ways, such as 'germany' and 'Germany'.
  Trim spaces and use one letter case. Otherwise a model sees separate categories.
! 'delivery_days' is 19.2% missing.
  Fill the gaps, drop these rows, or fix the source that stopped sending them.
! 'order_id' has to be unique, but 60 rows (2.5%) repeat an earlier value.
  Decide which record wins (usually the latest) and drop the rest.
! 'payment' uses '?' in 3.0% of rows, which looks like a missing value in disguise.
  Convert these to real nulls when loading, so that models do not learn from them.
· 'country' has 1 rare category (under 1% of rows): 'italy'.
· 'unit_price' is strongly skewed (7.8).

Passed  86.9/100, grade B
```

It passes, because warnings alone do not block. `--fail-on warn` changes that.

With `-o report.html` you get the findings as a web page. This one is for the training file of the example below:

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/report-dark.png"><img alt="Report for train.csv: not ready to use, 14 out of 100. A map shows each column as a line, with blocks where values are missing, invalid, repeated or extreme" src="docs/images/report-light.png"></picture>

[`examples/churn`](examples/churn) shows what this is good for, from a faulty file to a trained model. The file is blocked,
cleaned, checked again and used for training. The data is synthetic, and the score is measured on 2,000 new customers:

| Model trained on | AUC |
|:--|:--|
| The raw file | 0.755 |
| The file that passed the gate | **0.781** |

### What to keep in mind

| The tool | You should still |
|:--|:--|
| Finds values that look wrong | Write rules for what you know. A wrong value that looks normal is not found without one |
| Suggests rules from data you trust | Read them. If that data has faults, the rules allow them |
| Says what to do about a problem | Fix it yourself. It never changes your data |
| Tells you that the data has drifted | Decide whether that matters for your model |

## How well it works

### On real data

[`benchmarks/real_data.py`](benchmarks/real_data.py) checks 229 public tables that come in two versions: as found, and with
the errors corrected. No tool gets any rules. A column counts as **caught** when a tool flags it for a reason that is gone
once the errors are corrected. Flagging a column that has no errors is a **false alarm**. Notes that a column holds a
single value count as neither, for any tool.

| Caught | v0.4 | **v0.5** | [deepchecks](https://github.com/deepchecks/deepchecks) | [ydata-profiling](https://github.com/ydataai/ydata-profiling) |
|:--|:--|:--|:--|:--|
| **79 US government tables, not used for tuning** | 35% | **34%** | 25% | 14% |
| 143 other US government tables | 49% | **48%** | 38% | 10% |
| 5 files used to improve the checks | 69% | **69%** | 40% | 22% |
| 2 more files (restaurants, taxes) | 6% | 6% | 6% | 0% |

| False alarms | v0.4 | **v0.5** | deepchecks | ydata-profiling |
|:--|:--|:--|:--|:--|
| **79 US government tables, not used for tuning** | 13% | 11% | **6%** | 8% |
| 143 other US government tables | 16% | 5% | **1%** | 7% |
| 5 files used to improve the checks | 29% | 29% | 38% | 29% |
| 2 more files (restaurants, taxes) | 43% | 43% | 36% | **29%** |

What to take from this:

- **The first row is the fair one.** Version 0.5 was tuned on the 143 tables below it, which is why false alarms fell much
  further there.
- **It catches more than the other two,** and still raises more false alarms than deepchecks.
- **Most faulty columns are missed.** Each of the 79 tables comes with typing errors, wrong numbers and broken rules in
  turn. Half of the columns with typing errors are caught, but only 13% of those with wrong numbers and 22% of those with
  broken rules. A wrong value that looks normal needs a rule or a second source.
- **The comparison has limits.** Researchers added the errors to the government tables. The other tools do more than this
  one task, and I ran them with their default limits.

Correcting a table raised its score in 258 of 387 cases, left it the same in 111 and lowered it in 18. The data comes from
[Raha](https://github.com/BigDaMa/raha), [ED2](https://github.com/BigDaMa/ExampleDrivenErrorDetection) and
[Matelda](https://github.com/LUH-DBS/Matelda).

### On planted faults

[`benchmarks/detection.py`](benchmarks/detection.py) plants 12 kinds of fault, one at a time, in 20 clean files of 2,000
rows. I wrote both the faults and the checks, so this mostly guards against steps backwards: 220 of 240 are found when 2 to
10% of rows are affected, 200 of 240 at 0.5%, with no false alarms.

Checking 1 million rows and 11 columns takes about 8 seconds on my laptop.

## Architecture

```mermaid
flowchart LR
    source[File, SQL,<br>Hugging Face,<br>dataframe] --> loader
    contract[dqk.yaml] --> checks
    subgraph package[Python package]
        loader[loader.py<br>types and roles] --> checks[checks/<br>seven, and yours] --> scorer[scorer.py<br>score and gate]
        loader --> drift[drift.py]
    end
    scorer --> cli[Command line<br>exit code]
    scorer --> page[One web page]
    drift --> cli
    drift --> page
    page --> saved[Saved report]
    page --> local[Local app<br>FastAPI]
    page --> demo[Online demo<br>Pyodide]
```

| Part | Built with | What it does |
|:--|:--|:--|
| Checks and drift | pandas, NumPy, SciPy | Find problems, and remember which cells each one covers |
| Contracts | Pydantic, YAML | Read the rules, and refuse a file with a misspelled setting |
| Command line | Typer, Rich | Prints the findings, and sets the exit code |
| Web page | React, TypeScript | One HTML file, used for saved reports, the local app and the demo |
| Local app | FastAPI, SQLite | Checks files in memory, and keeps past reports |
| Live demo | Pyodide | Runs the Python package in the browser |

### Design decisions

- **One page for everything.** A saved report, the local app and the demo are the same HTML file with different data, so
  they always look the same.
- **The size of a change decides, not the p-value.** Otherwise every large dataset would count as drifted.
- **A broken check does not hide the others.** If one crashes, often your own, the report says so and the rest still run.
- **A typing error in a contract is an error.** A rule that is silently skipped is worse than none.
- **Accepted problems stay visible.** They no longer lower the score, but the report still lists them.

### Privacy and security

- **Your data stays on your machine.** `dqk ui` only answers your own browser, and refuses requests from other sites.
- **Reports quote example values.** Use `--hide-values` before you share one about sensitive data.
- **Past reports** from `dqk ui` are kept with their example values in `~/.dqk/history.db`. Set `DQK_HOME` to move it.
- **Plugins run code,** so only use contracts you trust. The web app refuses contracts that have plugins.
- **There is no login.** If you set `--host` to share the app on a network, anyone there can use it.

### Project layout

```
dqk/
  cli.py              the dqk command
  core/               loading, types and roles, contracts, fault map
  checks/             the seven checks
  scoring/            score and gate
  drift.py            comparing two datasets
  report.py           HTML and Markdown reports
  server.py           the local web app
  history.py          past runs
  samples.py          sample files with planted faults
  _web/app.html       the built web page
web/                  source of the web page
benchmarks/           tests on real tables and planted faults
examples/churn/       from a faulty file to a trained model
scripts/              builds the live demo
tests/                tests for all of the above
action.yml            the GitHub Action
Dockerfile            the web app as a container
```

## Reference

### Commands

| Command | What it does |
|:--|:--|
| `dqk check SOURCE` | Check one dataset |
| `dqk compare REFERENCE CURRENT` | Compare new data with old |
| `dqk init SOURCE` | Draft a contract, saved as `dqk.yaml` |
| `dqk schema SOURCE` | Show the type and role of each column |
| `dqk sample [NAME]` | Write a sample file, or list them |
| `dqk list-checks` | List the checks, including your own |
| `dqk ui` | Open the web app |

`check` and `compare` exit with 0 when the data passes, 1 when it is blocked and 2 when they could not run. Add `--help` to
any command for all of its options.

| Option of `dqk check` | What it does |
|:--|:--|
| `-o`, `--output` | Save the report as `.html`, `.json` or `.md`. Can be given more than once |
| `--contract` | Use this contract instead of `./dqk.yaml` |
| `-c`, `--checks` | Only run these checks, separated by commas |
| `--label` | Name of the label column, if it was not recognised |
| `--min-score` | Block below this score |
| `--fail-on` | Block on `fail` (the default), on `warn` too, or `never` |
| `--hide-values` | Leave cell values out of the saved report |
| `--track` | Add this run to the history in `dqk ui` |

### Contract settings

| Rule for a column | What it means |
|:--|:--|
| `type` | `string`, `integer`, `float`, `boolean`, `datetime` or `category` |
| `role` | `id`, `label`, `text`, `timestamp` or `feature` |
| `required` | The column has to exist. On by default |
| `unique` | No value may repeat |
| `max_missing` | Largest share of missing values, from 0 to 1 |
| `min`, `max` | Limits for numbers |
| `allowed` | List of valid values |
| `pattern` | Regular expression that values have to match |

| Other settings | Default | What it means |
|:--|:--|:--|
| `gate.min_score` | `0` | Block below this score |
| `gate.fail_on` | `fail` | `fail`, `warn` or `never` |
| `gate.ignore` | | Accepted problems, as `column.code`. `*` works as a wildcard |
| `drift.fail_on` | `severe` | `severe`, `moderate` or `never` |
| `drift.ignore` | | Columns to leave out |
| `drift.psi_severe` and others | See [Drift](#5-drift) | Limits for each level |
| `checks` | | Turn a check off with `text_quality: false`, or change its options |
| `plugins` | | Files with your own checks |

<details>
<summary><b>Optional extras</b></summary>
<br>

The basic install reads CSV, TSV and JSON. Add extras in the brackets, such as `dataqualitykit[ui,parquet]`.

| Extra | Adds |
|:--|:--|
| `ui` | The web app |
| `parquet` | Parquet files |
| `sql` | Databases, through SQLAlchemy. Yours may need its own driver |
| `hf` | Hugging Face datasets |
| `fuzzy` | Near-duplicate texts. Turn it on with `checks: {uniqueness: {fuzzy: true}}` |
| `lang` | Mixed languages. Turn it on with `checks: {text_quality: {check_language: true}}` |
| `all` | All of them |

</details>

<details>
<summary><b>Your own checks</b></summary>
<br>

```python
# my_checks.py
from dqk import BaseCheck, CheckSeverity, register_check


@register_check
class NoWeekendOrders(BaseCheck):
    name = "no_weekend_orders"
    description = "Orders placed on a day the shop is closed"

    def run(self, dataset):
        result = self._empty_result()
        weekend = (dataset.dates("ordered_at").dt.dayofweek >= 5).to_numpy()
        if weekend.any():
            result.add_issue(
                f"{weekend.sum()} orders were placed on a weekend.",
                "ordered_at",
                CheckSeverity.WARN,
                kind="invalid",
                mask=weekend,
                values=dataset.df["ordered_at"],
                penalty=0.1,
            )
        return result
```

Add `plugins: [my_checks.py]` to the contract to use it from the command line. The mask puts the rows on the fault map.

</details>

<details>
<summary><b>GitHub Action inputs</b></summary>
<br>

| Input | What it is |
|:--|:--|
| `source` | File or URL to check. Required |
| `reference` | Compare the source with this file instead, and fail on drift |
| `contract` | Path to a contract. `./dqk.yaml` is used when it exists |
| `min-score` | Fail below this score |
| `fail-on` | For checks `fail`, `warn` or `never`. For drift `severe`, `moderate` or `never` |
| `report` | Where to save the web page. The default is `dqk-report.html` |

The findings are also shown in the summary of the job.

</details>

<details>
<summary><b>Common problems</b></summary>
<br>

| What you see | What to do |
|:--|:--|
| `Cannot tell what format ... is` | Add `--format csv`, or `json`, `parquet`, `sql` or `hf` |
| `The file is not UTF-8` | Save it as UTF-8, or load it in Python with `DQKDataset.load(path, encoding="latin-1")` |
| `needs an extra` | Install the [extra](#reference) that it names |
| `dqk.yaml already exists` | Add `--force` to overwrite it, or `-o` for another name |
| `label_quality` is skipped | Name the label column with `--label` |
| A finding that is fine for you | Accept it in the web app, or add it to `gate.ignore` |
| A file over 500 MB is refused | Use `dqk check`. The limit is for the web app only |

</details>

## Development

```bash
git clone https://github.com/Darsh-Nandu/data-quality-kit && cd data-quality-kit && pip install -e ".[dev]"
```

| To | Run |
|:--|:--|
| Run the tests | `pytest -n auto` |
| Check style and types | `ruff check . && mypy` |
| Run the example | `python examples/churn/pipeline.py` |
| Build the web page | `cd web && npm ci && npm run build` |
| Build the live demo into `site/` | `python scripts/build_site.py site` |

The build of the web page updates `dqk/_web/app.html`, which is committed, so that installing the package does not need
Node. GitHub runs the tests on Python 3.10, 3.12 and 3.13, uses the web app in a real browser, and checks that the GitHub
Action blocks a faulty file.

## Version history

| Version | What it added |
|:--|:--|
| 0.5 | Fewer false alarms about extreme values, and a benchmark on 79 more tables |
| 0.4 | The consistency check, a benchmark on real tables, and a score that follows the damage |
| 0.3 | Samples, a form for rules, and a web app in plain words |
| 0.2 | Contracts, the gate, the fault map, the web app, the live demo and the GitHub Action |

The [changelog](CHANGELOG.md) has the details.

## License

[MIT](LICENSE.md)
