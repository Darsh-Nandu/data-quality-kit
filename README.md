# DataQualityKit

[![CI](https://github.com/Darsh-Nandu/data-quality-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/Darsh-Nandu/data-quality-kit/actions/workflows/ci.yml)

Find out what is wrong with a dataset before your model does.

DataQualityKit checks a table, shows which rows are at fault, and stops your pipeline when the data
should not be used. It also tells you when new data no longer looks like the data you trained on.

**[Try it in your browser](https://darsh-nandu.github.io/data-quality-kit/)** with a sample, such as
[shop orders](https://darsh-nandu.github.io/data-quality-kit/#/sample/orders) or
[product reviews](https://darsh-nandu.github.io/data-quality-kit/#/sample/reviews), or with a file
of your own. The demo runs the real Python package inside the page, so your files are not uploaded.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/report-dark.png">
  <img alt="Report for train.csv: not ready to use, 14 out of 100. A map shows each column as a line, with blocks where values are missing, invalid, repeated or extreme." src="assets/report-light.png">
</picture>

Each line in the map is a column, and the file runs from left to right. In this example an import
broke around row 900, a survey was switched off near row 2,300 and a job appended its last rows
twice. A summary table would only have shown three percentages.

## Start

```bash
pip install "dataqualitykit[ui] @ git+https://github.com/Darsh-Nandu/data-quality-kit"
```

```bash
dqk check train.csv                      # what is wrong with this file?
dqk check train.csv -o report.html       # the same, as one web page that works offline
dqk compare train.csv new_batch.csv      # has the data drifted?
dqk ui                                   # the web app, on your own machine
dqk sample orders                        # no data at hand? write a sample file
```

Files can be CSV, TSV, JSON or Parquet. Databases (`postgresql://...` with `--query`) and Hugging
Face datasets (`hf://name`) work too, with the `sql` and `hf` extras.

## Contracts

Without any setup, the checks look for faults that are wrong in almost every dataset. A contract
adds what only you know about yours. Fill in the form under Rules in the web app, or draft one from
data you trust and edit it:

```bash
dqk init good.csv
```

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

`dqk check` uses `dqk.yaml` in the current folder when there is one.

## In a pipeline

The exit code is 0 when the data passes, 1 when it is blocked and 2 when the check could not run.

```yaml
- uses: Darsh-Nandu/data-quality-kit@main
  with:
    source: data/train.csv
    contract: dqk.yaml
```

From Python:

```python
from dqk import DQKDataset, compare_datasets

report = DQKDataset.load("train.csv", contract="dqk.yaml").run_checks()
if not report.passed:
    raise SystemExit(report.gate.reasons)

for issue in report.issues:
    print(issue.severity.value, issue.message, [s.row for s in issue.samples])
```

[`examples/churn`](examples/churn) is a complete run: a faulty file is blocked, cleaned, checked
again and used for training, and then a later batch is found to have drifted. On 2,000 new
customers, the model trained on the raw file scores an AUC of 0.755, and the one trained after the
gate scores 0.781. The data is synthetic.

```bash
python examples/churn/pipeline.py
```

## What it checks

| Check | Looks for |
|---|---|
| completeness | missing values, empty columns, stand-ins such as `?` and `-999` |
| validity | wrong types, broken contract rules, one value spelled several ways, constant columns |
| consistency | mixed units and formats, misspellings, broken characters, columns that contradict each other |
| uniqueness | repeated rows, reused IDs, near-duplicate text (optional) |
| distribution | extreme values, strong skew, rare categories |
| text_quality | blank, very short, very long, all-caps and repeated texts, mixed languages (optional) |
| label_quality | missing labels, imbalance, same input with different labels, features that give the label away |

The score starts at 100 and falls with every problem, faster when the problem touches more rows.
Below 60 there is something to fix, and a file with ten failures scores lower than one with five.

Drift is judged by the size of the change: PSI for numbers and Jensen-Shannon distance for
categories, plus missing values, new categories and changed types. The p-value only rules out
noise, because with enough rows every change is significant.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/drift-dark.png">
  <img alt="Drift between training and production data, with before and after charts for country, plan, monthly spend and satisfaction." src="assets/drift-light.png">
</picture>

## How well it works

### On real data

[`benchmarks/real_data.py`](benchmarks/real_data.py) checks 229 public tables that come in two
versions: as found, and with the errors corrected. No tool gets any rules. A column counts as
**caught** when a tool flags it for a reason that is gone once the errors are corrected. Flagging a
column that has no errors is a **false alarm**. Notes that a column holds a single value count as
neither, for any tool.

| Caught | v0.4 | **v0.5** | [deepchecks](https://github.com/deepchecks/deepchecks) | [ydata-profiling](https://github.com/ydataai/ydata-profiling) |
|---|---|---|---|---|
| **79 US government tables, not used for tuning** | 35% | **34%** | 25% | 14% |
| 143 other US government tables | 49% | **48%** | 38% | 10% |
| 5 files used to improve the checks | 69% | **69%** | 40% | 22% |
| 2 more files (restaurants, taxes) | 6% | 6% | 6% | 0% |

| False alarms | v0.4 | **v0.5** | deepchecks | ydata-profiling |
|---|---|---|---|---|
| **79 US government tables, not used for tuning** | 13% | 11% | **6%** | 8% |
| 143 other US government tables | 16% | 5% | **1%** | 7% |
| 5 files used to improve the checks | 29% | 29% | 38% | 29% |
| 2 more files (restaurants, taxes) | 43% | 43% | 36% | **29%** |

What to take from this:

- The first row is the fair one. Version 0.5 was tuned on the 143 tables below it, which is why
  false alarms fell much further there.
- It catches more than the other two, and still raises more false alarms than deepchecks.
- Most faulty columns are missed. Each of the 79 tables comes with typing errors, wrong numbers and
  broken rules in turn. Half of the columns with typing errors are caught, but only 13% of those
  with wrong numbers and 22% of those with broken rules. A wrong value that looks normal needs a
  rule or a second source.
- Researchers added the errors to the government tables. The other tools do more than this one task,
  and I ran them with their default limits.

Correcting a table raised its score in 258 of 387 cases, left it the same in 111 and lowered it in
18. The data comes from [Raha](https://github.com/BigDaMa/raha),
[ED2](https://github.com/BigDaMa/ExampleDrivenErrorDetection) and
[Matelda](https://github.com/LUH-DBS/Matelda).

### On planted faults

[`benchmarks/detection.py`](benchmarks/detection.py) plants 12 kinds of fault, one at a time, in 20
clean files of 2,000 rows. I wrote both the faults and the checks, so this mostly guards against
steps backwards: 220 of 240 are found when 2 to 10% of rows are affected, 200 of 240 at 0.5%, with
no false alarms.

Checking 1 million rows and 11 columns takes about 8 seconds on my laptop.

## Your own checks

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

Add `plugins: [my_checks.py]` to the contract to use it from the command line. Plugins run code, so
only load contracts you trust. The web app refuses contracts that have plugins.

## Privacy

- Nothing leaves your machine. `dqk ui` only answers your own browser, and refuses requests from
  other sites.
- Reports quote example values. Use `--hide-values` before you share one about sensitive data.
- `dqk ui` keeps past reports, with their example values, in `~/.dqk/history.db`. Set `DQK_HOME` to
  move it.

## How it is built

```
 file, SQL, dataframe ─► loader ─► DQKDataset ─► checks ─► score and gate ─► exit code
                         (types       ▲            │
                         and roles)   │            └─► rows at fault ─► fault map
                              contract (dqk.yaml)                          │
                                                                           ▼
                          one web page: saved report, local app and online demo
```

The page in [`web/`](web) is React and TypeScript, built into a single HTML file that ships with
the package. It gets its data from the saved report itself, from the local server, or from the same
Python code running in the browser through Pyodide.

## Development

```bash
pip install -e ".[dev]"
pytest -n auto && ruff check . && mypy
```

```bash
cd web && npm ci && npm run build
```

The build updates `dqk/_web/app.html`, which is committed, so that installing the package does not
need Node.

[Changelog](CHANGELOG.md) · [MIT license](LICENSE.md)
