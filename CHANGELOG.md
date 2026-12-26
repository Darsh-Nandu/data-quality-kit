# Changelog

## 0.5.0

### Changed
- Extreme values are only reported when a gap separates them from the rest, so long tails are left
  alone. On 79 tables not used for tuning, these false alarms fell from 110 to 68.
- A column with the same value in every row is a note instead of a warning, and no longer lowers the
  score.
- The benchmark has 79 more tables, each with three kinds of errors.

## 0.4.0

### Added
- A benchmark on 150 real tables with known errors, with deepchecks and ydata-profiling on the same
  files.
- A consistency check: mixed units, odd formats, misspellings, broken characters, and columns that
  contradict each other.
- Two real files among the samples: US hospitals, and flight times from 38 websites.
- The number of affected rows, in the report.

### Changed
- The score follows the damage. It used to stop at 59 for nearly every file with a failure.
- Missing values fail a file from 50% instead of 20%, unless the contract sets a limit.
- Repeated texts are only a warning when the file has labels.

### Fixed
- Zip codes, phone numbers and other codes are no longer tested for extreme values.
- A film called "Unknown" is not a missing value.

## 0.3.0

### Added
- Sample data in the web app and the demo: five files to check and three pairs to compare.
  `dqk sample` writes them from the command line.
- A form for rules, so that nobody has to write YAML. Any finding can be accepted with one click.
- Links to samples, a working back button, and a button that saves the report on screen.

### Changed
- The web app starts with a choice of samples or your own file, uses plain words, and shows
  problems, columns and rules in separate tabs.
- Texts that appear with two different labels are reported even when there are few other columns.

### Fixed
- One-sided limits read "below 1" instead of "outside 1 to ∞".
- Skew that is only caused by outliers is no longer reported on top of the outliers.

## 0.2.0

### Added
- Contracts: a `dqk.yaml` file with rules per column and a gate. `dqk init` drafts one.
- A web app (`dqk ui`), a saved report and an online demo, all built from the same page.
- Row numbers and example values for every finding, and a map of where faults sit in the file.
- Exit codes: 0 passed, 1 blocked, 2 could not run.
- Checks for label leaks, placeholder values such as `-999`, inconsistent spelling and wrong types.
- A GitHub Action, a Dockerfile, run history (`--track`) and reports without values
  (`--hide-values`).

### Changed
- A failed check now limits the score to 59. Before, a file could fail a check and still get an A.
- Drift severity comes from the size of a change, not from its p-value. Missing values, new
  categories and type changes count as drift; IDs, dates and free text are skipped.
- The Jensen-Shannon figure is now a distance in base 2, from 0 to 1.
- Plotly, Hugging Face datasets, SQLAlchemy and scikit-learn are no longer required to install.
- Only `hf://` sources are read from the Hugging Face Hub. Before, any unknown path was.

### Fixed
- The type check compared a column with its own inferred type, so it could never fail.
- Range and pattern rules, and your own checks, could not be used from the command line.
- A misspelled label column was ignored without a message.
- A saved report needed a network connection to draw its charts.
