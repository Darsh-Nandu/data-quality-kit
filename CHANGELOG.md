# Changelog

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
