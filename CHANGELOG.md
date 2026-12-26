# Changelog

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
