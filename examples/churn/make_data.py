"""Write the example data: a faulty training set, a later production batch and unseen customers.

The data is synthetic. See dqk/samples.py for how it is made and which faults are planted.
"""

from __future__ import annotations

from pathlib import Path

from dqk.samples import clean_customers, plant_faults, production_batch

HERE = Path(__file__).parent


def main(folder: Path = HERE / "data") -> None:
    folder.mkdir(exist_ok=True)
    plant_faults(clean_customers(3000, seed=7), seed=8).to_csv(folder / "train.csv", index=False)
    production_batch(1500, seed=9).to_csv(folder / "production.csv", index=False)
    clean_customers(2000, seed=10, first_id=900_001).to_csv(folder / "holdout.csv", index=False)


if __name__ == "__main__":
    main()
