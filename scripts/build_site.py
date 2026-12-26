"""Build the online demo: the web app, an example report and the package itself, as static files.

python scripts/build_site.py site
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples" / "churn"))
from make_data import main as make_data  # noqa: E402
from pipeline import clean  # noqa: E402

from dqk import Contract, DQKDataset, __version__, compare_datasets  # noqa: E402
from dqk.report import render_html  # noqa: E402


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["uv", "build", "--wheel", "--quiet", "--out-dir", str(out.resolve())], cwd=ROOT, check=True
    )
    (out / ".gitignore").unlink(missing_ok=True)
    make_data(out / "example")
    text = (ROOT / "examples" / "churn" / "dqk.yaml").read_text(encoding="utf-8")
    contract = Contract.parse(text)

    raw = pd.read_csv(out / "example" / "train.csv")
    good = clean(raw)
    good.to_csv(out / "example" / "train_clean.csv", index=False)

    def load(name: str) -> DQKDataset:
        return DQKDataset.load(out / "example" / name, name=name, contract=contract)

    page = render_html(
        mode="demo",
        version=__version__,
        wheel=f"dataqualitykit-{__version__}-py3-none-any.whl",
        contract=text,
        files={"train": "example/train.csv"},
        report=load("train.csv").run_checks().to_dict(),
        drift=compare_datasets(load("train_clean.csv"), load("production.csv")).to_dict(),
    )
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"Built {out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) >> 10} kB")


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "site")
    shutil.rmtree(target, ignore_errors=True)
    main(target)
