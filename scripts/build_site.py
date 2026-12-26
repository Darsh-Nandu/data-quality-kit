"""Build the online demo: the web app, the samples and the package itself, as static files.

python scripts/build_site.py site
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from dqk import __version__
from dqk.report import render_html
from dqk.samples import catalogue, write_all

ROOT = Path(__file__).parents[1]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["uv", "build", "--wheel", "--quiet", "--out-dir", str(out.resolve())], cwd=ROOT, check=True
    )
    (out / ".gitignore").unlink(missing_ok=True)
    write_all(out / "samples")
    page = render_html(
        mode="demo",
        version=__version__,
        wheel=f"dataqualitykit-{__version__}-py3-none-any.whl",
        **catalogue(),
    )
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"Built {out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) >> 10} kB")


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "site")
    shutil.rmtree(target, ignore_errors=True)
    main(target)
