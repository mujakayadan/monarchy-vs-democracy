"""Compile the LaTeX paper with pdflatex and bibtex.

Run the data pipeline first (scripts 01 through 05) so the figures, tables, and
macros exist. This script only handles the LaTeX build.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path("paper")


def run(cmd: list[str]) -> None:
    print(f"  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PAPER_DIR, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stdout.write(result.stdout[-3000:])
        sys.stderr.write(result.stderr[-2000:])
        raise SystemExit(f"Command failed: {' '.join(cmd)}")


def main() -> None:
    print("Compiling paper...")
    run(["pdflatex", "-interaction=nonstopmode", "paper.tex"])
    run(["bibtex", "paper"])
    run(["pdflatex", "-interaction=nonstopmode", "paper.tex"])
    run(["pdflatex", "-interaction=nonstopmode", "paper.tex"])
    pdf = PAPER_DIR / "paper.pdf"
    print(f"Done. Wrote {pdf.resolve()}")


if __name__ == "__main__":
    main()
