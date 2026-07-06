"""Compile the LaTeX papers (English and Turkish) with pdflatex and bibtex.

Run the data pipeline first (scripts 01 through 05) so the figures, tables, and
macros exist. This script only handles the LaTeX build.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path("paper")

PAPERS = [
    ("paper.tex", "paper.pdf"),
    ("paper_tr.tex", "paper_tr.pdf"),
]


def run(cmd: list[str]) -> None:
    print(f"  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PAPER_DIR, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stdout.write(result.stdout[-3000:])
        sys.stderr.write(result.stderr[-2000:])
        raise SystemExit(f"Command failed: {' '.join(cmd)}")


def compile_paper(tex: str) -> None:
    base = tex.removesuffix(".tex")
    print(f"Compiling {tex}...")
    run(["pdflatex", "-interaction=nonstopmode", tex])
    run(["bibtex", base])
    run(["pdflatex", "-interaction=nonstopmode", tex])
    run(["pdflatex", "-interaction=nonstopmode", tex])


def main() -> None:
    for tex, pdf_name in PAPERS:
        compile_paper(tex)
        pdf = PAPER_DIR / pdf_name
        print(f"  wrote {pdf.resolve()}")
    print("Done.")


if __name__ == "__main__":
    main()
