"""Run the statistical and machine-learning analysis; write results/."""

from __future__ import annotations

from monarchy_democracy.analysis import run_all


def main() -> None:
    print("Running analysis...")
    run_all()
    print("\nDone. Result tables are in results/.")


if __name__ == "__main__":
    main()
