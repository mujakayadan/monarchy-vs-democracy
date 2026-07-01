"""Generate LaTeX table fragments and inline macros from results/."""

from __future__ import annotations

from monarchy_democracy.tables import write_all


def main() -> None:
    print("Generating LaTeX tables...")
    write_all()
    print("Done.")


if __name__ == "__main__":
    main()
