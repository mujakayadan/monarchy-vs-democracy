"""Generate all figures into figures/."""

from __future__ import annotations

from monarchy_democracy.viz import make_all


def main() -> None:
    print("Generating figures...")
    make_all()
    print("\nDone. Figures are in figures/.")


if __name__ == "__main__":
    main()
