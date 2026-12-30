"""Write the closed-study registry used by a later structural rewrite."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_stocks.evaluation.structural_prep import write_registry


def main():
    rows = write_registry(ROOT)
    print(f"wrote {len(rows)} registry rows")


if __name__ == "__main__":
    main()
