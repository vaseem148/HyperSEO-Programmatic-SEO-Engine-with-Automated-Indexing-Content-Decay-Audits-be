"""Precision/recall of the decay detector against simulator ground truth, over many seeds.

uv run python scripts/evaluate_detector.py [--seeds 20] [--pages 240]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.sim.harness import aggregate, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--pages", type=int, default=240)
    args = parser.parse_args()
    for use_cohort in (True, False):
        total = aggregate(
            [run(s, pages=args.pages, use_cohort=use_cohort) for s in range(1, args.seeds + 1)]
        )
        name = "with cohort control" if use_cohort else "without cohort control"
        print(
            f"{name}: precision {total['precision']:.3f}  recall {total['recall']:.3f}  "
            f"({total['flagged']} flagged, {total['positives']} planted, {total['runs']} sites)"
        )
        if not use_cohort:
            continue
        print(f"  {'scenario':<18}{'planted':>8}{'recall':>8}{'diagnosis ok':>14}")
        for kind, row in total["perKind"].items():
            recall = row["detected"] / row["pages"]
            accuracy = row["correct"] / row["detected"] if row["detected"] else 0.0
            print(f"  {kind:<18}{row['pages']:>8}{recall:>8.2f}{accuracy:>14.2f}")
        print(f"  recovered pages wrongly flagged: {total['recoveredFlagged']}")


if __name__ == "__main__":
    main()
