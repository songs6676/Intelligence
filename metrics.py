"""Summarize the 256 fixed-opponent trials. Only the standard library is needed."""
import csv
from pathlib import Path
from statistics import mean


def summarize(rows):
    tn, fp, fn, tp = [sum(int(row[key]) for row in rows) for key in ("tn", "fp", "fn", "tp")]
    # One prediction per active hider per scoring step, pooled within a group.
    f1 = 2 * tp / (2 * tp + fp + fn)
    safe_f1 = 2 * tn / (2 * tn + fp + fn)
    return {
        "games": len(rows),
        "hidden": mean(float(row["hidden"]) for row in rows),
        "wins": sum(int(row["win"]) for row in rows),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": (tp + tn) / (tn + fp + fn + tp),
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
        "F1": f1, "Macro-F1": (f1 + safe_f1) / 2,
    }


def main():
    path = Path(__file__).parent / "data" / "fixed-two-sets.csv"
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    if len(rows) != 256 or any(row["opponent"] != "script" or int(row["steps"]) != 36044800 for row in rows):
        raise ValueError("Unexpected sample count, opponent or policy version")
    for first in (9001, 19001):
        maps = range(first, first + 32)
        for vision in ("local", "god"):
            group = [r for r in rows if r["vision"] == vision and int(r["map"]) in maps]
            expected = {(seed, room) for seed in (17, 43) for room in maps}
            if len(group) != len(expected) or {(int(r["seed"]), int(r["map"])) for r in group} != expected:
                raise ValueError("Missing or duplicate seed/map pair")
            stats = summarize(group)
            print(f"{first}-{first+31} {vision:5}", "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in stats.items()
            ))


if __name__ == "__main__":
    main()
