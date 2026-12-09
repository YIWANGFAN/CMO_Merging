"""Write one CSV row per completed timestep in the multi-seed protocol."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    paths = sorted(root.glob("cl*/seed_*/t*/moead_results.json"))
    if not paths:
        parser.error(f"No completed timesteps under {root}")
    out = root / "results.csv"
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "ea_seed", "timestep", "n_tasks", "datasets",
                         "average_accuracy_pct", "average_normalized_accuracy_pct", "exact_evaluations"])
        for path in paths:
            r = json.loads(path.read_text())
            step = int(path.parent.name.split("_", 1)[0][1:])
            writer.writerow([path.parents[2].name, r["ea_seed"], step, r["n_tasks"],
                             ",".join(r["datasets"]), 100 * r["average_accuracy"],
                             r["average_normalized_accuracy"], r["surrogate"]["exact_evaluations"]])
    print(out)


if __name__ == "__main__":
    main()
