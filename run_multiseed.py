"""Run paired CL-8 and CL-16 trajectories for five evolutionary-search seeds."""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Experiment options such as --adapters-dir and --image-root apply to every seed.",
    )
    parser.add_argument("--initial-checkpoint", required=True,
                        help="Shared DeepSets checkpoint for every trajectory")
    parser.add_argument("--runs-root", type=Path, default=Path("runs/multiseed"))
    args, experiment_options = parser.parse_known_args()
    directory = Path(__file__).resolve().parent
    environment = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                       DISABLE_SAFETENSORS_CONVERSION="true")

    for preset in ("cl8", "cl16"):
        for ea_seed in range(1, 6):
            command = [
                sys.executable, str(directory / "run_experiment.py"), "continual",
                "--preset", preset, "--ea-seed", str(ea_seed),
                "--initial-checkpoint", args.initial_checkpoint,
                "--run-dir", str(args.runs_root / preset / f"seed_{ea_seed}"),
            ]
            if preset == "cl16":
                # Reuse exactly the same seven CL-8 environments across all five seeds.
                command.extend(["--prior-fronts", str(args.runs_root / "cl8" / "seed_1")])
            subprocess.run([*command, *experiment_options], check=True, env=environment)

    subprocess.run([sys.executable, str(directory / "cmo_merging" / "summarize.py"),
                    str(args.runs_root)], check=True)


if __name__ == "__main__":
    main()
