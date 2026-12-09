"""Run a sequence of CLIP LoRA merging experiments."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .experiment import run_timestep, write_json
from .schedules import build_schedule
from .train import NUM_SOLUTIONS, training_options


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("continual", "dynamic"):
        p = modes.add_parser(mode)
        schedule = p.add_mutually_exclusive_group(required=mode == "continual")
        schedule.add_argument("--dataset-pool", help="Comma-separated ordered task pool")
        schedule.add_argument("--timesteps", nargs="+", help="One comma-separated task set per step")
        if mode == "continual":
            schedule.add_argument("--preset", choices=["cl8", "cl16"])
            p.add_argument("--start-size", type=int, default=2)
            p.add_argument("--step-size", type=int, default=1)
        else:
            p.add_argument("--env-seed", type=int, default=2025)
            p.add_argument("--min-k", type=int, default=2)
            p.add_argument("--max-k", type=int, default=8)
            p.add_argument("--num-timesteps", type=int, default=10)
            p.add_argument("--no-repeat-sets", action="store_true",
                           help="Resample duplicate task sets, up to 100 attempts per timestep")
        p.add_argument("--run-dir", type=Path, required=True)
        p.add_argument("--initial-checkpoint", type=Path, help="DeepSets checkpoint; omit to cold-start")
        p.add_argument("--prior-fronts", type=Path, help="Read-only directory of additional training fronts")
        p.add_argument("--base-model", default="openai/clip-vit-base-patch32")
        p.add_argument("--image-root", type=Path, default=Path("data"))
        p.add_argument("--batch-size", type=int, default=96)
        p.add_argument("--generations", type=int, help="Default: 5 for up to 8 tasks, otherwise 10")
        p.add_argument("--population", type=int, default=55)
        p.add_argument("--ea-seed", type=int, default=1)
        p.add_argument("--surrogate-seed", type=int, default=42)
        p.add_argument("--initial-exact", type=int, default=25)
        p.add_argument("--exact-per-gen", type=int, default=5)
        p.add_argument("--max-exact", type=int, default=-1)
        p.add_argument("--min-train", type=int, default=8)
        p.add_argument("--beta", type=float, default=1.0)
        p.add_argument("--gp-noise", type=float, default=1e-5)
        p.add_argument("--length-scale", type=float, default=0.0)
        p.add_argument("--disable-surrogate", action="store_true")
        training_options(p)
    args = parser.parse_args()
    if args.population < NUM_SOLUTIONS or args.initial_exact < 1 or args.min_train < 2:
        parser.error("population must be >= 15, initial-exact >= 1 and min-train >= 2")
    initial_budget = min(args.population, max(args.initial_exact, args.min_train))
    if args.max_exact != -1 and args.max_exact < initial_budget:
        parser.error("max-exact must cover the initial evaluation budget or be -1")
    if args.exact_per_gen < 0 or args.gp_noise <= 0 or args.length_scale < 0:
        parser.error("Invalid evaluation budget or GP kernel parameters")
    if min(args.batch_size, args.epochs) < 1 or (args.generations is not None and args.generations < 1):
        parser.error("batch-size, epochs and generations must be positive")
    if min(args.ea_seed, args.surrogate_seed, args.sampling_seed, args.seed) < 0:
        parser.error("seeds must be nonnegative")
    return args


def save_rng(path, device):
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    torch.save(state, path)


def restore_rng(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def run(args):
    schedule = build_schedule(args)
    prior = []
    if args.prior_fronts:
        prior = sorted(args.prior_fronts.glob("*/final_pareto_front.json"))
        if not prior:
            raise ValueError(f"No prior fronts in {args.prior_fronts}")
    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings["timesteps"] = schedule
    settings["prior_fronts_sha256"] = {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in prior}
    if args.initial_checkpoint:
        settings["initial_checkpoint_sha256"] = hashlib.sha256(args.initial_checkpoint.read_bytes()).hexdigest()
    config = args.run_dir / "config.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError(f"Different configuration in {config}; choose a new run directory")
    tmp = config.with_suffix(".tmp")
    write_json(tmp, settings)
    tmp.replace(config)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = args.initial_checkpoint
    fronts = prior.copy()
    for t, names in enumerate(schedule):
        tag = f"t{t:02d}_" + "_".join(names)
        destination = args.run_dir / tag
        if destination.exists():
            restore_rng(destination / "rng.pt", device)
            print(f"Resume: {tag} complete")
        else:
            print(f"Timestep {t}: {', '.join(names)}", flush=True)
            # Publish all artifacts together so a retry can restart an interrupted timestep.
            with TemporaryDirectory(dir=args.run_dir, prefix=".step-") as work:
                stage = Path(work) / tag
                stage.mkdir()
                run_timestep(names, checkpoint, fronts, t, stage, args)
                save_rng(stage / "rng.pt", device)
                stage.rename(destination)
        checkpoint = destination / "centralized.pt"
        fronts.append(destination / "final_pareto_front.json")


def main():
    args = parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
