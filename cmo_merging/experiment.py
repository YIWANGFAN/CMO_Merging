"""One timestep of centralized multi-objective LoRA merging."""
import json

import numpy as np
import torch

from .features import feature_matrix
from .model import build_model
from .search import run_search, training_front
from .train import NUM_SOLUTIONS, fit


def run_timestep(names, checkpoint, previous_fronts, timestep, stage, args):
    """Predict candidate weights, measure their trade-offs, then train the next initializer.

    `names` fixes the order of adapters, coefficients and per-task accuracies.
    `previous_fronts` includes the earlier timesteps and any specified prior environments.
    """
    device = torch.device(args.device)
    model = build_model(num_solutions=NUM_SOLUTIONS).to(device).eval()
    if checkpoint is not None:
        weights = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(weights.get("model", weights))

    features = feature_matrix(names, args.adapters_dir, args.base_model_dir)
    with torch.no_grad():
        initial = model(torch.from_numpy(features).to(device)).T.cpu().numpy().clip(0, 1)
    np.save(stage / "initial_solutions.npy", initial)

    generations = args.generations or (5 if len(names) <= 8 else 10)
    result = run_search(names, initial, args, generations)
    write_json(stage / "moead_results.json", result)
    write_json(stage / "surrogate_report.json", result["surrogate"])
    front = stage / "final_pareto_front.json"
    write_json(front, training_front(result, timestep))

    # The source workflow retains the initializer when all fronts have <15 points.
    eligible = any(len(json.loads(p.read_text())["solutions"]) >= NUM_SOLUTIONS
                   for p in [*previous_fronts, front])
    if eligible:
        model = fit([*previous_fronts, front], args)
    torch.save(model.state_dict(), stage / "centralized.pt")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
