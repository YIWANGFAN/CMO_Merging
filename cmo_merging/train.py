"""Fit a 15-head DeepSets initializer on archived weight vectors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .features import feature_matrix
from .model import DiversityLoss, build_model, compute_loss


NUM_SOLUTIONS = 15


def train_initializer(fronts, adapters_dir, base_model_dir, device, *, epochs, lr,
                      sampling_seed, lambda_spread, lambda_anchor):
    rng = np.random.RandomState(sampling_seed)
    cache, samples = {}, []
    # Sorting by environment name also keeps prior and current fronts in the historical order.
    for path in sorted(fronts, key=lambda p: p.parent.name):
        front = json.loads(path.read_text())
        solutions = front["solutions"]
        indices = rng.choice(len(solutions), min(NUM_SOLUTIONS, len(solutions)), replace=False)
        if len(indices) < NUM_SOLUTIONS:
            continue
        names = front["selected_datasets"]
        weights = torch.tensor([solutions[i]["weights"] for i in indices], dtype=torch.float32)
        if weights.shape != (NUM_SOLUTIONS, len(names)):
            raise ValueError(f"Incompatible weights in {path}")
        features = feature_matrix(names, adapters_dir, base_model_dir, cache)
        samples.append((torch.from_numpy(features), weights.T))
    if not samples:
        raise ValueError("Training requires at least one front with 15 exact solutions")

    model = build_model(num_solutions=NUM_SOLUTIONS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    diversity = DiversityLoss(lambda_spread=lambda_spread, lambda_anchor=lambda_anchor).to(device)
    loader = DataLoader(samples, batch_size=None, shuffle=True)
    for epoch in range(epochs):
        total = 0.0
        for features, labels in loader:
            optimizer.zero_grad()
            loss = compute_loss(model(features.to(device)), labels.to(device), diversity)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1:02d} | loss={total / len(samples):.6f}")
    return model


def training_options(parser):
    parser.add_argument("--adapters-dir", type=Path, default=Path("adapters"))
    parser.add_argument("--base-model-dir", type=Path, default=Path("adapters/base_model"),
                        help="Reference weights used to compute the normalized norm feature")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-spread", type=float, default=0.06)
    parser.add_argument("--lambda-anchor", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-seed", type=int, default=42)


def fit(fronts, args):
    if args.epochs < 1 or args.lr <= 0:
        raise ValueError("epochs and lr must be positive")
    return train_initializer(fronts, args.adapters_dir, args.base_model_dir, args.device,
                             epochs=args.epochs, lr=args.lr, sampling_seed=args.sampling_seed,
                             lambda_spread=args.lambda_spread, lambda_anchor=args.lambda_anchor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fronts", type=Path, required=True,
                        help="Directory containing one final_pareto_front.json per subdirectory")
    parser.add_argument("--output", type=Path, required=True, help="Destination checkpoint")
    training_options(parser)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model = fit(args.fronts.glob("*/final_pareto_front.json"), args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    main()
