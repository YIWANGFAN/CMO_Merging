"""Run GP-prescreened decomposition search on a single set of adapters."""
import json
import os
from functools import partial

import numpy as np
from transformers import CLIPModel

from .evaluation import evaluate_merge
from .features import resolve_adapter_path
from .prescreen_moead import BASE_ACCURACY, ExactFitnessProblem, optimize_with_prescreen
from .surrogate import SurrogateConfig


def aggregate(accuracy):
    ordered = np.sort(accuracy)
    k = max(1, len(ordered) // 4)
    return np.array([ordered.mean(), ordered[:k].mean(), ordered[-k:].mean()])


def run_search(names, initial, args, generations):
    paths = [resolve_adapter_path(name, args.adapters_dir) for name in names]
    configs = [json.loads((path / "adapter_config.json").read_text()) for path in paths]
    if len({c["lora_alpha"] / c["r"] for c in configs}) != 1:
        raise ValueError("The source merging rule expects a shared LoRA scaling factor")
    hub_options = {}
    if args.base_model == "openai/clip-vit-base-patch32":
        # The official model is public; request its published weights anonymously.
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")
        hub_options["token"] = False
    model = CLIPModel.from_pretrained(args.base_model, **hub_options).to(args.device).eval()
    config = SurrogateConfig(
        enabled=not args.disable_surrogate, initial_exact=args.initial_exact,
        exact_per_generation=args.exact_per_gen, max_exact=args.max_exact,
        min_train=args.min_train, uncertainty_beta=args.beta, seed=args.surrogate_seed,
        noise=args.gp_noise, length_scale=args.length_scale,
    )
    problem = ExactFitnessProblem(model, paths, names, args.batch_size, configs[0], args.device,
                                  partial(evaluate_merge, image_root=args.image_root),
                                  aggregate, config, generations)
    weights, raw, normalized, history = optimize_with_prescreen(
        problem, initial, generations, args.population, seed=args.ea_seed)
    final = history["pareto_front_history"][-1]
    front = {
        "size": len(final["X"]), "strict_pareto_size": final["strict_pareto_size"],
        "selection_type": final["selection_type"], "weights": final["X"].tolist(),
        "raw_acc": final["raw_acc"].tolist(), "normalized_acc": final["normalized_acc"].tolist(),
        "F_agg": final["F_agg"].tolist(), "all_values_exactly_verified": True,
    }
    return {
        "algorithm": "Surrogate-prescreened exact-fitness MOEA/D",
        "ea_seed": args.ea_seed, "datasets": names, "n_tasks": len(names),
        "generations": generations, "pop_size_target": args.population,
        "reference_accuracies": {name: BASE_ACCURACY[name] for name in names},
        "best_weights": weights.tolist(), "best_raw_accuracy": raw.tolist(),
        "average_accuracy": float(raw.mean()), "best_normalized_accuracy": normalized.tolist(),
        "average_normalized_accuracy": float(normalized.mean()),
        "surrogate": problem.report(), "final_pareto_front": front,
    }


def training_front(result, timestep):
    front = result["final_pareto_front"]
    solutions = [
        {"weights": weights, "accuracies": raw, "avg_accuracy": float(np.mean(raw)),
         "normalized_accuracies": normalized, "avg_normalized_accuracy": float(np.mean(normalized))}
        for weights, raw, normalized in zip(front["weights"], front["raw_acc"], front["normalized_acc"])
    ]
    return {"selected_datasets": result["datasets"], "timestep": timestep,
            "pareto_front_size": len(solutions), "solutions": solutions,
            "reference_accuracies": result["reference_accuracies"]}
