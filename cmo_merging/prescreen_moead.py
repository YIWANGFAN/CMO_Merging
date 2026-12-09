"""Exact-fitness MOEA/D with a surrogate used only for prescreening.

The Gaussian process never supplies a fitness value to the evolutionary
archive.  It ranks a large, cheap offspring pool; only selected offspring are
evaluated by the real CLIP pipeline and only those exact observations can
become MOEA/D incumbents or Pareto-front members.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .surrogate import RBFGaussianProcess, SurrogateConfig, farthest_point_indices

BASE_ACCURACY: dict[str, float] = {
    "cifar10": 0.959,
    "cifar100": 0.8459,
    "mnist": 0.9935,
    "kmnist": 0.9749,
    "emnist": 0.8995212765957447,
    "fashionmnist": 0.941,
    "stl10": 0.9785,
    "cars": 0.8632010943912448,
    "flowers102": 0.8578431372549019,
    "food101": 0.8704158415841584,
    "oxfordiiitpet": 0.9334239130434783,
    "eurosat": 0.9829629629629629,
    "resisc45": 0.8857142857142857,
    "dtd": 0.7265957446808511,
    "gtsrb": 0.9874109263657957,
    "pcam": 0.9036865234375,
    "fer2013": 0.7064641961549178,
    "renderedsst2": 0.7314662273476112,
}


def _lhs(n_samples: int, n_var: int, rng: np.random.Generator) -> np.ndarray:
    result = np.empty((n_samples, n_var), dtype=float)
    for column in range(n_var):
        result[:, column] = (
            rng.permutation(n_samples) + rng.random(n_samples)
        ) / max(n_samples, 1)
    return result


def _nondominated_mask(values: np.ndarray) -> np.ndarray:
    """Return the non-dominated mask for maximization objectives."""

    values = np.atleast_2d(np.asarray(values, dtype=float))
    keep = np.ones(len(values), dtype=bool)
    for i in range(len(values)):
        if not keep[i]:
            continue
        dominates_i = np.all(values >= values[i], axis=1) & np.any(
            values > values[i], axis=1
        )
        if np.any(dominates_i):
            keep[i] = False
    return keep


def _exact_elite_indices(values: np.ndarray, minimum_size: int) -> tuple[np.ndarray, int]:
    """Select exact points by successive non-dominated layers.

    The first layer is the strict Pareto front.  If it contains fewer than the
    DeepSets target count, later layers are added so Step3 still receives enough
    *real-evaluated* supervision.
    """

    values = np.atleast_2d(np.asarray(values, dtype=float))
    remaining = np.arange(len(values), dtype=int)
    selected: list[int] = []
    strict_size = 0
    while remaining.size and len(selected) < minimum_size:
        mask = _nondominated_mask(values[remaining])
        layer = remaining[mask]
        if not selected:
            strict_size = len(layer)
        need = minimum_size - len(selected)
        if len(layer) > need and selected:
            layer_score = np.mean(values[layer], axis=1)
            layer = layer[np.argsort(-layer_score)[:need]]
        selected.extend(int(index) for index in layer)
        remaining = remaining[~mask]
    return np.asarray(selected, dtype=int), strict_size


def _reference_directions(n_obj: int, target_size: int) -> np.ndarray:
    if n_obj == 1:
        return np.ones((1, 1), dtype=float)
    if n_obj == 2:
        first = np.linspace(0.0, 1.0, max(target_size, 2))
        return np.stack([first, 1.0 - first], axis=1)
    if n_obj != 3:
        raise ValueError(f"prescreen MOEA/D supports 1-3 objectives, got {n_obj}")

    best_p, best_diff = 1, float("inf")
    for partitions in range(1, 100):
        size = (partitions + 1) * (partitions + 2) // 2
        difference = abs(size - target_size)
        if difference < best_diff:
            best_p, best_diff = partitions, difference
        if size > target_size and difference > best_diff:
            break
    rows = []
    for i in range(best_p + 1):
        for j in range(best_p - i + 1):
            k = best_p - i - j
            rows.append([i / best_p, j / best_p, k / best_p])
    return np.asarray(rows, dtype=float)


def _select_decomposition_population(
    x: np.ndarray,
    objectives: np.ndarray,
    reference_directions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose one exact incumbent for every MOEA/D reference direction."""

    ideal = np.max(objectives, axis=0)
    weights = np.maximum(reference_directions, 1e-6)
    selected = []
    for weight in weights:
        values = np.max(weight[None, :] * np.abs(ideal[None, :] - objectives), axis=1)
        selected.append(int(np.argmin(values)))
    selected_array = np.asarray(selected, dtype=int)
    return x[selected_array], objectives[selected_array]


def _generate_offspring(
    parents: np.ndarray,
    count: int,
    generation: int,
    max_generations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    parents = np.atleast_2d(np.asarray(parents, dtype=float))
    n_var = parents.shape[1]
    result = np.empty((count, n_var), dtype=float)
    random_count = max(1, count // 10)
    result[:random_count] = rng.random((random_count, n_var))
    progress = generation / max(max_generations - 1, 1)
    sigma = 0.18 * (1.0 - progress) + 0.04
    for index in range(random_count, count):
        first, second = rng.integers(0, len(parents), size=2)
        blend = rng.uniform(-0.20, 1.20, size=n_var)
        child = blend * parents[first] + (1.0 - blend) * parents[second]
        mutation = rng.random(n_var) < max(1.0 / n_var, 0.15)
        if not np.any(mutation):
            mutation[int(rng.integers(n_var))] = True
        child[mutation] += rng.normal(0.0, sigma, size=int(np.sum(mutation)))
        result[index] = np.clip(child, 0.0, 1.0)
    return result


@dataclass
class ExactObservation:
    weights: np.ndarray
    raw: np.ndarray
    normalized: np.ndarray
    objectives: np.ndarray


class ExactFitnessProblem:
    """Real evaluator, exact archive, and GP prescreener for one task set."""

    def __init__(
        self,
        base_model: Any,
        lora_paths: list[str],
        datasets_name: list[str],
        batch_size: int,
        lora_config: dict[str, Any],
        accelerator: Any,
        evaluate_fn: Callable[..., np.ndarray],
        aggregate_fn: Callable[[np.ndarray], np.ndarray],
        config: SurrogateConfig,
        max_iter: int,
    ) -> None:
        self.base_model = base_model
        self.lora_paths = lora_paths
        self.datasets_name = datasets_name
        self.batch_size = batch_size
        self.lora_config = lora_config
        self.accelerator = accelerator
        self.evaluate_fn = evaluate_fn
        self.aggregate_fn = aggregate_fn
        self.config = config
        self.use_aggregation = len(datasets_name) > 3
        self.n_obj = 3 if self.use_aggregation else len(datasets_name)
        missing = [name for name in datasets_name if name not in BASE_ACCURACY]
        if missing:
            raise KeyError(f"Missing BASE_ACCURACY for datasets: {missing}")
        self.reference_accuracies = np.asarray(
            [BASE_ACCURACY[name] for name in datasets_name], dtype=float
        )
        self.proxy = RBFGaussianProcess(
            noise=config.noise,
            length_scale=config.length_scale,
            min_train=config.min_train,
        )
        self.archive: dict[tuple[float, ...], ExactObservation] = {}
        self.pending_predictions: dict[tuple[float, ...], np.ndarray] = {}
        self.validation_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self.proxy_requests = 0
        self.max_search_exact = (
            config.max_exact
            if config.max_exact >= 0
            else max(config.initial_exact, config.min_train)
            + config.exact_per_generation * max(max_iter - 1, 0)
        )

    @staticmethod
    def key(weights: np.ndarray) -> tuple[float, ...]:
        return tuple(np.round(np.asarray(weights, dtype=float), 12).tolist())

    def objectives(self, raw: np.ndarray) -> np.ndarray:
        return self.aggregate_fn(raw) if self.use_aggregation else raw.copy()

    def evaluate_true(self, weights: np.ndarray) -> ExactObservation:
        weights = np.asarray(weights, dtype=float).copy()
        key = self.key(weights)
        if key in self.archive:
            return self.archive[key]
        raw = np.asarray(
            self.evaluate_fn(
                self.base_model,
                self.lora_paths,
                weights,
                self.datasets_name,
                self.batch_size,
                self.lora_config,
                self.accelerator,
            ),
            dtype=float,
        )
        normalized = raw / self.reference_accuracies * 100.0
        observation = ExactObservation(
            weights=weights,
            raw=raw,
            normalized=normalized,
            objectives=self.objectives(raw),
        )
        prediction = self.pending_predictions.pop(key, None)
        if prediction is not None:
            self.validation_pairs.append((prediction, raw.copy()))
        self.archive[key] = observation
        return observation

    def fit_proxy(self) -> None:
        observations = list(self.archive.values())
        if not observations:
            return
        self.proxy.fit(
            np.stack([row.weights for row in observations]),
            np.stack([row.raw for row in observations]),
        )

    def exact_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rows = list(self.archive.values())
        return (
            np.stack([row.weights for row in rows]),
            np.stack([row.raw for row in rows]),
            np.stack([row.normalized for row in rows]),
            np.stack([row.objectives for row in rows]),
        )

    def prescreen(self, candidates: np.ndarray, count: int) -> np.ndarray:
        candidates = np.atleast_2d(np.asarray(candidates, dtype=float))
        unseen = np.asarray(
            [row for row in candidates if self.key(row) not in self.archive], dtype=float
        )
        if count <= 0 or unseen.size == 0:
            return np.empty((0, candidates.shape[1]), dtype=float)
        # Stable de-duplication after continuous variation.
        unique: dict[tuple[float, ...], np.ndarray] = {}
        for row in unseen:
            unique.setdefault(self.key(row), row)
        unseen = np.stack(list(unique.values()))
        count = min(count, len(unseen))
        if not self.config.enabled or not self.proxy.ready:
            indices = farthest_point_indices(
                unseen, count=count, preferred=0, seed=self.config.seed + len(self.archive)
            )
            return unseen[indices]

        mean, std = self.proxy.predict(unseen)
        self.proxy_requests += len(unseen)
        upper = 100.0 if max(row.raw.max() for row in self.archive.values()) > 2 else 1.0
        mean = np.clip(mean, 0.0, upper)
        ucb = mean + self.config.uncertainty_beta * std
        predicted_objectives = np.stack([self.objectives(row) for row in ucb])
        pareto_indices = np.flatnonzero(_nondominated_mask(predicted_objectives))
        uncertainty = np.mean(std, axis=1)
        distance = self.proxy.min_distance(unseen)
        score = np.mean(predicted_objectives, axis=1) + 0.05 * distance

        selected: list[int] = []
        if pareto_indices.size:
            selected.append(int(pareto_indices[np.argmax(score[pareto_indices])]))
        if count > len(selected):
            candidate = int(np.argmax(uncertainty))
            if candidate not in selected:
                selected.append(candidate)
        order = np.argsort(-score)
        for candidate in order:
            if int(candidate) not in selected:
                selected.append(int(candidate))
            if len(selected) == count:
                break
        selected = selected[:count]
        for index in selected:
            self.pending_predictions[self.key(unseen[index])] = mean[index].copy()
        return unseen[selected]

    def report(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "mode": "prescreen_only_exact_fitness",
            "config": self.config.to_dict(),
            "exact_evaluations": len(self.archive),
            "surrogate_prescreen_predictions": self.proxy_requests,
            "max_search_exact": self.max_search_exact,
            "reference_accuracies": {
                name: float(value)
                for name, value in zip(self.datasets_name, self.reference_accuracies)
            },
        }
        if self.validation_pairs:
            predicted = np.stack([row[0] for row in self.validation_pairs])
            actual = np.stack([row[1] for row in self.validation_pairs])
            error = predicted - actual
            result["proxy_validation"] = {
                "count": len(predicted),
                "mae_per_task": np.mean(np.abs(error), axis=0).tolist(),
                "rmse_per_task": np.sqrt(np.mean(error * error, axis=0)).tolist(),
            }
        else:
            result["proxy_validation"] = {"count": 0}
        return result


def _history_snapshot(problem: ExactFitnessProblem, generation: int) -> dict[str, Any]:
    x, raw, normalized, objectives = problem.exact_arrays()
    mask = _nondominated_mask(objectives)
    front_raw = raw[mask]
    best_index = int(np.argmax(np.mean(raw, axis=1)))
    return {
        "generation": generation,
        "X": x[mask],
        "F_agg": objectives[mask],
        "raw_acc": front_raw,
        "normalized_acc": normalized[mask],
        "best_raw": raw[best_index],
        "population_average_objective": float(np.mean(objectives)),
        "best_average_objective": float(np.max(np.mean(objectives, axis=1))),
    }


def optimize_with_prescreen(
    problem: ExactFitnessProblem,
    deepsets_solutions: np.ndarray,
    n_gen: int,
    target_pop_size: int,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run decomposition search whose official fitness archive is fully exact."""

    rng = np.random.default_rng(seed)
    n_gen = max(int(n_gen), 1)
    n_var = deepsets_solutions.shape[1]
    initial_population = np.vstack([
        np.clip(deepsets_solutions, 0.0, 1.0),
        _lhs(max(target_pop_size - len(deepsets_solutions), 0), n_var, rng),
    ])
    initial_budget = (
        len(initial_population)
        if not problem.config.enabled
        else min(
            max(problem.config.initial_exact, problem.config.min_train),
            len(initial_population),
        )
    )
    initial_indices = farthest_point_indices(
        initial_population,
        count=initial_budget,
        preferred=min(len(deepsets_solutions), initial_budget),
        seed=problem.config.seed,
    )
    for index in initial_indices:
        problem.evaluate_true(initial_population[index])
    problem.fit_proxy()
    unseen_initial = np.asarray(
        [row for i, row in enumerate(initial_population) if i not in set(initial_indices)],
        dtype=float,
    )

    refs = _reference_directions(problem.n_obj, target_pop_size)
    history = {
        "avg_obj_history": [],
        "max_avg_obj_history": [],
        "best_raw_acc_history": [],
        "pareto_front_history": [],
    }

    def append_history(generation: int) -> None:
        snap = _history_snapshot(problem, generation)
        history["avg_obj_history"].append(snap.pop("population_average_objective"))
        history["max_avg_obj_history"].append(snap.pop("best_average_objective"))
        history["best_raw_acc_history"].append(snap.pop("best_raw"))
        history["pareto_front_history"].append(snap)
        best = history["best_raw_acc_history"][-1]
        print(
            f"[Exact MOEA/D Gen {generation}] exact_archive={len(problem.archive)} "
            f"pareto={len(history['pareto_front_history'][-1]['X'])} "
            f"best_average_accuracy={np.mean(best):.6f}"
        )

    append_history(1)
    for generation in range(2, n_gen + 1):
        x_exact, _, _, objectives = problem.exact_arrays()
        parents, _ = _select_decomposition_population(x_exact, objectives, refs)
        if problem.config.enabled:
            exact_budget = min(
                problem.config.exact_per_generation,
                max(problem.max_search_exact - len(problem.archive), 0),
            )
            pool_size = max(target_pop_size * 5, exact_budget * 20)
        else:
            exact_budget = target_pop_size
            pool_size = target_pop_size
        generated = _generate_offspring(
            parents, pool_size, generation - 1, n_gen, rng
        )
        if unseen_initial.size:
            candidates = np.vstack([unseen_initial, generated])
            unseen_initial = np.empty((0, n_var), dtype=float)
        else:
            candidates = generated
        selected = problem.prescreen(candidates, exact_budget)
        for weights in selected:
            problem.evaluate_true(weights)
        problem.fit_proxy()
        print(
            f"[Prescreen Gen {generation}] candidates={len(candidates)} "
            f"selected_for_true_eval={len(selected)} "
            f"proxy_predictions={problem.proxy_requests}"
        )
        append_history(generation)

    # Preserve the strict true Pareto front, but guarantee enough exact elite
    # solutions for the 15-head DeepSets retraining stage.
    x_all, raw_all, normalized_all, objectives_all = problem.exact_arrays()
    strict_mask = _nondominated_mask(objectives_all)
    minimum_final = min(15, len(x_all))
    if int(np.sum(strict_mask)) >= minimum_final:
        final_indices = np.flatnonzero(strict_mask)
        strict_size = len(final_indices)
        selection_type = "strict_exact_pareto_front"
    else:
        final_indices, strict_size = _exact_elite_indices(objectives_all, minimum_final)
        selection_type = "strict_pareto_plus_exact_nondominated_layers"
    final = history["pareto_front_history"][-1]
    final.update({
        "X": x_all[final_indices],
        "F_agg": objectives_all[final_indices],
        "raw_acc": raw_all[final_indices],
        "normalized_acc": normalized_all[final_indices],
        "selection_type": selection_type,
        "strict_pareto_size": int(strict_size),
        "all_values_exactly_evaluated": True,
    })
    best_index = int(np.argmax(np.mean(final["raw_acc"], axis=1)))
    return (
        final["X"][best_index].copy(),
        final["raw_acc"][best_index].copy(),
        final["normalized_acc"][best_index].copy(),
        history,
    )
