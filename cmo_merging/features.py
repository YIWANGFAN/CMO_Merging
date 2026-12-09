"""Feature order and adapter resolution for the DeepSets initializer."""
from pathlib import Path

import numpy as np
import torch

from . import direction_features as direction
from . import relative_features as relative


FEATURE_ORDER = (
    "pdc_1", "pdc_2", "pdc_3", "shared_subspace_norm", "shared_alignment_ratio",
    "residual_direction_ratio", "global_norm", "normalized_norm", "shallow_norm_ratio",
    "middle_norm_ratio", "deep_norm_ratio", "spectral_entropy",
)


def resolve_adapter_path(name: str, adapters_dir: Path) -> Path:
    for root in (adapters_dir / name, adapters_dir / f"{name}_r16"):
        if (root / "best_adapter").is_dir():
            return root / "best_adapter"
        if root.is_dir():
            return root
    raise FileNotFoundError(f"Adapter for {name} not found under {adapters_dir}")


def feature_matrix(names, adapters_dir, base_model_dir=None, cache=None):
    """Return an (n_adapters, 12) matrix with PCA computed on this task set."""
    if len(names) < 2:
        raise ValueError("PCA requires at least two adapters")
    if cache is None:
        cache = {}
    for name in names:
        if name not in cache:
            path = resolve_adapter_path(name, adapters_dir)
            data = relative.load_lora_weights(str(path), verbose=False)
            vector = relative.vectorize_lora(data)
            if not vector.numel():
                raise ValueError(f"No LoRA weights in {path}")
            cache[name] = data, vector
    pca = relative.compute_pca_shared_directions(torch.stack([cache[n][1] for n in names]), n_components=3)
    base = direction.load_base_model_weights(str(base_model_dir), verbose=False) if base_model_dir else None
    rows = []
    for name in names:
        data, _ = cache[name]
        features = relative.compute_shared_direction_features(data, pca, verbose=False)
        features["global_norm"] = direction.compute_global_norm(data, verbose=False)
        features["normalized_norm"] = direction.compute_normalized_norm(data, base, verbose=False) if base else 0.0
        features.update(direction.compute_hierarchical_norm_ratios(data, verbose=False))
        features["spectral_entropy"] = direction.compute_spectral_entropy(data, verbose=False)
        rows.append([features[k] for k in FEATURE_ORDER])
    return np.asarray(rows, dtype=np.float32)
