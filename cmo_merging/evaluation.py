"""Apply weighted LoRA deltas and measure each task with its own classifier."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .datasets import TASKS, evaluation_loader


@torch.no_grad()
def merge_with_weights(base_model, lora_paths, weights, lora_config):
    merged = deepcopy(base_model)
    params = dict(merged.named_parameters())
    states = [load_file(str(Path(path) / "adapter_model.safetensors")) for path in lora_paths]
    scale = lora_config["lora_alpha"] / lora_config["r"]
    layers = sorted(key.removesuffix(".lora_A.weight") for key in states[0]
                    if key.endswith(".lora_A.weight"))
    if not layers:
        raise ValueError("Adapter contains no LoRA A matrices")
    for layer in layers:
        name = layer + ".weight"
        keys = [name.removeprefix(prefix) for prefix in ("", "base_model.model.", "base_model.", "model.")]
        param = next((params[key] for key in keys if key in params), None)
        if param is None:
            raise KeyError(f"LoRA layer {layer} does not match the base model")
        delta = None
        for state, weight in zip(states, weights, strict=True):
            update = (state[layer + ".lora_B.weight"] @ state[layer + ".lora_A.weight"]) * scale
            update = update * weight
            delta = update if delta is None else delta + update
        param.add_(delta.to(param))
    return merged


@torch.no_grad()
def evaluate_merge(base_model, lora_paths, weights, datasets_name, batch_size,
                   lora_config, device, *, image_root):
    model = merge_with_weights(base_model, lora_paths, weights, lora_config).eval()
    accuracies = []
    for name, path in zip(datasets_name, lora_paths, strict=True):
        loader = evaluation_loader(name, image_root, batch_size)
        head = torch.nn.Linear(model.vision_model.config.hidden_size, TASKS[name][1])
        state = torch.load(Path(path) / "classifier.pt", map_location="cpu", weights_only=True)
        head.load_state_dict(state.get("state_dict", state))
        head.to(device).eval()
        correct = total = 0
        for pixels, labels in loader:
            pooled = model.vision_model(pixel_values=pixels.to(device)).pooler_output
            pred = head(pooled).argmax(dim=-1)
            correct += (pred == labels.to(device)).sum().item()
            total += len(labels)
        accuracies.append(correct / total)
    return np.asarray(accuracies)
