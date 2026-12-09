"""
加载LoRA适配器的权重和配置，并提取用于模型融合的特征
"""

import os
import torch
from safetensors.torch import load_file
from typing import Dict
import numpy as np


def _extract_layer_index(layer_name: str) -> int:
    """尝试从层名称里提取层号，未找到则返回 -1"""
    parts = layer_name.split('.')
    for i, part in enumerate(parts):
        if part == 'layers' and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return -1
    return -1


def _compute_delta_norm(lora_A: torch.Tensor, lora_B: torch.Tensor, alpha: float, rank: int,
                        use_approx: bool = False) -> float:
    """返回单层 ΔW 的 Frobenius 范数"""
    if use_approx:
        norm_A = torch.norm(lora_A, p='fro')
        norm_B = torch.norm(lora_B, p='fro')
        delta_norm = (alpha / rank) * norm_A * norm_B
        return delta_norm.item()
    delta = (alpha / rank) * torch.matmul(lora_B, lora_A)
    return torch.norm(delta, p='fro').item()


def _compute_delta_matrix(lora_A: torch.Tensor, lora_B: torch.Tensor, alpha: float, rank: int) -> torch.Tensor:
    """返回单层 ΔW 矩阵，放在 CPU 上避免显存占用"""
    return (alpha / rank) * torch.matmul(lora_B.cpu(), lora_A.cpu())


def _map_lora_key_to_base(layer_name: str) -> str:
    """
    将 LoRA 层名映射到 base 权重名。

    当前 LoRA 层名示例：
      base_model.model.text_model.encoder.layers.0.self_attn.q_proj
      base_model.model.vision_model.encoder.layers.0.self_attn.q_proj

    目标 base ViT 层名示例：
      encoder.layer.0.attention.attention.query

    仅覆盖常见 self_attn q/k/v/out 四类；其他层返回 None。
    """
    core = None
    if layer_name.startswith("base_model.model.text_model."):
        core = layer_name.replace("base_model.model.text_model.", "")
    elif layer_name.startswith("base_model.model.vision_model."):
        core = layer_name.replace("base_model.model.vision_model.", "")
    else:
        return None

    # 解析层号与剩余路径
    parts = core.split('.')
    try:
        idx_pos = parts.index("layers")
        layer_idx = parts[idx_pos + 1]
    except (ValueError, IndexError):
        return None

    # self_attn.* 映射
    if ".self_attn." not in core:
        return None

    # 头部: encoder.layer.{i}.attention.
    prefix = f"encoder.layer.{layer_idx}.attention"
    if ".q_proj" in core:
        return f"{prefix}.attention.query"
    if ".k_proj" in core:
        return f"{prefix}.attention.key"
    if ".v_proj" in core:
        return f"{prefix}.attention.value"
    if ".out_proj" in core:
        return f"{prefix}.output.dense"

    return None

def compute_global_norm(lora_data: Dict, verbose: bool = True, use_approx: bool = False) -> float:
    """
    global_norm = sum_ℓ ||ΔW_ℓ||_F^2，其中 ΔW_ℓ = (α/r)·B_ℓ·A_ℓ
    """
    alpha = lora_data['lora_alpha']
    rank = lora_data['r']
    total = 0.0
    for lw in lora_data['weights'].values():
        if 'lora_A' in lw and 'lora_B' in lw:
            dn = _compute_delta_norm(lw['lora_A'], lw['lora_B'], alpha, rank, use_approx)
            total += dn ** 2
    if verbose:
        print(f"global_norm = {total:.6f} (use_approx={use_approx})")
    return total


def load_base_model_weights(base_model_path: str, verbose: bool = True) -> Dict[str, torch.Tensor]:
    """
    加载 base model 权重，用于 normalized_norm 计算。

    支持传入目录（自动寻找 model.safetensors / pytorch_model.bin）或直接传文件路径。
    """
    candidate_paths = []

    if os.path.isdir(base_model_path):
        candidate_paths = [
            os.path.join(base_model_path, 'model.safetensors'),
            os.path.join(base_model_path, 'pytorch_model.bin'),
            os.path.join(base_model_path, 'model.bin'),
        ]
    else:
        candidate_paths = [base_model_path]

    chosen_path = None
    for p in candidate_paths:
        if os.path.exists(p):
            chosen_path = p
            break

    if chosen_path is None:
        raise FileNotFoundError(f"未找到 base model 权重文件: {base_model_path}")

    if chosen_path.endswith('.safetensors'):
        state_dict = load_file(chosen_path)
    else:
        state_dict = torch.load(chosen_path, map_location='cpu', weights_only=True)

    if verbose:
        print(f"✓ 加载 base model 权重: {chosen_path}")
        print(f"   参数量: {len(state_dict)}")

    return state_dict


def compute_hierarchical_norm_ratios(lora_data: Dict, verbose: bool = True, use_approx: bool = False) -> Dict[str, float]:
    """
    分层比例: shallow/middle/deep，每段 = Σ||ΔW||_F / Σ全层||ΔW||_F
    """
    alpha = lora_data['lora_alpha']
    rank = lora_data['r']
    per_layer = []
    for name, lw in lora_data['weights'].items():
        if 'lora_A' in lw and 'lora_B' in lw:
            idx = _extract_layer_index(name)
            if idx < 0:
                continue
            dn = _compute_delta_norm(lw['lora_A'], lw['lora_B'], alpha, rank, use_approx)
            per_layer.append((idx, dn))
    if not per_layer:
        return {"shallow_norm_ratio": 0.0, "middle_norm_ratio": 0.0, "deep_norm_ratio": 0.0,
                "S_shallow": 0.0, "S_middle": 0.0, "S_deep": 0.0, "S_total": 0.0}

    max_idx = max(i for i, _ in per_layer)
    e_bound, m_bound = max_idx / 3, max_idx * 2 / 3
    S_s = S_m = S_d = 0.0
    for idx, dn in per_layer:
        if idx < e_bound:
            S_s += dn
        elif idx < m_bound:
            S_m += dn
        else:
            S_d += dn
    S_total = S_s + S_m + S_d
    r_s = S_s / S_total if S_total else 0.0
    r_m = S_m / S_total if S_total else 0.0
    r_d = S_d / S_total if S_total else 0.0
    if verbose:
        print(f"hierarchical ratios -> shallow={r_s:.4f}, middle={r_m:.4f}, deep={r_d:.4f}")
    return {"shallow_norm_ratio": r_s, "middle_norm_ratio": r_m, "deep_norm_ratio": r_d,
            "S_shallow": S_s, "S_middle": S_m, "S_deep": S_d, "S_total": S_total}


def compute_spectral_entropy(lora_data: Dict, verbose: bool = True, eps: float = 1e-8) -> float:
    """
    spectral_entropy = mean_ℓ H_ℓ，其中 H_ℓ = -Σ q_{ℓ,i} log(q_{ℓ,i}+ε), q_{ℓ,i}=σ_{ℓ,i}/Σσ_{ℓ,j}
    """
    alpha = lora_data['lora_alpha']
    rank = lora_data['r']
    entropies = []
    for lw in lora_data['weights'].values():
        if 'lora_A' in lw and 'lora_B' in lw:
            delta = _compute_delta_matrix(lw['lora_A'], lw['lora_B'], alpha, rank)
            s = torch.linalg.svdvals(delta).float()
            if s.numel() == 0:
                continue
            q = s / (s.sum() + eps)
            H = -torch.sum(q * torch.log(q + eps)).item()
            entropies.append(H)
    spectral_entropy = float(np.mean(entropies)) if entropies else 0.0
    if verbose:
        print(f"spectral_entropy = {spectral_entropy:.6f} (layers={len(entropies)})")
    return spectral_entropy


def compute_normalized_norm(lora_data: Dict, base_weights: Dict[str, torch.Tensor], verbose: bool = True,
                            eps: float = 1e-8, use_approx: bool = False) -> float:
    """
    normalized_norm = sum_ℓ ( ||ΔW_ℓ||_F / (||W_ℓ||_F + ε) )^2
    """
    alpha = lora_data['lora_alpha']
    rank = lora_data['r']
    total = 0.0
    matched = 0
    missing_keys = []
    for layer_name, lw in lora_data['weights'].items():
        if 'lora_A' in lw and 'lora_B' in lw:
            mapped = _map_lora_key_to_base(layer_name)
            base_key = f"{layer_name}.weight" if mapped is None else f"{mapped}.weight"
            if base_key not in base_weights:
                missing_keys.append(base_key)
                continue
            dn = _compute_delta_norm(lw['lora_A'], lw['lora_B'], alpha, rank, use_approx)
            bn = torch.norm(base_weights[base_key], p='fro').item()
            total += (dn / (bn + eps)) ** 2
            matched += 1
    if verbose:
        print(f"normalized_norm = {total:.12f} (eps={eps}, use_approx={use_approx}), matched_layers={matched}")
        if missing_keys:
            print(f"未匹配的层示例(最多3个): {missing_keys[:3]}")
            sample_base = list(base_weights.keys())[:3]
            print(f"base 权重前缀示例: {sample_base}")
        if matched == 0:
            print("⚠️  未匹配到任何层，请检查 _map_lora_key_to_base 是否覆盖当前模型的前缀与命名。")
    return total
