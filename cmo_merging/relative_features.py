"""
LoRA 集合相对特征提取（基于 PCA 的共享方向分析）

给定一组 LoRA，计算每个 LoRA 在集合共享方向上的投影坐标和相对特征：
- pdc_1/2/3: 主方向坐标（PCA 前三个成分）
- shared_subspace_norm: 共享子空间强度
- shared_alignment_ratio: 对齐到集合主方向的比例
- residual_direction_ratio: 独立方向比例
"""

import os
import json
from typing import Dict

import torch
from safetensors.torch import load_file


# -------------------------
# 工具函数
# -------------------------

def _compute_delta_matrix(lora_A: torch.Tensor, lora_B: torch.Tensor, alpha: float, rank: int) -> torch.Tensor:
    """返回单层 ΔW 矩阵"""
    return (alpha / rank) * torch.matmul(lora_B.cpu(), lora_A.cpu())


def load_lora_weights(adapter_path: str, verbose: bool = False) -> Dict:
    """加载 LoRA 适配器"""
    if not os.path.exists(adapter_path):
        raise FileNotFoundError(f"适配器路径不存在: {adapter_path}")

    config_path = os.path.join(adapter_path, "adapter_config.json")
    with open(config_path, "r") as f:
        config = json.load(f)

    safetensors_path = os.path.join(adapter_path, "adapter_model.safetensors")
    bin_path = os.path.join(adapter_path, "adapter_model.bin")

    if os.path.exists(safetensors_path):
        state_dict = load_file(safetensors_path)
        if verbose:
            print(f"✓ 从 safetensors 加载: {safetensors_path}")
    elif os.path.exists(bin_path):
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        if verbose:
            print(f"✓ 从 bin 加载: {bin_path}")
    else:
        raise FileNotFoundError("未找到 adapter_model.safetensors 或 adapter_model.bin")

    weights_by_layer: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, value in state_dict.items():
        if "lora_A" in key:
            layer = key.replace(".lora_A.weight", "")
            weights_by_layer.setdefault(layer, {})['lora_A'] = value
        elif "lora_B" in key:
            layer = key.replace(".lora_B.weight", "")
            weights_by_layer.setdefault(layer, {})['lora_B'] = value

    return {
        "r": config["r"],
        "lora_alpha": config["lora_alpha"],
        "weights": weights_by_layer,
    }


def vectorize_lora(lora_data: Dict) -> torch.Tensor:
    """
    将 LoRA 所有层的 ΔW 展平为一维向量 v~^(i)。
    用于 PCA 和集合方向分析。
    """
    alpha = lora_data['lora_alpha']
    rank = lora_data['r']
    all_deltas = []

    for lw in lora_data['weights'].values():
        if 'lora_A' in lw and 'lora_B' in lw:
            delta = _compute_delta_matrix(lw['lora_A'], lw['lora_B'], alpha, rank)
            all_deltas.append(delta.flatten())

    if not all_deltas:
        return torch.tensor([], dtype=torch.float32)

    return torch.cat(all_deltas)


# -------------------------
# PCA 和相对特征计算
# -------------------------

def compute_pca_shared_directions(lora_vectors: torch.Tensor, n_components: int = 3) -> Dict:
    """
    对 LoRA 集合做 PCA，提取共享主方向。

    Args:
        lora_vectors: (N, D) 张量，N 个 LoRA，每个维度 D
        n_components: 保留的主成分数量

    Returns:
        {
            'W_k': (D, k) 主方向矩阵，列为主成分
            'mean': (D,) 集合均值
            'explained_variance_ratio': (k,) 每个成分的方差占比
        }
    """
    if lora_vectors.shape[0] < 2:
        raise ValueError(f"PCA 需要至少 2 个样本，当前仅有 {lora_vectors.shape[0]} 个")

    # 中心化
    mean = lora_vectors.mean(dim=0)
    centered = lora_vectors - mean

    # SVD: X = U Σ V^T
    U, S, Vt = torch.linalg.svd(centered, full_matrices=False)

    # 主成分: V 的前 k 列
    k = min(n_components, S.shape[0])
    W_k = Vt[:k, :].T  # (D, k)

    # 方差占比
    total_var = (S ** 2).sum()
    explained_var = (S[:k] ** 2) / total_var

    return {
        'W_k': W_k,
        'mean': mean,
        'explained_variance_ratio': explained_var.numpy()
    }


def compute_shared_direction_features(lora_data: Dict, pca_result: Dict, verbose: bool = False) -> Dict[str, float]:
    """
    计算单个 LoRA 基于集合 PCA 的共享方向特征。

    返回 6 个指标：
      - pdc_1, pdc_2, pdc_3: 前三主成分坐标 c^(i)
      - shared_subspace_norm: ||c^(i)||_2
      - shared_alignment_ratio: ||c^(i)||_2 / ||v~^(i)||_2
      - residual_direction_ratio: ||v~ - W_k c||_2 / ||v~||_2
    """
    v_tilde = vectorize_lora(lora_data)  # (D,)

    if v_tilde.numel() == 0:
        return {
            'pdc_1': 0.0, 'pdc_2': 0.0, 'pdc_3': 0.0,
            'shared_subspace_norm': 0.0,
            'shared_alignment_ratio': 0.0,
            'residual_direction_ratio': 1.0
        }

    W_k = pca_result['W_k']  # (D, k)
    mean = pca_result['mean']  # (D,)

    # 中心化
    v_centered = v_tilde - mean

    # 投影坐标 c^(i) = W_k^T (v~ - mean)
    c = torch.matmul(W_k.T, v_centered)  # (k,)

    # 重构 W_k c
    reconstructed = torch.matmul(W_k, c)  # (D,)

    # 各指标
    norm_v = torch.norm(v_centered, p=2).item()
    norm_c = torch.norm(c, p=2).item()
    residual = v_centered - reconstructed
    norm_res = torch.norm(residual, p=2).item()

    # 补齐到 3 维
    pdc_vals = c.tolist() + [0.0] * (3 - len(c))

    shared_alignment = norm_c / (norm_v + 1e-12)
    residual_ratio = norm_res / (norm_v + 1e-12)

    result = {
        'pdc_1': pdc_vals[0],
        'pdc_2': pdc_vals[1],
        'pdc_3': pdc_vals[2],
        'shared_subspace_norm': norm_c,
        'shared_alignment_ratio': shared_alignment,
        'residual_direction_ratio': residual_ratio
    }

    if verbose:
        print(f"  PCA 特征: pdc=[{result['pdc_1']:.4f}, {result['pdc_2']:.4f}, {result['pdc_3']:.4f}]")
        print(f"    shared_subspace_norm={result['shared_subspace_norm']:.4f}")
        print(f"    shared_alignment_ratio={result['shared_alignment_ratio']:.4f}")
        print(f"    residual_direction_ratio={result['residual_direction_ratio']:.4f}")

    return result
