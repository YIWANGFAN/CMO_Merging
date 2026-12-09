"""DeepSets-style fusion model for centralized LoRA merging.

改进点（相比原版）：
  1. SetDecoder 改为「共享主干 + 独立输出头」结构，强制各解特征分化。
  2. 新增 DiversityLoss 模块，封装推荐组合损失：
       总损失 = MSE + λ_spread × spread_loss + λ_anchor × anchored_diversity_loss
  3. 公开 compute_loss() 工具函数，方便训练循环直接调用。
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn


# ─────────────────────────────────────────────
# 1. 编码器：共享 MLP，x_i -> h_i
# ─────────────────────────────────────────────

class SetEncoder(nn.Module):
    """Shared MLP that encodes each LoRA feature vector x_i -> h_i."""

    def __init__(self, input_dim: int = 12, hidden_dim: int = 64, output_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (n, input_dim) -> (n, output_dim)
        return self.net(x)


# ─────────────────────────────────────────────
# 2. 聚合器：置换不变的集合表示
# ─────────────────────────────────────────────

class SetAggregator(nn.Module):
    """Permutation-invariant aggregation (mean or mean+max)."""

    def __init__(self, mode: str = "mean"):
        super().__init__()
        if mode not in {"mean", "mean_max"}:
            raise ValueError("mode must be 'mean' or 'mean_max'")
        self.mode = mode

    def forward(self, h: Tensor) -> Tensor:
        # h: (n, d)
        mean = h.mean(dim=0, keepdim=True)          # (1, d)
        if self.mode == "mean":
            return mean
        maxv, _ = h.max(dim=0, keepdim=True)        # (1, d)
        return torch.cat([mean, maxv], dim=-1)       # (1, 2d)


# ─────────────────────────────────────────────
# 3. 解码器：共享主干 + 独立输出头（核心改动）
# ─────────────────────────────────────────────

class SetDecoder(nn.Module):
    """Conditioned decoder with a shared trunk and per-solution independent heads.

    结构：
        z -> trunk -> feat  （共享特征提取）
                          ├─ head_0 -> α_0   （解 0 独立路径）
                          ├─ head_1 -> α_1
                          └─ head_{m-1} -> α_{m-1}

    独立头的作用：
      - 每个头拥有自己的参数，梯度不再完全耦合。
      - 配合多样性损失，各头会被"推离"彼此，收敛到不同区域。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_solutions: int = 15,
        head_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.num_solutions = num_solutions
        head_hidden = head_hidden_dim if head_hidden_dim is not None else hidden_dim // 2

        # 共享主干：负责从拼接特征中提取公共表示
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )

        # 独立输出头：每个解一条独立的小网络
        # 使用 ModuleList 确保参数被正确注册和优化
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, head_hidden),
                nn.ReLU(),
                nn.Linear(head_hidden, 1),
                nn.Sigmoid(),           # 输出归一化到 (0, 1)
            )
            for _ in range(num_solutions)
        ])

    def forward(self, z: Tensor) -> Tensor:
        # z: (n, input_dim)
        feat = self.trunk(z)                                        # (n, hidden_dim)
        head_outs = [head(feat).squeeze(-1) for head in self.heads] # list of (n,)
        if self.num_solutions == 1:
            return head_outs[0]                                     # (n,)
        # 堆叠后转置：(num_solutions, n) -> 便于后续按解索引
        return torch.stack(head_outs, dim=0).T                      # (n, num_solutions)


# ─────────────────────────────────────────────
# 4. 多样性损失（推荐组合策略）
# ─────────────────────────────────────────────

class DiversityLoss(nn.Module):
    """组合多样性损失：spread_loss + anchored_diversity_loss。

    使用方式：
        criterion = DiversityLoss(lambda_spread=0.1, lambda_anchor=0.05)
        total_loss = mse_loss + criterion(alphas)

    Args:
        lambda_spread:  排斥损失权重，鼓励各解在 L2 距离上尽量分散。
        lambda_anchor:  锚点损失权重，给第 k 个解指定不同的目标激活均值，
                        强制各解覆盖 [anchor_low, anchor_high] 的不同区间。
        anchor_low:     锚点区间下界（默认 0.1）。
        anchor_high:    锚点区间上界（默认 0.9）。
    """

    def __init__(
        self,
        lambda_spread: float = 0.5,
        lambda_anchor: float = 0.3,
        anchor_low: float = 0.1,
        anchor_high: float = 0.9,
    ):
        super().__init__()
        self.lambda_spread = lambda_spread
        self.lambda_anchor = lambda_anchor
        self.anchor_low = anchor_low
        self.anchor_high = anchor_high

    # ------------------------------------------------------------------
    # 子损失 1：Spread Loss —— 最大化解之间的成对 L2 距离
    # ------------------------------------------------------------------
    @staticmethod
    def _spread_loss(alphas: Tensor) -> Tensor:
        """alphas: (num_solutions, n_models)
        最小化「负平均成对距离」= 最大化多样性。
        """
        # 广播计算所有解对的差值
        diff = alphas.unsqueeze(0) - alphas.unsqueeze(1)    # (m, m, n)
        dist = diff.pow(2).sum(-1)                           # (m, m)
        # 只取上三角（避免重复计数和自身距离）
        m = alphas.shape[0]
        mask = torch.triu(torch.ones(m, m, device=alphas.device), diagonal=1).bool()
        # 取负号：最小化负距离 = 最大化距离
        return -dist[mask].mean()

    # ------------------------------------------------------------------
    # 子损失 2：Anchored Diversity Loss —— 强制各解负责不同激活区间
    # ------------------------------------------------------------------
    def _anchored_diversity_loss(self, alphas: Tensor) -> Tensor:
        """alphas: (num_solutions, n_models)
        第 k 个解的平均激活值应接近均匀分布在 [anchor_low, anchor_high] 的第 k 个锚点。
        这让各解在「稀疏程度」或「激活强度」上天然错开。
        """
        m = alphas.shape[0]
        targets = torch.linspace(
            self.anchor_low, self.anchor_high, m, device=alphas.device
        )                                                    # (m,)
        norms = alphas.mean(dim=-1)                          # (m,) 每个解的平均激活
        return F.mse_loss(norms, targets)

    def forward(self, alphas: Tensor) -> Tensor:
        """
        Args:
            alphas: (num_solutions, n_models)，即 DeepSetsFusion 输出转置后的形式。
                    若输入为 (n_models, num_solutions)，请先调用 .T。

        Returns:
            标量损失值。
        """
        spread = self._spread_loss(alphas)
        anchor = self._anchored_diversity_loss(alphas)
        return self.lambda_spread * spread + self.lambda_anchor * anchor


# ─────────────────────────────────────────────
# 5. 主模型：DeepSetsFusion
# ─────────────────────────────────────────────

class DeepSetsFusion(nn.Module):
    """DeepSets-based fusion coefficient predictor.

    Forward inputs can be either:
      - Tensor of shape (B, N, F) with padded batches (N fixed), or
      - List of tensors, each (n_i, F) for variable set sizes.
    Outputs match input form: list of tensors (n_i,) or tensor (B, N).

    当 num_solutions > 1 时，每个元素输出形状为 (n, num_solutions)；
    解维度在最后一维，方便直接索引某条帕累托解。
    """

    def __init__(
        self,
        feature_dim: int = 12,
        encoder_hidden: int = 64,
        encoder_out: int = 16,
        decoder_hidden: int = 64,
        agg_mode: str = "mean",
        num_solutions: int = 1,
        head_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.num_solutions = num_solutions

        self.encoder = SetEncoder(feature_dim, encoder_hidden, encoder_out)
        self.aggregator = SetAggregator(mode=agg_mode)

        # 解码器输入维度 = 元素编码 h_i (encoder_out) + 集合表示 h_set (encoder_out 或 2×encoder_out)
        agg_out_dim = encoder_out if agg_mode == "mean" else encoder_out * 2
        dec_in_dim = encoder_out + agg_out_dim

        self.decoder = SetDecoder(
            input_dim=dec_in_dim,
            hidden_dim=decoder_hidden,
            num_solutions=num_solutions,
            head_hidden_dim=head_hidden_dim,
        )

    def _forward_single(self, x: Tensor) -> Tensor:
        # x: (n, f)
        h = self.encoder(x)                             # (n, d)
        h_set = self.aggregator(h)                      # (1, d') 集合级表示
        h_set_exp = h_set.expand(h.shape[0], -1)        # (n, d')
        z = torch.cat([h, h_set_exp], dim=-1)           # (n, d+d')
        alpha = self.decoder(z)                         # (n,) 或 (n, num_solutions)
        return alpha

    def forward(
        self, x: Union[Tensor, Sequence[Tensor]]
    ) -> Union[Tensor, List[Tensor]]:
        if isinstance(x, Tensor):
            if x.dim() == 2:
                # 单个集合：(N, F)
                return self._forward_single(x)
            # 批量集合：(B, N, F)
            return torch.stack(
                [self._forward_single(x[b]) for b in range(x.shape[0])], dim=0
            )   # (B, N) 或 (B, N, num_solutions)
        # 可变长度集合列表
        return [self._forward_single(t) for t in x]


# ─────────────────────────────────────────────
# 6. 工具函数：训练损失一步计算
# ─────────────────────────────────────────────


def hungarian_mse_loss(pred, target):
    """
    pred:   [D, N]
    target: [D, N]
    """

    # 转成 [N, D]
    pred = pred.T
    target = target.T

    # pairwise cost matrix
    # [N, N]
    cost = torch.cdist(pred, target, p=2) ** 2

    # Hungarian matching
    row_ind, col_ind = linear_sum_assignment(
        cost.detach().cpu().numpy()
    )

    # matched loss
    loss = cost[row_ind, col_ind].mean()

    return loss


def compute_loss(
    pred: Tensor,
    target: Tensor,
    diversity_criterion: Optional[DiversityLoss] = None,
) -> Tensor:
    """一步计算总训练损失。

    总损失 = MSE(pred, target)
           + λ_spread × spread_loss(pred)
           + λ_anchor × anchored_diversity_loss(pred)

    Args:
        pred:   模型输出，形状 (n, num_solutions) 或 (n,)。
        target: 监督目标，形状与 pred 相同。
        diversity_criterion: DiversityLoss 实例；为 None 时仅返回 MSE。

    Returns:
        标量总损失。

    Example::
        criterion = DiversityLoss(lambda_spread=0.1, lambda_anchor=0.05)
        model = build_model(num_solutions=15)

        pred = model(x_batch)           # (n, 15)
        loss = compute_loss(pred, target, criterion)
        loss.backward()
    """
    mse = hungarian_mse_loss(pred, target)
    if diversity_criterion is None or pred.dim() < 2:
        return mse
    # DiversityLoss 期望 (num_solutions, n_models)，故转置
    div = diversity_criterion(pred.T)
    return mse + div


# ─────────────────────────────────────────────
# 7. 工厂函数
# ─────────────────────────────────────────────

def build_model(
    feature_dim: int = 12,
    encoder_hidden: int = 64,
    encoder_out: int = 16,
    decoder_hidden: int = 64,
    agg_mode: str = "mean",
    num_solutions: int = 1,
    head_hidden_dim: Optional[int] = None,
) -> DeepSetsFusion:
    """构建 DeepSetsFusion 模型。

    Args:
        feature_dim:     每个 LoRA 的输入特征维度。
        encoder_hidden:  编码器隐藏层维度。
        encoder_out:     编码器输出维度（集合元素表示维度）。
        decoder_hidden:  解码器共享主干隐藏层维度。
        agg_mode:        聚合模式，'mean' 或 'mean_max'。
        num_solutions:   帕累托解的数量（即独立输出头数量）。
        head_hidden_dim: 每个独立输出头的隐藏层维度；
                         默认为 decoder_hidden // 2。

    Example::
        model = build_model(num_solutions=15)
        diversity_loss = DiversityLoss(lambda_spread=0.1, lambda_anchor=0.05)

        # 训练循环
        pred = model(x)                         # (n, 15)
        loss = compute_loss(pred, target, diversity_loss)
        loss.backward()
        optimizer.step()

        # 推理：取第 k 条帕累托解的融合系数
        alphas_k = pred[:, k]                   # (n,)
    """
    return DeepSetsFusion(
        feature_dim=feature_dim,
        encoder_hidden=encoder_hidden,
        encoder_out=encoder_out,
        decoder_hidden=decoder_hidden,
        agg_mode=agg_mode,
        num_solutions=num_solutions,
        head_hidden_dim=head_hidden_dim,
    )


__all__ = [
    "SetEncoder",
    "SetAggregator",
    "SetDecoder",
    "DeepSetsFusion",
    "DiversityLoss",
    "compute_loss",
    "build_model",
]
