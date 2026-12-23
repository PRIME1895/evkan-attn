"""Clean PyTorch Kolmogorov-Arnold Network (KAN) layers using De Boor B-splines.

Implements ``KANLinear`` and ``KAN`` directly in PyTorch (following Liu et al.,
ICLR 2025, and the efficient-kan formulation) with configurable residual base
activation (SiLU or ReLU), spline polynomial degree, grid interval count,
regularization, and explicit univariate edge-curve extraction.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_base_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "silu":
        return nn.SiLU()
    if key == "relu":
        return nn.ReLU()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported base activation {name!r}")


class KANLinear(nn.Module):
    """Univariate edge-activation layer: phi(x) = w_b * b(x) + w_s * B-spline(x)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_degree: int = 3,
        grid_range: tuple[float, float] = (-2.5, 2.5),
        base_activation: str = "silu",
        noise_scale: float = 0.05,
        base_scale: float = 1.0,
        spline_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if grid_size < 1 or spline_degree < 1:
            raise ValueError("grid_size and spline_degree must be >= 1")
        if grid_range[1] <= grid_range[0]:
            raise ValueError(f"Invalid grid_range {grid_range}")

        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_degree = spline_degree
        self.grid_range = grid_range
        self.n_basis = grid_size + spline_degree

        h = (grid_range[1] - grid_range[0]) / grid_size
        knots = (
            torch.arange(-spline_degree, grid_size + spline_degree + 1, dtype=torch.float32)
            * h
            + grid_range[0]
        )
        # Buffer shape: (in_features, grid_size + 2*spline_degree + 1)
        self.register_buffer("grid", knots.unsqueeze(0).expand(in_features, -1).contiguous())

        self.base_act = _make_base_activation(base_activation)
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, self.n_basis))
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        self.noise_scale = noise_scale
        self.base_scale = base_scale
        self.spline_scale = spline_scale
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.base_scale)
        with torch.no_grad():
            self.spline_scaler.fill_(self.spline_scale)
            self.spline_weight.normal_(0.0, self.noise_scale / math.sqrt(self.n_basis))
            self.bias.zero_()

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Cox-de Boor B-spline basis values of shape (..., in_features, n_basis)."""
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last dim {self.in_features}, got {x.shape[-1]}")

        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_features)
        grid = self.grid  # (in_features, M)

        x_u = x_flat.unsqueeze(-1)  # (N, in_features, 1)
        # Indicator on [t_i, t_{i+1}) with right endpoint included on the interior upper knot.
        bases = ((x_u >= grid[:, :-1]) & (x_u < grid[:, 1:])).to(x.dtype)

        for k in range(1, self.spline_degree + 1):
            left_num = x_u - grid[:, : -(k + 1)]
            left_den = grid[:, k:-1] - grid[:, : -(k + 1)]
            right_num = grid[:, k + 1 :] - x_u
            right_den = grid[:, k + 1 :] - grid[:, 1:-k]

            bases = (left_num / left_den) * bases[:, :, :-1] + (
                right_num / right_den
            ) * bases[:, :, 1:]

        return bases.reshape(*orig_shape, self.in_features, self.n_basis)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual base function + trainable univariate B-spline matrix."""
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_features)

        base_out = F.linear(self.base_act(x_flat), self.base_weight)

        splines = self.b_splines(x_flat)  # (N, in_features, n_basis)
        scaled_spline_w = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        # Single cuBLAS GEMM avoids slow Triton einsum JIT overhead on GPU
        spline_out = F.linear(
            splines.reshape(x_flat.shape[0], -1),
            scaled_spline_w.reshape(self.out_features, -1),
        )

        out = base_out + spline_out + self.bias
        return out.reshape(*orig_shape, self.out_features)

    def regularization_loss(self, l1_weight: float = 1.0, entropy_weight: float = 0.0) -> torch.Tensor:
        """Compute L1 magnitude (and optional entropy) penalty on spline coefficients."""
        scaled_w = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        l1_per_edge = scaled_w.abs().mean(dim=-1)
        loss = l1_weight * l1_per_edge.sum()
        if entropy_weight > 0.0:
            edge_sum = l1_per_edge.sum() + 1e-12
            p = l1_per_edge / edge_sum
            entropy = -torch.sum(p * torch.log(p + 1e-12))
            loss = loss + entropy_weight * entropy
        return loss

    @torch.no_grad()
    def evaluate_edge_curves(
        self, num_points: int = 100
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate every learned univariate edge function phi_{o,i}(x) on the grid domain.

        Returns:
            x_vals: Tensor of shape (num_points,)
            curves: Tensor of shape (out_features, in_features, num_points)
        """
        device = self.base_weight.device
        x_vals = torch.linspace(
            self.grid_range[0], self.grid_range[1], num_points, device=device
        )
        x_in = x_vals.unsqueeze(-1).expand(num_points, self.in_features)
        base_term = self.base_act(x_in).T.unsqueeze(0) * self.base_weight.unsqueeze(-1)
        splines = self.b_splines(x_in)  # (R, in_features, n_basis)
        scaled_w = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_term = torch.einsum("rib,oib->oir", splines, scaled_w)
        return x_vals.cpu(), (base_term + spline_term).cpu()


class KAN(nn.Module):
    """Multi-layer Kolmogorov-Arnold Network built from stacked ``KANLinear`` layers."""

    def __init__(
        self,
        widths: Sequence[int],
        grid_size: int = 5,
        spline_degree: int = 3,
        grid_range: tuple[float, float] = (-2.5, 2.5),
        base_activation: str = "silu",
        noise_scale: float = 0.05,
    ) -> None:
        super().__init__()
        if len(widths) < 2:
            raise ValueError("KAN requires at least input and output widths")

        self.widths = list(widths)
        self.layers = nn.ModuleList(
            [
                KANLinear(
                    in_features=widths[i],
                    out_features=widths[i + 1],
                    grid_size=grid_size,
                    spline_degree=spline_degree,
                    grid_range=grid_range,
                    base_activation=base_activation,
                    noise_scale=noise_scale,
                )
                for i in range(len(widths) - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def regularization_loss(self, l1_weight: float = 1.0, entropy_weight: float = 0.0) -> torch.Tensor:
        return sum(
            (layer.regularization_loss(l1_weight, entropy_weight) for layer in self.layers),
            start=torch.zeros((), device=self.layers[0].base_weight.device),
        )
