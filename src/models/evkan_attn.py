"""EvKAN-Attn: Uncertainty-Aware Kolmogorov-Arnold Composition Attention Network."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.featurizers import load_mat2vec_matrix
from src.models.kan import KAN


@dataclass
class EvKANOutput:
    """Structured forward output with NIG parameters, uncertainties, and attention maps."""

    gamma: torch.Tensor
    nu: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    aleatoric_var: torch.Tensor
    epistemic_var: torch.Tensor
    attn_weights: list[torch.Tensor]


class SinusoidalFractionEncoding(nn.Module):
    """Continuous differentiable sinusoidal encoding of atomic fractions in (0, 1].

    Combines linear-fraction and log10-fraction Fourier features so both major
    stoichiometries and trace dopants (e.g., 10^-4 in steels) remain distinguishable.
    """

    def __init__(self, d_frac: int, min_frac: float = 1e-4) -> None:
        super().__init__()
        if d_frac % 4 != 0:
            raise ValueError(f"d_frac must be divisible by 4, got {d_frac}")
        self.d_frac = d_frac
        self.min_frac = min_frac
        n_freq = d_frac // 4
        freqs = torch.exp(torch.linspace(0.0, math.log(32.0), n_freq)) * math.pi
        self.register_buffer("freqs", freqs)

    def forward(self, fracs: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        f_clamped = fracs.clamp(min=self.min_frac, max=1.0)
        lin_arg = f_clamped.unsqueeze(-1) * self.freqs
        # Rescale -log10(f) from [0, 4] into [0, 1] smoothly
        log_scaled = (-torch.log10(f_clamped) / 4.0).clamp(0.0, 1.0)
        log_arg = log_scaled.unsqueeze(-1) * self.freqs

        enc = torch.cat(
            [
                torch.sin(lin_arg),
                torch.cos(lin_arg),
                torch.sin(log_arg),
                torch.cos(log_arg),
            ],
            dim=-1,
        )
        return enc.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class _MatchedMLPFFN(nn.Module):
    """Parameter-matched residual MLP feed-forward block used strictly for Phase 4 ablation."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CompositionAttentionBlock(nn.Module):
    """Pre-LN composition self-attention block with masked MHA and KAN (or MLP) FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_kan_hidden: int,
        grid_size: int = 5,
        spline_degree: int = 3,
        grid_range: tuple[float, float] = (-2.5, 2.5),
        base_activation: str = "silu",
        dropout: float = 0.1,
        use_attention: bool = True,
        use_kan: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_attention = use_attention
        self.use_kan = use_kan

        if use_attention:
            self.norm1 = nn.LayerNorm(d_model)
            self.qkv_proj = nn.Linear(d_model, 3 * d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_drop = nn.Dropout(dropout)
        if use_kan:
            self.ffn: nn.Module = KAN(
                widths=[d_model, d_kan_hidden, d_model],
                grid_size=grid_size,
                spline_degree=spline_degree,
                grid_range=grid_range,
                base_activation=base_activation,
            )
        else:
            # Match KAN parameter factor (~grid_size + spline_degree + 2 = 10x linear weights)
            matched_hidden = max(d_model, (grid_size + spline_degree + 2) * d_kan_hidden)
            self.ffn = _MatchedMLPFFN(d_model, matched_hidden, dropout=dropout)

    def forward(
        self, x: torch.Tensor, pad_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = x.shape
        attn_weights: torch.Tensor | None = None

        if self.use_attention:
            h = self.norm1(x).masked_fill(pad_mask.unsqueeze(-1), 0.0)
            qkv = self.qkv_proj(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, L, D_h)
            q, k, v = qkv[0], qkv[1], qkv[2]

            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            # Strictly prevent any token from attending to padded key slots
            scores = scores.masked_fill(pad_mask[:, None, None, :], -1e9)
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = attn_weights.masked_fill(pad_mask[:, None, :, None], 0.0)
            attn_weights = attn_weights.masked_fill(pad_mask[:, None, None, :], 0.0)

            attn_probs = self.attn_drop(attn_weights)
            context = torch.matmul(attn_probs, v)  # (B, H, L, D_h)
            context = context.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
            attn_out = self.out_proj(context).masked_fill(pad_mask.unsqueeze(-1), 0.0)
            x = x + attn_out

        h2 = self.norm2(x).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        ffn_out = self.ffn_drop(self.ffn(h2)).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = (x + ffn_out).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return x, attn_weights


class EvidentialHead(nn.Module):
    """Map pooled composition representation via KAN (or MLP) to NIG, Gaussian, or point head."""

    def __init__(
        self,
        d_model: int,
        d_head_hidden: int,
        grid_size: int = 5,
        spline_degree: int = 3,
        grid_range: tuple[float, float] = (-2.5, 2.5),
        base_activation: str = "silu",
        use_kan: bool = True,
        evidential: bool = True,
        head_mode: str | None = None,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        if head_mode is None:
            head_mode = "evidential" if evidential else "mse"
        if head_mode not in ("evidential", "mse", "gaussian"):
            raise ValueError(f"Unsupported head_mode {head_mode!r}")

        self.head_mode = head_mode
        self.evidential = head_mode == "evidential"
        self.eps = eps
        out_dim = {"evidential": 4, "gaussian": 2, "mse": 1}[head_mode]

        if use_kan:
            self.head: nn.Module = KAN(
                widths=[d_model, d_head_hidden, out_dim],
                grid_size=grid_size,
                spline_degree=spline_degree,
                grid_range=grid_range,
                base_activation=base_activation,
            )
        else:
            matched_hidden = max(d_model, (grid_size + spline_degree + 2) * d_head_hidden)
            self.head = nn.Sequential(
                nn.Linear(d_model, matched_hidden),
                nn.SiLU(),
                nn.Linear(matched_hidden, out_dim),
            )

    def forward(
        self, pooled: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.head(pooled)
        if self.head_mode == "mse":
            gamma = raw.squeeze(-1)
            zeros = torch.zeros_like(gamma)
            ones = torch.ones_like(gamma)
            return gamma, ones, ones + 1.0, zeros

        if self.head_mode == "gaussian":
            gamma = raw[:, 0]
            var = F.softplus(raw[:, 1]) + self.eps
            # Map Gaussian variance sigma^2 into beta/(alpha-1) with alpha=2, nu=1
            ones = torch.ones_like(gamma)
            return gamma, ones, ones + 1.0, var

        gamma = raw[:, 0]
        nu = F.softplus(raw[:, 1]) + self.eps
        alpha = F.softplus(raw[:, 2]) + 1.0 + self.eps
        beta = F.softplus(raw[:, 3]) + self.eps
        return gamma, nu, alpha, beta


class EvKANAttn(nn.Module):
    """Uncertainty-Aware Kolmogorov-Arnold Composition Attention Network."""

    def __init__(
        self,
        d_model: int = 64,
        d_elem: int = 32,
        d_frac: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        d_kan_hidden: int = 32,
        d_head_hidden: int = 32,
        grid_size: int = 5,
        spline_degree: int = 3,
        grid_range: tuple[float, float] = (-2.5, 2.5),
        base_activation: str = "silu",
        dropout: float = 0.1,
        use_attention: bool = True,
        use_kan: bool = True,
        use_fraction_encoding: bool = True,
        evidential: bool = True,
        head_mode: str | None = None,
        eps: float = 1e-4,
        mat2vec_matrix: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if head_mode is None:
            head_mode = "evidential" if evidential else "mse"
        self.d_model = d_model
        self.d_elem = d_elem
        self.d_frac = d_frac
        self.use_attention = use_attention
        self.use_kan = use_kan
        self.use_fraction_encoding = use_fraction_encoding
        self.evidential = head_mode == "evidential"
        self.head_mode = head_mode

        if mat2vec_matrix is None:
            mat2vec_matrix = load_mat2vec_matrix()
        # L2-normalize non-zero Mat2Vec rows for stable conditioning
        m2v = mat2vec_matrix.clone()
        norms = m2v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        m2v[1:] = m2v[1:] / norms[1:]
        m2v[0].zero_()

        self.mat2vec_emb = nn.Embedding.from_pretrained(m2v, freeze=True, padding_idx=0)
        self.mat2vec_proj = nn.Linear(m2v.shape[1], d_elem)
        self.learned_elem_emb = nn.Embedding(119, d_elem, padding_idx=0)
        with torch.no_grad():
            self.learned_elem_emb.weight[0].zero_()
        self.elem_norm = nn.LayerNorm(d_elem)

        self.frac_encoder = SinusoidalFractionEncoding(d_frac=d_frac)
        self.input_proj = nn.Linear(d_elem + d_frac, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList(
            [
                CompositionAttentionBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_kan_hidden=d_kan_hidden,
                    grid_size=grid_size,
                    spline_degree=spline_degree,
                    grid_range=grid_range,
                    base_activation=base_activation,
                    dropout=dropout,
                    use_attention=use_attention,
                    use_kan=use_kan,
                )
                for _ in range(n_layers)
            ]
        )

        self.pool_norm = nn.LayerNorm(d_model)
        self.evidential_head = EvidentialHead(
            d_model=d_model,
            d_head_hidden=d_head_hidden,
            grid_size=grid_size,
            spline_degree=spline_degree,
            grid_range=grid_range,
            base_activation=base_activation,
            use_kan=use_kan,
            evidential=evidential,
            head_mode=head_mode,
            eps=eps,
        )

    def forward(
        self,
        elem_ids: torch.Tensor,
        fracs: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> EvKANOutput:
        if pad_mask is None:
            pad_mask = elem_ids == 0

        domain_vec = self.mat2vec_proj(self.mat2vec_emb(elem_ids))
        learned_vec = self.learned_elem_emb(elem_ids)
        elem_vec = self.elem_norm(domain_vec + learned_vec).masked_fill(pad_mask.unsqueeze(-1), 0.0)

        if self.use_fraction_encoding:
            frac_vec = self.frac_encoder(fracs, pad_mask)
        else:
            frac_vec = torch.zeros(
                elem_ids.shape[0], elem_ids.shape[1], self.d_frac,
                dtype=elem_vec.dtype, device=elem_vec.device,
            )

        x = self.input_proj(torch.cat([elem_vec, frac_vec], dim=-1))
        x = self.input_norm(x).masked_fill(pad_mask.unsqueeze(-1), 0.0)

        attn_maps: list[torch.Tensor] = []
        for block in self.blocks:
            x, attn = block(x, pad_mask)
            if attn is not None:
                attn_maps.append(attn)

        # Fraction-weighted pooling strictly over non-padded elements
        weights = fracs.masked_fill(pad_mask, 0.0).unsqueeze(-1)
        pooled = torch.sum(weights * x, dim=1)
        pooled = self.pool_norm(pooled)

        gamma, nu, alpha, beta = self.evidential_head(pooled)
        denom = alpha - 1.0
        aleatoric_var = beta / denom
        epistemic_var = beta / (nu * denom)
        return EvKANOutput(
            gamma=gamma,
            nu=nu,
            alpha=alpha,
            beta=beta,
            aleatoric_var=aleatoric_var,
            epistemic_var=epistemic_var,
            attn_weights=attn_maps,
        )

    def kan_regularization_loss(self, l1_weight: float = 1.0) -> torch.Tensor:
        """Sum L1 spline penalties across all KAN layers in the network."""
        total = torch.zeros((), device=self.input_proj.weight.device)
        for block in self.blocks:
            if isinstance(block.ffn, KAN):
                total = total + block.ffn.regularization_loss(l1_weight=l1_weight)
        if isinstance(self.evidential_head.head, KAN):
            total = total + self.evidential_head.head.regularization_loss(l1_weight=l1_weight)
        return total
