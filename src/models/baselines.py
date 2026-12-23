"""Phase 2 baseline models: Dummy Mean, Magpie RF, Magpie XGBoost, CrabNet reimpl, EWKAN-style."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import TensorDataset
from xgboost import XGBRegressor

from src.data.featurizers import load_mat2vec_matrix
from src.data.scalers import FeatureScaler, TargetScaler
from src.models.kan import KAN


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count for a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Tabular Baselines (Dummy Mean, Random Forest, XGBoost on Magpie features)
# ---------------------------------------------------------------------------


def fit_predict_dummy(y_train: np.ndarray, n_test: int) -> np.ndarray:
    """Fit mean predictor on training targets and predict constant mean."""
    model = DummyRegressor(strategy="mean")
    dummy_x = np.zeros((len(y_train), 1), dtype=np.float64)
    model.fit(dummy_x, y_train)
    return model.predict(np.zeros((n_test, 1), dtype=np.float64))


def fit_predict_magpie_rf(
    X_inner_tr: np.ndarray,
    y_inner_tr: np.ndarray,
    X_inner_val: np.ndarray,
    y_inner_val: np.ndarray,
    X_outer_tr: np.ndarray,
    y_outer_tr: np.ndarray,
    X_outer_te: np.ndarray,
    seed: int,
    n_estimators: int = 500,
    max_features_grid: tuple[Any, ...] = ("sqrt", 0.3, 1.0),
    min_samples_leaf_grid: tuple[int, ...] = (1, 3),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Tune RF on inner validation using train-only FeatureScaler, then refit on outer train."""
    val_scaler = FeatureScaler()
    X_tr_s = val_scaler.fit_transform(X_inner_tr)
    X_val_s = val_scaler.transform(X_inner_val)

    best_mae = float("inf")
    best_cfg: dict[str, Any] = {"max_features": "sqrt", "min_samples_leaf": 1}
    for mf in max_features_grid:
        for msl in min_samples_leaf_grid:
            rf = RandomForestRegressor(
                n_estimators=n_estimators,
                max_features=mf,
                min_samples_leaf=msl,
                random_state=seed,
                n_jobs=-1,
            )
            rf.fit(X_tr_s, y_inner_tr)
            pred_val = rf.predict(X_val_s)
            mae = float(np.mean(np.abs(y_inner_val - pred_val)))
            if mae < best_mae:
                best_mae = mae
                best_cfg = {"max_features": mf, "min_samples_leaf": msl}

    outer_scaler = FeatureScaler()
    X_outer_tr_s = outer_scaler.fit_transform(X_outer_tr)
    X_outer_te_s = outer_scaler.transform(X_outer_te)

    final_rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_features=best_cfg["max_features"],
        min_samples_leaf=best_cfg["min_samples_leaf"],
        random_state=seed,
        n_jobs=-1,
    )
    final_rf.fit(X_outer_tr_s, y_outer_tr)
    pred_test = final_rf.predict(X_outer_te_s)
    return pred_test, {"selected_params": best_cfg, "inner_val_mae": best_mae}


def fit_predict_magpie_xgb(
    X_inner_tr: np.ndarray,
    y_inner_tr: np.ndarray,
    X_inner_val: np.ndarray,
    y_inner_val: np.ndarray,
    X_outer_te: np.ndarray,
    seed: int,
    n_estimators: int = 1500,
    learning_rate: float = 0.03,
    max_depth_grid: tuple[int, ...] = (4, 6),
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    early_stopping_rounds: int = 50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train XGBoost with inner-val early stopping and FeatureScaler fit on inner train."""
    scaler = FeatureScaler()
    X_tr_s = scaler.fit_transform(X_inner_tr)
    X_val_s = scaler.transform(X_inner_val)
    X_te_s = scaler.transform(X_outer_te)

    best_mae = float("inf")
    best_model: XGBRegressor | None = None
    best_cfg: dict[str, Any] = {}

    for depth in max_depth_grid:
        use_cuda = torch.cuda.is_available()
        model = XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric="mae",
            random_state=seed,
            n_jobs=4,
            tree_method="hist",
            device="cuda" if use_cuda else "cpu",
        )
        model.fit(
            X_tr_s,
            y_inner_tr,
            eval_set=[(X_val_s, y_inner_val)],
            verbose=False,
        )
        if use_cuda:
            model.set_params(device="cpu")
        pred_val = model.predict(X_val_s)
        mae = float(np.mean(np.abs(y_inner_val - pred_val)))
        if mae < best_mae:
            best_mae = mae
            best_model = model
            best_cfg = {
                "max_depth": depth,
                "best_iteration": int(model.best_iteration),
            }

    assert best_model is not None
    pred_test = best_model.predict(X_te_s)
    return pred_test, {"selected_params": best_cfg, "inner_val_mae": best_mae}


# ---------------------------------------------------------------------------
# CrabNet Reimplementation (Wang et al., npj Comput. Mater. 2021)
# Clearly labelled faithful PyTorch reimplementation (official package <3.11).
# ---------------------------------------------------------------------------


class CrabNetEmbedder(nn.Module):
    """Project frozen 200-d Mat2Vec element vectors into d_model dimensions."""

    def __init__(self, d_model: int, mat2vec_matrix: torch.Tensor | None = None) -> None:
        super().__init__()
        if mat2vec_matrix is None:
            mat2vec_matrix = load_mat2vec_matrix()
        feat_size = mat2vec_matrix.shape[1]
        self.cbfv = nn.Embedding.from_pretrained(mat2vec_matrix.clone(), freeze=True, padding_idx=0)
        self.fc_mat2vec = nn.Linear(feat_size, d_model)

    def forward(self, elem_ids: torch.Tensor) -> torch.Tensor:
        return self.fc_mat2vec(self.cbfv(elem_ids))


class CrabNetFractionalEncoder(nn.Module):
    """Discretized linear/log2 sinusoidal prevalence encoding from CrabNet."""

    def __init__(self, d_model: int, resolution: int = 5000, log10: bool = False) -> None:
        super().__init__()
        half_d = d_model // 2
        self.d_model = half_d
        self.resolution = resolution
        self.log10 = log10

        x = torch.linspace(0, resolution - 1, resolution).view(resolution, 1)
        fraction = torch.linspace(0, half_d - 1, half_d).view(1, half_d).repeat(resolution, 1)

        pe = torch.zeros(resolution, half_d)
        pe[:, 0::2] = torch.sin(x / torch.pow(50.0, 2 * fraction[:, 0::2] / half_d))
        pe[:, 1::2] = torch.cos(x / torch.pow(50.0, 2 * fraction[:, 1::2] / half_d))
        self.register_buffer("pe", pe)

    def forward(self, frac: torch.Tensor) -> torch.Tensor:
        x = frac.clone()
        if self.log10:
            x = torch.clamp(x, min=1e-12)
            x = 0.0025 * (torch.log2(x)) ** 2
            x = torch.clamp(x, max=1.0)
        x = torch.clamp(x, min=1.0 / self.resolution, max=1.0)
        frac_idx = torch.round(x * self.resolution).to(dtype=torch.long) - 1
        frac_idx = torch.clamp(frac_idx, min=0, max=self.resolution - 1)
        return self.pe[frac_idx]


class CrabNetResidualNetwork(nn.Module):
    """Element-wise residual MLP head used in CrabNet (out_dims=3)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 3,
        hidden_layer_dims: tuple[int, ...] = (1024, 512, 256, 128),
        bias: bool = False,
    ) -> None:
        super().__init__()
        dims = [input_dim] + list(hidden_layer_dims)
        self.fcs = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.res_fcs = nn.ModuleList(
            [
                nn.Linear(dims[i], dims[i + 1], bias=bias)
                if dims[i] != dims[i + 1]
                else nn.Identity()
                for i in range(len(dims) - 1)
            ]
        )
        self.acts = nn.ModuleList([nn.LeakyReLU() for _ in range(len(dims) - 1)])
        self.fc_out = nn.Linear(dims[-1], output_dim)

    def forward(self, fea: torch.Tensor) -> torch.Tensor:
        for fc, res_fc, act in zip(self.fcs, self.res_fcs, self.acts):
            fea = act(fc(fea)) + res_fc(fea)
        return self.fc_out(fea)


class CrabNetReimpl(nn.Module):
    """Faithful PyTorch reimplementation of CrabNet (Wang et al., 2021)."""

    def __init__(
        self,
        d_model: int = 512,
        n_layers: int = 3,
        heads: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        out_hidden: tuple[int, ...] = (1024, 512, 256, 128),
        pe_resolution: int = 5000,
        ple_resolution: int = 5000,
        mat2vec_matrix: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embed = CrabNetEmbedder(d_model=d_model, mat2vec_matrix=mat2vec_matrix)
        self.pe = CrabNetFractionalEncoder(d_model=d_model, resolution=pe_resolution, log10=False)
        self.ple = CrabNetFractionalEncoder(d_model=d_model, resolution=ple_resolution, log10=True)

        self.emb_scaler = nn.Parameter(torch.tensor([1.0]))
        self.pos_scaler = nn.Parameter(torch.tensor([1.0]))
        self.pos_scaler_log = nn.Parameter(torch.tensor([1.0]))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.output_nn = CrabNetResidualNetwork(
            input_dim=d_model,
            output_dim=3,
            hidden_layer_dims=out_hidden,
            bias=False,
        )

    def forward(
        self,
        elem_ids: torch.Tensor,
        fracs: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(elem_ids) * self.emb_scaler
        pe = self.pe(fracs) * self.pos_scaler
        ple = self.ple(fracs) * self.pos_scaler_log
        enc_frac = torch.cat([pe, ple], dim=-1)

        x_src = (x + enc_frac).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        h = self.transformer(x_src, src_key_padding_mask=pad_mask)
        h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        out = self.output_nn(h)
        out = out.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        counts = (~pad_mask).sum(dim=1, keepdim=True).clamp(min=1).to(out.dtype)
        pooled = out.sum(dim=1) / counts  # (B, 3)

        output, logits = pooled.chunk(2, dim=-1)  # (B, 2), (B, 1)
        prob = torch.ones_like(output)
        prob[:, :1] = torch.sigmoid(logits)
        output = output * prob
        pred, log_std = output[:, 0], output[:, 1]
        return pred, log_std


def robust_l1_loss(pred: torch.Tensor, log_std: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CrabNet RobustL1 heteroscedastic Laplace NLL loss."""
    log_std_clamped = torch.clamp(log_std, min=-8.0, max=8.0)
    return torch.mean(math.sqrt(2.0) * torch.abs(pred - target) * torch.exp(-log_std_clamped) + log_std_clamped)


# ---------------------------------------------------------------------------
# EWKAN-Style Composition KAN (Zu et al., 2026 / arXiv:2604.04636v1)
# Attention-free linear fraction-weighted pooling + [n, 2n+1, 1] KAN layers.
# ---------------------------------------------------------------------------


class EWKANStyleModel(nn.Module):
    """Attention-free composition KAN following Zu et al. (2026).

    Matches confirmed paper details: learnable element embeddings E in R^{119 x n},
    linear fraction-weighted pooling f_comp = sum_i f_i * e_i, and a 2-layer KAN
    [n, 2n+1, 1] with ReLU residual basis and quadratic (degree=2, order=3) B-splines
    on g=5 grid intervals. Optimizer/training hyperparameters follow our documented
    EWKAN-style training protocol since they are unspecified in the paper.
    """

    def __init__(
        self,
        embed_dim: int = 7,
        grid_size: int = 5,
        spline_degree: int = 2,
        grid_range: tuple[float, float] = (-2.5, 2.5),
        base_activation: str = "relu",
        n_elements_vocab: int = 119,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.elem_embedding = nn.Embedding(n_elements_vocab, embed_dim, padding_idx=0)
        nn.init.normal_(self.elem_embedding.weight, mean=0.0, std=0.5)
        with torch.no_grad():
            self.elem_embedding.weight[0].zero_()

        self.kan = KAN(
            widths=[embed_dim, 2 * embed_dim + 1, 1],
            grid_size=grid_size,
            spline_degree=spline_degree,
            grid_range=grid_range,
            base_activation=base_activation,
        )

    def forward(
        self,
        elem_ids: torch.Tensor,
        fracs: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        emb = self.elem_embedding(elem_ids)  # (B, L, n)
        weights = fracs.unsqueeze(-1)
        if pad_mask is not None:
            weights = weights.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        f_comp = torch.sum(weights * emb, dim=1)  # (B, n)
        return self.kan(f_comp).squeeze(-1)  # (B,)


# ---------------------------------------------------------------------------
# PyTorch Baseline Training Loops (with leak-free TargetScaler & inner-val ES)
# ---------------------------------------------------------------------------


def train_eval_crabnet_fold(
    elem_ids: torch.Tensor,
    fracs: torch.Tensor,
    pad_mask: torch.Tensor,
    targets: np.ndarray,
    inner_tr_idx: np.ndarray,
    inner_val_idx: np.ndarray,
    outer_te_idx: np.ndarray,
    device: torch.device,
    seed: int,
    cfg: dict[str, Any],
    max_epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train CrabNet reimplementation on inner_train, early-stop on inner_val, predict outer_test."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    scaler = TargetScaler().fit(targets[inner_tr_idx])
    y_tr_s = torch.tensor(scaler.transform(targets[inner_tr_idx]), dtype=torch.float32, device=device)
    y_val_true = targets[inner_val_idx]

    tr_ids = elem_ids[inner_tr_idx].to(device, non_blocking=True)
    tr_frac = fracs[inner_tr_idx].to(device, non_blocking=True)
    tr_mask = pad_mask[inner_tr_idx].to(device, non_blocking=True)

    val_ids = elem_ids[inner_val_idx].to(device, non_blocking=True)
    val_frac = fracs[inner_val_idx].to(device, non_blocking=True)
    val_mask = pad_mask[inner_val_idx].to(device, non_blocking=True)

    te_ids = elem_ids[outer_te_idx].to(device, non_blocking=True)
    te_frac = fracs[outer_te_idx].to(device, non_blocking=True)
    te_mask = pad_mask[outer_te_idx].to(device, non_blocking=True)

    n_tr = tr_ids.shape[0]
    model = CrabNetReimpl(
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        heads=cfg["heads"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
        out_hidden=tuple(cfg["out_hidden"]),
        pe_resolution=cfg["pe_resolution"],
        ple_resolution=cfg["ple_resolution"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    fudge = float(cfg["fudge"])

    best_val_mae = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience = int(cfg["patience"])
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            b_ids = tr_ids[idx]
            b_frac = tr_frac[idx]
            b_mask = tr_mask[idx]
            b_y = y_tr_s[idx]

            if fudge > 0.0:
                jitter = 1.0 + fudge * torch.randn_like(b_frac)
                jitter = torch.clamp(jitter, min=0.5)
                b_frac = (b_frac * jitter).masked_fill(b_mask, 0.0)
                b_frac = b_frac / b_frac.sum(dim=1, keepdim=True).clamp(min=1e-8)

            optimizer.zero_grad(set_to_none=True)
            pred_s, log_std = model(b_ids, b_frac, b_mask)
            loss = robust_l1_loss(pred_s, log_std, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        pred_val = _predict_batches_crabnet(model, val_ids, val_frac, val_mask, scaler)
        val_mae = float(np.mean(np.abs(y_val_true - pred_val)))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    pred_test = _predict_batches_crabnet(model, te_ids, te_frac, te_mask, scaler)
    return pred_test, {
        "n_params": count_trainable_parameters(model),
        "best_epoch": best_epoch,
        "inner_val_mae": best_val_mae,
    }


@torch.no_grad()
def _predict_batches_crabnet(
    model: CrabNetReimpl,
    elem_ids: torch.Tensor,
    fracs: torch.Tensor,
    pad_mask: torch.Tensor,
    scaler: TargetScaler,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for i in range(0, len(elem_ids), batch_size):
        pred_s, _ = model(
            elem_ids[i : i + batch_size],
            fracs[i : i + batch_size],
            pad_mask[i : i + batch_size],
        )
        preds.append(scaler.inverse_transform(pred_s.cpu().numpy()))
    return np.concatenate(preds, axis=0)


def train_eval_ewkan_style_fold(
    elem_ids: torch.Tensor,
    fracs: torch.Tensor,
    pad_mask: torch.Tensor,
    targets: np.ndarray,
    inner_tr_idx: np.ndarray,
    inner_val_idx: np.ndarray,
    outer_te_idx: np.ndarray,
    device: torch.device,
    seed: int,
    cfg: dict[str, Any],
    max_epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train EWKAN-style model, tune embed_dim strictly on inner_val, predict outer_test."""
    scaler = TargetScaler().fit(targets[inner_tr_idx])
    y_tr_s = torch.tensor(scaler.transform(targets[inner_tr_idx]), dtype=torch.float32, device=device)
    y_val_true = targets[inner_val_idx]

    tr_ids = elem_ids[inner_tr_idx].to(device, non_blocking=True)
    tr_frac = fracs[inner_tr_idx].to(device, non_blocking=True)
    tr_mask = pad_mask[inner_tr_idx].to(device, non_blocking=True)

    val_ids = elem_ids[inner_val_idx].to(device, non_blocking=True)
    val_frac = fracs[inner_val_idx].to(device, non_blocking=True)
    val_mask = pad_mask[inner_val_idx].to(device, non_blocking=True)

    te_ids = elem_ids[outer_te_idx].to(device, non_blocking=True)
    te_frac = fracs[outer_te_idx].to(device, non_blocking=True)
    te_mask = pad_mask[outer_te_idx].to(device, non_blocking=True)

    n_tr = tr_ids.shape[0]
    overall_best_mae = float("inf")
    overall_best_model: EWKANStyleModel | None = None
    overall_meta: dict[str, Any] = {}

    for embed_dim in cfg["embed_dims_grid"]:
        torch.manual_seed(seed + int(embed_dim))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + int(embed_dim))

        model = EWKANStyleModel(
            embed_dim=int(embed_dim),
            grid_size=int(cfg["grid_size"]),
            spline_degree=int(cfg["spline_degree"]),
            grid_range=tuple(cfg["grid_range"]),
            base_activation=str(cfg["base_activation"]),
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

        best_mae = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 0
        no_improve = 0
        patience = int(cfg["patience"])

        for epoch in range(1, max_epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                pred_s = model(tr_ids[idx], tr_frac[idx], tr_mask[idx])
                loss = F.mse_loss(pred_s, y_tr_s[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            pred_val = _predict_batches_ewkan(model, val_ids, val_frac, val_mask, scaler)
            val_mae = float(np.mean(np.abs(y_val_true - pred_val)))
            if val_mae < best_mae:
                best_mae = val_mae
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_mae < overall_best_mae:
            overall_best_mae = best_mae
            model.load_state_dict(best_state)
            overall_best_model = copy.deepcopy(model)
            overall_meta = {
                "selected_embed_dim": int(embed_dim),
                "n_params": count_trainable_parameters(model),
                "best_epoch": best_epoch,
                "inner_val_mae": best_mae,
            }

    assert overall_best_model is not None
    pred_test = _predict_batches_ewkan(overall_best_model, te_ids, te_frac, te_mask, scaler)
    return pred_test, overall_meta


@torch.no_grad()
def _predict_batches_ewkan(
    model: EWKANStyleModel,
    elem_ids: torch.Tensor,
    fracs: torch.Tensor,
    pad_mask: torch.Tensor,
    scaler: TargetScaler,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for i in range(0, len(elem_ids), batch_size):
        pred_s = model(
            elem_ids[i : i + batch_size],
            fracs[i : i + batch_size],
            pad_mask[i : i + batch_size],
        )
        preds.append(scaler.inverse_transform(pred_s.cpu().numpy()))
    return np.concatenate(preds, axis=0)
