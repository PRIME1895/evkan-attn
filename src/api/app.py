"""FastAPI inference and sustainability scoring backend for EvKAN-Attn Web Workbench."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.data.datasets import load_task_dataframe
from src.data.featurizers import formulas_to_tensors
from src.data.formula_parser import parse_formula
from src.data.splits import build_cv_splits
from src.design.charge_neutrality import is_charge_neutral_formula
from src.design.optimizer import VALIDATION_LABEL, canonical_pairs_to_formula, composition_l1_distance
from src.design.sustainability import DEFAULT_SUSTAINABILITY_WEIGHTS, load_elements_db, score_composition
from src.train.seed import get_device
from src.train.trainer import load_evkan_checkpoint, predict_evkan

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
CKPT_DIR = ROOT / "results" / "checkpoints"
SURROGATE_SEED = 42
SURROGATE_FOLD = 0


@dataclass
class TaskRuntime:
    """Loaded surrogate checkpoint and training composition lookup index for one task."""

    task: str
    units: str
    model: torch.nn.Module
    scaler: Any
    train_pairs: list[list[tuple[str, float]]]
    train_formulas: list[str]
    train_reduced_set: set[str]


class WeightsInput(BaseModel):
    """User-adjustable sustainability objective weights."""

    hhi_reserve: float = Field(default=0.4, ge=0.0, le=10.0)
    scarcity: float = Field(default=0.3, ge=0.0, le=10.0)
    toxicity: float = Field(default=0.3, ge=0.0, le=10.0)


class PredictRequest(BaseModel):
    """Prediction payload for /predict."""

    formula: str = Field(..., min_length=1, max_length=256)
    task: Literal["matbench_steels", "matbench_expt_gap"] = "matbench_steels"
    weights: WeightsInput | None = None


def _load_runtime_state() -> dict[str, Any]:
    device = get_device(prefer_cuda=True)
    db = load_elements_db(ROOT / "data" / "elements.json")

    task_specs = {
        "matbench_steels": "MPa",
        "matbench_expt_gap": "eV",
    }
    runtimes: dict[str, TaskRuntime] = {}

    for task, units in task_specs.items():
        ckpt_path = CKPT_DIR / f"{task}_seed{SURROGATE_SEED}_fold{SURROGATE_FOLD}.pt"
        model, scaler, _ = load_evkan_checkpoint(ckpt_path, device=device)

        df = load_task_dataframe(task)
        fold0 = build_cv_splits(task, df, val_fraction=0.15, seed=SURROGATE_SEED)[SURROGATE_FOLD]
        tr_df = df.iloc[fold0.outer_train_idx]

        runtimes[task] = TaskRuntime(
            task=task,
            units=units,
            model=model,
            scaler=scaler,
            train_pairs=[list(ps) for ps in tr_df["pairs"].tolist()],
            train_formulas=[str(f) for f in tr_df["formula"].tolist()],
            train_reduced_set={str(r) for r in tr_df["reduced_formula"].tolist()},
        )

    return {
        "device": str(device),
        "db": db,
        "tasks": runtimes,
    }


def _find_nearest_training_match(
    pairs: list[tuple[str, float]],
    reduced_formula: str,
    rt: TaskRuntime,
) -> tuple[bool, str, float]:
    """Compute closest training sample under L1 composition distance."""
    cand_els = {el for el, _ in pairs}
    best_dist = 1.0
    best_formula = ""
    for tr_ps, tr_f in zip(rt.train_pairs, rt.train_formulas):
        tr_els = {el for el, _ in tr_ps}
        if not (cand_els & tr_els):
            continue
        dist = composition_l1_distance(pairs, tr_ps)
        if dist < best_dist:
            best_dist = dist
            best_formula = tr_f
            if best_dist < 1e-6:
                break
    in_train = (reduced_formula in rt.train_reduced_set) or (best_dist < 0.005)
    return bool(in_train), best_formula, float(best_dist)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime = _load_runtime_state()
    yield


app = FastAPI(
    title="EvKAN-Attn Materials Design API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _ensure_runtime() -> dict[str, Any]:
    rt = getattr(app.state, "runtime", None)
    if rt is None:
        rt = _load_runtime_state()
        app.state.runtime = rt
    return rt


@app.get("/health")
def health() -> dict[str, Any]:
    """Report service status, active compute device, and loaded surrogate tasks."""
    rt = _ensure_runtime()
    return {
        "status": "ok",
        "model": "EvKAN-Attn",
        "seed": SURROGATE_SEED,
        "fold": SURROGATE_FOLD,
        "device": rt["device"],
        "tasks": list(rt["tasks"].keys()),
        "validation_status": VALIDATION_LABEL,
    }


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    """Evaluate EvKAN-Attn property, aleatoric/epistemic std, and sustainability score."""
    rt_state = _ensure_runtime()
    task_rt: TaskRuntime = rt_state["tasks"][req.task]
    db: dict[str, Any] = rt_state["db"]

    try:
        parsed = parse_formula(req.formula)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    pairs = list(parsed.pairs)
    elem_ids, frac_t, pad_mask = formulas_to_tensors(
        [list(parsed.atomic_numbers)],
        [list(parsed.fractions)],
    )
    out = predict_evkan(task_rt.model, elem_ids, frac_t, pad_mask, task_rt.scaler, batch_size=1)

    y_raw = float(out["y_pred"][0])
    y_disp = float(max(0.0, y_raw)) if req.task == "matbench_expt_gap" else y_raw
    ale_std = float(out["aleatoric_std"][0])
    epi_std = float(out["epistemic_std"][0])

    weights = (
        req.weights.model_dump()
        if req.weights is not None
        else dict(DEFAULT_SUSTAINABILITY_WEIGHTS)
    )
    if sum(weights.values()) <= 0.0:
        weights = dict(DEFAULT_SUSTAINABILITY_WEIGHTS)

    sust = score_composition(pairs, weights=weights, db=db)
    in_train, closest_train, l1_dist = _find_nearest_training_match(
        pairs, parsed.reduced_formula, task_rt
    )

    charge_neutral: bool | None = None
    neutrality_check: str | None = None
    if req.task == "matbench_expt_gap":
        if len(pairs) == 1:
            charge_neutral = True
            neutrality_check = "elemental_solid"
        else:
            ok, reason = is_charge_neutral_formula(pairs)
            charge_neutral = bool(ok)
            neutrality_check = reason

    caveats = [
        "Predictions are computational surrogate estimates, not experimentally validated.",
        "Evidential aleatoric/epistemic split follows Amini et al. (2020) NIG regularization and is heuristic (Meinert et al., 2023).",
    ]
    if req.task == "matbench_expt_gap" and y_raw < 0.0:
        caveats.append("Negative raw band-gap estimate clipped to 0.0 eV for physical display.")

    return {
        "task": req.task,
        "units": task_rt.units,
        "formula_input": req.formula,
        "normalized_formula": canonical_pairs_to_formula(pairs, decimals=4),
        "reduced_formula": parsed.reduced_formula,
        "y_pred": round(y_disp, 5),
        "raw_predicted_value": round(y_raw, 5),
        "aleatoric_std": round(ale_std, 5),
        "epistemic_std": round(epi_std, 5),
        "sustainability_score": round(float(sust["sustainability_score"]), 5),
        "weights_used": sust["weights_used"],
        "missing_sustainability_fields": sust["missing_fields_present"],
        "elements": sust["elements"],
        "in_training_data": in_train,
        "closest_training_formula": closest_train,
        "l1_distance_to_nearest_train": round(l1_dist, 5),
        "charge_neutral": charge_neutral,
        "neutrality_check": neutrality_check,
        "validation_status": VALIDATION_LABEL,
        "caveats": caveats,
    }


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
