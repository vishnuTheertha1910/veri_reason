"""Train and tune the reference XGBoost model (ARCHITECTURE C3, §4.3).

Why a small fixed grid (12 configs): the goal is a solid, honest reference model, not a
leaderboard score. All 12 grid models are kept, because Task 4.5 reuses those that are
within epsilon of the best as a free hyperparameter-diversity sensitivity (R1-14).
Why measure fit_seconds here: the Rashomon study (Step 4) trains ~40 more models, and its
Colab budget is planned from this measured time, not a guess.

Run:  python -m verireason.model.train --config configs/default.yaml
"""

import argparse
import itertools
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from verireason.artifacts import make_tag, update_current, write_manifest
from verireason.config import load_config
from verireason.data.features import apply_schema, processed_dir
from verireason.data.load import peak_rss_mb

logger = logging.getLogger(__name__)
SPLITS = ["train", "valid", "test"]


def load_split_matrices(cfg: dict[str, Any]) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """{split: (X, y)} from features.parquet + splits.parquet, X indexed by SK_ID_CURR.

    X goes through apply_schema, the same function the service uses, so training sees
    exactly the dtypes and category lists that serving will produce.
    """
    folder = processed_dir(cfg)
    table = pd.read_parquet(folder / "features.parquet")
    splits = pd.read_parquet(folder / "splits.parquet")
    schema = json.loads((folder / "feature_schema.json").read_text(encoding="utf-8"))

    # A left merge keeps the table's row order; validate guards against duplicate ids.
    split = table[["SK_ID_CURR"]].merge(splits, on="SK_ID_CURR", how="left", validate="1:1")
    split = split["split"].to_numpy()
    y = table["TARGET"].to_numpy()
    X, _ = apply_schema(table.set_index("SK_ID_CURR"), schema)
    del table

    data = {}
    for name in SPLITS:
        in_split = split == name
        data[name] = (X[in_split], y[in_split])
    return data


def train_xgb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    params: dict[str, Any],
    seed: int,
) -> xgb.Booster:
    """Fit one hist-method booster with early stopping on valid AUC.

    The returned booster is cut at the best iteration. Booster.predict uses every tree by
    default, including the early_stopping_rounds trees after the best one (checked on
    xgboost 3.3.0), so cutting here means every later step (policy, SHAP, Rashomon)
    scores with the model that was actually selected.
    """
    params = dict(params)  # the caller's dict is left unchanged
    num_rounds = params.pop("num_boost_round")
    early_stopping = params.pop("early_stopping_rounds")
    params["seed"] = seed
    # QuantileDMatrix builds the hist bins directly, without a full float copy of X.
    dtrain = xgb.QuantileDMatrix(X_tr, y_tr, enable_categorical=True)
    dvalid = xgb.QuantileDMatrix(X_va, y_va, enable_categorical=True, ref=dtrain)
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=num_rounds,
        evals=[(dvalid, "valid")],
        early_stopping_rounds=early_stopping,
        verbose_eval=False,
    )
    best_iteration = booster.best_iteration
    if booster.num_boosted_rounds() == num_rounds:
        logger.warning("early stopping never triggered: capped at %d rounds", num_rounds)
    best = booster[: best_iteration + 1]
    best.set_attr(best_iteration=str(best_iteration))  # slicing drops the attribute
    return best


def predict_pd(booster: xgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """Probability of default for each row of X."""
    return booster.predict(xgb.DMatrix(X, enable_categorical=True))


def evaluate_auc(booster: xgb.Booster, X: pd.DataFrame, y: np.ndarray) -> float:
    """ROC-AUC of the booster on (X, y)."""
    return float(roc_auc_score(y, predict_pd(booster, X)))


def bootstrap_auc_ci(
    y: np.ndarray, p: np.ndarray, n: int, seed: int, level: float
) -> tuple[float, float]:
    """Percentile bootstrap CI of the AUC: resample rows with replacement n times.

    It shows how much of an AUC difference is sampling noise (used for the epsilon context
    in Step 4 and the test-AUC CI in baseline.json).
    """
    rng = np.random.default_rng(seed)
    aucs = np.empty(n)
    for i in range(n):
        rows = rng.integers(0, len(y), len(y))
        aucs[i] = roc_auc_score(y[rows], p[rows])
    tail = (1 - level) / 2
    return float(np.quantile(aucs, tail)), float(np.quantile(aucs, 1 - tail))


def tune(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run the 12-config grid, keep every booster, and save the best as the reference.

    Writes, under artifacts/models/ref/<tag>/: grid/config_XX.ubj (all configs),
    model.ubj (the best by valid AUC; ties go to the lower config_id), tuning.csv and
    manifest.json. Also writes results/model/tuning.csv and points CURRENT.json at the tag.
    The reference is the best grid booster itself: refitting the same params with the
    same seed would give an identical model (training is deterministic, tested).
    Returns the manifest, whose "params" are the best params.
    """
    data = load_split_matrices(cfg)
    X_tr, y_tr = data["train"]
    X_va, y_va = data["valid"]
    X_te, y_te = data["test"]

    tag = make_tag("ref", cfg["model"]["ref_version"])
    folder = Path(cfg["paths"]["artifact_dir"]) / "models" / "ref" / tag
    (folder / "grid").mkdir(parents=True, exist_ok=True)

    grid = cfg["tuning_grid"]
    combos = itertools.product(
        grid["max_depth"], grid["min_child_weight"], grid["colsample_bytree"]
    )
    rows = []
    boosters = []
    for config_id, (max_depth, min_child_weight, colsample) in enumerate(combos):
        params = dict(cfg["xgb"])
        params.update(
            max_depth=max_depth, min_child_weight=min_child_weight, colsample_bytree=colsample
        )
        start = time.perf_counter()
        booster = train_xgb(X_tr, y_tr, X_va, y_va, params, cfg["seed"])
        fit_seconds = time.perf_counter() - start
        booster.save_model(folder / "grid" / f"config_{config_id:02d}.ubj")
        row = {
            "config_id": config_id,
            "max_depth": max_depth,
            "min_child_weight": min_child_weight,
            "colsample_bytree": colsample,
            "best_iteration": int(booster.attr("best_iteration")),
            "val_auc": evaluate_auc(booster, X_va, y_va),
            "fit_seconds": round(fit_seconds, 2),
        }
        print(json.dumps(row))
        rows.append(row)
        boosters.append(booster)

    tuning = pd.DataFrame(rows)
    results = Path(cfg["paths"]["results_dir"]) / "model"
    results.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(results / "tuning.csv", index=False)
    tuning.to_csv(folder / "tuning.csv", index=False)

    best = tuning.loc[tuning["val_auc"].idxmax()]
    reference = boosters[int(best["config_id"])]
    reference.save_model(folder / "model.ubj")
    best_params = dict(cfg["xgb"])
    best_params.update(
        max_depth=int(best["max_depth"]),
        min_child_weight=int(best["min_child_weight"]),
        colsample_bytree=float(best["colsample_bytree"]),
    )

    p_test = predict_pd(reference, X_te)
    ci_low, ci_high = bootstrap_auc_ci(
        y_te, p_test, cfg["eval"]["auc_bootstrap"], cfg["seed"], cfg["model"]["ci_level"]
    )
    fit_seconds = float(best["fit_seconds"])
    inputs = {
        name: processed_dir(cfg) / name
        for name in ["features.parquet", "splits.parquet", "feature_schema.json"]
    }
    schema = json.loads(inputs["feature_schema.json"].read_text(encoding="utf-8"))
    extra = {
        "params": best_params,
        "best_config_id": int(best["config_id"]),
        "best_iteration": int(best["best_iteration"]),
        "val_auc": float(best["val_auc"]),
        "test_auc": float(roc_auc_score(y_te, p_test)),
        "test_auc_ci": [ci_low, ci_high],
        "ci_level": cfg["model"]["ci_level"],
        "n": {name: len(data[name][1]) for name in SPLITS},
        "fit_seconds": fit_seconds,
        # config 0 also carries first-call warm-up, so the median is a second view (R1-09).
        "median_grid_fit_seconds": float(tuning["fit_seconds"].median()),
        # Step 4 budget: n_candidates fits at about the reference model's fit time.
        "projected_rashomon_hours": round(cfg["rashomon"]["n_candidates"] * fit_seconds / 3600, 2),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "feature_schema_version": schema["feature_schema_version"],
    }
    write_manifest(folder, cfg, inputs, extra)
    update_current(cfg, "ref_model", tag)
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and save the reference XGBoost model.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    manifest = tune(load_config(args.config))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
