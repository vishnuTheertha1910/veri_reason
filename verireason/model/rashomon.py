"""The retraining-variation ("Rashomon") set: many near-equally-accurate models (C8, §4.5).

Why this module exists: a reason is only worth stating if an equally good model would
also give it. To measure that we need many models that are about as accurate as the
reference. Under DEC-06 = B they differ only in random draws: the seed (which rows and
columns each tree samples), `subsample` and `colsample_bytree`. Everything else is the
reference model's tuned recipe. That makes this a *retraining-variation* set, a narrow
slice of the true Rashomon set, so the instability we measure is a LOWER BOUND (R1-14).

Why candidate 0 is a copy of the reference model file, not a retrain: the stability gate
asks "would the other models agree with the model we deploy?". Copying guarantees the
deployed model is in the set bit for bit, and saves one fit.

Why every model is saved before the next one starts (resumable): Colab does not publish
session limits and a disconnect is likely during ~40 fits. Each candidate writes its
booster, then a small JSON row; a candidate counts as done only when its row exists, so
a disconnect loses at most the model being trained.

Selection (DEC-05): best = max validation AUC; set = {m : val_auc_m >= best - eps},
eps = 0.005. Validation only: the test split never chooses anything (§4.1).

CHECKPOINT 4-A (BUILD_PLAN): fewer than `min_members` members, or the reference outside
the set, means STOP and raise a change request. That rule is code here
(checkpoint_4a_problems / require_checkpoint_4a), so later steps refuse a failed set.

Run:  python -m verireason.model.rashomon --config configs/default.yaml
      python -m verireason.model.rashomon --sample 5000 --n 3     (local smoke run)
"""

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from verireason.artifacts import make_tag, update_current, write_manifest
from verireason.config import load_config
from verireason.data.features import processed_dir
from verireason.data.load import peak_rss_mb
from verireason.model.policy import fit_threshold
from verireason.model.train import (
    bootstrap_auc_ci,
    evaluate_auc,
    load_split_matrices,
    predict_pd,
    train_xgb,
)

logger = logging.getLogger(__name__)
REF_MODEL_ID = 0  # candidate 0 is always the deployed reference model
CANDIDATE_COLUMNS = [
    "model_id",
    "seed",
    "subsample",
    "colsample_bytree",
    "best_iteration",
    "val_auc",
    "test_auc",
    "threshold",
    "fit_seconds",
]


class RashomonSetError(RuntimeError):
    """The set fails CHECKPOINT 4-A: a change request is needed before Step 4 continues."""


def sample_perturbations(n: int, cfg: dict[str, Any], ref_params: dict[str, Any]) -> list[dict]:
    """The perturbation of each of n candidates (§4.5, DEC-06 = B). Candidate 0 = reference.

    Candidates 1..n-1 draw, in this order, from one generator seeded with rashomon.seed:
    seed ~ U{0..seed_max}, subsample ~ U[subsample_range], colsample_bytree ~ U[c - delta,
    c + delta] intersected with colsample_clip (c = the reference's tuned value).
    Drawing candidate by candidate means the first n of a longer list are the same n
    draws, so extending the set towards max_candidates never changes earlier models.
    Uniform on the intersected interval rather than clipping a draw: clipping would pile
    probability onto the bounds (for the real grid, c in {0.5, 0.8}, nothing is clipped).
    """
    r = cfg["rashomon"]
    center = ref_params["colsample_bytree"]
    col_low = max(center - r["colsample_delta"], r["colsample_clip"][0])
    col_high = min(center + r["colsample_delta"], r["colsample_clip"][1])
    sub_low, sub_high = r["subsample_range"]

    perturbations = [
        {
            "model_id": REF_MODEL_ID,
            "seed": cfg["seed"],
            "subsample": float(ref_params["subsample"]),
            "colsample_bytree": float(center),
        }
    ]
    rng = np.random.default_rng(r["seed"])
    for model_id in range(1, n):
        seed = int(rng.integers(0, r["seed_max"] + 1))  # +1: the upper bound is inclusive
        subsample = float(rng.uniform(sub_low, sub_high))
        colsample = float(rng.uniform(col_low, col_high))
        perturbations.append(
            {
                "model_id": model_id,
                "seed": seed,
                "subsample": subsample,
                "colsample_bytree": colsample,
            }
        )
    return perturbations


def select_rashomon(candidates: pd.DataFrame, eps: float) -> dict[str, Any]:
    """The set {m : val_auc_m >= best - eps}, plus the facts set.json reports (C8).

    n_excluded_by_eps is reported because, if eps excludes nothing, eps is not what
    defines the set (R1-14). ref_in_set feeds CHECKPOINT 4-A.
    """
    best = float(candidates["val_auc"].max())
    in_set = candidates["val_auc"] >= best - eps
    members = [int(m) for m in candidates.loc[in_set, "model_id"]]
    return {
        "eps": eps,
        "best_val_auc": best,
        "members": members,
        "n_candidates": int(len(candidates)),
        "n_excluded_by_eps": int((~in_set).sum()),
        "ref_in_set": REF_MODEL_ID in members,
    }


def checkpoint_4a_problems(selection: dict[str, Any], min_members: int) -> list[str]:
    """Why the set fails CHECKPOINT 4-A (an empty list means it passes)."""
    problems = []
    if len(selection["members"]) < min_members:
        problems.append(f"only {len(selection['members'])} members, need >= {min_members}")
    if not selection["ref_in_set"]:
        problems.append("the reference model is not in the set")
    return problems


def require_checkpoint_4a(set_record: dict[str, Any]) -> None:
    """Raise RashomonSetError if set.json recorded CHECKPOINT 4-A problems.

    Called by every consumer of the set (stability metrics, the gated engine), so a set
    that needs a change request can never silently feed letters.
    """
    problems = set_record["checkpoint_4a_problems"]
    if problems:
        raise RashomonSetError(
            "CHECKPOINT 4-A failed, STOP and raise a change request: " + "; ".join(problems)
        )


def reference(cfg: dict[str, Any]) -> tuple[str, Path, dict[str, Any]]:
    """(tag, folder, manifest) of the current reference model, as named in CURRENT.json."""
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    current = json.loads((artifact_dir / "CURRENT.json").read_text(encoding="utf-8"))
    tag = current["ref_model"]
    folder = artifact_dir / "models" / "ref" / tag
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    return tag, folder, manifest


def run_folder(cfg: dict[str, Any], plan: dict[str, Any], resume: bool) -> Path:
    """The folder this run writes to: the current unfinished run if it has the same plan.

    plan = the reference model tag, the train-row sample and every perturbation. Reusing
    a folder whose plan differs would mix models from two different recipes, so that
    raises instead. The folder is named in CURRENT.json before the first fit, so a run
    started on Colab can be found again after a disconnect, even from a fresh clone.
    """
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    current_path = artifact_dir / "CURRENT.json"
    current = json.loads(current_path.read_text(encoding="utf-8")) if current_path.exists() else {}
    if resume and "rashomon" in current:
        folder = artifact_dir / "rashomon" / current["rashomon"]
        if read_plan(folder) == plan:
            return folder

    folder = artifact_dir / "rashomon" / make_tag("rashomon", cfg["rashomon"]["version"])
    existing = read_plan(folder)
    if resume and existing is not None and existing != plan:
        raise ValueError(
            f"{folder} holds a run with a different plan: bump rashomon.version, "
            "or rerun with --no-resume to overwrite it"
        )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    update_current(cfg, "rashomon", folder.name)
    return folder


def read_plan(folder: Path) -> dict[str, Any] | None:
    """folder/plan.json, or None if the folder has no run yet."""
    path = folder / "plan.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def fit_or_load(
    perturbation: dict[str, Any],
    folder: Path,
    data: dict[str, tuple[pd.DataFrame, np.ndarray]],
    ref_folder: Path,
    ref_manifest: dict[str, Any],
    cfg: dict[str, Any],
    resume: bool,
) -> dict[str, Any]:
    """One candidate's candidates.csv row; trains (or copies) the model only if needed.

    The row JSON is written last, after the booster file: a candidate whose row exists
    is complete, so resume can skip it safely.
    """
    model_id = perturbation["model_id"]
    row_path = folder / f"model_{model_id:03d}.json"
    if resume and row_path.exists():
        return json.loads(row_path.read_text(encoding="utf-8"))

    X_tr, y_tr = data["train"]
    X_va, y_va = data["valid"]
    X_te, y_te = data["test"]
    model_path = folder / f"model_{model_id:03d}.ubj"
    if model_id == REF_MODEL_ID:
        shutil.copyfile(ref_folder / "model.ubj", model_path)
        fit_seconds = float(ref_manifest["fit_seconds"])  # measured when it was trained
    else:
        params = dict(ref_manifest["params"])
        params["subsample"] = perturbation["subsample"]
        params["colsample_bytree"] = perturbation["colsample_bytree"]
        start = time.perf_counter()
        booster = train_xgb(X_tr, y_tr, X_va, y_va, params, perturbation["seed"])
        fit_seconds = time.perf_counter() - start
        booster.save_model(model_path)

    # Every candidate, copied or trained, is scored the same way: from its saved file.
    booster = xgb.Booster(model_file=model_path)
    row = {
        **perturbation,
        "best_iteration": int(booster.attr("best_iteration")),
        "val_auc": evaluate_auc(booster, X_va, y_va),
        "test_auc": evaluate_auc(booster, X_te, y_te),
        # Each model gets its own threshold at the same reject share (§4.4), for multiplicity.
        "threshold": fit_threshold(predict_pd(booster, X_va), cfg["policy"]["reject_share"]),
        "fit_seconds": round(fit_seconds, 2),
    }
    row_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    print(json.dumps(row))
    return row


def sample_train(
    data: dict[str, tuple[pd.DataFrame, np.ndarray]], sample: int | None, seed: int
) -> None:
    """Keep at most `sample` train rows (in place), for small local runs. Valid and test
    stay whole, so AUCs and thresholds remain comparable with the reference's."""
    X_tr, y_tr = data["train"]
    if sample is None or sample >= len(y_tr):
        return
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(len(y_tr), size=sample, replace=False))
    data["train"] = (X_tr.iloc[rows], y_tr[rows])


def train_candidates(
    cfg: dict[str, Any], resume: bool = True, sample: int | None = None
) -> pd.DataFrame:
    """Train the candidates, select the set, and write the run folder (C8 outputs).

    Trains rashomon.n_candidates models; if fewer than min_members pass eps, trains more,
    one at a time, up to max_candidates (C8 failure handling). Writes, under
    artifacts/rashomon/<tag>/: model_###.ubj and .json per candidate, candidates.csv,
    set.json and manifest.json; copies candidates.csv to results/stability/rashomon_set.csv.
    Returns the candidates table.
    """
    start = time.perf_counter()
    r = cfg["rashomon"]
    ref_tag, ref_folder, ref_manifest = reference(cfg)
    perturbations = sample_perturbations(r["max_candidates"], cfg, ref_manifest["params"])
    plan = {"ref_model": ref_tag, "sample": sample, "perturbations": perturbations}
    folder = run_folder(cfg, plan, resume)

    data = load_split_matrices(cfg)
    sample_train(data, sample, cfg["seed"])

    rows = []
    for perturbation in perturbations[: r["n_candidates"]]:
        rows.append(fit_or_load(perturbation, folder, data, ref_folder, ref_manifest, cfg, resume))
    selection = select_rashomon(pd.DataFrame(rows), r["eps"])
    next_id = r["n_candidates"]
    while len(selection["members"]) < r["min_members"] and next_id < r["max_candidates"]:
        perturbation = perturbations[next_id]
        rows.append(fit_or_load(perturbation, folder, data, ref_folder, ref_manifest, cfg, resume))
        selection = select_rashomon(pd.DataFrame(rows), r["eps"])
        next_id += 1

    candidates = pd.DataFrame(rows)[CANDIDATE_COLUMNS]
    candidates.to_csv(folder / "candidates.csv", index=False)
    results = Path(cfg["paths"]["results_dir"]) / "stability"
    results.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(results / "rashomon_set.csv", index=False)

    # Is eps inside sampling noise? CI of the reference's validation AUC (§4.5). Its lower
    # half-width is also DEC-05's "bootstrap-CI eps" sensitivity.
    X_va, y_va = data["valid"]
    ref_booster = xgb.Booster(model_file=folder / f"model_{REF_MODEL_ID:03d}.ubj")
    ref_val_pd = predict_pd(ref_booster, X_va)
    ci_low, ci_high = bootstrap_auc_ci(
        y_va, ref_val_pd, r["auc_bootstrap"], cfg["seed"], cfg["model"]["ci_level"]
    )
    ref_val_auc = float(candidates.loc[candidates["model_id"] == REF_MODEL_ID, "val_auc"].iloc[0])
    set_record = {
        **selection,
        "ref_model": ref_tag,
        "ref_val_auc": ref_val_auc,
        "ref_val_auc_ci": [ci_low, ci_high],
        "eps_bootstrap_ci": ref_val_auc - ci_low,
        "sample": sample,
        "min_members": r["min_members"],
        "checkpoint_4a_problems": checkpoint_4a_problems(selection, r["min_members"]),
    }
    (folder / "set.json").write_text(json.dumps(set_record, indent=2) + "\n", encoding="utf-8")

    inputs = {
        "model.ubj": ref_folder / "model.ubj",
        "features.parquet": processed_dir(cfg) / "features.parquet",
        "splits.parquet": processed_dir(cfg) / "splits.parquet",
    }
    extra = {
        "n_trained": len(rows),
        "total_fit_seconds": round(float(candidates["fit_seconds"].sum()), 1),
        "runtime_seconds": round(time.perf_counter() - start, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    write_manifest(folder, cfg, inputs, extra)
    return candidates


def load_set(cfg: dict[str, Any]) -> tuple[Path, dict[str, Any], pd.DataFrame]:
    """(folder, set.json, candidates.csv) of the current Rashomon run (CURRENT.json)."""
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    current = json.loads((artifact_dir / "CURRENT.json").read_text(encoding="utf-8"))
    folder = artifact_dir / "rashomon" / current["rashomon"]
    set_record = json.loads((folder / "set.json").read_text(encoding="utf-8"))
    candidates = pd.read_csv(folder / "candidates.csv")
    return folder, set_record, candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Rashomon candidates (resumable).")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--n", type=int, help="number of candidates (smoke runs); no extension")
    parser.add_argument("--sample", type=int, help="train on at most this many train rows")
    parser.add_argument("--no-resume", action="store_true", help="retrain every candidate")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config)
    if args.n is not None:
        cfg["rashomon"]["n_candidates"] = args.n
        cfg["rashomon"]["max_candidates"] = args.n

    train_candidates(cfg, resume=not args.no_resume, sample=args.sample)
    folder, set_record, _ = load_set(cfg)
    print(json.dumps(set_record, indent=2))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({k: manifest[k] for k in ["tag", "n_trained", "runtime_seconds"]}))
    print(json.dumps({"peak_rss_mb": manifest["peak_rss_mb"]}))
    require_checkpoint_4a(set_record)  # a failed set ends the run with a clear error


if __name__ == "__main__":
    main()
