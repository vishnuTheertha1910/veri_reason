"""Stability of the reasons across the Rashomon set (ARCHITECTURE C9, §1.4, §5.3).

Why this module exists: it answers the project's research question. For each rejected
test applicant i and reason family f, P[i, f] is the share of near-equally-accurate
models that also put f in their top-k positive families. A reason with low P depends on
which of the equally good models happened to be deployed.

Everything works on one array, F_all: float32[M models, n applicants, K families], the
family SHAP of every model on the reference-rejected test applicants. All metrics are
numpy operations over that array: no Python loop over applicants (9.2k on real data).

Conventions (documented once, used everywhere):
- top-k means the top-k families with SHAP > 0, best first (fewer than k is allowed);
  ties go to the LOWER family index (shap_groups.ranked_positive, a stable sort);
- P includes the reference model (§5.3); models that would APPROVE applicant i still
  count, because P asks "which families would model m rank as risk factors for i?"
  (§4.5, stated choice). Whether m would reject i is reported separately (multiplicity);
- U and U1 are shares in [0, 1]; every "pct_" value is a percentage in [0, 100];
- a family is stable when P >= tau (P == tau passes).

Why a member bootstrap for the CIs (R1-02): U's uncertainty comes mostly from having only
M models (each P is a vote out of M), not from the number of applicants. Resampling the
models with replacement and recomputing P and U measures that; a Wilson interval over
9.2k applicants would be falsely narrow. In the bootstrap, the reference's top-k mask
is fixed; all M models, the reference included, are resampled: the letter states the
deployed model's reasons, and P includes the reference (§5.3).

Run (after python -m verireason.model.rashomon):
  python -m verireason.reasons.stability --compute-shap --config configs/default.yaml
  python -m verireason.reasons.stability --config configs/default.yaml           (summary)
  python -m verireason.reasons.stability --sweep --config configs/default.yaml   (4.5)
"""

import argparse
import hashlib
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.figure import Figure

from verireason.artifacts import sha256_file
from verireason.config import load_config
from verireason.data.load import peak_rss_mb
from verireason.model.policy import decide
from verireason.model.rashomon import (
    REF_MODEL_ID,
    load_set,
    read_plan,
    reference,
    require_checkpoint_4a,
    select_rashomon,
)
from verireason.model.train import load_split_matrices, predict_pd
from verireason.reasons.gate import family_groups, gate_summary
from verireason.reasons.shap_groups import (
    check_additivity,
    feature_contribs,
    group_to_families,
    predict_margin,
    ranked_positive,
)
from verireason.reasons.taxonomy import Taxonomy, family_index, load_taxonomy

# --- family SHAP for many models (Task 4.2) --------------------------------------------------


def member_family_shap(
    boosters: list[xgb.Booster], X: pd.DataFrame, tax: Taxonomy, tol: float
) -> np.ndarray:
    """float32[M, n, K]: family SHAP of every booster on the rows of X.

    Used by both the batch study and the live single-applicant gate, so the two compute
    P from exactly the same numbers. The additivity check runs for every model: a model
    whose families do not add up to its score must not vote.
    """
    names = list(X.columns)
    F_all = np.empty((len(boosters), len(X), len(family_index(tax))), dtype=np.float32)
    for m, booster in enumerate(boosters):  # loop over models, never over applicants
        contribs = feature_contribs(booster, X)
        F, bias = group_to_families(contribs, names, tax)
        check_additivity(F, bias, predict_margin(booster, X), tol)
        F_all[m] = F
    return F_all


# --- metrics (Task 4.3) ---------------------------------------------------------------------


def topk_positive(F: np.ndarray, k: int) -> np.ndarray:
    """bool[..., K]: True where a family is in that row's top-k positive families.

    Works on any leading shape (e.g. [M, n, K]) by flattening to rows. Reuses the
    engine's ranked_positive, so "top-k" means the same thing in letters and in metrics.
    """
    K = F.shape[-1]
    flat = F.reshape(-1, K)
    ranked = ranked_positive(flat, k)  # [rows, k], -1 = fewer than k positive
    mask = np.zeros(flat.shape, dtype=bool)
    rows, slots = np.nonzero(ranked >= 0)
    mask[rows, ranked[rows, slots]] = True
    return mask.reshape(F.shape)


def inclusion_prob(F_all: np.ndarray, k: int) -> np.ndarray:
    """P: float[n, K], the share of the M models with family f in applicant i's top-k."""
    return topk_positive(F_all, k).mean(axis=0)


def group_matrix(tax: Taxonomy) -> np.ndarray:
    """float32[K, G] 0/1: family f (family_index order) belongs to coarse group g
    (tax.coarse_groups order). Opaque families have no group, so their rows are all 0:
    group stability is computed over sayable families only (§5.3). Built from
    gate.family_groups, so the gate and the metrics share one family -> group map."""
    groups = family_groups(tax)  # int[K], -1 = opaque
    M = np.zeros((len(groups), len(tax.coarse_groups)), dtype=np.float32)
    has_group = groups >= 0
    M[np.flatnonzero(has_group), groups[has_group]] = 1.0
    return M


def group_inclusion_prob(F_all: np.ndarray, k: int, tax: Taxonomy) -> np.ndarray:
    """Pg: float[n, G], the share of models whose top-k holds ANY sayable family of group g.

    A matrix product counts each model's top-k families per group; > 0 means "at least one".
    """
    in_topk = topk_positive(F_all, k).astype(np.float32)  # [M, n, K]
    hits = in_topk @ group_matrix(tax)  # [M, n, G]
    return (hits > 0).mean(axis=0)


def top1_agreement(F_all: np.ndarray, ref_idx: int) -> np.ndarray:
    """float[n]: the share of models (reference included, as in P) whose #1 positive
    family equals the reference's #1. An applicant with no positive family under the
    reference agrees with the models that also have none."""
    M, n, K = F_all.shape
    top1 = ranked_positive(F_all.reshape(-1, K), 1).reshape(M, n)
    return (top1 == top1[ref_idx]).mean(axis=0)


def mean_topk_jaccard(F_all: np.ndarray, ref_idx: int, k: int) -> np.ndarray:
    """float[n]: Jaccard of each OTHER model's top-k with the reference's, averaged.

    The reference is left out (its Jaccard with itself is trivially 1). Two empty top-k
    sets count as identical (Jaccard 1).
    """
    if F_all.shape[0] < 2:
        raise ValueError("mean_topk_jaccard needs the reference plus at least one other model")
    in_topk = topk_positive(F_all, k)
    ref = in_topk[ref_idx]
    inter = (in_topk & ref).sum(axis=-1)
    union = (in_topk | ref).sum(axis=-1)
    jaccard = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    others = np.delete(jaccard, ref_idx, axis=0)
    return others.mean(axis=0)


def multiplicity(
    pd_all: np.ndarray, thresholds: np.ndarray, ref_rejected_mask: np.ndarray
) -> dict[str, Any]:
    """Would the other models also reject the reference-rejected applicants? (C9)

    pd_all: float[M, n_test]; thresholds: float[M], each model's own threshold at the same
    reject share; PD >= threshold rejects (policy.decide). Percentages are of the
    reference-rejected applicants.
    """
    rejected = decide(pd_all, thresholds[:, np.newaxis])[:, ref_rejected_mask]  # [M, n_rej]
    return {
        "pct_rejected_by_each_model": (100 * rejected.mean(axis=1)).tolist(),
        "pct_rejected_by_all": float(100 * rejected.all(axis=0).mean()),
        "pct_approved_by_any": float(100 * (~rejected).any(axis=0).mean()),
    }


def family_instability(P: np.ndarray, ref_topk: np.ndarray, families: list[str]) -> pd.DataFrame:
    """Per family: how many applicants have it in the reference top-k, and their mean P.

    mean_P is NaN for a family that is never in the reference top-k.
    """
    counts = ref_topk.sum(axis=0)
    P_sum = np.where(ref_topk, P, 0.0).sum(axis=0)
    mean_P = np.where(counts > 0, P_sum / np.maximum(counts, 1), np.nan)
    return pd.DataFrame({"family": families, "n_in_ref_topk": counts, "mean_P": mean_P})


def unstable_share(P: np.ndarray, ref_mask: np.ndarray, tau: float) -> float:
    """Share of applicants with at least one masked family below tau.

    With ref_mask = the reference's top-k this is U (§1.4); with the reference's top-1 it
    is U1 (§5.3). An applicant with no positive family has an empty mask: not unstable.
    """
    return float((ref_mask & (P < tau)).any(axis=1).mean())


def borderline_slots(P: np.ndarray, ref_topk: np.ndarray, tau: float, margin: float) -> int:
    """Number of (applicant, reference top-k family) pairs with |P - tau| <= margin.

    Finite-M caveat (§5.3): with M = 40 the binomial standard error of P near 0.8 is about
    0.063, so these verdicts could flip with another draw of models.
    """
    return int((ref_topk & (np.abs(P - tau) <= margin)).sum())


def bootstrap_replicates(
    F_all: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    n_boot: int,
    seed: int,
    k: int,
) -> np.ndarray:
    """float[n_boot]: stat_fn(P) for each member-bootstrap replicate (C9). The reference's
    top-k mask is fixed; all M models, the reference included, are resampled.

    Each replicate draws M model indices; P is then the share of draws with f in the
    top-k: (times each model was drawn) times the 0/1 top-k array, one matrix product per
    replicate. The vote COUNT is summed first (whole numbers, exact in float32 below 2**24)
    and divided by M once, in float64, as inclusion_prob does. Summing float weights
    counts/M instead gave 6 x (1/6) = 0.9999999999999999 < 1.0, which broke "P == tau is
    stable" inside the bootstrap (caught by the Step 4 smoke sweep at tau = 1.0).
    stat_fn receives P only; it closes over the reference's fixed top-k mask and tau.
    """
    in_topk = topk_positive(F_all, k).astype(np.float32)  # [M, n, K]
    M = in_topk.shape[0]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):  # loop over bootstrap replicates (not applicants)
        draws = rng.integers(0, M, size=M)
        times_drawn = np.bincount(draws, minlength=M).astype(np.float32)
        votes = np.tensordot(times_drawn, in_topk, axes=1)  # [n, K], whole numbers
        P = votes.astype(np.float64) / M
        stats[b] = stat_fn(P)
    return stats


def percentile_ci(stats: np.ndarray, level: float) -> tuple[float, float]:
    """The frozen percentile CI (§1.4) of the bootstrap replicates."""
    tail = (1 - level) / 2
    return float(np.quantile(stats, tail)), float(np.quantile(stats, 1 - tail))


def bootstrap_members(
    F_all: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    n_boot: int,
    seed: int,
    k: int,
    level: float,
) -> tuple[float, float]:
    """Percentile CI of stat_fn(P) when the M models are resampled with replacement (C9)."""
    return percentile_ci(bootstrap_replicates(F_all, stat_fn, n_boot, seed, k), level)


def ci_summary(stats: np.ndarray, point: float, level: float) -> dict[str, Any]:
    """The percentile CI plus D-006's verdict hull and bias diagnostics.

    U thresholds P at tau, and a percentile bootstrap of such a statistic can sit off
    centre, even excluding the point estimate (seen at tau = 1.0, where a resample can
    only lose disagreeing models). D-006 (Vishnu, before any real run): keep the
    percentile CI as reported, use the hull [min(lo, U), max(hi, U)] for the verdict so
    the estimate is always inside its interval, and report mean and bias = mean - U.
    """
    low, high = percentile_ci(stats, level)
    mean = float(stats.mean())
    return {
        "ci": [low, high],
        "hull": [min(low, point), max(high, point)],
        "boot_mean": mean,
        "boot_bias": mean - point,
    }


def u_and_ci(
    F_all: np.ndarray, F_ref: np.ndarray, tau: float, k: int, boot: dict[str, Any]
) -> dict[str, Any]:
    """U and U1 with their member-bootstrap intervals, for one model set and one tau.

    For each of U and U1: the percentile CI (`_ci`), the verdict hull (`_hull`), the
    bootstrap mean and bias (`_boot_mean`, `_boot_bias`), per D-006.
    boot = {"n_boot", "seed", "level"}. F_ref is the reference's float[n, K]: its top-k
    and top-1 define which reasons a letter would state.
    """
    P = inclusion_prob(F_all, k)
    result: dict[str, Any] = {"n_models": int(F_all.shape[0])}
    masks = {"U": topk_positive(F_ref, k), "U1": topk_positive(F_ref, 1)}
    for name, mask in masks.items():
        point = unstable_share(P, mask, tau)
        stats = bootstrap_replicates(
            F_all,
            lambda P_b, m=mask: unstable_share(P_b, m, tau),
            boot["n_boot"],
            boot["seed"],
            k,
        )
        summary = ci_summary(stats, point, boot["level"])
        result[name] = point
        result[f"{name}_ci"] = summary["ci"]
        result[f"{name}_hull"] = summary["hull"]
        result[f"{name}_boot_mean"] = summary["boot_mean"]
        result[f"{name}_boot_bias"] = summary["boot_bias"]
    return result


def interval_columns(u: dict[str, Any]) -> dict[str, float]:
    """Flat table columns for U and U1 from u_and_ci (the tau and eps tables)."""
    columns = {}
    for name in ["U", "U1"]:
        columns[name] = u[name]
        columns[f"{name}_lo"], columns[f"{name}_hi"] = u[f"{name}_ci"]
        columns[f"{name}_hull_lo"], columns[f"{name}_hull_hi"] = u[f"{name}_hull"]
        columns[f"{name}_boot_mean"] = u[f"{name}_boot_mean"]
        columns[f"{name}_boot_bias"] = u[f"{name}_boot_bias"]
    return columns


def boot_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """The member-bootstrap settings from cfg.stability."""
    s = cfg["stability"]
    return {"n_boot": s["n_boot"], "seed": s["boot_seed"], "level": s["ci_level"]}


# --- sensitivities (Task 4.5) ----------------------------------------------------------------


def tau_sweep(
    F_all: np.ndarray, ref_idx: int, tax: Taxonomy, tau_grid: list[float], k: int, boot: dict
) -> pd.DataFrame:
    """One row per tau: U, U1 (with CIs) and what the gate would state (§5.3 table).

    U and U_ci at every tau let Task 7.5 compute the verdict across the grid. The gate
    columns come from gate.gate_summary, the same per-slot rule apply_gate uses.
    """
    F_ref = F_all[ref_idx]
    P = inclusion_prob(F_all, k)
    Pg = group_inclusion_prob(F_all, k, tax)
    rows = []
    for tau in tau_grid:
        u = u_and_ci(F_all, F_ref, tau, k, boot)
        gate = gate_summary(F_ref, P, Pg, tax, tau, k)
        rows.append({"tau": tau, **interval_columns(u), **gate})
    return pd.DataFrame(rows)


def eps_sensitivity(
    candidates: pd.DataFrame,
    eps_list: list[float],
    F_cand: np.ndarray,
    tau: float,
    k: int,
    boot: dict,
) -> pd.DataFrame:
    """Re-filter the candidates at each eps; report the set size and U, U1 (DEC-05).

    F_cand is float[N, n, K] in candidates.csv row order. If the reference falls outside
    the set at some eps, that set fails CHECKPOINT 4-A by definition, so U is left NaN
    rather than computed for a set the gate would never use.
    """
    model_ids = candidates["model_id"].tolist()
    F_ref = F_cand[model_ids.index(REF_MODEL_ID)]
    rows = []
    for eps in eps_list:
        selection = select_rashomon(candidates, eps)
        row = {
            "eps": eps,
            "n_members": len(selection["members"]),
            "n_excluded_by_eps": selection["n_excluded_by_eps"],
            "ref_in_set": selection["ref_in_set"],
        }
        if selection["ref_in_set"]:
            positions = [model_ids.index(m) for m in selection["members"]]
            row.update(interval_columns(u_and_ci(F_cand[positions], F_ref, tau, k, boot)))
        rows.append(row)
    return pd.DataFrame(rows)  # a set without the reference gets NaN in every U column


def grid_sensitivity(
    grid_F: np.ndarray,
    grid_val_auc: np.ndarray,
    ref_config_id: int,
    F_members: np.ndarray,
    ref_idx: int,
    best_val_auc: float,
    eps: float,
    tau: float,
    k: int,
    boot: dict,
) -> dict[str, Any]:
    """U and U1 with the in-eps tuning-grid models: other hyperparameters, no retraining
    (R1-14). Not used for the verdict.

    Two sets are reported, because "using those models as well" (§4.5) reads both ways:
    - grid_only: the grid models within eps of the Rashomon best;
    - members_plus_grid: the Rashomon members plus those grid models, minus the grid's
      best config, which IS the reference model (candidate 0) and must not vote twice.
    """
    in_eps = np.flatnonzero(grid_val_auc >= best_val_auc - eps)
    F_ref = F_members[ref_idx]
    result: dict[str, Any] = {
        "eps": eps,
        "best_val_auc": best_val_auc,
        "grid_in_eps": in_eps.tolist(),
        "ref_config_id": ref_config_id,
    }
    if ref_config_id in in_eps:
        result["grid_only"] = u_and_ci(grid_F[in_eps], F_ref, tau, k, boot)
    else:
        result["grid_only"] = None  # the reference is not an in-eps grid model
    extra = [c for c in in_eps if c != ref_config_id]
    combined = np.concatenate([F_members, grid_F[extra]], axis=0)
    result["members_plus_grid"] = u_and_ci(combined, F_ref, tau, k, boot)
    return result


def plot_tau_tradeoff(table: pd.DataFrame, path: Path) -> None:
    """tau_tradeoff.png: the cost of a stricter gate (vaguer letters) vs U at that tau.

    A bare Figure (no pyplot): no global backend or open-figure state, so it runs the same
    on Windows, headless CI and Colab.
    """
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    ax.plot(table["tau"], 100 * table["U"], marker="o", label="U: letters with an unstable reason")
    # The shaded band is the D-006 verdict interval (hull), which always contains U.
    ax.fill_between(table["tau"], 100 * table["U_hull_lo"], 100 * table["U_hull_hi"], alpha=0.2)
    ax.plot(table["tau"], table["pct_reasons_specific"], marker="s", label="% reasons specific")
    ax.plot(
        table["tau"], table["pct_letters_generic_only"], marker="^", label="% letters generic only"
    )
    ax.set_xlabel("tau (stability threshold)")
    ax.set_ylabel("%")
    ax.set_title("Stability gate trade-off (retraining-variation set; a lower bound)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


# --- runs -------------------------------------------------------------------------------------


def compute_shap(cfg: dict[str, Any], taxonomy_path: str | Path) -> dict[str, Any]:
    """Task 4.2: family SHAP and PD for every candidate and every tuning-grid model.

    The applicants are the reference-rejected TEST applicants, in test order, under the
    reference threshold from baseline.json: the same rows as the engine's reasons.jsonl.
    Writes into the Rashomon run folder: family_shap.npy float32[N, n_rej, K] (candidates
    in candidates.csv order), pd.npy float32[N, n_test], grid_family_shap.npy
    float32[12, n_rej, K], applicant_ids.npy, family_index.json and shap.json (stats).

    Resumable, one model in memory at a time (review R1-06): each model's slice is saved
    to shap_parts/ as soon as it is computed, and a rerun skips the slices that exist.
    A part is reused only if it was made (a) for the same taxonomy file, threshold and
    applicants (shap_parts/plan.json; otherwise every part is deleted and redone) and
    (b) from the very model file now on disk (its sha256 is stored in the part; review
    R2-01: after a --no-resume retrain into the same folder, old parts must not be used).
    """
    start = time.perf_counter()
    folder, set_record, candidates = load_set(cfg)
    ref_tag, ref_folder, _ = reference(cfg)
    if set_record["ref_model"] != ref_tag:
        raise ValueError(f"set {folder.name} was built for another model than {ref_tag}")
    baseline_path = Path(cfg["paths"]["results_dir"]) / "model" / "baseline.json"
    policy = json.loads(baseline_path.read_text(encoding="utf-8"))
    if policy["model_tag"] != ref_tag:
        raise ValueError("baseline.json is for another model: run verireason.model.policy first")

    tax = load_taxonomy(taxonomy_path)
    tol = cfg["shap"]["additivity_tol"]
    X_test, _ = load_split_matrices(cfg)["test"]
    ref_booster = xgb.Booster(model_file=folder / f"model_{REF_MODEL_ID:03d}.ubj")
    rejected = decide(predict_pd(ref_booster, X_test), policy["threshold"])
    X_rej = X_test[rejected]

    taxonomy_sha256 = sha256_file(Path(taxonomy_path))
    ids = X_rej.index.to_numpy()
    plan = {
        "taxonomy_sha256": taxonomy_sha256,
        "threshold": policy["threshold"],
        "applicant_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
    }
    parts = folder / "shap_parts"
    if read_plan(parts) != plan:  # stale or missing parts: start the batch afresh
        shutil.rmtree(parts, ignore_errors=True)
        parts.mkdir(parents=True)
        (parts / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    model_paths = [folder / f"model_{m:03d}.ubj" for m in candidates["model_id"]]
    F_list, pd_list = [], []
    for path in model_paths:  # one booster in memory at a time
        part = shap_part(parts / f"{path.stem}.npz", path, X_rej, X_test, tax, tol)
        F_list.append(part["F"])
        pd_list.append(part["pd"])
    family_shap = np.stack(F_list)
    pd_all = np.stack(pd_list).astype(np.float32)

    grid_paths = sorted((ref_folder / "grid").glob("config_*.ubj"))
    grid_F = []
    for path in grid_paths:
        part = shap_part(parts / f"grid_{path.stem}.npz", path, X_rej, X_test, tax, tol)
        grid_F.append(part["F"])
    grid_shap = np.stack(grid_F)

    np.save(folder / "family_shap.npy", family_shap)
    np.save(folder / "pd.npy", pd_all)
    np.save(folder / "grid_family_shap.npy", grid_shap)
    np.save(folder / "applicant_ids.npy", ids)
    (folder / "family_index.json").write_text(json.dumps(family_index(tax)), encoding="utf-8")
    stats = {
        "n_candidates": len(model_paths),
        "n_grid": len(grid_paths),
        "n_test": int(len(X_test)),
        "n_rejected": int(rejected.sum()),
        "n_families": int(family_shap.shape[2]),
        "family_shap_mb": round(family_shap.nbytes / 2**20, 1),
        "threshold": policy["threshold"],
        "taxonomy_version": tax.version,
        "taxonomy_sha256": taxonomy_sha256,
        "runtime_seconds": round(time.perf_counter() - start, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    (folder / "shap.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return {"tag": folder.name, **stats}


def shap_part(
    part_path: Path,
    model_path: Path,
    X_rej: pd.DataFrame,
    X_test: pd.DataFrame,
    tax: Taxonomy,
    tol: float,
) -> dict[str, np.ndarray]:
    """{"F": float32[n_rej, K], "pd": float32[n_test]} for one model, from its saved part
    if that part was computed from this exact model file, else computed and saved.

    The model file's sha256 is stored in the part and compared on reuse: a retrained
    model with the same file name gets new SHAP, never the old model's (review R2-01).
    The part is written to a temporary name and then renamed, so a disconnect mid-write
    never leaves a half-written part behind."""
    model_sha256 = sha256_file(model_path)
    if part_path.exists():
        with np.load(part_path) as saved:
            # A part without a fingerprint (older format) counts as stale.
            if "model_sha256" in saved.files and str(saved["model_sha256"]) == model_sha256:
                return {"F": saved["F"], "pd": saved["pd"]}
    booster = xgb.Booster(model_file=model_path)
    part = {
        "F": member_family_shap([booster], X_rej, tax, tol)[0],
        "pd": predict_pd(booster, X_test).astype(np.float32),
    }
    tmp = part_path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, model_sha256=np.array(model_sha256), **part)
    tmp.replace(part_path)
    return part


def load_study(cfg: dict[str, Any], taxonomy_path: str | Path) -> dict[str, Any]:
    """Everything the metrics need, after checking the set passed CHECKPOINT 4-A and that
    the SHAP was computed with this taxonomy file."""
    folder, set_record, candidates = load_set(cfg)
    require_checkpoint_4a(set_record)
    shap_stats = json.loads((folder / "shap.json").read_text(encoding="utf-8"))
    if shap_stats["taxonomy_sha256"] != sha256_file(Path(taxonomy_path)):
        raise ValueError("the taxonomy changed since --compute-shap: run it again")
    model_ids = candidates["model_id"].tolist()
    positions = [model_ids.index(m) for m in set_record["members"]]
    F_cand = np.load(folder / "family_shap.npy")
    return {
        "folder": folder,
        "set": set_record,
        "candidates": candidates,
        "tax": load_taxonomy(taxonomy_path),
        "F_cand": F_cand,
        "F_all": F_cand[positions],
        "ref_idx": set_record["members"].index(REF_MODEL_ID),
        "positions": positions,
    }


def run_summary(cfg: dict[str, Any], taxonomy_path: str | Path) -> dict[str, Any]:
    """Task 4.3: results/stability/summary.json and family_instability.csv."""
    s = cfg["stability"]
    k, tau = s["top_k"], s["tau"]
    study = load_study(cfg, taxonomy_path)
    F_all, ref_idx, tax = study["F_all"], study["ref_idx"], study["tax"]
    F_ref = F_all[ref_idx]
    P = inclusion_prob(F_all, k)
    ref_topk = topk_positive(F_ref, k)

    pd_all = np.load(study["folder"] / "pd.npy")[study["positions"]]
    thresholds = study["candidates"]["threshold"].to_numpy()[study["positions"]]
    ref_rejected = decide(pd_all[ref_idx], thresholds[ref_idx])
    record = {
        "rashomon_tag": study["folder"].name,
        "members": study["set"]["members"],
        "n_rejected": int(F_all.shape[1]),
        "top_k": k,
        "tau": tau,
        "eps": study["set"]["eps"],
        "n_boot": s["n_boot"],
        "ci_level": s["ci_level"],
        **u_and_ci(F_all, F_ref, tau, k, boot_settings(cfg)),
        "pct_top1_disagree": float(100 * (top1_agreement(F_all, ref_idx) < 0.5).mean()),
        "mean_topk_jaccard": float(mean_topk_jaccard(F_all, ref_idx, k).mean()),
        "n_ref_topk_slots": int(ref_topk.sum()),
        "n_borderline_slots": borderline_slots(P, ref_topk, tau, s["borderline_margin"]),
        "borderline_margin": s["borderline_margin"],
        "multiplicity": multiplicity(pd_all, thresholds, ref_rejected),
    }
    out = Path(cfg["paths"]["results_dir"]) / "stability"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    table = family_instability(P, ref_topk, family_index(tax))
    table.to_csv(out / "family_instability.csv", index=False)
    return record


def run_sweep(cfg: dict[str, Any], taxonomy_path: str | Path) -> dict[str, Any]:
    """Task 4.5: tau_tradeoff.csv/.png, eps_sensitivity.csv, grid_sensitivity.json."""
    s = cfg["stability"]
    k, tau = s["top_k"], s["tau"]
    boot = boot_settings(cfg)
    study = load_study(cfg, taxonomy_path)
    out = Path(cfg["paths"]["results_dir"]) / "stability"
    out.mkdir(parents=True, exist_ok=True)

    sweep = tau_sweep(study["F_all"], study["ref_idx"], study["tax"], s["tau_grid"], k, boot)
    sweep.to_csv(out / "tau_tradeoff.csv", index=False)
    plot_tau_tradeoff(sweep, out / "tau_tradeoff.png")

    # DEC-05: 0.005 primary; 0.002 and 0.01 (§1.4) and the bootstrap-CI eps as sensitivity.
    r = cfg["rashomon"]
    eps_list = sorted({*r["eps_sensitivity"], r["eps"], study["set"]["eps_bootstrap_ci"]})
    eps_table = eps_sensitivity(study["candidates"], eps_list, study["F_cand"], tau, k, boot)
    eps_table["is_bootstrap_ci_eps"] = eps_table["eps"] == study["set"]["eps_bootstrap_ci"]
    eps_table.to_csv(out / "eps_sensitivity.csv", index=False)

    _, ref_folder, ref_manifest = reference(cfg)
    tuning = pd.read_csv(ref_folder / "tuning.csv")
    grid_F = np.load(study["folder"] / "grid_family_shap.npy")
    grid = grid_sensitivity(
        grid_F,
        tuning["val_auc"].to_numpy(),
        int(ref_manifest["best_config_id"]),
        study["F_all"],
        study["ref_idx"],
        study["set"]["best_val_auc"],
        study["set"]["eps"],
        tau,
        k,
        boot,
    )
    (out / "grid_sensitivity.json").write_text(json.dumps(grid, indent=2) + "\n", encoding="utf-8")
    return {"tau_tradeoff": sweep, "eps_sensitivity": eps_table, "grid_sensitivity": grid}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stability study (Step 4).")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    parser.add_argument("--compute-shap", action="store_true", help="Task 4.2 SHAP batch")
    parser.add_argument("--sweep", action="store_true", help="Task 4.5 tau/eps/grid tables")
    args = parser.parse_args()
    cfg = load_config(args.config)
    pd.set_option("display.width", 200)

    if args.compute_shap:
        print(json.dumps(compute_shap(cfg, args.taxonomy), indent=2))
    elif args.sweep:
        result = run_sweep(cfg, args.taxonomy)
        print(result["tau_tradeoff"].to_string(index=False))
        print(result["eps_sensitivity"].to_string(index=False))
        print(json.dumps(result["grid_sensitivity"], indent=2))
    else:
        print(json.dumps(run_summary(cfg, args.taxonomy), indent=2))
        out = Path(cfg["paths"]["results_dir"]) / "stability" / "family_instability.csv"
        print(pd.read_csv(out).to_string(index=False))


if __name__ == "__main__":
    main()
