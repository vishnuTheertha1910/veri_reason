"""Proxy audit: which model features carry information about the protected attributes.

Why this module exists (ARCHITECTURE C7, objective O3): DEC-04 = A removes the 5 protected
columns from the model, but other features can still stand in for them (a "proxy": for
example, years employed rises with age). A letter built from a proxy is lawful on its face
but may still reflect the protected attribute. We do not drop proxies automatically
(DEC-04); we measure and report them, so the README can say plainly which families
contain strong proxies.

Two views of the same question:
- pairwise association (proxy_audit): one number in [0, 1] per (feature, protected
  attribute), with the measure chosen by the two column types (C7 table);
- recoverability: how well a small model predicts each protected attribute from ALL
  model features together. Many weak proxies can add up to a strong one, which the
  pairwise view misses.

Why a 50k stratified sample: it bounds the runtime of the ~660 pairs and the 5 models,
and 50k rows estimate an association of 0.3 far more precisely than the 0.3 cut-off needs.

This is the only module that reads protected.parquet (DATA_PLAN §3.3). It writes only
aggregate statistics, never applicant rows.

The unsayable audit (Task 3.4, needs the Step 3 SHAP) asks a different O3 question: how
often is the reference model's honest top reason a family we may not explain (opaque:
external scores, `other`)? A high share means many letters must use vague wording even
when the model is sure. That is a cost of lawful reasons, so we measure it.

Run:  python -m verireason.reasons.audit --config configs/default.yaml
      python -m verireason.reasons.audit --unsayable --config configs/default.yaml
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import chi2_contingency
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from verireason.artifacts import git_sha, sha256_file
from verireason.config import config_sha256, load_config
from verireason.data.features import processed_dir
from verireason.data.load import PROTECTED_FILE, interim_dir, peak_rss_mb
from verireason.reasons.shap_groups import group_to_families, ranked_positive
from verireason.reasons.taxonomy import Taxonomy, family_index, load_taxonomy, map_features

# A missing categorical value is its own category (C7): "not given" can itself be informative.
MISSING_LABEL = "<missing>"
AUDIT_COLUMNS = [
    "feature",
    "family",
    "protected_attr",
    "metric",
    "value",
    "flagged",
    "rank",
    "dropped_classes",
]
OTHER_FAMILY = "other"  # the catch-all opaque family (ARCHITECTURE C5)
NO_POSITIVE = "none"  # family_top1_counts row for applicants with no positive family


def is_categorical(values: pd.Series) -> bool:
    """Non-numeric columns (pandas category or text) are categorical; bool flags count as
    numeric, because their 0/1 values have an order."""
    return not pd.api.types.is_numeric_dtype(values)


def as_labels(values: pd.Series) -> pd.Series:
    """Category labels as plain objects, with NaN replaced by its own MISSING_LABEL.

    Going through object drops unused categories, which would otherwise appear as empty
    rows in a contingency table (and make the chi-squared expected counts zero).
    """
    return values.astype(object).fillna(MISSING_LABEL)


def rare_classes(target: pd.Series, min_rows: int) -> list[str]:
    """Labels (missing counts as its own label) with fewer than min_rows rows, sorted.

    One function for both audit views, so they score the same population (R1-01).
    """
    counts = as_labels(target).value_counts()
    return sorted(str(label) for label in counts[counts < min_rows].index)


def correlation_ratio_frame(cat: pd.Series, nums: pd.DataFrame) -> pd.Series:
    """Correlation ratio eta of every column of `nums` given the groups in `cat`.

    eta = sqrt(between-group sum of squares / total sum of squares): the share of a numeric
    column's spread that the category explains, in [0, 1]. It is computed for all columns
    in one groupby, with NaN numbers dropped per column (pandas sum/count skip NaN). A
    constant column has no spread to explain, so its eta is NaN (never flagged).
    eta is computed on RANKS (review R1-05): one extreme income would otherwise dominate
    the total sum of squares, and ranks match the rank-based Spearman used for
    numeric x numeric. It measures differences in group means of ranks, not in spread.
    """
    groups = as_labels(cat)
    nums = nums.rank()  # per column, over its non-NaN rows; NaN stays NaN; float64
    present = nums.notna()

    mean = nums.sum() / present.sum()
    group_count = present.groupby(groups).sum()
    group_mean = nums.groupby(groups).sum() / group_count
    # A group with no numbers in a column has mean NaN; sum() skips it, as it should.
    between = (group_count * (group_mean - mean) ** 2).sum()
    total = ((nums - mean) ** 2).sum()
    return np.sqrt(between / total.where(total > 0))


def correlation_ratio(cat: pd.Series, num: pd.Series) -> float:
    """eta for one (categorical, numeric) pair; see correlation_ratio_frame."""
    return float(correlation_ratio_frame(cat, num.to_frame()).iloc[0])


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Cramer's V of two categorical columns: sqrt(chi2 / (n * (min(rows, cols) - 1))).

    Plain chi-squared (correction=False): Yates' continuity correction would lower V on
    2x2 tables only, so the same association would score differently by table shape.
    Bias-uncorrected V, as ARCHITECTURE C7 specifies. NaN when a column has one category.
    """
    table = pd.crosstab(as_labels(a), as_labels(b))
    smaller_side = min(table.shape)
    if smaller_side < 2:
        return float("nan")
    chi2 = chi2_contingency(table.to_numpy(), correction=False)[0]
    return float(np.sqrt(chi2 / (table.to_numpy().sum() * (smaller_side - 1))))


def proxy_audit(
    features: pd.DataFrame, protected: pd.DataFrame, tax: Taxonomy, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Score every (feature, protected attribute) pair with the C7 type-pair measure.

    | feature x protected        | measure        |
    | numeric x numeric          | abs(Spearman)  |
    | categorical x numeric      | eta            |
    | numeric x categorical      | eta            |
    | categorical x categorical  | Cramer's V     |

    `features` and `protected` must be row-aligned (the caller samples them together).
    For a categorical protected attribute, classes with fewer than
    cfg["audit"]["min_class_rows"] rows are dropped before scoring and listed in
    `dropped_classes`: a single stray "XNA" row would add a column to every table and
    divide V by up to sqrt(2) (review R1-01).
    A pair is flagged when value >= cfg["audit"]["assoc_flag"]: an absolute strength, so
    weak associations are never flagged just for being the largest. `rank` (1 = strongest
    for that protected attribute) is for display only.
    """
    if not features.index.equals(protected.index):
        raise ValueError("features and protected must be row-aligned (same index)")
    families = map_features(list(features.columns), tax)
    cat_feats = [c for c in features.columns if is_categorical(features[c])]
    num_feats = [c for c in features.columns if not is_categorical(features[c])]

    rows = []
    for attr in protected.columns:
        target = protected[attr]
        dropped: list[str] = []
        if is_categorical(target):
            # R1-01: drop rare protected classes first, the same rule recoverability uses.
            dropped = rare_classes(target, cfg["audit"]["min_class_rows"])
            keep = ~as_labels(target).isin(dropped)
            target = target[keep]
            kept = features[keep]
            scores = {"eta": correlation_ratio_frame(target, kept[num_feats])}
            v = {c: cramers_v(kept[c], target) for c in cat_feats}
            scores["cramers_v"] = pd.Series(v, dtype=np.float64)
        else:
            # corrwith(method="spearman") drops NaN pairwise, column by column.
            spearman = features[num_feats].corrwith(target.astype(np.float64), method="spearman")
            scores = {"spearman": spearman.abs()}
            eta = {c: correlation_ratio(features[c], target) for c in cat_feats}
            scores["eta"] = pd.Series(eta, dtype=np.float64)
        for metric, values in scores.items():
            for feature, value in values.items():
                rows.append(
                    {
                        "feature": feature,
                        "family": families[feature],
                        "protected_attr": attr,
                        "metric": metric,
                        "value": float(value),
                        "dropped_classes": ", ".join(dropped),
                    }
                )

    audit = pd.DataFrame(rows)
    audit["flagged"] = audit["value"] >= cfg["audit"]["assoc_flag"]  # NaN -> False
    rank = audit.groupby("protected_attr")["value"].rank(ascending=False, method="min")
    audit["rank"] = rank.astype("Int64")  # nullable int: a NaN value has no rank
    audit = audit.sort_values(["protected_attr", "rank"], ignore_index=True)
    return audit[AUDIT_COLUMNS]


def stratified_sample(
    table: pd.DataFrame, n_rows: int, stratify_col: str, seed: int
) -> pd.DataFrame:
    """A seeded sample of n_rows with the same `stratify_col` rate as the table.

    Stratified on TARGET so the ~8% defaulters are represented exactly as in the data.
    If the table is not larger than n_rows, all of it is used.
    """
    if n_rows >= len(table):
        return table
    sample, _ = train_test_split(
        table, train_size=n_rows, stratify=table[stratify_col], random_state=seed
    )
    return sample


def recoverability(features: pd.DataFrame, target: pd.Series, cfg: dict[str, Any]) -> dict:
    """How well a small XGBoost predicts one protected attribute from all model features.

    Reported on a held-out share: AUC for 2 classes, one-vs-rest macro AUC for more,
    R2 for a numeric attribute. 0.5 AUC / 0 R2 means "not recoverable". This is a fact we
    report, not a gate (C7).
    Rows with a missing attribute are dropped. Classes rarer than audit.min_class_rows are
    dropped too (and listed): a handful of rows cannot be split into train and held-out
    parts, and their AUC would be noise.
    Reference points (R1-07):
    - value_ci: a percentile bootstrap of the held-out rows. It covers which rows were
      held out, not a refit, so it is a lower bound on the real uncertainty;
    - classification: the held-out class shares and the majority share (the accuracy of
      always guessing the commonest class); multiclass also gets a one-vs-rest AUC per
      class, because a macro AUC can hide one very recoverable class;
    - regression: baseline_r2, the held-out R2 of predicting the training mean (about 0).
    """
    rcfg = cfg["audit"]["recoverability"]
    keep = target.notna()
    dropped_classes: list[str] = []
    if is_categorical(target):
        labels = target.astype(object)
        dropped_classes = rare_classes(labels[keep], cfg["audit"]["min_class_rows"])
        keep &= ~labels.isin(dropped_classes)
        y, classes = pd.factorize(labels[keep], sort=True)
        task = "binary" if len(classes) == 2 else "multiclass"
    else:
        y = target[keep].to_numpy(dtype=np.float64)
        task = "regression"

    X = features[keep]
    stratify = y if task != "regression" else None
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=rcfg["valid_share"], stratify=stratify, random_state=cfg["seed"]
    )
    params: dict[str, Any] = {
        "tree_method": "hist",
        "max_depth": rcfg["max_depth"],
        "learning_rate": rcfg["learning_rate"],
        "seed": cfg["seed"],
        "nthread": cfg["xgb"]["nthread"],
    }
    if task == "binary":
        params["objective"] = "binary:logistic"
    elif task == "multiclass":
        params["objective"] = "multi:softprob"
        params["num_class"] = len(classes)
    else:
        params["objective"] = "reg:squarederror"

    dtrain = xgb.DMatrix(X_tr, y_tr, enable_categorical=True)
    booster = xgb.train(params, dtrain, num_boost_round=rcfg["num_boost_round"])
    pred = booster.predict(xgb.DMatrix(X_va, enable_categorical=True))
    if task == "binary":
        metric, score = "auc", roc_auc_score
    elif task == "multiclass":
        metric = "auc_ovr_macro"

        def score(y, p):
            return roc_auc_score(y, p, multi_class="ovr")
    else:
        metric, score = "r2", r2_score

    result: dict[str, Any] = {
        "task": task,
        "metric": metric,
        "value": float(score(y_va, pred)),
        "value_ci": bootstrap_ci(score, y_va, pred, rcfg["n_boot"], rcfg["ci_level"], cfg["seed"]),
        "n_train": len(y_tr),
        "n_valid": len(y_va),
        "n_dropped_rows": int((~keep).sum()),
        "dropped_classes": dropped_classes,
    }
    if task == "regression":
        mean_guess = np.full(len(y_va), y_tr.mean())
        result["baseline_r2"] = float(r2_score(y_va, mean_guess))
    else:
        shares = {str(c): float((y_va == k).mean()) for k, c in enumerate(classes)}
        result["class_prevalence"] = shares
        result["majority_share"] = max(shares.values())
    if task == "multiclass":
        per_class = {}
        for k, c in enumerate(classes):
            per_class[str(c)] = float(roc_auc_score(y_va == k, pred[:, k]))
        result["per_class_auc"] = per_class
    return result


def bootstrap_ci(
    score: Callable, y: np.ndarray, pred: np.ndarray, n_boot: int, level: float, seed: int
) -> list[float]:
    """Percentile bootstrap interval of score(y, pred): resample held-out rows n_boot times.

    Same method as model.train.bootstrap_auc_ci, but for any score (AUC, macro AUC, R2).
    """
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for i in range(n_boot):
        rows = rng.integers(0, len(y), len(y))
        values[i] = score(y[rows], pred[rows])
    tail = (1 - level) / 2
    return [float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail))]


def proxy_summary_by_family(audit: pd.DataFrame) -> pd.DataFrame:
    """One row per family: how many features, how many flagged pairs, and the strongest pair.

    This is the view the README and RESULTS.md report ("which families contain strong
    proxies", DEC-04). Strongest family first.
    """
    rows = []
    for family, group in audit.groupby("family"):
        strongest = group.loc[group["value"].idxmax()]
        flagged_features = sorted(group.loc[group["flagged"], "feature"].unique())
        rows.append(
            {
                "family": family,
                "n_features": group["feature"].nunique(),
                "n_flagged_pairs": int(group["flagged"].sum()),
                "flagged_features": ", ".join(flagged_features),
                "max_value": float(strongest["value"]),
                "max_feature": strongest["feature"],
                "max_protected_attr": strongest["protected_attr"],
                "max_metric": strongest["metric"],
            }
        )
    summary = pd.DataFrame(rows)
    return summary.sort_values("max_value", ascending=False, ignore_index=True)


def run_audit(cfg: dict[str, Any], taxonomy_path: str | Path) -> dict[str, Any]:
    """Join features with protected attributes, sample, audit, and write results/audit/.

    Writes proxy_audit.csv, proxy_summary_by_family.csv and recoverability.json (with the
    sample size, runtime and peak RSS, BUILD_PLAN 2.2). Returns the recoverability record.
    """
    start = time.perf_counter()
    tax = load_taxonomy(taxonomy_path)
    table = pd.read_parquet(processed_dir(cfg) / "features.parquet")
    protected = pd.read_parquet(interim_dir(cfg) / f"{PROTECTED_FILE}.parquet")
    protected_cols = cfg["features"]["protected"]
    feature_cols = [c for c in table.columns if c not in ("SK_ID_CURR", "TARGET")]

    # In memory only (DATA_PLAN §3.3); inner join, and the row count is checked below.
    joined = table.merge(protected, on="SK_ID_CURR", how="inner", validate="1:1")
    if len(joined) != len(table):
        raise ValueError(f"{len(table) - len(joined)} feature rows have no protected row")
    del table, protected
    sample = stratified_sample(joined, cfg["audit"]["sample_rows"], "TARGET", cfg["seed"])
    del joined

    audit = proxy_audit(sample[feature_cols], sample[protected_cols], tax, cfg)
    summary = proxy_summary_by_family(audit)
    by_attribute = {}
    for attr in protected_cols:
        by_attribute[attr] = recoverability(sample[feature_cols], sample[attr], cfg)

    record = {
        "taxonomy_version": tax.version,
        # R1-08: the `family` column depends on the exact YAML; a one-line move (e.g.
        # NAME_EDUCATION_TYPE) does not bump `version`, but it changes this hash.
        "taxonomy_sha256": sha256_file(Path(taxonomy_path)),
        "git_sha": git_sha(),
        "min_class_rows": cfg["audit"]["min_class_rows"],
        "config_sha256": config_sha256(cfg),
        "n_rows_sample": len(sample),
        "n_features": len(feature_cols),
        "assoc_flag": cfg["audit"]["assoc_flag"],
        "n_pairs": len(audit),
        "n_flagged_pairs": int(audit["flagged"].sum()),
        "by_attribute": by_attribute,
        "runtime_seconds": round(time.perf_counter() - start, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    out = Path(cfg["paths"]["results_dir"]) / "audit"
    out.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out / "proxy_audit.csv", index=False)
    summary.to_csv(out / "proxy_summary_by_family.csv", index=False)
    (out / "recoverability.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def opaque_mask(tax: Taxonomy) -> np.ndarray:
    """bool[K] in family_index order: True for families we may not explain (sayable: false)."""
    sayable = {family.id: family.sayable for family in tax.families}
    return np.array([not sayable[family] for family in family_index(tax)])


def unsayable_audit(F_ref: np.ndarray, tax: Taxonomy, k: int) -> dict[str, Any]:
    """How often the reference model's honest reasons are opaque (ARCHITECTURE C7, O3).

    F_ref is float[n, K] family SHAP of the rejected applicants (family_index order).
    Reasons are ranked exactly as the engine ranks them (ranked_positive), so these
    percentages describe the reasons the letters state before the gate:
    - pct_top1_opaque: the #1 reason is opaque;
    - pct_any_top3_opaque: at least one of the top-k reasons is opaque (k = top_k = 3);
    - pct_top1_other: the #1 reason is the `other` bucket.
    Percentages are of ALL rejected applicants. One with no positive family has no #1
    reason, so it counts as not opaque; their number is n_no_positive.
    """
    families = family_index(tax)
    opaque = opaque_mask(tax)
    ranked = ranked_positive(F_ref, k)  # [n, k], -1 where fewer than k are positive
    present = ranked >= 0
    # opaque[-1] reads the last family, so padded slots are masked out by `present`.
    is_opaque = present & opaque[ranked]
    top1_is_other = present[:, 0] & (ranked[:, 0] == families.index(OTHER_FAMILY))
    return {
        "n_rejected": int(len(F_ref)),
        "top_k": k,
        "opaque_families": [f for f, is_op in zip(families, opaque, strict=True) if is_op],
        "pct_top1_opaque": float(100 * is_opaque[:, 0].mean()),
        "pct_any_top3_opaque": float(100 * is_opaque.any(axis=1).mean()),
        "pct_top1_other": float(100 * top1_is_other.mean()),
        "n_no_positive": int((~present[:, 0]).sum()),
    }


def family_top1_counts(F_ref: np.ndarray, tax: Taxonomy) -> pd.DataFrame:
    """How often each family is the #1 reason among the rejected (O2, family_top1.csv).

    One row per family in family_index order, plus a final NO_POSITIVE row, so the counts
    add up to the number of rejected applicants. pct_top1 is out of all rejected.
    """
    families = family_index(tax)
    top1 = ranked_positive(F_ref, 1)[:, 0]
    counts = np.bincount(top1[top1 >= 0], minlength=len(families))
    n_none = int((top1 < 0).sum())
    table = pd.DataFrame(
        {
            "family": [*families, NO_POSITIVE],
            "sayable": [*(~opaque_mask(tax)).tolist(), None],
            "n_top1": [*counts.tolist(), n_none],
        }
    )
    table["pct_top1"] = 100 * table["n_top1"] / len(F_ref)
    return table


def run_unsayable(cfg: dict[str, Any], taxonomy_path: str | Path) -> dict[str, Any]:
    """Unsayable audit on the current reasons run. Writes results/audit/unsayable.json and
    results/reasons/family_top1.csv; returns the unsayable.json record.

    Family SHAP is rebuilt from contribs_ref.npy with the feature order saved in the
    reasons manifest. The taxonomy file must be the one the engine used: grouping with an
    edited taxonomy would audit reasons that no letter states, so a different file hash
    raises ValueError.
    """
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    current = json.loads((artifact_dir / "CURRENT.json").read_text(encoding="utf-8"))
    folder = artifact_dir / "reasons" / current["reasons"]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    taxonomy_sha256 = sha256_file(Path(taxonomy_path))
    if taxonomy_sha256 != manifest["inputs"]["taxonomy.yaml"]:
        raise ValueError(
            f"{taxonomy_path} is not the taxonomy the reasons run {folder.name} used: "
            "run python -m verireason.reasons.engine again"
        )
    tax = load_taxonomy(taxonomy_path)
    contribs = np.load(folder / "contribs_ref.npy")
    F_ref, _ = group_to_families(contribs, manifest["feature_names"], tax)

    record = {
        "reasons_tag": folder.name,
        "taxonomy_version": tax.version,
        "taxonomy_sha256": taxonomy_sha256,
        **unsayable_audit(F_ref, tax, cfg["stability"]["top_k"]),
    }
    results = Path(cfg["paths"]["results_dir"])
    (results / "audit").mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2) + "\n"
    (results / "audit" / "unsayable.json").write_text(text, encoding="utf-8")
    (results / "reasons").mkdir(parents=True, exist_ok=True)
    family_top1_counts(F_ref, tax).to_csv(results / "reasons" / "family_top1.csv", index=False)
    return record


def main() -> None:
    """Run the proxy audit, or with --unsayable the unsayable audit, and print what the
    step report needs. Proxy audit: the flagged pairs, the REGION_RATING_CLIENT* rows
    (DEC-14 = B), the family summary and recoverability. Unsayable audit: unsayable.json
    and family_top1.csv."""
    parser = argparse.ArgumentParser(description="Proxy audit (Step 2), unsayable audit (Step 3).")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    parser.add_argument(
        "--unsayable", action="store_true", help="unsayable audit (needs the engine run first)"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.unsayable:
        print(json.dumps(run_unsayable(cfg, args.taxonomy), indent=2))
        top1 = Path(cfg["paths"]["results_dir"]) / "reasons" / "family_top1.csv"
        print(pd.read_csv(top1).to_string(index=False))
        return

    record = run_audit(cfg, args.taxonomy)
    out = Path(cfg["paths"]["results_dir"]) / "audit"
    audit = pd.read_csv(out / "proxy_audit.csv")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print("== flagged pairs (value >= assoc_flag) ==")
    print(audit[audit["flagged"]].sort_values("value", ascending=False).to_string(index=False))
    print("== REGION_RATING_CLIENT* (DEC-14 = B) ==")
    region = audit[audit["feature"].str.startswith("REGION_RATING_CLIENT")]
    print(region.to_string(index=False))
    print("== summary by family ==")
    print(pd.read_csv(out / "proxy_summary_by_family.csv").to_string(index=False))
    print("== recoverability.json ==")
    print(json.dumps(record, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
