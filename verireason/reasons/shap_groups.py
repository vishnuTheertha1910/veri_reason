"""Per-applicant TreeSHAP, summed into reason families (ARCHITECTURE C6, §5.2).

Why XGBoost's own pred_contribs and not the `shap` package: it is the same exact,
path-dependent TreeSHAP (what `shap.TreeExplainer(model)` gives with no background
data), it handles native categorical features and missing values, and it avoids a
dependency whose versions must track XGBoost's.

Why margin (log-odds) space: SHAP values add up exactly there,
bias + sum of contributions = margin. Any partition of the features into families
therefore also adds up, so a family's value is simply the sum of its features' values.
The logistic link is monotone, so ranking families in margin space is the standard choice;
in probability space the values would not add up.

Why one feature x family matrix: the grouping is then a single matrix product for all
applicants at once (no row loops), and the matrix column order is family_index(tax), the
one fixed order every family matrix in the project uses.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from verireason.reasons.taxonomy import Taxonomy, family_index, map_features


class ShapAdditivityError(RuntimeError):
    """Family SHAP plus bias does not reproduce the model margin (C6 failure handling)."""


def feature_contribs(booster: xgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """float32[n, p+1] TreeSHAP contributions in log-odds; the last column is the bias.

    X must already have passed apply_schema, so its columns, dtypes and categories are
    the ones the booster was trained on.
    """
    dmatrix = xgb.DMatrix(X, enable_categorical=True)
    return booster.predict(dmatrix, pred_contribs=True).astype(np.float32)


def predict_margin(booster: xgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """The raw model score (log-odds) per row: what the contributions must add up to."""
    return booster.predict(xgb.DMatrix(X, enable_categorical=True), output_margin=True)


def family_matrix(feature_names: list[str], tax: Taxonomy) -> np.ndarray:
    """float32[p, K] 0/1 matrix: row j has a single 1, in the column of feature j's family.

    Columns follow family_index(tax). map_features raises TaxonomyError if a feature has
    no family, two families, or the protected family, so every row has exactly one 1.
    """
    mapping = map_features(feature_names, tax)
    families = family_index(tax)
    M = np.zeros((len(feature_names), len(families)), dtype=np.float32)
    for row, name in enumerate(feature_names):
        M[row, families.index(mapping[name])] = 1.0
    return M


def group_to_families(
    contribs: np.ndarray, feature_names: list[str], tax: Taxonomy
) -> tuple[np.ndarray, np.ndarray]:
    """Split contribs into (F float32[n, K] family SHAP, bias float32[n]).

    F = contribs[:, :p] @ M sums each family's feature contributions (see module
    docstring). feature_names must be the columns of the X that produced contribs.
    """
    n_features = len(feature_names)
    if contribs.shape[1] != n_features + 1:
        raise ValueError(
            f"contribs has {contribs.shape[1]} columns, expected {n_features} features + bias"
        )
    M = family_matrix(feature_names, tax)
    F = contribs[:, :n_features] @ M
    bias = contribs[:, n_features]
    return F.astype(np.float32), bias.astype(np.float32)


def additivity_error(F: np.ndarray, bias: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """Per row |sum_f F[i, f] + bias_i - margin_i|, computed in float64.

    float64 so that the check measures XGBoost's float32 error, not ours from summing.
    """
    total = F.astype(np.float64).sum(axis=1) + bias.astype(np.float64)
    return np.abs(total - margin.astype(np.float64))


def check_additivity(F: np.ndarray, bias: np.ndarray, margin: np.ndarray, tol: float) -> float:
    """Return the max additivity error; raise ShapAdditivityError if it exceeds tol.

    A failure means the reasons would not explain this model's score, so the batch stops
    (C6) rather than writing reasons that do not add up. It fails closed: a NaN anywhere
    makes the max NaN, and NaN > tol is False, so "not finite" is checked explicitly
    (review R1-02). An empty batch has no max, so it raises a clear ValueError instead.
    """
    if len(F) == 0:
        raise ValueError("no rows to explain: the additivity check needs at least one row")
    max_error = float(additivity_error(F, bias, margin).max())
    if not np.isfinite(max_error) or max_error > tol:
        raise ShapAdditivityError(f"max additivity error {max_error:.3g} > tol {tol:g}")
    return max_error


def ranked_positive(F: np.ndarray, k: int) -> np.ndarray:
    """int[n, k]: each row's top-k family indices among families with F > 0, best first.

    Only F > 0 pushes the score towards default, so only those families can be rejection
    reasons (§5.2); a family at exactly 0 did not push either way. Rows with fewer than k
    positive families are padded with -1 at the end. Ties go to the lower family index
    (a stable sort), the deterministic rule C9 documents.
    """
    order = np.argsort(-F, axis=1, kind="stable")[:, :k]
    values = np.take_along_axis(F, order, axis=1)
    # Sorted best first, so the non-positive entries are always at the end of the row.
    return np.where(values > 0, order, -1)
