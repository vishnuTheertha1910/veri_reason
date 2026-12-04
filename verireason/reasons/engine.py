"""The reason engine: from one applicant's features to reasons.json (ARCHITECTURE C11).

Why this module exists: it is the single place where a rejection turns into stated
reasons. The service (Step 8) calls build_reasons for one applicant; the batch run below
does the same for every rejected test applicant, so the two can never disagree.

Rules (ARCHITECTURE §5.2-5.4), applied to the reference model's family SHAP:
- only families with SHAP > 0 pushed the score towards default, so only they can be
  reasons; the top-k (k = stability.top_k = 3) are stated, best first;
- every non-protected family can be ranked, opaque ones included, so the ranking is the
  model's honest one. An opaque family (sayable: false) is stated with its own generic
  label and never with tips (the taxonomy guarantees opaque families have no tips);
- if no family is positive, the letter states the single generic reason.

Step 3 is UNGATED: every stated reason is "specific" with stability=None. The stability
gate (Task 4.4) later decides specific / coarse / generic. Provenance records this as
tau = 0.0 and n_models = 1: with tau = 0 every top-k family passes the gate, which is
exactly the ungated behaviour.

Run:  python -m verireason.reasons.engine --config configs/default.yaml
"""

import argparse
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from verireason import __version__
from verireason.artifacts import (
    make_tag,
    sha256_array,
    sha256_file,
    update_current,
    write_manifest,
)
from verireason.config import load_config
from verireason.data.features import processed_dir
from verireason.data.load import peak_rss_mb
from verireason.model.policy import decide
from verireason.model.train import load_split_matrices, predict_pd
from verireason.reasons.shap_groups import (
    check_additivity,
    feature_contribs,
    group_to_families,
    predict_margin,
    ranked_positive,
)
from verireason.reasons.taxonomy import Taxonomy, family_index, load_taxonomy
from verireason.service.schemas import Provenance, Reasons, StatedReason, WriterInput, WriterReason

GENERIC_ID = "generic"
UNGATED_TAU = 0.0  # every top-k family "passes"; see the module docstring
UNGATED_N_MODELS = 1  # only the reference model
NO_RASHOMON_SET = "none"


@dataclass(frozen=True)
class ModelBundle:
    """The loaded reference model plus the facts provenance needs about it.

    Loaded once (by the batch run, or at service start-up) and reused for every applicant.
    The taxonomy object and the hash of the file it came from travel together, so the
    provenance hash always describes the wording actually used (review R1-05).
    """

    booster: xgb.Booster
    threshold: float  # PD at or above it is rejected (policy.decide)
    model_version: str  # the reference model's artefact tag
    model_sha256: str
    feature_schema_version: str
    tax: Taxonomy
    taxonomy_sha256: str  # sha256 of the file `tax` was loaded from


def load_bundle(cfg: dict[str, Any], taxonomy_path: str | Path) -> ModelBundle:
    """Load the current reference model and its threshold from results/model/baseline.json.

    The threshold must come from the same model: a threshold fitted on another model's PD
    would reject the wrong share of applicants, so a tag mismatch raises ValueError.
    """
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    current = json.loads((artifact_dir / "CURRENT.json").read_text(encoding="utf-8"))
    tag = current["ref_model"]
    folder = artifact_dir / "models" / "ref" / tag
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    baseline_path = Path(cfg["paths"]["results_dir"]) / "model" / "baseline.json"
    policy = json.loads(baseline_path.read_text(encoding="utf-8"))
    if policy["model_tag"] != tag:
        raise ValueError(
            f"baseline.json is for model {policy['model_tag']}, but the current model is "
            f"{tag}: run python -m verireason.model.policy first"
        )
    return ModelBundle(
        booster=xgb.Booster(model_file=folder / "model.ubj"),
        threshold=float(policy["threshold"]),
        model_version=tag,
        model_sha256=sha256_file(folder / "model.ubj"),
        feature_schema_version=str(manifest["feature_schema_version"]),
        tax=load_taxonomy(taxonomy_path),
        taxonomy_sha256=sha256_file(Path(taxonomy_path)),
    )


def generic_reason(tax: Taxonomy) -> StatedReason:
    """The single fallback reason when no family pushed towards default.

    It was not ranked by the model, so ref_rank is 0 and family_shap 0.0 (C11 ranks
    start at 1), and source_family is "generic".
    """
    return StatedReason(
        reason_id=GENERIC_ID,
        level="generic",
        source_family=GENERIC_ID,
        ref_rank=0,
        family_shap=0.0,
        stability=None,
        group_stability=None,
        label_en=tax.generic.label_en,
        allowed_tips=[],
        aliases=list(tax.generic.aliases),
    )


def stated_reasons(F_row: np.ndarray, tax: Taxonomy, k: int) -> list[StatedReason]:
    """Ungated reasons for one applicant: the top-k positive families, best first.

    F_row is float[K] in family_index(tax) order. Opaque families keep their own label;
    their allowed_tips list is empty by the taxonomy's load-time rule.
    """
    families = family_index(tax)
    by_id = {family.id: family for family in tax.families}
    ranked = ranked_positive(F_row[np.newaxis, :], k)[0]

    stated = []
    for rank, column in enumerate(ranked, start=1):
        if column < 0:  # padding: fewer than k positive families
            break
        family = by_id[families[column]]
        reason = StatedReason(
            reason_id=family.id,
            level="specific",
            source_family=family.id,
            ref_rank=rank,
            family_shap=float(F_row[column]),
            stability=None,
            group_stability=None,
            label_en=family.label_en,
            allowed_tips=list(family.allowed_tips),
            aliases=list(family.aliases),
        )
        stated.append(reason)
    if not stated:
        stated = [generic_reason(tax)]
    return stated


def assemble_reasons(
    request_ref: str,
    applicant_id: str | None,
    pd_value: float,
    F_row: np.ndarray,
    contribs_row: np.ndarray,
    bundle: ModelBundle,
    tax: Taxonomy,
    cfg: dict[str, Any],
    created_at: str,
) -> Reasons:
    """Build the Reasons record from one rejected applicant's already computed SHAP.

    Shared by build_reasons (one applicant) and the batch run (SHAP for all applicants
    in one call), so both produce identical records.
    `tax` must be bundle.tax: provenance certifies bundle.taxonomy_sha256, which would
    not describe the wording of a different Taxonomy object (review R1-05).
    """
    if tax is not bundle.tax:
        raise ValueError("tax must be bundle.tax, the taxonomy whose hash provenance records")
    k = cfg["stability"]["top_k"]
    provenance = Provenance(
        model_version=bundle.model_version,
        model_sha256=bundle.model_sha256,
        rashomon_set_version=NO_RASHOMON_SET,
        n_models=UNGATED_N_MODELS,
        tau=UNGATED_TAU,
        top_k=k,
        taxonomy_version=tax.version,
        taxonomy_sha256=bundle.taxonomy_sha256,
        feature_schema_version=bundle.feature_schema_version,
        shap_sha256=sha256_array(contribs_row, cfg["shap"]["hash_decimals"]),
        engine_version=__version__,
        created_at=created_at,
    )
    return Reasons(
        schema_version="1.0",
        request_ref=request_ref,
        applicant_id=applicant_id,
        decision="reject",
        pd=float(pd_value),
        threshold=bundle.threshold,
        stated=stated_reasons(F_row, tax, k),
        dropped_unstable=[],  # nothing is dropped before the gate exists
        letter_numbers_allowed=[request_ref],  # the application reference
        provenance=provenance,
    )


def now_utc() -> str:
    """ISO-8601 UTC timestamp for Provenance.created_at."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def build_reasons(
    request_ref: str,
    applicant_id: str | None,
    x: pd.DataFrame,
    bundle: ModelBundle,
    tax: Taxonomy,
    cfg: dict[str, Any],
) -> Reasons | None:
    """Reasons for one applicant, or None if the policy approves them.

    x is a 1-row frame that has already passed apply_schema. The additivity check runs
    here too, so a reason set that does not add up to the model's score is never
    returned (ShapAdditivityError instead; the service turns it into a generic letter).
    """
    if len(x) != 1:
        raise ValueError(f"build_reasons takes one applicant, got {len(x)} rows")
    pd_values = predict_pd(bundle.booster, x)
    if not decide(pd_values, bundle.threshold)[0]:
        return None
    contribs = feature_contribs(bundle.booster, x)
    F, bias = group_to_families(contribs, list(x.columns), tax)
    check_additivity(F, bias, predict_margin(bundle.booster, x), cfg["shap"]["additivity_tol"])
    return assemble_reasons(
        request_ref, applicant_id, pd_values[0], F[0], contribs[0], bundle, tax, cfg, now_utc()
    )


def to_writer_input(r: Reasons, cfg: dict[str, Any]) -> WriterInput:
    """The letter-safe view of r: reason wording and tips only, no PD and no SHAP."""
    reasons = []
    for stated in r.stated:
        reasons.append(
            WriterReason(
                reason_id=stated.reason_id,
                level=stated.level,
                label=stated.label_en,
                allowed_tips=list(stated.allowed_tips),
            )
        )
    return WriterInput(
        application_ref=r.request_ref,
        reasons=reasons,
        numbers_allowed=list(r.letter_numbers_allowed),
        lender_name=cfg["letter"]["lender_name"],
        grievance_contact=cfg["letter"]["grievance_contact"],
        language="en",
    )


def run_engine(cfg: dict[str, Any], taxonomy_path: str | Path) -> dict[str, Any]:
    """Reasons for every rejected TEST applicant, written to artifacts/reasons/<tag>/.

    Writes reasons.jsonl (one Reasons per line), contribs_ref.npy (float32[n_rej, p+1];
    row i belongs to line i) and manifest.json (with the feature order of contribs).
    SHAP is computed for all rejected applicants in one call; the additivity check covers
    every row and stops the run if any row fails. Returns the run statistics.
    """
    start = time.perf_counter()
    bundle = load_bundle(cfg, taxonomy_path)
    tax = bundle.tax
    X_test, _ = load_split_matrices(cfg)["test"]

    pd_test = predict_pd(bundle.booster, X_test)
    rejected = decide(pd_test, bundle.threshold)
    X_rej = X_test[rejected]
    pd_rej = pd_test[rejected]
    feature_names = list(X_rej.columns)

    contribs = feature_contribs(bundle.booster, X_rej)
    F, bias = group_to_families(contribs, feature_names, tax)
    margin = predict_margin(bundle.booster, X_rej)
    max_error = check_additivity(F, bias, margin, cfg["shap"]["additivity_tol"])

    tag = make_tag("reasons", cfg["reasons"]["version"])
    folder = Path(cfg["paths"]["artifact_dir"]) / "reasons" / tag
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "contribs_ref.npy", contribs)

    created_at = now_utc()  # one timestamp for the whole batch
    n_stated = np.zeros(cfg["stability"]["top_k"] + 1, dtype=int)  # index = number of reasons
    n_generic = 0
    with open(folder / "reasons.jsonl", "w", encoding="utf-8") as out:
        for row, applicant in enumerate(X_rej.index):
            ref = str(applicant)
            reasons = assemble_reasons(
                ref, ref, pd_rej[row], F[row], contribs[row], bundle, tax, cfg, created_at
            )
            out.write(reasons.model_dump_json() + "\n")
            if reasons.stated[0].level == "generic":
                n_generic += 1
            else:
                n_stated[len(reasons.stated)] += 1

    stats = {
        "n_test": int(len(X_test)),
        "n_rejected": int(rejected.sum()),
        "threshold": bundle.threshold,
        "max_additivity_error": max_error,
        "additivity_tol": cfg["shap"]["additivity_tol"],
        "n_generic_only": n_generic,
        "n_with_k_reasons": {str(k): int(n) for k, n in enumerate(n_stated) if k > 0},
        "model_version": bundle.model_version,
        "taxonomy_version": tax.version,
        "runtime_seconds": round(time.perf_counter() - start, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }
    model_folder = Path(cfg["paths"]["artifact_dir"]) / "models" / "ref" / bundle.model_version
    inputs = {
        "model.ubj": model_folder / "model.ubj",
        "baseline.json": Path(cfg["paths"]["results_dir"]) / "model" / "baseline.json",
        "taxonomy.yaml": Path(taxonomy_path),
        "features.parquet": processed_dir(cfg) / "features.parquet",
        "splits.parquet": processed_dir(cfg) / "splits.parquet",
        "feature_schema.json": processed_dir(cfg) / "feature_schema.json",
    }
    write_manifest(folder, cfg, inputs, {**stats, "feature_names": feature_names})
    update_current(cfg, "reasons", tag)
    return {"tag": tag, **stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ungated reasons for rejected test applicants.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    args = parser.parse_args()
    print(json.dumps(run_engine(load_config(args.config), args.taxonomy), indent=2))


if __name__ == "__main__":
    main()
