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

Two modes:
- UNGATED (Step 3, a bundle without a Rashomon set): every stated reason is "specific"
  with stability=None. Provenance records tau = 0.0, n_models = 1 and set "none": with
  tau = 0 every top-k family passes the gate, which is exactly the ungated behaviour.
- GATED (Task 4.4, a bundle with the Rashomon members): the stability gate
  (reasons/gate.py) decides specific / coarse / generic, and provenance records the real
  set tag, its size and tau. A single applicant (the service) gets P computed LIVE from
  every member; the batch reads P from the SHAP the study already computed
  (family_shap.npy). Both use stability.member_family_shap and inclusion_prob, so they
  agree (tested on 200 applicants).

Run:  python -m verireason.reasons.engine --config configs/default.yaml           (ungated)
      python -m verireason.reasons.engine --gated --config configs/default.yaml   (gated)
"""

import argparse
import json
import secrets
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
from verireason.model.rashomon import load_set, require_checkpoint_4a
from verireason.model.train import load_split_matrices, predict_pd
from verireason.reasons.gate import apply_gate, generic_reason
from verireason.reasons.shap_groups import (
    check_additivity,
    feature_contribs,
    group_to_families,
    predict_margin,
    ranked_positive,
)
from verireason.reasons.stability import (
    group_inclusion_prob,
    inclusion_prob,
    member_family_shap,
)
from verireason.reasons.taxonomy import Taxonomy, family_index, load_taxonomy
from verireason.service.schemas import Provenance, Reasons, StatedReason, WriterInput, WriterReason

UNGATED_TAU = 0.0  # every top-k family "passes"; see the module docstring
UNGATED_N_MODELS = 1  # only the reference model
NO_RASHOMON_SET = "none"


@dataclass(frozen=True)
class RashomonMembers:
    """The Rashomon set's member models, loaded once for live gating (Task 4.4).

    boosters are in set.json member order and include the reference model (P includes
    it, §5.3); set_version is the run's artefact tag, recorded in provenance.
    """

    boosters: list[xgb.Booster]
    set_version: str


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
    rashomon: RashomonMembers | None = None  # None = ungated (Step 3 behaviour)


def load_bundle(cfg: dict[str, Any], taxonomy_path: str | Path, gated: bool = False) -> ModelBundle:
    """Load the current reference model and its threshold from results/model/baseline.json.

    The threshold must come from the same model: a threshold fitted on another model's PD
    would reject the wrong share of applicants, so a tag mismatch raises ValueError.
    gated=True also loads the Rashomon members, after checking that the set passed
    CHECKPOINT 4-A and was built around this same reference model.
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
    rashomon = None
    if gated:
        set_folder, set_record, _ = load_set(cfg)
        require_checkpoint_4a(set_record)
        if set_record["ref_model"] != tag:
            raise ValueError(f"Rashomon set {set_folder.name} was built for another model")
        boosters = [
            xgb.Booster(model_file=set_folder / f"model_{m:03d}.ubj") for m in set_record["members"]
        ]
        rashomon = RashomonMembers(boosters=boosters, set_version=set_folder.name)
    return ModelBundle(
        booster=xgb.Booster(model_file=folder / "model.ubj"),
        threshold=float(policy["threshold"]),
        model_version=tag,
        model_sha256=sha256_file(folder / "model.ubj"),
        feature_schema_version=str(manifest["feature_schema_version"]),
        tax=load_taxonomy(taxonomy_path),
        taxonomy_sha256=sha256_file(Path(taxonomy_path)),
        rashomon=rashomon,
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
    P_row: np.ndarray | None = None,
    Pg_row: np.ndarray | None = None,
) -> Reasons:
    """Build the Reasons record from one rejected applicant's already computed SHAP.

    Shared by build_reasons (one applicant) and the batch run (SHAP for all applicants
    in one call), so both produce identical records.
    `tax` must be bundle.tax: provenance certifies bundle.taxonomy_sha256, which would
    not describe the wording of a different Taxonomy object (review R1-05).
    With a gated bundle, P_row (float[K]) and Pg_row (float[G]) are this applicant's
    inclusion probabilities and the gate decides the wording; otherwise they must be None.
    """
    if tax is not bundle.tax:
        raise ValueError("tax must be bundle.tax, the taxonomy whose hash provenance records")
    k = cfg["stability"]["top_k"]
    if bundle.rashomon is None:
        if P_row is not None or Pg_row is not None:
            raise ValueError("P given for an ungated bundle: load_bundle(..., gated=True)")
        stated, dropped = stated_reasons(F_row, tax, k), []  # nothing dropped without a gate
        set_version, n_models, tau = NO_RASHOMON_SET, UNGATED_N_MODELS, UNGATED_TAU
    else:
        tau = cfg["stability"]["tau"]
        stated, dropped = apply_gate(F_row, P_row, Pg_row, tax, tau, k)
        set_version, n_models = bundle.rashomon.set_version, len(bundle.rashomon.boosters)
    provenance = Provenance(
        model_version=bundle.model_version,
        model_sha256=bundle.model_sha256,
        rashomon_set_version=set_version,
        n_models=n_models,
        tau=tau,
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
        stated=stated,
        dropped_unstable=dropped,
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
    With a gated bundle, P and Pg are computed live from every Rashomon member (M
    pred_contribs calls on one row).
    """
    if len(x) != 1:
        raise ValueError(f"build_reasons takes one applicant, got {len(x)} rows")
    pd_values = predict_pd(bundle.booster, x)
    if not decide(pd_values, bundle.threshold)[0]:
        return None
    contribs = feature_contribs(bundle.booster, x)
    F, bias = group_to_families(contribs, list(x.columns), tax)
    tol = cfg["shap"]["additivity_tol"]
    check_additivity(F, bias, predict_margin(bundle.booster, x), tol)
    P_row = Pg_row = None
    if bundle.rashomon is not None:
        k = cfg["stability"]["top_k"]
        F_members = member_family_shap(bundle.rashomon.boosters, x, tax, tol)  # [M, 1, K]
        P_row = inclusion_prob(F_members, k)[0]
        Pg_row = group_inclusion_prob(F_members, k, tax)[0]
    return assemble_reasons(
        request_ref,
        applicant_id,
        pd_values[0],
        F[0],
        contribs[0],
        bundle,
        tax,
        cfg,
        now_utc(),
        P_row,
        Pg_row,
    )


def new_letter_ref() -> str:
    """A fresh synthetic letter reference: 10 random digits (CR-02, ARCHITECTURE §10).

    The writers are external free-tier APIs, so they must never see SK_ID_CURR or the
    caller's request_ref. Digits only, so the letter's one allowed number looks like
    before; 10 digits, so it cannot be mistaken for a 6-digit SK_ID_CURR. `secrets`,
    not the seeded RNG, because the seeds are public and a seeded ref could be mapped
    back to the applicant.
    Stored-ref rule (C11): called ONLY by writer.batch.make_letter_refs and the service
    request handler. Everyone else reads the stored ref; a fresh one elsewhere would
    make verifier R5 fail every LLM letter.
    """
    return str(secrets.randbelow(9 * 10**9) + 10**9)


def to_writer_input(r: Reasons, cfg: dict[str, Any], letter_ref: str) -> WriterInput:
    """The letter-safe view of r: reason wording and tips only, no PD and no SHAP.

    application_ref is the stored synthetic letter_ref, never r.request_ref (CR-02);
    request_ref is replaced by letter_ref in numbers_allowed too, so the one number a
    letter must quote is the synthetic one.
    """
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
    numbers_allowed = []
    for number in r.letter_numbers_allowed:
        numbers_allowed.append(letter_ref if number == r.request_ref else number)
    return WriterInput(
        application_ref=letter_ref,
        reasons=reasons,
        numbers_allowed=numbers_allowed,
        lender_name=cfg["letter"]["lender_name"],
        grievance_contact=cfg["letter"]["grievance_contact"],
        language="en",
    )


def precomputed_gate_inputs(
    cfg: dict[str, Any], bundle: ModelBundle, applicant_ids: pd.Index
) -> tuple[np.ndarray, np.ndarray]:
    """(P float[n_rej, K], Pg float[n_rej, G]) from the study's family_shap.npy (Task 4.2).

    The study's rows must be these applicants in this order, and its families must come
    from this taxonomy file: otherwise P would belong to other people or other families.
    """
    folder, set_record, candidates = load_set(cfg)
    shap_stats = json.loads((folder / "shap.json").read_text(encoding="utf-8"))
    if shap_stats["taxonomy_sha256"] != bundle.taxonomy_sha256:
        raise ValueError("the stability SHAP used another taxonomy: rerun --compute-shap")
    study_ids = np.load(folder / "applicant_ids.npy", allow_pickle=False)
    if not np.array_equal(study_ids, applicant_ids.to_numpy()):
        raise ValueError("the stability SHAP covers other applicants: rerun --compute-shap")
    model_ids = candidates["model_id"].tolist()
    positions = [model_ids.index(m) for m in set_record["members"]]
    F_members = np.load(folder / "family_shap.npy")[positions]
    k = cfg["stability"]["top_k"]
    return inclusion_prob(F_members, k), group_inclusion_prob(F_members, k, bundle.tax)


def run_engine(
    cfg: dict[str, Any], taxonomy_path: str | Path, gated: bool = False
) -> dict[str, Any]:
    """Reasons for every rejected TEST applicant, written to artifacts/reasons/<tag>/.

    The folder is artifacts/reasons/reasons-v<n>-<git7>/ (ungated, CURRENT key "reasons")
    or reasons-gated-v<n>-<git7>/ (gated, CURRENT key "reasons_gated"; Step 5 reads this).
    Writes reasons.jsonl (one Reasons per line), contribs_ref.npy (float32[n_rej, p+1];
    row i belongs to line i) and manifest.json (with the feature order of contribs).
    SHAP is computed for all rejected applicants in one call; the additivity check covers
    every row and stops the run if any row fails. gated=True applies the stability gate
    with P precomputed by the study. Returns the run statistics.
    """
    start = time.perf_counter()
    bundle = load_bundle(cfg, taxonomy_path, gated=gated)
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
    if gated:
        P, Pg = precomputed_gate_inputs(cfg, bundle, X_rej.index)

    # Gated and ungated runs get their own tag and CURRENT.json key, so neither can
    # overwrite the other and a tag always names one kind of content (review R1-05).
    kind = "reasons-gated" if gated else "reasons"
    tag = make_tag(kind, cfg["reasons"]["version"])
    folder = Path(cfg["paths"]["artifact_dir"]) / "reasons" / tag
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "contribs_ref.npy", contribs)

    created_at = now_utc()  # one timestamp for the whole batch
    n_stated = np.zeros(cfg["stability"]["top_k"] + 1, dtype=int)  # index = number of reasons
    n_generic = 0
    n_levels = {"specific": 0, "coarse": 0, "generic": 0}
    with open(folder / "reasons.jsonl", "w", encoding="utf-8") as out:
        for row, applicant in enumerate(X_rej.index):
            ref = str(applicant)
            P_row = P[row] if gated else None
            Pg_row = Pg[row] if gated else None
            reasons = assemble_reasons(
                ref,
                ref,
                pd_rej[row],
                F[row],
                contribs[row],
                bundle,
                tax,
                cfg,
                created_at,
                P_row,
                Pg_row,
            )
            out.write(reasons.model_dump_json() + "\n")
            for stated in reasons.stated:
                n_levels[stated.level] += 1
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
        "gated": gated,
        "rashomon_set_version": bundle.rashomon.set_version if gated else NO_RASHOMON_SET,
        "n_reasons_by_level": n_levels,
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
    if gated:  # the gate's inputs: which models voted, and the votes they cast
        set_folder, _, _ = load_set(cfg)
        inputs["set.json"] = set_folder / "set.json"
        inputs["family_shap.npy"] = set_folder / "family_shap.npy"
    write_manifest(folder, cfg, inputs, {**stats, "feature_names": feature_names})
    update_current(cfg, kind.replace("-", "_"), tag)  # "reasons" or "reasons_gated"
    return {"tag": tag, **stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="Reasons for rejected test applicants.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    parser.add_argument("--gated", action="store_true", help="apply the stability gate (Step 4)")
    args = parser.parse_args()
    stats = run_engine(load_config(args.config), args.taxonomy, gated=args.gated)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
