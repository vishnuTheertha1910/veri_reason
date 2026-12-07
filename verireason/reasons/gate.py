"""The stability gate: how specifically each reason may be stated (ARCHITECTURE C10, §5.3-5.4).

Why this module exists: the reference model's top-k families are what an ungated letter
would state. The gate keeps a family's specific wording only if at least tau of the
equally good models agree (P >= tau). Otherwise a sayable family may still be stated by
its coarse group ("your credit history") if the GROUP is stable (Pg >= tau), because the
group label is a true description of every family in it (signed off in Step 2).

The rule, for each of the reference's top-k positive families f, best first (§5.3):
    P[f] >= tau                              -> specific (an opaque family keeps its own
                                                vague label, never tips)
    else f sayable and Pg[group(f)] >= tau   -> coarse (one statement per group: dedupe)
    else                                     -> dropped_unstable (audit only, not in letter)
    nothing stated at all                    -> the single generic reason

How §5.3 and §5.4 fit together (resolved in the Step 4 report): §5.4 says an unstable
opaque family "goes straight to generic". In §5.4's own table, "generic" is also the
level of a SAYABLE family that fails both checks, and §5.3's pseudocode handles that
case by dropping the family and adding the generic sentence only when nothing else is
stated. So "straight to generic" means "skips the coarse check and takes the same
'neither' branch": dropped, with generic wording only if the letter would otherwise be
empty. It never becomes coarse (R1-01). The lesson-00 answer to Q2 reads it the same way.
Both cases are pinned in tests/test_gate.py.

Why one vectorised slot rule (slot_levels): apply_gate (one applicant, building the
StatedReason objects) and gate_summary (all applicants, for the tau sweep) both call it,
so the sweep's numbers always describe exactly what the letters would say.
"""

import numpy as np

from verireason.reasons.shap_groups import ranked_positive
from verireason.reasons.taxonomy import Family, Taxonomy, family_index
from verireason.service.schemas import StatedReason

GENERIC_ID = "generic"
# Per-slot outcome codes. EMPTY marks a padded slot (fewer than k positive families).
EMPTY, SPECIFIC, COARSE, DROPPED = 0, 1, 2, 3


def family_groups(tax: Taxonomy) -> np.ndarray:
    """int[K]: each family's coarse-group position in tax.coarse_groups; -1 if opaque."""
    group_ids = [group.id for group in tax.coarse_groups]
    by_id = {family.id: family for family in tax.families}
    groups = []
    for family_id in family_index(tax):
        group = by_id[family_id].coarse_group
        groups.append(-1 if group is None else group_ids.index(group))
    return np.array(groups, dtype=int)


def slot_levels(
    F_ref: np.ndarray, P: np.ndarray, Pg: np.ndarray, groups: np.ndarray, tau: float, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """(ranked int[n, k], levels int[n, k]): the §5.3 outcome of each reference top-k slot.

    F_ref float[n, K] is the reference's family SHAP; P float[n, K] and Pg float[n, G]
    the inclusion probabilities. levels holds EMPTY / SPECIFIC / COARSE / DROPPED; the
    per-group dedupe is left to the callers, because it changes how a slot is worded,
    not whether it passed. P == tau and Pg == tau pass (>=).
    """
    ranked = ranked_positive(F_ref, k)
    present = ranked >= 0
    columns = np.where(present, ranked, 0)  # padded slots read column 0, then are masked
    P_slot = np.take_along_axis(P, columns, axis=1)
    slot_group = groups[columns]
    has_group = present & (slot_group >= 0)
    Pg_slot = np.take_along_axis(Pg, np.where(has_group, slot_group, 0), axis=1)

    specific = present & (P_slot >= tau)
    coarse = has_group & ~specific & (Pg_slot >= tau)
    levels = np.full(ranked.shape, DROPPED, dtype=int)
    levels[specific] = SPECIFIC
    levels[coarse] = COARSE
    levels[~present] = EMPTY
    return ranked, levels


def generic_reason(tax: Taxonomy) -> StatedReason:
    """The single fallback reason when nothing more specific may be stated.

    It was not ranked by the model, so ref_rank is 0 and family_shap 0.0 (C11 ranks
    start at 1), and source_family is "generic". It has no P of its own, so stability
    stays None even in gated records.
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


def specific_reason(family: Family, rank: int, shap: float, P: float) -> StatedReason:
    """The family stated in its own words; tips only come from the family (opaque: none)."""
    return StatedReason(
        reason_id=family.id,
        level="specific",
        source_family=family.id,
        ref_rank=rank,
        family_shap=shap,
        stability=P,
        group_stability=None,
        label_en=family.label_en,
        allowed_tips=list(family.allowed_tips),
        aliases=list(family.aliases),
    )


def apply_gate(
    ref_F_row: np.ndarray,
    P_row: np.ndarray,
    Pg_row: np.ndarray,
    tax: Taxonomy,
    tau: float,
    k: int,
) -> tuple[list[StatedReason], list[str]]:
    """(stated reasons in reference rank order, dropped_unstable family ids) for ONE
    applicant. Rows are float[K], float[K] and float[G] in family_index / coarse_groups
    order. A family whose group was already stated coarsely is merged into that statement
    (it passed via its group, so it is not "dropped").
    """
    families = family_index(tax)
    by_id = {family.id: family for family in tax.families}
    groups = {group.id: group for group in tax.coarse_groups}
    group_ids = [group.id for group in tax.coarse_groups]
    ranked, levels = slot_levels(
        ref_F_row[np.newaxis], P_row[np.newaxis], Pg_row[np.newaxis], family_groups(tax), tau, k
    )

    stated: list[StatedReason] = []
    dropped: list[str] = []
    groups_said: set[str] = set()
    for rank, (column, level) in enumerate(zip(ranked[0], levels[0], strict=True), start=1):
        if level == EMPTY:
            break
        family = by_id[families[column]]
        shap, P = float(ref_F_row[column]), float(P_row[column])
        if level == SPECIFIC:
            stated.append(specific_reason(family, rank, shap, P))
        elif level == COARSE:
            if family.coarse_group in groups_said:
                continue  # dedupe: this group is already in the letter
            groups_said.add(family.coarse_group)
            group = groups[family.coarse_group]
            reason = StatedReason(
                reason_id=group.id,
                level="coarse",
                source_family=family.id,
                ref_rank=rank,
                family_shap=shap,
                stability=P,
                group_stability=float(Pg_row[group_ids.index(group.id)]),
                label_en=group.label_en,
                allowed_tips=[],  # no tips at the coarse level (§5.4)
                aliases=list(group.aliases),
            )
            stated.append(reason)
        else:
            dropped.append(family.id)
    if not stated:
        stated = [generic_reason(tax)]
    return stated, dropped


def gate_summary(
    F_ref: np.ndarray, P: np.ndarray, Pg: np.ndarray, tax: Taxonomy, tau: float, k: int
) -> dict[str, float]:
    """What the gate states over ALL applicants at one tau (the §5.3 sweep columns).

    Counts follow apply_gate exactly, dedupe included: each applicant states its specific
    families, one reason per distinct coarse group, or else one generic reason.
    - pct_reasons_specific: % of all stated reasons at level "specific". Opaque families
      stated at "specific" count here, although their label is vague (Step 3 R1-08), so
    - pct_reasons_specific_sayable: the same, counting sayable families only;
    - pct_letters_generic_only: % of applicants whose letter has only the generic reason;
    - expected_false_specific: mean (1 - P) over stated specific reasons (NaN if none);
    - pct_top1_specific: % of applicants whose #1 family is stated specifically.
    """
    groups = family_groups(tax)
    sayable = groups >= 0  # sayable <=> has a coarse group (taxonomy load-time rule, C5)
    ranked, levels = slot_levels(F_ref, P, Pg, groups, tau, k)
    columns = np.where(ranked >= 0, ranked, 0)
    specific = levels == SPECIFIC
    coarse = levels == COARSE

    coarse_groups = np.zeros((len(F_ref), len(tax.coarse_groups)), dtype=bool)
    rows, slots = np.nonzero(coarse)
    coarse_groups[rows, groups[columns[rows, slots]]] = True  # one per distinct group

    n_specific = specific.sum(axis=1)
    n_stated = n_specific + coarse_groups.sum(axis=1)
    generic_only = n_stated == 0
    n_reasons = int((n_stated + generic_only).sum())
    P_specific = np.take_along_axis(P, columns, axis=1)[specific]
    return {
        "pct_reasons_specific": float(100 * n_specific.sum() / n_reasons),
        "pct_reasons_specific_sayable": float(
            100 * (specific & sayable[columns]).sum() / n_reasons
        ),
        "pct_letters_generic_only": float(100 * generic_only.mean()),
        "expected_false_specific": float((1 - P_specific).mean()) if P_specific.size else np.nan,
        "pct_top1_specific": float(100 * specific[:, 0].mean()),
    }
