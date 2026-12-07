"""The reason, provenance, writer-input and letter schemas (ARCHITECTURE C11, C12).

Why two reason objects:
- `Reasons` (= reasons.json) is the internal, auditable record. It keeps the PD, the
  threshold, each family's SHAP value and the provenance hashes, so a letter can be traced
  back to the exact model, taxonomy and SHAP row it came from.
- `WriterInput` is the letter-safe subset the LLM sees. It has no float field at all (no
  PD, no SHAP, no raw values): a number the writer never sees is a number it cannot leak
  into the letter (verifier rule R5).

Why Pydantic with extra="forbid": these objects cross process boundaries (JSONL files,
the API, the LLM prompt). A misspelt or extra key, such as a stray "pd" in a writer
reason, becomes an error instead of being silently kept or dropped.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

ReasonLevel = Literal["specific", "coarse", "generic"]


class StatedReason(BaseModel):
    """One reason as stated in a letter, plus the audit facts behind it (C11)."""

    model_config = ConfigDict(extra="forbid")
    reason_id: str  # family id, coarse group id, or "generic"
    level: ReasonLevel
    source_family: str  # family the reference model ranked (for audit)
    ref_rank: int  # 1..k in the reference model's positive ranking
    family_shap: float  # log-odds contribution, reference model
    stability: float | None  # P[i, source_family]; None until the gate exists (Task 4.4)
    group_stability: float | None  # P of the coarse group, when level == "coarse"
    label_en: str  # wording allowed in the letter
    allowed_tips: list[str]  # only when level == "specific" and the family is sayable
    # The taxonomy aliases frozen when this record was made. NOT the verifier's list: the
    # verifier reads configs/taxonomy.yaml + configs/verifier_aliases.yaml (D-009, Step 6
    # review R1-10), so never display this field as "what the verifier accepts".
    aliases: list[str]


class Provenance(BaseModel):
    """Everything needed to reproduce, or challenge, one reasons.json (C11, §9)."""

    model_config = ConfigDict(extra="forbid")
    model_version: str  # the reference model's artefact tag, e.g. "ref-v1-<git7>"
    model_sha256: str
    rashomon_set_version: str
    n_models: int
    tau: float
    top_k: int
    taxonomy_version: str
    taxonomy_sha256: str
    feature_schema_version: str
    shap_sha256: str  # artifacts.sha256_array of this applicant's contribs row
    engine_version: str  # verireason.__version__
    created_at: str  # ISO-8601 UTC

    @model_validator(mode="after")
    def gated_fields_agree(self) -> "Provenance":
        """Ungated <=> no Rashomon set, tau 0 and one model (Step 3 review R1-08).

        Without this, a gated record could ship with the ungated placeholders, or the
        reverse, and the audit log would misdescribe how the reasons were chosen.
        """
        ungated = self.rashomon_set_version == "none"
        if ungated != (self.tau == 0.0 and self.n_models == 1):
            raise ValueError(
                "provenance is inconsistent: rashomon_set_version 'none' requires tau 0.0 "
                "and n_models 1, and a real set requires a gate (tau > 0 or n_models > 1)"
            )
        return self


class Reasons(BaseModel):
    """reasons.json: the internal record for one rejected applicant (C11)."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1.0"]
    request_ref: str  # applicant_id if given, else the caller's ref or a generated uuid
    applicant_id: str | None
    decision: Literal["reject"]
    pd: float
    threshold: float
    stated: list[StatedReason]  # ordered; 1..k items (generic if nothing else)
    dropped_unstable: list[str]  # families that failed the gate (audit only, never in letter)
    letter_numbers_allowed: list[str]
    provenance: Provenance


class WriterReason(BaseModel):
    """One reason as the writer sees it: wording only, no numbers (C11 `reasons` item).

    A typed model rather than the architecture's plain dict, so that "no float reaches
    the writer" is checked by the type itself; the JSON has the same four keys.
    """

    model_config = ConfigDict(extra="forbid")
    reason_id: str
    level: ReasonLevel
    label: str
    allowed_tips: list[str]


class WriterInput(BaseModel):
    """The letter-safe subset of Reasons that the LLM sees (C11). No float field."""

    model_config = ConfigDict(extra="forbid")
    application_ref: str
    reasons: list[WriterReason]  # in stated order
    numbers_allowed: list[str]
    lender_name: str  # placeholder from configs (letter.lender_name)
    grievance_contact: str  # placeholder from configs (letter.grievance_contact)
    language: Literal["en"]  # widened only if DEC-11 = A/B, in Task 5.6 (R1-13)


class Letter(BaseModel):
    """A letter from either the template or an LLM writer: the same shape for both (C12)."""

    model_config = ConfigDict(extra="forbid")
    letter_text: str
    families_cited: list[str]  # reason_ids the letter claims to cite
    language: Literal["en"]


class CheckResult(BaseModel):
    """The outcome of one verifier rule on one letter (C14)."""

    model_config = ConfigDict(extra="forbid")
    name: str  # the rule's function name, e.g. "missing_reason"
    passed: bool
    detail: str  # human-readable evidence, e.g. the offending span; "" when passed


class ModelCheckResult(BaseModel):
    """The outcome of the offline model check on one letter (C15, DEC-09 = C).

    Defined here, not in verifier/model_check.py, so that Verdict (which the service
    stores) can hold one without the service ever importing the model-check module.
    """

    model_config = ConfigDict(extra="forbid")
    checker: str  # e.g. "minicheck-flan-t5-large"
    passed: bool
    min_support_prob: float  # 1.0 when the letter has no claim sentence
    unsupported_sentences: list[str]
    latency_ms: float


class Verdict(BaseModel):
    """Everything the verifier decided about one letter (C16).

    model_check is None and model_check_skipped is True in the service (rules only,
    DEC-09 = C) and in any offline run that did not ask for the model check.
    """

    model_config = ConfigDict(extra="forbid")
    passed: bool
    failed_checks: list[str]  # rule names, plus "model_check" if it failed
    checks: list[CheckResult]
    model_check: ModelCheckResult | None
    model_check_skipped: bool
    verifier_version: str
