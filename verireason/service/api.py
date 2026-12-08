"""The VeriReason HTTP service (ARCHITECTURE §8.1, C19; BUILD_PLAN Task 8.3).

Endpoints:
    GET  /health                       open (D-001), for container health checks
    POST /v1/letters                   X-API-Key; decision + reasons + letter, audited
    GET  /v1/letters/{letter_id}/audit X-API-Key; the stored audit row, 404 if unknown

Why the service reuses the batch code instead of having its own:
- features: the `application` path runs the SAME downcast (load.py),
  build_application_features and apply_schema as training, so ratios, the 365243 fix
  and the category lists are computed in one place (no train/serve skew, R1-08);
- reasons: engine.build_reasons, gated live by the Rashomon members (§8.1 "Startup");
- letter: writer.pipeline.produce_letter, rules-only verification (DEC-09 = C), any
  writer error -> the template letter.
The service imports no model_check, torch or transformers (tests/test_model_check.py).

Privacy (§10, CR-02): the writer only ever sees a fresh synthetic letter_ref, drawn here
(one of the two allowed callers of new_letter_ref) and stored in the audit row.
produce_letter runs the same check_no_local_id guard as generate_batch before the call.

Run:  uvicorn verireason.service.api:app --port 8000
"""

import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import openai
import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from verireason.config import load_config
from verireason.data.features import apply_schema, build_application_features, processed_dir
from verireason.data.load import downcast
from verireason.model.policy import decide
from verireason.model.train import predict_pd
from verireason.reasons.engine import (
    ModelBundle,
    build_reasons,
    load_bundle,
    new_letter_ref,
    now_utc,
)
from verireason.service.audit import connect, get_record, init_db, insert_record, letter_ref_taken
from verireason.service.auth import require_api_key
from verireason.service.cost import letter_cost_inr
from verireason.service.schemas import AuditRecord, LetterRequest, LetterResponse, Reasons
from verireason.verifier.rules import RuleContext, load_rule_context
from verireason.writer.batch import LetterClient
from verireason.writer.llm_client import REPO_ROOT, LLMClient, LLMResult, api_key_from_env
from verireason.writer.pipeline import LetterOutcome, elapsed_ms, produce_letter
from verireason.writer.prompts import PROMPT_VERSION
from verireason.writer.template import load_template

logger = logging.getLogger(__name__)
DEFAULT_CONFIG = "configs/default.yaml"


class LockedClient:
    """One LLM call at a time. LLMClient keeps per-minute throttle state that is not
    thread-safe, and FastAPI runs sync handlers in a thread pool."""

    def __init__(self, inner: LetterClient) -> None:
        self.inner = inner
        self.lock = threading.Lock()

    def generate(
        self, messages: list[dict[str, str]], cached_tokens_in: int | None = None
    ) -> LLMResult:
        with self.lock:
            return self.inner.generate(messages, cached_tokens_in)


@dataclass
class Services:
    """Everything loaded once at start-up and shared by every request."""

    cfg: dict[str, Any]
    bundle: ModelBundle
    schema: dict[str, Any]  # feature_schema.json
    lookup: pd.DataFrame  # test_features.parquet, index = str(SK_ID_CURR) (demo path)
    ctx: RuleContext
    template: dict[str, Any]
    client: LetterClient | None  # None when the writer's key is not set
    db_path: Path


def check_required_fields(required: list[str], schema: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Refuse a service.required_fields list that does not produce the model's features.

    A probe row of nulls goes through build_application_features; its columns must be
    exactly the schema's. This catches a missing field (a feature would be all-NaN at
    serving time) and an extra one, without a second copy of the feature list.
    """
    leaked = set(required) & set(cfg["features"]["protected"])
    if leaked:
        raise ValueError(f"protected fields in service.required_fields: {sorted(leaked)}")
    probe = pd.DataFrame([{name: np.nan for name in required}])
    probe.insert(0, "SK_ID_CURR", 0)
    built = set(build_application_features(probe, cfg).columns)
    expected = {feature["name"] for feature in schema["features"]}
    if built != expected:
        raise ValueError(
            "service.required_fields does not match feature_schema.json: missing "
            f"{sorted(expected - built)}, extra {sorted(built - expected)}"
        )


def make_client(cfg: dict[str, Any]) -> LetterClient | None:
    """The writer client, or None if its key is unset (llm requests then get the template)."""
    provider_cfg = cfg["writer"]["providers"][cfg["service"]["writer"]]
    try:
        key = api_key_from_env(provider_cfg)
    except RuntimeError:
        logger.warning("%s is not set: llm requests will use the template", provider_cfg["key_env"])
        return None
    return LockedClient(LLMClient(provider_cfg, cfg["writer"], key))


def load_services(cfg: dict[str, Any]) -> Services:
    """Load the model bundle, schema, lookup table, verifier and template; open the DB."""
    load_dotenv(REPO_ROOT / ".env")  # VERIREASON_API_KEYS for a local run; never printed
    bundle = load_bundle(cfg, cfg["verifier"]["taxonomy_path"], gated=cfg["service"]["gated"])
    folder = processed_dir(cfg)
    schema = json.loads((folder / "feature_schema.json").read_text(encoding="utf-8"))
    if str(schema["feature_schema_version"]) != bundle.feature_schema_version:
        raise ValueError("feature_schema.json is not the version the model was trained on")
    check_required_fields(cfg["service"]["required_fields"], schema, cfg)
    lookup = pd.read_parquet(folder / "test_features.parquet")
    lookup.index = lookup.pop("SK_ID_CURR").astype(str)
    db_path = Path(cfg["service"]["audit_db_path"])
    init_db(db_path)
    return Services(
        cfg=cfg,
        bundle=bundle,
        schema=schema,
        lookup=lookup,
        ctx=load_rule_context(cfg),
        template=load_template(cfg["writer"]["template_path"]),
        client=make_client(cfg),
        db_path=db_path,
    )


# --- Request -> one row of model features ---------------------------------------------------


def validate_application(application: dict[str, Any], services: Services) -> None:
    """422 for a protected, unknown or absent key, or text in a numeric field (§8.1).

    Protected keys are refused first and by name, so lawfulness holds at the boundary
    even when the caller sends a full application_train row.
    """
    cfg = services.cfg
    required = cfg["service"]["required_fields"]
    protected = sorted(set(application) & set(cfg["features"]["protected"]))
    if protected:
        raise HTTPException(422, f"protected attributes are not accepted: {protected}")
    unknown = sorted(set(application) - set(required))
    if unknown:
        raise HTTPException(422, f"unknown fields: {unknown}")
    absent = [name for name in required if name not in application]
    if absent:
        raise HTTPException(422, f"required fields absent (send null if unknown): {absent}")
    numeric = {f["name"] for f in services.schema["features"] if f["dtype"] != "category"}
    text_in_numeric = sorted(
        name for name in numeric & set(application) if isinstance(application[name], str)
    )
    if text_in_numeric:
        raise HTTPException(422, f"these fields must be numbers or null: {text_in_numeric}")


def features_from_application(
    application: dict[str, Any], schema: dict[str, Any], cfg: dict[str, Any]
) -> tuple[pd.DataFrame, int, int]:
    """(x, n_null_fields, n_unseen_categories) for a raw application, via the training code.

    null -> NaN ("unknown"; XGBoost's missing branch). downcast applies the raw-table
    dtype rules of data/interim, so float32 ratios come out bit-identical to training.
    SK_ID_CURR is a placeholder index: build_application_features needs one, the model
    never sees it.
    """
    row = {}
    for name, value in application.items():
        row[name] = np.nan if value is None else value
    raw = pd.DataFrame([row])
    raw.insert(0, "SK_ID_CURR", 0)
    feats = build_application_features(downcast(raw), cfg)
    x, stats = apply_schema(feats, schema)
    n_null = sum(value is None for value in application.values())
    return x, n_null, stats["n_unseen_categories"]


def features_from_applicant(applicant_id: str, services: Services) -> tuple[pd.DataFrame, int, int]:
    """(x, n_null_fields, n_unseen_categories) for a test-split applicant (demo path).

    n_null_fields counts NaN among the required fields of the stored FEATURE row, so here
    a DAYS_EMPLOYED placeholder (already NaN in features) counts as null; on the
    application path the raw 365243 does not. Audit readers should know the difference.
    """
    if applicant_id not in services.lookup.index:
        raise HTTPException(404, "unknown applicant_id")
    row = services.lookup.loc[[applicant_id]]
    x, stats = apply_schema(row, services.schema)
    required = services.cfg["service"]["required_fields"]
    n_null = int(row[required].isna().to_numpy().sum())
    return x, n_null, stats["n_unseen_categories"]


# --- Letter ---------------------------------------------------------------------------------


def fresh_letter_ref(conn: Any) -> str:
    """A new synthetic letter_ref not yet in the audit log (CR-02).

    Drawn and checked BEFORE the letter is written, because the ref is printed in the
    letter and an audit row can never be updated; a clash (about 1 in 9e9 per row) is
    redrawn once. Known, accepted race: two concurrent requests drawing the same ref both
    pass this check; the second insert then hits UNIQUE and returns a 500 (loud, never a
    silent duplicate).
    """
    ref = new_letter_ref()
    if letter_ref_taken(conn, ref):
        ref = new_letter_ref()
        if letter_ref_taken(conn, ref):
            raise RuntimeError("two letter_ref clashes in a row: check the random source")
    return ref


def write_letter(
    services: Services, r: Reasons, letter_ref: str, mode: Literal["llm", "template"]
) -> LetterOutcome:
    """produce_letter, plus the two service-only fallbacks to the template (C13):
    no writer key configured ("writer_unavailable"), and an API error the client
    raises instead of returning, e.g. a 401 ("api_error"). Errors the client returns
    (timeout, malformed, rate_limited, server_error) are already handled by the pipeline.
    """
    cfg, ctx, template = services.cfg, services.ctx, services.template
    if mode == "llm" and services.client is None:
        outcome = produce_letter(r, letter_ref, "template", cfg, ctx, template)
        return outcome.model_copy(update={"fallback_reason": "writer_unavailable"})
    try:
        return produce_letter(r, letter_ref, mode, cfg, ctx, template, services.client)
    except openai.APIError as err:
        logger.warning("writer API error %s: using the template", type(err).__name__)
        outcome = produce_letter(r, letter_ref, "template", cfg, ctx, template)
        return outcome.model_copy(update={"fallback_reason": "api_error"})


def audit_record(
    services: Services,
    key_id: str,
    req: LetterRequest,
    request_ref: str,
    pd_value: float,
    counts: tuple[int, int],
    r: Reasons | None,
    letter_ref: str | None,
    outcome: LetterOutcome | None,
    timings: dict[str, float],
) -> AuditRecord:
    """The audit row for one request; r, letter_ref and outcome are None for an approval."""
    bundle, cfg = services.bundle, services.cfg
    llm = outcome.llm_output if outcome else None
    verdict = outcome.verdict if outcome else None
    cost = None
    if llm is not None:
        pricing = cfg["pricing"]
        writer_pricing = pricing[cfg["service"]["writer"]]
        cost = letter_cost_inr(llm.tokens_in, llm.tokens_out, writer_pricing, pricing)
    provenance = r.provenance if r else None
    return AuditRecord(
        letter_id=str(uuid.uuid4()),
        created_at=now_utc(),
        client_key_id=key_id,
        request_ref=request_ref,
        letter_ref=letter_ref,
        applicant_id=req.applicant_id,
        mode=req.mode,
        n_null_fields=counts[0],
        n_unseen_categories=counts[1],
        decision="reject" if r else "approve",
        pd=pd_value,
        threshold=bundle.threshold,
        model_version=bundle.model_version,
        model_sha256=bundle.model_sha256,
        rashomon_set_version=provenance.rashomon_set_version if provenance else None,
        taxonomy_version=bundle.tax.version,
        taxonomy_sha256=bundle.taxonomy_sha256,
        feature_schema_version=bundle.feature_schema_version,
        shap_sha256=provenance.shap_sha256 if provenance else None,
        tau=provenance.tau if provenance else None,
        reasons_json=r.model_dump_json() if r else None,
        writer_model=llm.model_id if llm else None,
        prompt_version=PROMPT_VERSION if llm else None,
        llm_output_json=llm.model_dump_json() if llm else None,
        verdict_json=verdict.model_dump_json() if verdict else None,
        verifier_passed=verdict.passed if verdict else None,
        failed_checks=verdict.failed_checks if verdict else None,
        path_used=outcome.path_used if outcome else None,
        fallback_reason=outcome.fallback_reason if outcome else None,
        final_letter=outcome.final_letter.letter_text if outcome else None,
        language=outcome.final_letter.language if outcome else None,
        latency_ms_total=timings["total"],
        latency_ms_reasons=timings["reasons"],
        latency_ms_writer=outcome.timings_ms.get("llm") if outcome else None,
        latency_ms_verifier=outcome.timings_ms.get("verify") if outcome else None,
        tokens_in=llm.tokens_in if llm else None,
        tokens_out=llm.tokens_out if llm else None,
        cost_inr=cost,
    )


def handle_letter(services: Services, req: LetterRequest, key_id: str) -> LetterResponse:
    """Features -> decision -> reasons -> letter -> audit row (one SQLite connection)."""
    start = time.perf_counter()
    if req.application is not None:
        validate_application(req.application, services)
        x, n_null, n_unseen = features_from_application(
            req.application, services.schema, services.cfg
        )
    else:
        x, n_null, n_unseen = features_from_applicant(req.applicant_id, services)
    request_ref = req.request_ref or str(uuid.uuid4())

    bundle = services.bundle
    pd_value = float(predict_pd(bundle.booster, x)[0])
    r = None
    if decide(np.array([pd_value]), bundle.threshold)[0]:
        # C11: the reasons' request_ref is the applicant_id when given. It is local only.
        reasons_ref = req.applicant_id or request_ref
        r = build_reasons(reasons_ref, req.applicant_id, x, bundle, bundle.tax, services.cfg)
    timings = {"reasons": elapsed_ms(start)}

    conn = connect(services.db_path)
    try:
        letter_ref = outcome = None
        if r is not None:
            letter_ref = fresh_letter_ref(conn)
            outcome = write_letter(services, r, letter_ref, req.mode)
        timings["total"] = elapsed_ms(start)
        rec = audit_record(
            services=services,
            key_id=key_id,
            req=req,
            request_ref=request_ref,
            pd_value=pd_value,
            counts=(n_null, n_unseen),
            r=r,
            letter_ref=letter_ref,
            outcome=outcome,
            timings=timings,
        )
        insert_record(conn, rec)
    finally:
        conn.close()

    if outcome is None:
        return LetterResponse(
            letter_id=None,
            decision="approve",
            final_letter=None,
            path_used=None,
            fallback_reason=None,
            verdict=None,
            reasons=None,
        )
    return LetterResponse(
        letter_id=rec.letter_id,
        decision="reject",
        final_letter=outcome.final_letter.letter_text,
        path_used=outcome.path_used,
        fallback_reason=outcome.fallback_reason,
        verdict=outcome.verdict,
        reasons=r.stated,
    )


def create_app(services: Services | None = None, config_path: str = DEFAULT_CONFIG) -> FastAPI:
    """The FastAPI app. Tests pass ready-made Services; uvicorn loads them at start-up.

    Loading happens in the lifespan hook, not at import, so importing this module (the
    import-graph test, uvicorn's worker) never touches the artefacts.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or load_services(load_config(config_path))
        yield

    # No /docs, /redoc or /openapi.json: they would expose the request schema without a
    # key, and D-001 allows only /health to be open (review R1-02).
    app = FastAPI(
        title="VeriReason",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        """422 without echoing the caller's values: FastAPI's default body includes each
        bad input, which crashes on NaN/Infinity (not valid JSON) and would reflect
        applicant data back (review R1-05)."""
        errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    def get_services(request: Request) -> Services:
        return request.app.state.services

    # Dependency injection: FastAPI calls these before each handler. Auth comes first in
    # every protected handler, so an unauthenticated caller gets 401 before any validation.
    ClientKeyId = Annotated[str, Depends(require_api_key)]
    LoadedServices = Annotated[Services, Depends(get_services)]

    @app.get("/health")
    def health(s: LoadedServices) -> dict[str, str]:
        return {
            "status": "ok",
            "model_version": s.bundle.model_version,
            "taxonomy_version": s.bundle.tax.version,
        }

    # Plain `def` handlers: FastAPI runs them in a thread pool, so the blocking XGBoost
    # and LLM calls never stall the event loop.
    @app.post("/v1/letters")
    def post_letter(key_id: ClientKeyId, s: LoadedServices, req: LetterRequest) -> LetterResponse:
        return handle_letter(s, req, key_id)

    @app.get("/v1/letters/{letter_id}/audit")
    def get_audit(key_id: ClientKeyId, s: LoadedServices, letter_id: str) -> AuditRecord:
        conn = connect(s.db_path)
        try:
            rec = get_record(conn, letter_id)
        finally:
            conn.close()
        if rec is None:
            raise HTTPException(404, "unknown letter_id")
        return rec

    return app


app = create_app()
