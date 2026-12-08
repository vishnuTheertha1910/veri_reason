"""Read-only ops dashboard (Step 9, D-015). Run: streamlit run verireason/dashboard/app.py

Why this file exists: examiners and the lender's ops team should see the headline numbers,
one applicant's reasons and letter, and the stability table without reading JSON. It only
reads files that earlier steps wrote; it never writes and never calls an LLM.
Privacy (ARCHITECTURE section 10): the applicant view shows only the synthetic letter_ref,
never SK_ID_CURR (applicant_id) and never a raw protected field.
"""

import hmac
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from verireason.config import load_config
from verireason.verifier.verify import letters_folders, read_jsonl_rows
from verireason.writer.batch import current_reasons_path, read_reasons

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
BASELINE = REPO_ROOT / "results" / "model" / "baseline.json"
STABILITY_DIR = REPO_ROOT / "results" / "stability"
LETTER_WRITER = "groq"  # D-014: Groq is the primary writer; Gemini is dev-only
VERDICT_FILE = "verdicts-v-prov.jsonl"  # provisional, rules-only (the frozen one is not run yet)
PASSWORD_VAR = "VERIREASON_DASHBOARD_PASSWORD"


def password_ok(entered: str, expected: str | None) -> bool:
    """Fail closed: no configured password means nobody gets in (D-001).

    hmac.compare_digest compares in constant time, so timing does not leak the password.
    """
    if not expected:
        return False
    return hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8"))


def load_results() -> dict[str, Any]:
    """Headline numbers, each read from its own file (the caller labels the source)."""
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    summary = json.loads((STABILITY_DIR / "summary.json").read_text(encoding="utf-8"))
    return {"baseline": baseline, "summary": summary}


def load_stability() -> dict[str, pd.DataFrame]:
    """The per-family instability table and the tau trade-off table."""
    return {
        "family": pd.read_csv(STABILITY_DIR / "family_instability.csv"),
        "tau": pd.read_csv(STABILITY_DIR / "tau_tradeoff.csv"),
    }


def applicant_index(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """letter_ref -> {reasons, letter row, verdict row} for the Groq eval letters.

    The key is the synthetic letter_ref. applicant_id is used here only to join the three
    files and is dropped by applicant_view().
    """
    reasons = read_reasons(current_reasons_path(cfg))
    folder = letters_folders(cfg)[LETTER_WRITER]
    verdicts = {r["letter_id"]: r for r in read_jsonl_rows(folder / VERDICT_FILE)}
    index = {}
    for row in read_jsonl_rows(folder / "letters.jsonl"):
        if row["letter"] is None or row["letter_id"] not in verdicts:
            continue
        index[row["letter_ref"]] = {
            "reasons": reasons[row["applicant_id"]],
            "letter": row,
            "verdict": verdicts[row["letter_id"]]["verdict"],
        }
    return index


def applicant_view(entry: dict[str, Any]) -> dict[str, Any]:
    """The display-safe fields for one applicant. No SK_ID_CURR, no protected fields."""
    r = entry["reasons"]
    return {
        "letter_ref": entry["letter"]["letter_ref"],
        "pd": r.pd,
        "threshold": r.threshold,
        "stated": [
            {"reason": s.label_en, "level": s.level, "stability": s.stability} for s in r.stated
        ],
        "dropped": list(r.dropped_unstable),
        "letter_text": entry["letter"]["letter"]["letter_text"],
        "rules_passed": entry["verdict"]["passed"],
        "rules_failed": entry["verdict"]["failed_checks"],
    }


def gate() -> None:
    """Block the page until the right password is entered; stop if none is configured."""
    load_dotenv(override=True)
    expected = os.environ.get(PASSWORD_VAR)
    if not expected:
        st.error(f"{PASSWORD_VAR} is not set. The dashboard will not start without it.")
        st.stop()
    if st.session_state.get("authed"):
        return
    entered = st.text_input("Password", type="password")
    if entered and password_ok(entered, expected):
        st.session_state["authed"] = True
        st.rerun()
    if entered:
        st.error("Wrong password.")
    st.stop()


def show_results() -> None:
    data = load_results()
    test = data["baseline"]["test"]
    lo, hi = data["baseline"]["test_auc_ci"]
    st.subheader("Model")
    st.caption("Source: results/model/baseline.json")
    st.write(f"Test AUC: {test['auc']:.3f} (95% CI {lo:.3f} to {hi:.3f}), n = {test['n']}")
    st.write(f"Rejection threshold (PD): {data['baseline']['threshold']:.4f}")
    st.write(f"Default rate among approved: {test['default_rate_approved']:.3f}")
    st.write(f"Default rate among rejected: {test['default_rate_rejected']:.3f}")
    s = data["summary"]
    st.subheader(f"Reason stability at tau = {s['tau']}")
    st.caption("Source: results/stability/summary.json")
    st.write(
        f"U (any of top {s['top_k']} reasons unstable): {s['U']:.3f}, "
        f"95% CI {s['U_ci'][0]:.3f} to {s['U_ci'][1]:.3f}"
    )
    st.write(
        f"U1 (top reason unstable): {s['U1']:.4f}, "
        f"95% CI {s['U1_ci'][0]:.4f} to {s['U1_ci'][1]:.4f}"
    )
    st.write(
        f"Rejected by all {s['n_models']} models: {s['multiplicity']['pct_rejected_by_all']:.1f}%"
    )
    st.write(f"Approved by at least one model: {s['multiplicity']['pct_approved_by_any']:.1f}%")
    st.caption("Source: results/stability/tau_tradeoff.png")
    st.image(str(STABILITY_DIR / "tau_tradeoff.png"))


def show_applicant() -> None:
    index = applicant_index(load_config(CONFIG_PATH))
    ref = st.selectbox("letter_ref (Groq eval letters)", sorted(index))
    view = applicant_view(index[ref])
    st.write(f"PD {view['pd']:.3f} versus threshold {view['threshold']:.3f}")
    st.write("Stated reasons")
    st.table(pd.DataFrame(view["stated"]))
    st.write(
        "Dropped reasons (failed the stability gate): " + (", ".join(view["dropped"]) or "none")
    )
    st.write("Letter")
    st.text(view["letter_text"])
    verdict = "passed" if view["rules_passed"] else "failed: " + ", ".join(view["rules_failed"])
    st.write(f"Rules-only verdict (provisional v-prov, no model check): {verdict}")


def show_stability() -> None:
    tables = load_stability()
    st.caption("Source: results/stability/family_instability.csv")
    st.dataframe(tables["family"])
    st.caption("Source: results/stability/tau_tradeoff.csv")
    st.dataframe(tables["tau"])


def main() -> None:
    st.title("VeriReason ops dashboard")
    gate()
    view = st.sidebar.radio("View", ["Results", "Applicant", "Stability"])
    if view == "Results":
        show_results()
    elif view == "Applicant":
        show_applicant()
    else:
        show_stability()


if __name__ == "__main__":
    main()
