"""Step 9 dashboard tests: the password gate, the file loaders and applicant privacy."""

from pathlib import Path

import pytest
from fixtures.dashboard_world import APPLICANT_ID, LETTER_REF, write_fake_artifacts

from verireason.config import load_config
from verireason.dashboard import app

CONFIG = Path(app.CONFIG_PATH)


def test_gate_refuses_when_unset_or_wrong_and_accepts_right() -> None:
    assert not app.password_ok("anything", None)
    assert not app.password_ok("", "")
    assert not app.password_ok("wrong", "right")
    assert app.password_ok("right", "right")


def test_loaders_return_expected_keys() -> None:
    results = app.load_results()
    assert {"auc", "n"} <= set(results["baseline"]["test"])
    assert {"U", "U_ci", "U1", "U1_ci", "tau", "multiplicity"} <= set(results["summary"])
    tables = app.load_stability()
    assert "family" in tables["family"].columns
    assert "tau" in tables["tau"].columns


def test_applicant_view_never_returns_applicant_id(tmp_path: Path) -> None:
    """Runs in CI: uses a fake artifacts tree, because artifacts/ is git-ignored."""
    cfg = write_fake_artifacts(tmp_path)
    index = app.applicant_index(cfg)
    assert list(index) == [LETTER_REF]
    view = app.applicant_view(index[LETTER_REF])
    assert "applicant_id" not in view
    assert APPLICANT_ID not in repr(view)
    assert view["letter_ref"] == LETTER_REF
    assert view["dropped"] == ["employment_stability"]


@pytest.mark.data
def test_applicant_view_real_artifacts() -> None:
    """Same privacy check on the real Groq letters (local only: needs artifacts/)."""
    index = app.applicant_index(load_config(CONFIG))
    ref = sorted(index)[0]
    view = app.applicant_view(index[ref])
    assert index[ref]["reasons"].applicant_id not in repr(view).replace(ref, "")


@pytest.mark.parametrize("name", ["tau_tradeoff.png"])
def test_tau_image_exists(name: str) -> None:
    assert (app.STABILITY_DIR / name).exists()
