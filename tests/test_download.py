"""Tests for verireason.data.download that need no network or Kaggle credentials.

The real download is a manual check recorded in the step report (ARCHITECTURE C1).
"""

import hashlib
import json
import subprocess
import zipfile

import pytest

from verireason.artifacts import sha256_file
from verireason.data import download as dl

RULES_URL = "https://www.kaggle.com/competitions/home-credit-default-risk/rules"
SENTINEL_TIME = "2000-01-01T00:00:00+00:00"


def make_cfg(tmp_path, files):
    return {
        "paths": {"data_dir": str(tmp_path)},
        "data": {
            "kaggle_competition": "home-credit-default-risk",
            "rules_url": RULES_URL,
            "files": files,
        },
    }


def fake_fetch(competition, name, raw_dir, rules_url):
    """Stands in for the Kaggle CLI: writes a small CSV with known content."""
    # Bytes, not text: text mode on Windows would write CRLF and change the hash.
    (raw_dir / name).write_bytes(f"col\n{name}\n".encode())


def test_manifest_lists_bytes_and_sha256(tmp_path):
    (tmp_path / "a.csv").write_bytes(b"x,y\n1,2\n")
    manifest_path = dl.write_manifest(tmp_path, "a.csv")

    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_path.name == "MANIFEST.json"
    assert len(entries) == 1
    entry = entries[0]
    assert entry["file"] == "a.csv"
    assert entry["bytes"] == 8
    # sha256 of b"x,y\n1,2\n", computed independently with hashlib
    assert entry["sha256"] == "81bf9fa83c6f7f151bd491a98cd7d933de3965289e3ebd77c6c425f7eaa16392"
    assert entry["downloaded_at"]


def test_download_fetches_missing_files_and_writes_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "fetch_file", fake_fetch)
    dl.download(make_cfg(tmp_path, ["a.csv", "b.csv"]))

    raw_dir = tmp_path / "raw"
    entries = dl.read_manifest(raw_dir)
    assert set(entries) == {"a.csv", "b.csv"}
    assert entries["a.csv"]["sha256"] == sha256_file(raw_dir / "a.csv")


def test_rerun_skips_existing_files_and_keeps_timestamp(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "fetch_file", fake_fetch)
    cfg = make_cfg(tmp_path, ["a.csv"])
    dl.download(cfg)

    # Plant a sentinel timestamp: both runs finish within one second, so comparing two
    # real timestamps could not tell "kept" from "restamped" (review R1-02, M1).
    raw_dir = tmp_path / "raw"
    manifest_path = raw_dir / "MANIFEST.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries[0]["downloaded_at"] = SENTINEL_TIME
    manifest_path.write_text(json.dumps(entries), encoding="utf-8")

    def must_not_fetch(*args):
        raise AssertionError("an existing file was downloaded again")

    monkeypatch.setattr(dl, "fetch_file", must_not_fetch)
    dl.download(cfg)
    assert dl.read_manifest(raw_dir)["a.csv"]["downloaded_at"] == SENTINEL_TIME


def test_present_file_without_manifest_entry_is_refetched(tmp_path, monkeypatch):
    """A file on disk that the manifest does not know may be partial (review R1-01)."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "a.csv").write_text("col\n", encoding="utf-8")  # truncated leftover
    (raw_dir / "a.csv.zip").write_bytes(b"half a zip")  # leftover from a cut download
    (raw_dir / "a.csv.part").write_bytes(b"col\n")  # leftover from a cut extraction
    fetched = []

    def recording_fetch(competition, name, raw_dir, rules_url):
        fetched.append(name)
        fake_fetch(competition, name, raw_dir, rules_url)

    monkeypatch.setattr(dl, "fetch_file", recording_fetch)
    dl.download(make_cfg(tmp_path, ["a.csv"]))

    assert fetched == ["a.csv"]
    assert not (raw_dir / "a.csv.zip").exists()
    assert not (raw_dir / "a.csv.part").exists()
    full = b"col\na.csv\n"
    assert dl.read_manifest(raw_dir)["a.csv"]["sha256"] == hashlib.sha256(full).hexdigest()


def test_manifest_written_after_each_fetch(tmp_path, monkeypatch):
    """If the 2nd fetch fails, the 1st file is already recorded as complete."""

    def fetch_then_fail(competition, name, raw_dir, rules_url):
        if name == "b.csv":
            (raw_dir / name).write_text("partial", encoding="utf-8")
            raise dl.DownloadError("network dropped")
        fake_fetch(competition, name, raw_dir, rules_url)

    monkeypatch.setattr(dl, "fetch_file", fetch_then_fail)
    with pytest.raises(dl.DownloadError):
        dl.download(make_cfg(tmp_path, ["a.csv", "b.csv"]))

    assert set(dl.read_manifest(tmp_path / "raw")) == {"a.csv"}


def test_drifted_file_is_not_reblessed_when_another_file_is_fetched(tmp_path, monkeypatch):
    """a.csv missing + b.csv drifted: fetching a must not record b's bad hash (R2-01)."""
    monkeypatch.setattr(dl, "fetch_file", fake_fetch)
    cfg = make_cfg(tmp_path, ["a.csv", "b.csv"])
    dl.download(cfg)
    raw_dir = tmp_path / "raw"
    good_b_hash = dl.read_manifest(raw_dir)["b.csv"]["sha256"]

    (raw_dir / "a.csv").unlink()
    (raw_dir / "b.csv").write_bytes(b"opened and saved in Excel\n")

    with pytest.raises(dl.DownloadError, match="Checksum mismatch for b.csv"):
        dl.download(cfg)
    assert dl.read_manifest(raw_dir)["b.csv"]["sha256"] == good_b_hash

    # The natural reaction to an error is to re-run: it must still refuse b.csv.
    with pytest.raises(dl.DownloadError, match="Checksum mismatch for b.csv"):
        dl.download(cfg)


def test_stray_csv_is_never_recorded(tmp_path, monkeypatch):
    """Only files named in the config enter the manifest (R2-01 point ii)."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "stray.csv").write_bytes(b"not ours\n")
    monkeypatch.setattr(dl, "fetch_file", fake_fetch)
    dl.download(make_cfg(tmp_path, ["a.csv"]))
    assert set(dl.read_manifest(raw_dir)) == {"a.csv"}


def test_rerun_detects_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "fetch_file", fake_fetch)
    cfg = make_cfg(tmp_path, ["a.csv"])
    dl.download(cfg)

    (tmp_path / "raw" / "a.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(dl.DownloadError, match="Checksum mismatch"):
        dl.download(cfg)


def test_403_message_points_to_rules_page():
    message = dl.explain_kaggle_error("403 Client Error: Forbidden for url: ...", RULES_URL)
    assert "accept the competition rules" in message.lower()
    assert RULES_URL in message


def test_auth_message_points_to_token():
    # First line of the real kaggle 2.2.5 output without credentials (Step 0 run).
    message = dl.explain_kaggle_error("Authentication required to call the Kaggle API.", RULES_URL)
    assert "kaggle.json" in message
    assert "KAGGLE_API_TOKEN" in message


def test_other_errors_pass_through():
    assert "boom" in dl.explain_kaggle_error("boom", RULES_URL)


def test_unzip_extracts_and_removes_zip(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.csv.zip", "w") as zf:
        zf.writestr("a.csv", "col\n1\n")
    dl.unzip_if_needed(tmp_path, "a.csv")
    assert (tmp_path / "a.csv").read_text() == "col\n1\n"
    assert not (tmp_path / "a.csv.zip").exists()


def test_unzip_rejects_zip_without_expected_member(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.csv.zip", "w") as zf:
        zf.writestr("other.csv", "x\n")
    with pytest.raises(dl.DownloadError, match="does not contain"):
        dl.unzip_if_needed(tmp_path, "a.csv")


def test_bad_zip_raises_download_error(tmp_path):
    (tmp_path / "a.csv.zip").write_bytes(b"not a zip at all")
    with pytest.raises(dl.DownloadError, match="corrupt"):
        dl.unzip_if_needed(tmp_path, "a.csv")


def test_interrupted_unzip_leaves_no_final_file(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "a.csv.zip", "w") as zf:
        zf.writestr("a.csv", "col\n1\n")

    def cut_off(src, dst):
        dst.write(b"col\n")
        raise KeyboardInterrupt  # e.g. Ctrl-C or a Colab disconnect mid-extraction

    monkeypatch.setattr(dl.shutil, "copyfileobj", cut_off)
    with pytest.raises(KeyboardInterrupt):
        dl.unzip_if_needed(tmp_path, "a.csv")
    assert not (tmp_path / "a.csv").exists()


# --- fetch_file: the Kaggle CLI boundary, with subprocess.run faked (review R1-02) ---


@pytest.fixture
def kaggle_installed(monkeypatch):
    """CI installs only [dev], so pretend the kaggle package is importable."""
    monkeypatch.setattr(dl.importlib.util, "find_spec", lambda name: object())


def test_fetch_file_builds_command_and_unzips(tmp_path, monkeypatch, kaggle_installed):
    calls = []

    def fake_run(command, capture_output, text):
        calls.append(command)
        with zipfile.ZipFile(tmp_path / "a.csv.zip", "w") as zf:
            zf.writestr("a.csv", "col\n1\n")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(dl.subprocess, "run", fake_run)
    dl.fetch_file("home-credit-default-risk", "a.csv", tmp_path, RULES_URL)

    command = calls[0]
    assert command[1:3] == ["-m", "kaggle"]
    assert command[command.index("-c") + 1] == "home-credit-default-risk"
    assert command[command.index("-f") + 1] == "a.csv"
    assert command[command.index("-p") + 1] == str(tmp_path)
    assert (tmp_path / "a.csv").read_text() == "col\n1\n"
    assert not (tmp_path / "a.csv.zip").exists()


def test_fetch_file_raises_on_nonzero_exit(tmp_path, monkeypatch, kaggle_installed):
    def fake_run(command, capture_output, text):
        return subprocess.CompletedProcess(command, 1, "", "403 - Forbidden")

    monkeypatch.setattr(dl.subprocess, "run", fake_run)
    with pytest.raises(dl.DownloadError, match="(?i)accept the competition rules"):
        dl.fetch_file("home-credit-default-risk", "a.csv", tmp_path, RULES_URL)


def test_fetch_file_raises_if_file_missing_after_success(tmp_path, monkeypatch, kaggle_installed):
    def fake_run(command, capture_output, text):
        return subprocess.CompletedProcess(command, 0, "", "")  # exit 0, but no file

    monkeypatch.setattr(dl.subprocess, "run", fake_run)
    with pytest.raises(dl.DownloadError, match="is not in"):
        dl.fetch_file("home-credit-default-risk", "a.csv", tmp_path, RULES_URL)
