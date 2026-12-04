"""Hashing and manifests for every artefact folder (ARCHITECTURE §3, §9).

Why this module exists: "every letter traced to model version" needs a fingerprint for
every file a result was built from. One hashing helper lives here, and every writer (raw
download, interim Parquet, models) uses it, so the hashes are always computed the same way.
"""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from verireason.config import config_sha256

HASH_CHUNK_BYTES = 1 << 20  # read 1 MiB at a time so a 690 MB CSV never sits in RAM
REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    """Hash a file in chunks (the largest raw file is ~690 MB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(values: np.ndarray, decimals: int) -> str:
    """Fingerprint of a stored numeric array, e.g. one applicant's SHAP row (C11 shap_sha256).

    It proves "this record was built from exactly this stored row". It is NOT a
    cross-machine reproducibility check: rounding to `decimals` (then float32) removes
    -0.0 and sub-10**-decimals representation differences of this row, but noise that
    crosses a rounding boundary still changes the hash (review R1-03 measured 62% of rows
    changing under 1-ulp noise on every value). To verify a recomputation, compare the
    contributions with np.allclose (e.g. atol=1e-5), not the hashes.
    Adding 0.0 turns -0.0 into 0.0: equal numbers with different bytes.
    """
    rounded = np.round(np.asarray(values, dtype=np.float64), decimals) + 0.0
    data = np.ascontiguousarray(rounded.astype(np.float32))
    return hashlib.sha256(data.tobytes()).hexdigest()


def git_sha() -> str:
    """The commit the code ran from, or "unknown" outside a git checkout (e.g. a zip copy)
    or where the git binary is absent (e.g. a slim Docker image, review R1-09)."""
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
        )
    except FileNotFoundError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def make_tag(kind: str, version_number: int) -> str:
    """Artefact folder name `<kind>-v<n>-<git7>` (ARCHITECTURE §9)."""
    return f"{kind}-v{version_number}-{git_sha()[:7]}"


def write_manifest(
    folder: Path, cfg: dict[str, Any], inputs: dict[str, Path], extra: dict[str, Any]
) -> Path:
    """Write folder/manifest.json: what produced this folder, from which exact inputs.

    The fixed fields follow ARCHITECTURE §9 (tag, created_at, git_sha, config_sha256,
    inputs as {name: sha256}, seed, python, xgboost_version, platform); `extra` adds the
    folder-specific results (for the reference model: params, AUCs, fit time, RSS).
    """
    manifest = {
        "tag": folder.name,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "config_sha256": config_sha256(cfg),
        "inputs": {name: sha256_file(path) for name, path in inputs.items()},
        "seed": cfg["seed"],
        "python": sys.version.split()[0],
        "xgboost_version": version("xgboost"),
        "platform": platform.platform(),
    }
    manifest.update(extra)
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def update_current(cfg: dict[str, Any], key: str, tag: str) -> Path:
    """Record in artifacts/CURRENT.json which tag later steps load for `key`."""
    path = Path(cfg["paths"]["artifact_dir"]) / "CURRENT.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current[key] = tag
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
