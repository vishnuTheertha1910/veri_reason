"""Load the YAML config and fingerprint it.

Why this module exists: brief §6 says every number lives in `configs/*.yaml`, so the code
needs exactly one place that reads YAML. The same config must run on Windows and on Colab
(where data lives on Google Drive), so two env vars may override the data and artifact
folders without editing the file.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

# env var name -> key inside cfg["paths"] that it overrides (ARCHITECTURE §9)
PATH_OVERRIDES = {
    "VERIREASON_DATA_DIR": "data_dir",
    "VERIREASON_ARTIFACT_DIR": "artifact_dir",
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config and apply the path overrides from the environment.

    An env var that is unset or empty leaves the YAML value alone, so an empty line in
    `.env` (copied from `.env.example`) does not wipe the default path.
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for env_name, key in PATH_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            cfg["paths"][key] = value
    return cfg


def config_sha256(cfg: dict[str, Any]) -> str:
    """Return a stable sha256 of the config's settings, for artefact manifests.

    `paths` is left out on purpose: the same experiment run locally and on Colab has
    different folders but identical settings, and should get the same fingerprint.
    Keys are sorted so that YAML key order does not change the hash.
    """
    settings = {key: value for key, value in cfg.items() if key != "paths"}
    text = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
