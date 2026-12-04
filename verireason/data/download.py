"""Download the Home Credit files from Kaggle and record their sha256 (DATA_PLAN §1.4).

Why one file at a time: the full competition archive has 10 files (~2.7 GB unzipped); we
use 5 (DATA_PLAN §1.1), so `-f <file>` saves time and disk.
Why a manifest: every later artefact points back to the exact raw bytes it came from,
and a re-run proves the local files are still the ones we downloaded.

Run:  python -m verireason.data.download --config configs/default.yaml
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from verireason.config import load_config

MANIFEST_NAME = "MANIFEST.json"
HASH_CHUNK_BYTES = 1 << 20  # read 1 MiB at a time so a 690 MB CSV never sits in RAM


class DownloadError(RuntimeError):
    """A download, unzip or checksum step failed; the message says what to do."""


def sha256_of(path: Path) -> str:
    """Hash a file in chunks (the largest raw file is ~690 MB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(raw_dir: Path) -> dict[str, dict[str, Any]]:
    """Return the existing manifest as {file name: entry}, or {} if there is none yet."""
    manifest_path = raw_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return {}
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {entry["file"]: entry for entry in entries}


def write_manifest(raw_dir: Path, name: str) -> Path:
    """Record the file `name`, just fetched, in MANIFEST.json as {file, bytes, sha256,
    downloaded_at}.

    Only this one entry is hashed and replaced; every other entry is copied unchanged.
    We never rebuild the manifest from a folder listing: that would re-hash files that
    have not been verified yet and could record a drifted file's bad hash as good
    (review R2-01).
    """
    entries = read_manifest(raw_dir)
    path = raw_dir / name
    entries[name] = {
        "file": name,
        "bytes": path.stat().st_size,
        "sha256": sha256_of(path),
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    entries = [entries[key] for key in sorted(entries)]

    manifest_path = raw_dir / MANIFEST_NAME
    manifest_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def explain_kaggle_error(cli_output: str, rules_url: str) -> str:
    """Turn the Kaggle CLI's error text into an instruction a person can act on.

    403 usually means the competition rules were not accepted. That text is assumed from
    community reports (ARCHITECTURE C1), not seen in a real run. "Authentication required"
    is the real kaggle 2.2.5 text when no credentials are found (seen in Step 0).
    """
    if "403" in cli_output:
        return (
            "Kaggle returned 403 Forbidden. Accept the competition rules at "
            f"{rules_url} while logged in, then re-run."
        )
    if "401" in cli_output or "Authentication required" in cli_output:
        return (
            "Kaggle could not authenticate you. Generate a new token at "
            "https://www.kaggle.com/settings/api and either set KAGGLE_API_TOKEN, or save it "
            r"as %USERPROFILE%\.kaggle\access_token. The legacy kaggle.json "
            "(or KAGGLE_USERNAME + KAGGLE_KEY) also works with kaggle 2.2.5."
        )
    return "Kaggle download failed:\n" + cli_output


def fetch_file(competition: str, name: str, raw_dir: Path, rules_url: str) -> None:
    """Download one file with the Kaggle CLI and unzip it if it arrived zipped.

    The CLI runs as `python -m kaggle` with this interpreter, so it works even when the
    venv's Scripts folder is not on PATH (e.g. `.venv\\Scripts\\python.exe -m ...`).
    """
    if importlib.util.find_spec("kaggle") is None:
        raise DownloadError('Kaggle CLI not found. Install it with: pip install -e ".[kaggle]"')

    command = [
        sys.executable,
        "-m",
        "kaggle",
        "competitions",
        "download",
        "-c",
        competition,
        "-f",
        name,
        "-p",
        str(raw_dir),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise DownloadError(explain_kaggle_error(result.stdout + result.stderr, rules_url))

    unzip_if_needed(raw_dir, name)
    if not (raw_dir / name).exists():
        raise DownloadError(f"Kaggle reported success but {name} is not in {raw_dir}.")


def unzip_if_needed(raw_dir: Path, name: str) -> None:
    """Kaggle may deliver `<name>.zip`; extract just `<name>` and remove the zip.

    We extract to `<name>.part` and rename it at the end, so an interrupted extraction
    (Ctrl-C, Colab disconnect) never leaves a truncated file under the final name.
    """
    zip_path = raw_dir / f"{name}.zip"
    if not zip_path.exists():
        return
    part_path = raw_dir / f"{name}.part"
    try:
        with zipfile.ZipFile(zip_path) as zf:
            if name not in zf.namelist():
                raise DownloadError(f"{zip_path.name} does not contain {name}: {zf.namelist()}")
            with zf.open(name) as src, open(part_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile as err:
        message = f"{zip_path.name} is corrupt ({err}). Re-run to download it again."
        raise DownloadError(message) from err
    os.replace(part_path, raw_dir / name)  # atomic rename on the same disk
    zip_path.unlink()


def discard_untrusted(raw_dir: Path, name: str) -> None:
    """Delete `<name>` and its leftovers when the manifest does not vouch for it.

    A file enters the manifest only after its fetch completed, so a file that is present
    but not in the manifest may be partial (the Kaggle CLI writes straight to the final
    name). Deleting it forces a fresh download instead of hashing a truncated file.
    """
    for leftover in (name, f"{name}.zip", f"{name}.part"):
        path = raw_dir / leftover
        if path.exists():
            print(f"delete {leftover} (not in manifest, may be partial)")
            path.unlink()


def download(cfg: dict[str, Any]) -> None:
    """Fetch every file in cfg['data']['files'] that is missing, updating the manifest.

    - In the manifest: not downloaded again; its sha256 is re-checked, and a mismatch
      stops the run (the raw data must not drift).
    - Not in the manifest: deleted (with any .zip/.part leftovers) and fetched again.
    - After **each** successful fetch, only that file's manifest entry is written, so
      "in the manifest" always means "a fetch completed". Files this run did not fetch
      keep their old entry untouched, so a drifted file is flagged again next run.
    """
    raw_dir = Path(cfg["paths"]["data_dir"]) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    competition = cfg["data"]["kaggle_competition"]
    rules_url = cfg["data"]["rules_url"]
    previous = read_manifest(raw_dir)

    # First remove every untrusted file (present but never recorded as complete).
    for name in cfg["data"]["files"]:
        if name not in previous:
            discard_untrusted(raw_dir, name)

    for name in cfg["data"]["files"]:
        path = raw_dir / name
        if path.exists():
            actual = sha256_of(path)
            if actual != previous[name]["sha256"]:
                raise DownloadError(
                    f"Checksum mismatch for {name}: manifest has "
                    f"{previous[name]['sha256']}, file has {actual}."
                )
            print(f"skip   {name} (present, sha256 verified)")
            continue
        print(f"fetch  {name}")
        fetch_file(competition, name, raw_dir, rules_url)
        manifest_path = write_manifest(raw_dir, name)
        print(f"manifest updated: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Home Credit raw files.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    load_dotenv()  # KAGGLE_USERNAME / KAGGLE_KEY / VERIREASON_DATA_DIR may live in .env
    cfg = load_config(args.config)
    try:
        download(cfg)
    except DownloadError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
