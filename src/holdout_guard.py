"""Rebuild guard: the holdout stays scored once, even on a fresh clone.

The write-once checks in src/forecast.py look at the local frozen folders and
the local holdout run folder, which are not committed. On a fresh clone those
folders are empty, so on its own the final run would freeze new artifacts and
score the holdout again. This module closes that gap with the two records
that are committed:

- reports/frozen_manifest.json: the SHA-256 of every frozen artifact.
- reports/holdout_run.json: the hashes of the sealed forecasts and of every
  holdout result, whose CSV copies are also committed in reports/.

Rules: the holdout is never scored and no holdout result is ever written here.
Rebuilt artifacts are restored into the frozen folders only if every hash
equals the committed manifest; if any differs, nothing is restored.

Kept apart from src/forecast.py on purpose: that module is frozen and hashed.
"""

import json
from pathlib import Path

import pandas as pd

from src import data, forecast

REPORTS = Path("reports")
FROZEN_DIR = Path("data") / "processed" / "frozen"
MODEL_DIR = Path("models") / "frozen"
RUN_DIR = Path("data") / "processed" / "holdout_run"
NOT_RESCORED = "verified from the committed record, not rescored"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _target(name: str, root: Path) -> Path:
    """Where a manifest entry lives under `root` (the project, or a test folder)."""
    return root / name


def _check_files(hashes: dict[str, str], root: Path) -> list[str]:
    """Names whose file under `root` is missing or hashes differently."""
    return [name for name, digest in hashes.items()
            if not _target(name, root).exists() or forecast.sha256_file(_target(name, root)) != digest]


# ------------------------------------------------------------- freeze


def regenerated_hashes(content: dict[Path, bytes], references: list[Path]) -> dict[str, str]:
    """Hashes of the rebuilt artifacts and the files hashed in place, by manifest name."""
    hashes = {forecast._name(path): forecast.sha256_bytes(blob) for path, blob in content.items()}
    hashes.update({forecast._name(path): forecast.sha256_file(path) for path in references})
    return hashes


def freeze_or_restore(content: dict[Path, bytes], references: list[Path], root: Path = data.PROJECT_ROOT) -> dict:
    """Verify the local frozen state, or restore it if a rebuild is identical.

    Returns a dict with "status", "restored" (frozen files usable) and
    "differ" (names whose rebuilt hash differs from the committed manifest).
    """
    tracked_path = root / REPORTS / "frozen_manifest.json"
    tracked = _read_json(tracked_path)["sha256"]
    rebuilt = regenerated_hashes(content, references)
    differ = sorted(n for n in set(rebuilt) | set(tracked) if rebuilt.get(n) != tracked.get(n))
    local_path = root / FROZEN_DIR / forecast.MANIFEST_NAME

    if local_path.exists():
        if local_path.read_bytes() != tracked_path.read_bytes():
            raise forecast.FrozenArtifactError("the local frozen manifest differs from reports/frozen_manifest.json")
        bad = _check_files(tracked, root)
        if bad or differ:
            raise forecast.FrozenArtifactError(f"frozen artifacts changed since the freeze: {sorted(set(bad + differ))}")
        return {"status": "verified", "restored": True, "differ": []}

    if differ:
        return {"status": "not restored: the rebuild differs from the frozen artifacts", "restored": False,
                "differ": differ}
    for path, blob in content.items():
        target = _target(forecast._name(path), root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    # The committed bytes, so the manifest hash still matches the holdout run record.
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(tracked_path.read_bytes())
    return {"status": "restored, identical to the freeze", "restored": True, "differ": []}


# ------------------------------------------------------------ holdout


def tracked_results(root: Path = data.PROJECT_ROOT) -> tuple[dict, dict[str, pd.DataFrame]]:
    """The committed run record and holdout result tables, each checked against its hash."""
    record = _read_json(root / REPORTS / forecast.RUN_RECORD_NAME)
    if not record.get("results"):
        raise forecast.FrozenArtifactError("the committed run record holds no holdout results")
    results = {}
    for key, file in forecast.RESULT_FILES.items():
        if not file.endswith(".csv"):
            continue  # the scored rows are local only
        path = root / REPORTS / file
        if forecast.sha256_file(path) != record["results"][(RUN_DIR / file).as_posix()]:
            raise forecast.FrozenArtifactError(f"reports/{file} differs from the holdout run record")
        results[key] = pd.read_csv(path)
    return record, results


def restore_sealed_forecasts(table, wide, record: dict, root: Path) -> str:
    """Rebuild the sealed holdout forecasts from restored frozen files.

    Forecasting reads no actual. The file is kept only if it hashes exactly as
    the committed record says; otherwise it is removed.
    """
    name, digest = next(iter(record["forecasts"].items()))
    target = _target(name, root)
    frozen = forecast.load_frozen(root / FROZEN_DIR, root / MODEL_DIR)
    temp = target.with_name(target.name + ".tmp")
    temp.parent.mkdir(parents=True, exist_ok=True)
    forecast.forecast_from_frozen(table, wide, frozen).to_parquet(temp, index=False)
    if forecast.sha256_file(temp) != digest:
        temp.unlink()
        return "sealed forecasts not restored: the rebuild differs"
    temp.replace(target)
    return "sealed forecasts restored, identical"


def holdout_results(table, wide, frozen_state: dict, root: Path = data.PROJECT_ROOT) -> tuple[dict, object, str]:
    """The holdout results, never rescored.

    Returns the committed result tables, the local scored rows (None when the
    local run folder is absent, for example on a fresh clone) and a status.
    """
    record, results = tracked_results(root)
    run_record = root / RUN_DIR / forecast.RUN_RECORD_NAME
    tracked_record = root / REPORTS / forecast.RUN_RECORD_NAME
    if run_record.exists():
        if run_record.read_bytes() != tracked_record.read_bytes():
            raise forecast.FrozenArtifactError("the local holdout run record differs from reports/holdout_run.json")
        bad = _check_files({**record["forecasts"], **record["results"]}, root)
        if bad:
            raise forecast.FrozenArtifactError(f"saved holdout files changed: {bad}")
        scored = pd.read_parquet(root / RUN_DIR / forecast.RESULT_FILES["scored"])
        return results, scored, f"{NOT_RESCORED}; local run files verified"

    if not frozen_state["restored"]:
        return results, None, (f"{NOT_RESCORED}; frozen artifacts not restored ({len(frozen_state['differ'])} "
                               "differ), so the app needs the original frozen artifacts")
    if _target(next(iter(record["forecasts"])), root).exists():
        if _check_files(record["forecasts"], root):
            raise forecast.FrozenArtifactError("the local sealed holdout forecasts changed")
        note = "sealed forecasts present and verified"
    else:
        note = restore_sealed_forecasts(table, wide, record, root)
    return results, None, f"{NOT_RESCORED}; {note}"
