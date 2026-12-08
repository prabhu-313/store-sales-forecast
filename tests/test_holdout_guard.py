"""Checks of the rebuild guard: restore only identical artifacts, never rescore."""

import json

import pandas as pd
import pytest

from src import backtest, forecast, holdout_guard
from src.holdout_guard import FROZEN_DIR, MODEL_DIR, REPORTS, RUN_DIR


def _hash(blob: bytes) -> str:
    return forecast.sha256_bytes(blob)


@pytest.fixture(autouse=True)
def never_score(monkeypatch):
    """Any attempt to read actuals or score the holdout fails the test."""
    def refuse(*args, **kwargs):
        raise AssertionError("the guard must never score the holdout")

    for name in ["run_holdout", "score_holdout", "load_actuals"]:
        monkeypatch.setattr(forecast, name, refuse)
    monkeypatch.setattr(backtest, "window_actuals", refuse)


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A fresh clone under tmp_path: committed records, no local frozen or run folders."""
    root = tmp_path
    # Manifest names are paths relative to the project; here the project is tmp_path.
    monkeypatch.setattr(forecast.data, "PROJECT_ROOT", root)
    content = {
        root / MODEL_DIR / "lgbm_point.txt": b"tree\n",
        root / FROZEN_DIR / "costs.csv": b"cost_type,c_u\nfresh,2\n",
    }
    reference = root / "src" / "features.py"
    reference.parent.mkdir(parents=True)
    reference.write_bytes(b"x = 1\n")
    hashes = {forecast._name(p): _hash(b) for p, b in content.items()}
    hashes[forecast._name(reference)] = _hash(reference.read_bytes())
    (root / REPORTS).mkdir()
    manifest_bytes = json.dumps({"frozen_at": "then", "sha256": hashes}).encode()
    (root / REPORTS / "frozen_manifest.json").write_bytes(manifest_bytes)

    sealed = pd.DataFrame({"forecast": [1.0, 2.0]})
    sealed_bytes_path = tmp_path / "sealed.parquet"
    sealed.to_parquet(sealed_bytes_path, index=False)
    results = {}
    for file in forecast.RESULT_FILES.values():
        if file.endswith(".csv"):
            blob = b"value\n0.5\n"
            (root / REPORTS / file).write_bytes(blob)
            results[(RUN_DIR / file).as_posix()] = _hash(blob)
    results[(RUN_DIR / forecast.RESULT_FILES["scored"]).as_posix()] = "local only"
    record = {"manifest_sha256": _hash(manifest_bytes),
              "forecasts": {(RUN_DIR / forecast.FORECASTS_NAME).as_posix(): forecast.sha256_file(sealed_bytes_path)},
              "results": results}
    (root / REPORTS / forecast.RUN_RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(forecast, "load_frozen", lambda *a: {})
    monkeypatch.setattr(forecast, "forecast_from_frozen", lambda table, wide, frozen: sealed.copy())
    return root, content, [reference]


def _written(root):
    return sorted(p.relative_to(root).as_posix() for folder in [FROZEN_DIR, MODEL_DIR, RUN_DIR]
                  if (root / folder).exists() for p in (root / folder).rglob("*") if p.is_file())


def test_identical_rebuild_is_restored_and_not_rescored(clone):
    root, content, references = clone
    state = holdout_guard.freeze_or_restore(content, references, root)
    assert state["status"] == "restored, identical to the freeze"
    manifest = root / FROZEN_DIR / forecast.MANIFEST_NAME
    assert manifest.read_bytes() == (root / REPORTS / "frozen_manifest.json").read_bytes()
    for path, blob in content.items():
        assert path.read_bytes() == blob

    results, scored, status = holdout_guard.holdout_results(None, None, state, root)
    assert status.startswith(holdout_guard.NOT_RESCORED) and "sealed forecasts restored" in status
    assert scored is None and set(results) == {"metrics", "bootstrap", "intervals", "policies", "quantiles"}
    # Only the sealed forecasts join the frozen files: no result and no run record is written.
    assert _written(root) == sorted([*(p.relative_to(root).as_posix() for p in content),
                                     (FROZEN_DIR / forecast.MANIFEST_NAME).as_posix(),
                                     (RUN_DIR / forecast.FORECASTS_NAME).as_posix()])

    # A second pass now verifies the restored state.
    assert holdout_guard.freeze_or_restore(content, references, root)["status"] == "verified"


def test_any_difference_restores_nothing(clone):
    root, content, references = clone
    changed = {**content, root / FROZEN_DIR / "costs.csv": b"cost_type,c_u\nfresh,3\n"}
    state = holdout_guard.freeze_or_restore(changed, references, root)
    assert not state["restored"] and state["differ"] == ["data/processed/frozen/costs.csv"]
    results, scored, status = holdout_guard.holdout_results(None, None, state, root)
    assert "app needs the original frozen artifacts" in status and scored is None
    assert len(results) == 5
    assert _written(root) == []


def test_differing_sealed_forecasts_are_not_kept(clone, monkeypatch):
    root, content, references = clone
    state = holdout_guard.freeze_or_restore(content, references, root)
    monkeypatch.setattr(forecast, "forecast_from_frozen", lambda *a: pd.DataFrame({"forecast": [9.0]}))
    _, _, status = holdout_guard.holdout_results(None, None, state, root)
    assert "not restored" in status
    assert not (root / RUN_DIR).exists() or not any((root / RUN_DIR).iterdir())


def test_a_changed_committed_result_is_refused(clone):
    root, content, references = clone
    (root / REPORTS / "holdout_metrics.csv").write_bytes(b"value\n0.1\n")
    with pytest.raises(forecast.FrozenArtifactError):
        holdout_guard.holdout_results(None, None, {"restored": False, "differ": []}, root)


def test_a_local_manifest_unlike_the_committed_one_is_refused(clone):
    root, content, references = clone
    holdout_guard.freeze_or_restore(content, references, root)
    (root / FROZEN_DIR / forecast.MANIFEST_NAME).write_bytes(b"{}")
    with pytest.raises(forecast.FrozenArtifactError):
        holdout_guard.freeze_or_restore(content, references, root)


@pytest.mark.skipif(not (forecast.RUN_DIR / forecast.RUN_RECORD_NAME).exists(),
                    reason="the local holdout run is made in Step 7")
def test_local_project_state_verifies_without_rescoring():
    results, scored, status = holdout_guard.holdout_results(None, None, {"restored": True, "differ": []})
    assert status == f"{holdout_guard.NOT_RESCORED}; local run files verified"
    assert len(scored) == 27_664
