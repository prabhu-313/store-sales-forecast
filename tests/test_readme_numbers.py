"""Every number in the README comes from reports/results.json, which comes from saved results."""

import json
import re

import pytest

from src import data, results

README = data.PROJECT_ROOT / "README.md"
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# A number not glued to a word (log1p, q10 and SHA-256 are names, not results).
NUMBER = re.compile(r"(?<![\w.-])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w])")
# Names that contain digits: hash type, step and notebook numbers, baseline names.
NAMES = re.compile(r"SHA-256|Step \d|Steps? \d+ to \d+|notebooks? \d+|\d+-day moving average", re.I)


def prose(text: str) -> str:
    """README text without code blocks, inline code, link targets and list markers."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"^\s*\d+\.\s", " ", text, flags=re.M)  # numbered list markers
    text = re.sub(r"^\|\s*\d+\.\s", "| ", text, flags=re.M)  # step numbers in the steps table
    return NAMES.sub(" ", text)


def tokens(text: str) -> tuple[set[str], list[str]]:
    dates = set(DATE.findall(text))
    numbers = [n.lstrip("+-") for n in NUMBER.findall(DATE.sub(" ", text))]
    return dates, numbers


@pytest.fixture(scope="module")
def saved():
    return json.loads(results.RESULTS_PATH.read_text(encoding="utf-8"))


def test_every_readme_number_is_in_results_json(saved):
    allowed_dates, allowed = set(), set()
    for value in saved["display"].values():
        dates, numbers = tokens(value)
        allowed_dates |= dates
        allowed |= set(numbers)
    dates, numbers = tokens(prose(README.read_text(encoding="utf-8")))
    assert dates <= allowed_dates, f"dates not in results.json: {sorted(dates - allowed_dates)}"
    missing = sorted({n for n in numbers if n not in allowed})
    assert not missing, f"README numbers not in results.json: {missing}"


def test_headline_numbers_appear_in_the_readme(saved):
    text = README.read_text(encoding="utf-8")
    d = saved["display"]
    for key in ["holdout_wape_lgbm", "holdout_wape_lgbm_lo", "holdout_wape_lgbm_hi", "holdout_wape_sma",
                "holdout_coverage", "holdout_total_C_cost_per_sales", "holdout_total_B_cost_per_sales",
                "holdout_total_A_cost_per_sales", "eval_wape_lightgbm", "eval_bias_lightgbm"]:
        assert d[key] in text, key


def test_results_json_matches_a_fresh_build(saved):
    if not (data.PROCESSED_DIR / "series_status.csv").exists():
        pytest.skip("the processed data is made by notebook 01")
    assert json.loads(json.dumps(results.build())) == saved


def test_display_values_follow_their_sources(saved):
    h = saved["holdout"]
    d = saved["display"]
    assert d["holdout_wape_lgbm"] == f"{h['models']['lightgbm']['wape']:.3f}"
    assert d["holdout_coverage"] == f"{h['bootstrap']['interval_coverage']['value'] * 100:.1f}%"
    assert abs(h["bootstrap"]["wape_lightgbm"]["value"] - h["models"]["lightgbm"]["wape"]) < 1e-6
