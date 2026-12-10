"""Unit tests for simulator calibration metrics and strict provenance labeling."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inferpath.evaluation.simulator_calibration import (  # noqa: E402
    compute_failure_mode_alignment,
    compute_ks_statistic,
    evaluate_quality_calibration_error,
    run_sensitivity_analysis,
)
from scripts.evaluate_simulator_calibration import generate_calibration_report  # noqa: E402


def test_ks_statistic_identical():
    sample = [1.0, 2.0, 3.0, 4.0, 5.0]
    res = compute_ks_statistic(sample, sample)
    assert res["ks_statistic"] == 0.0
    assert res["p_value_approx"] == 1.0


def test_ks_statistic_different():
    s1 = [1.0, 2.0, 3.0]
    s2 = [10.0, 20.0, 30.0]
    res = compute_ks_statistic(s1, s2)
    assert res["ks_statistic"] == 1.0


def test_failure_mode_alignment():
    f1 = {"timeout": 10, "format_error": 5}
    f2 = {"timeout": 10, "format_error": 5}
    res = compute_failure_mode_alignment(f1, f2)
    assert res["total_variation_distance"] == 0.0
    assert res["cosine_similarity"] == 1.0


def test_quality_calibration_error():
    probs = [0.8, 0.9, 0.2, 0.1]
    outcomes = [1, 1, 0, 0]
    res = evaluate_quality_calibration_error(probs, outcomes)
    assert res["ece"] >= 0.0
    assert res["brier_score"] <= 0.05


def test_sensitivity_analysis():
    res = run_sensitivity_analysis(0.004, 25.0, 0.65)
    assert len(res) == 7
    assert all("is_stable" in r for r in res)


def test_calibration_script_without_external_file_cannot_emit_empirical_label(tmp_path):
    """A run without an external observations file must emit synthetic_sanity_check provenance."""
    out_file = tmp_path / "sim_cal.json"
    report = generate_calibration_report(observations_file=None, output_file=out_file)

    assert report["provenance"] == "synthetic_sanity_check"
    assert report["has_external_observations"] is False
    assert "empirical" not in report["provenance"].lower()
    assert "empirical" not in report["reference_source"].lower()
    assert "empirical" not in json.dumps(report).lower()


def test_calibration_script_with_external_observations_file(tmp_path):
    """Supplying an external observations file enables external_observations_calibration provenance."""
    obs_path = tmp_path / "ext_obs.json"
    obs_path.write_text(
        json.dumps(
            {
                "latencies_ms": [25.0, 30.0, 35.0, 40.0, 45.0],
                "failure_counts": {"timeout": 2, "format_json_error": 3},
                "predicted_probs": [0.8, 0.9, 0.4, 0.7],
                "observed_outcomes": [1, 1, 0, 1],
            }
        ),
        encoding="utf-8",
    )
    out_file = tmp_path / "ext_cal.json"
    report = generate_calibration_report(observations_file=obs_path, output_file=out_file)

    assert report["provenance"] == "external_observations_calibration"
    assert report["has_external_observations"] is True
    assert report["sample_size"] == 5
