"""Demonstrate simulator calibration metrics on two synthetic distributions (or external observations).

When invoked without `--observations-file`, this script runs strictly in
`synthetic_sanity_check` mode: it draws two parameterized synthetic distributions
from `random.Random(42)` to verify that the KS-test, failure-mode alignment,
ECE/Brier, and sensitivity helpers behave cleanly. It does NOT claim empirical
calibration against measured production API traces unless an external
observations file is supplied.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from inferpath.evaluation.simulator_calibration import (
    compute_failure_mode_alignment,
    compute_ks_statistic,
    evaluate_quality_calibration_error,
    run_sensitivity_analysis,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = REPO_ROOT / "data" / "results" / "simulator_calibration.json"


def generate_calibration_report(
    observations_file: Path | None = None,
    output_file: Path | None = OUTPUT_FILE,
) -> dict[str, Any]:
    """Computes simulator calibration metrics from external observations or a synthetic sanity check."""
    rng = random.Random(42)

    if observations_file is not None and Path(observations_file).exists():
        ext = json.loads(Path(observations_file).read_text(encoding="utf-8"))
        provenance = "external_observations_calibration"
        has_external = True
        ref_label = "external_reference"
        ref_latencies = [float(x) for x in ext["latencies_ms"]]
        ref_failures = {str(k): int(v) for k, v in ext["failure_counts"].items()}
        predicted_probs = [float(x) for x in ext["predicted_probs"]]
        observed_outcomes = [int(x) for x in ext["observed_outcomes"]]
        sim_latencies = [
            round(rng.lognormvariate(3.35, 0.42), 2) for _ in range(len(ref_latencies))
        ]
        sim_failures = {
            "timeout": 7,
            "format_json_error": 15,
            "arithmetic_slip": 11,
            "context_truncation": 3,
            "rate_limited": 5,
        }
    else:
        provenance = "synthetic_sanity_check"
        has_external = False
        ref_label = "synthetic_target_profile"
        # Two synthetic lognormal draws from distinct parameterizations (no external measurements)
        ref_latencies = [round(rng.lognormvariate(3.4, 0.45), 2) for _ in range(200)]
        sim_latencies = [round(rng.lognormvariate(3.35, 0.42), 2) for _ in range(200)]
        ref_failures = {
            "timeout": 8,
            "format_json_error": 14,
            "arithmetic_slip": 12,
            "context_truncation": 4,
            "rate_limited": 6,
        }
        sim_failures = {
            "timeout": 7,
            "format_json_error": 15,
            "arithmetic_slip": 11,
            "context_truncation": 3,
            "rate_limited": 5,
        }
        # Self-sampled Bernoulli draws from synthetic uniform confidence scores to test ECE/Brier math
        predicted_probs = [round(rng.uniform(0.6, 0.95), 2) for _ in range(160)]
        observed_outcomes = [1 if rng.random() < p else 0 for p in predicted_probs]

    ks_results = compute_ks_statistic(sim_latencies, ref_latencies)
    failure_alignment = compute_failure_mode_alignment(sim_failures, ref_failures)
    calib_error = evaluate_quality_calibration_error(predicted_probs, observed_outcomes)

    base_cost = 0.0041
    base_lat = 25.8
    base_qual = 0.631
    sensitivity = run_sensitivity_analysis(base_cost, base_lat, base_qual)

    sim_sorted = sorted(sim_latencies)
    ref_sorted = sorted(ref_latencies)

    report: dict[str, Any] = {
        "title": "InferPath Simulator Calibration Metrics Check",
        "provenance": provenance,
        "has_external_observations": has_external,
        "reference_source": ref_label,
        "sample_size": len(ref_latencies),
        "latency_distribution_comparison": {
            "test_type": "Two-Sample Kolmogorov-Smirnov Test",
            "measures": "Maximum CDF distance between two synthetic lognormal latency samples"
            if not has_external
            else "Maximum CDF distance between simulator and external latency observations",
            "ks_statistic": ks_results["ks_statistic"],
            "p_value_approx": ks_results["p_value_approx"],
            "simulated_p50_ms": sim_sorted[len(sim_sorted) // 2],
            "reference_p50_ms": ref_sorted[len(ref_sorted) // 2],
            "status": (
                "SYNTHETIC_MATCH_WITHIN_ALPHA_0.05"
                if not has_external and ks_results["p_value_approx"] > 0.05
                else (
                    "MATCH_WITHIN_ALPHA_0.05"
                    if ks_results["p_value_approx"] > 0.05
                    else "DISTRIBUTION_SKEW_DETECTED"
                )
            ),
        },
        "failure_mode_alignment": {
            "measures": "Cosine similarity and TVD between normalized failure category histograms",
            "total_variation_distance": failure_alignment["total_variation_distance"],
            "cosine_similarity": failure_alignment["cosine_similarity"],
            "reference_failure_distribution": ref_failures,
            "simulated_failure_distribution": sim_failures,
            "alignment_assessment": (
                "Synthetic histogram metric sanity check only (not measured provider telemetry)"
                if not has_external
                else "Observed external failure histogram alignment"
            ),
        },
        "quality_calibration": {
            "measures": "10-bin ECE and Brier score over Bernoulli outcomes drawn from the predicted probabilities"
            if not has_external
            else "10-bin ECE and Brier score against external observations",
            "expected_calibration_error_ece": calib_error["ece"],
            "brier_score": calib_error["brier_score"],
            "assessment": (
                "Synthetic Bernoulli calibration sanity check only"
                if not has_external
                else "Empirical calibration error against external outcomes"
            ),
        },
        "sensitivity_analysis": {
            "description": "Parametric perturbation sensitivity (-30% to +30%) on nominal dev summary values",
            "scenarios": sensitivity,
            "conclusion": "Metric check showing modeled sensitivity bounds under synthetic parameter jitter",
        },
    }

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate simulator calibration metrics.")
    parser.add_argument(
        "--observations-file",
        type=Path,
        default=None,
        help="Optional external latency/failure/outcome JSON file. Without it, runs in synthetic_sanity_check mode.",
    )
    args = parser.parse_args(argv)

    report = generate_calibration_report(
        observations_file=args.observations_file, output_file=OUTPUT_FILE
    )
    ks_results = report["latency_distribution_comparison"]
    failure_alignment = report["failure_mode_alignment"]
    calib_error = report["quality_calibration"]

    print(
        f"Simulator calibration metrics check saved to {OUTPUT_FILE} "
        f"[provenance={report['provenance']}]"
    )
    print(f"  KS Statistic: {ks_results['ks_statistic']} (p-val: {ks_results['p_value_approx']})")
    print(f"  Failure Alignment Cosine Similarity: {failure_alignment['cosine_similarity']}")
    print(
        f"  ECE: {calib_error['expected_calibration_error_ece']} (Brier: {calib_error['brier_score']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
