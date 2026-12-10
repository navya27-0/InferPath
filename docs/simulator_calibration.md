# Simulator Calibration Metrics Check (Synthetic Sanity Check)

> [!IMPORTANT]
> **Methodological Scope**: Without an external observations file (`--observations-file`), `scripts/evaluate_simulator_calibration.py` runs strictly as a **`synthetic_sanity_check`**. Both latency distributions and failure-mode histograms are synthetic parameterized inputs, and ECE/Brier evaluate Bernoulli draws from those same uniform probabilities. These numbers demonstrate that the calibration metric implementations work—they are **not** evidence of calibration against measured real-provider telemetry.

---

## 1. Purpose

To keep simulator-metric helpers tested independently of routing rules, [`scripts/evaluate_simulator_calibration.py`](../scripts/evaluate_simulator_calibration.py) exercises four statistical checks:
1. **Latency Distribution Comparison (Two-Sample KS Test)**: Measures the maximum cumulative distribution difference between two synthetic lognormal samples (`lognormvariate(3.4, 0.45)` vs `lognormvariate(3.35, 0.42)`, $n = 200$).
2. **Failure Mode Histogram Alignment**: Measures Total Variation Distance (TVD) and cosine similarity between two hand-configured 5-category failure histograms (`timeout`, `format_json_error`, `arithmetic_slip`, `context_truncation`, `rate_limited`).
3. **Calibration Error (10-Bin ECE & Brier Score)**: Evaluates expected calibration error and Brier score when Bernoulli outcomes (`rng.random() < p`) are sampled from uniform synthetic probabilities $p \in [0.60, 0.95]$ ($n = 160$).
4. **Sensitivity Analysis**: Sweeps $\pm 30\%$ synthetic perturbations around nominal `dev` summary constants (`cost=$0.0041`, `latency=25.8 ms`, `pass_rate=63.1%`).

---

## 2. Recorded Output (`synthetic_sanity_check`)

Artifact: [`data/results/simulator_calibration.json`](../data/results/simulator_calibration.json) (`provenance: "synthetic_sanity_check"`, `has_external_observations: false`)

- **Two-Sample KS Test** (synthetic target vs synthetic simulator lognormal draws): $D = 0.075$, $p \approx 0.6303$, median `simulated_p50_ms` vs `reference_p50_ms` recorded in JSON.
- **Failure-Mode Histogram Alignment** (synthetic reference vs synthetic simulator counts): Cosine Similarity = `0.9948`, TVD = `0.021`.
- **10-Bin ECE & Brier** (Bernoulli draws from the evaluated uniform scores): ECE = `0.0581`, Brier Score = `0.1603`.

Supply `--observations-file <path.json>` containing measured `latencies_ms`, `failure_counts`, `predicted_probs`, and `observed_outcomes` to run calibration against external provider data (`provenance: "external_observations_calibration"`).
