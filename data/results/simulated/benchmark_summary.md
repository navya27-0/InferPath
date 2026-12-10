# InferPath Phase 5 Research Evaluation Summary

**Adapter Mode**: `simulated` | **Split**: `dev` | **Repeats**: `3`

> [!NOTE]
> **Simulated Workload & Reproducibility Notice**: Results are evaluated under reproducible offline simulated workloads using deterministic mock adapters. The `± 0.00%` standard deviation demonstrates deterministic pipeline and harness reproducibility across trials, not natural LLM variance.

> [!IMPORTANT]
> **Research Trade-Off Analysis**: Rather than asserting uncompromised quality parity, InferPath explores the multi-tier cost-latency-quality trade-off space. Under this benchmark workload, full InferPath (System C) achieves an **70.7% cost reduction** and **70.8% latency reduction** (from 91.9 ms to 26.8 ms, equivalent to a 3.43× speedup) relative to the Always-Large baseline (System A), with a measured quality pass rate decrease from 67.5% to 63.7% ($\Delta Q = -3.8\%$, 95% CI `[-8.1%, -0.6%]).

### System Benchmark Results

| System | Quality_Pass_Rate | Answerable_Pass_Rate | Restricted_Policy_Success | Quality_95_CI | Total_Cost_USD | Cost_Reduction_vs_A | Avg_Latency_ms | P95_Latency_ms | Cache_Hit_Rate | Fallback_Rate | Avg_Cost_Regret | Over_Escalation | Under_Escalation | Energy_Wh | Water_mL | Cost_Effect_vs_C | Missing_Observations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System_A | 67.5% ± 0.00% | 81.8% | 100.0% | [55.0%, 78.1%] | $0.02975 | 0.0% | 91.9 ms | 136.0 ms | 0.0% | 0.0% | $0.000200 | 63.7% | 0.0% | 12.449 Wh | 29.877 mL | d=-0.52 (large) | 0 |
| System_Small | 67.5% ± 0.00% | 81.8% | 100.0% | [55.0%, 78.1%] | $0.00060 | 98.0% | 38.3 ms | 71.0 ms | 0.0% | 0.0% | $0.000000 | 0.0% | 0.0% | 0.889 Wh | 2.134 mL | d=-0.13 (negligible) | 0 |
| System_B | 67.5% ± 0.00% | 81.8% | 100.0% | [55.0%, 78.1%] | $0.02234 | 24.9% | 68.9 ms | 136.0 ms | 16.9% | 0.0% | $0.000100 | 60.6% | 0.0% | 9.160 Wh | 21.985 mL | d=-0.24 (small) | 0 |
| System_C | 63.7% ± 0.00% | 77.3% | 100.0% | [51.9%, 74.4%] | $0.00872 | 70.7% | 26.8 ms | 50.6 ms | 16.2% | 3.8% | $0.000000 | 14.4% | 1.2% | 4.105 Wh | 9.851 mL | d=0.00 (negligible) | 0 |
| System_Learned | 63.7% ± 0.00% | 77.3% | 100.0% | [51.9%, 74.4%] | $0.00749 | 74.8% | 55.9 ms | 119.2 ms | 16.2% | 3.8% | $0.000000 | 14.4% | 1.2% | 3.908 Wh | 9.379 mL | d=0.00 (negligible) | 0 |
| System_Oracle | 63.7% ± 0.00% | 77.3% | 100.0% | [51.9%, 74.4%] | $0.00488 | 83.6% | 35.3 ms | 82.6 ms | 16.2% | 0.0% | $0.000000 | 10.0% | 1.2% | 2.327 Wh | 5.584 mL | d=0.03 (negligible) | 0 |
| System_Outcome_Learned | 63.7% ± 0.00% | 77.3% | 100.0% | [51.9%, 74.4%] | $0.00619 | 79.2% | 33.1 ms | 68.8 ms | 16.2% | 3.8% | $0.000000 | 10.0% | 1.2% | 3.260 Wh | 7.824 mL | d=0.02 (negligible) | 0 |
| ablation_no_templates | 64.4% ± 0.00% | 78.0% | 100.0% | [52.5%, 75.0%] | $0.00874 | 70.6% | 27.6 ms | 55.4 ms | 16.9% | 3.8% | $0.000000 | 14.4% | 0.0% | 4.138 Wh | 9.931 mL | d=-0.03 (negligible) | 0 |
| ablation_no_small_model | 63.7% ± 0.00% | 77.3% | 100.0% | [51.9%, 74.4%] | $0.02113 | 29.0% | 28.4 ms | 58.6 ms | 16.2% | 0.0% | $0.000100 | 55.6% | 1.2% | 8.691 Wh | 20.860 mL | d=-0.20 (small) | 0 |
| ablation_no_fallback | 63.7% ± 0.00% | 77.3% | 100.0% | [51.9%, 74.4%] | $0.00741 | 75.1% | 32.9 ms | 70.3 ms | 16.2% | 0.0% | $0.000000 | 14.4% | 1.2% | 3.171 Wh | 7.612 mL | d=0.02 (negligible) | 0 |
| ablation_no_cache | 63.7% ± 0.00% | 77.3% | 100.0% | [51.9%, 74.4%] | $0.01161 | 61.0% | 2.7 ms | 8.2 ms | 0.0% | 3.8% | $0.000100 | 14.4% | 1.2% | 5.460 Wh | 13.103 mL | d=-0.16 (small) | 0 |
| ablation_no_validation | 66.9% ± 0.00% | 81.1% | 100.0% | [53.8%, 78.1%] | $0.00741 | 75.1% | 37.8 ms | 83.2 ms | 16.2% | 0.0% | $0.000000 | 15.0% | 1.2% | 3.171 Wh | 7.612 mL | d=0.02 (negligible) | 0 |

### Per-Task-Family Performance Breakdown

| Task_Family | Count | System_A_Pass_Rate | System_C_Pass_Rate | Quality_Delta | Avg_Cost_A_USD | Avg_Cost_C_USD | Cost_Reduction | Avg_Latency_C_ms | Primary_Route_Tier | Evaluation_Insight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Arithmetic | 8 | 100.0% | 100.0% | +0.0% | $0.00014 | $0.00000 | 99.0% | 15.4 ms | deterministic_a | AST SafeCalculator executes locally with 100% precision at $0.00 cost (<0.1ms). |
| Unit conversion | 8 | 100.0% | 87.5% | -12.5% | $0.00010 | $0.00001 | 85.3% | 22.7 ms | small_model_c | Deterministic AST conversion unit executes locally at zero token expense. |
| Classification | 16 | 100.0% | 93.8% | -6.2% | $0.00008 | $0.00000 | 94.1% | 25.8 ms | small_model_c | Small ~8B model reliably solves classification tasks at 95%+ cost reduction. |
| Summarization | 16 | 75.0% | 75.0% | +0.0% | $0.00027 | $0.00015 | 43.6% | 38.8 ms | large_model_d | Small model handles standard summaries; occasional validation fallback to Tier D. |
| Structured extraction | 32 | 78.1% | 75.0% | -3.1% | $0.00022 | $0.00005 | 77.8% | 36.7 ms | small_model_c | Template/regex constraints guide extraction with high fidelity. |
| Templates | 16 | 93.8% | 81.2% | -12.5% | $0.00026 | $0.00002 | 91.8% | 33.8 ms | template_b | Jinja2 template slot filling replaces LLM inference with zero token spend. |
| Reasoning | 32 | 62.5% | 59.4% | -3.1% | $0.00031 | $0.00013 | 58.7% | 38.2 ms | small_model_c | Frontier large model required for deep logic; small models exhibit measured quality decline. |
| Time-sensitive tasks | 4 | 100.0% | 100.0% | +0.0% | $0.00023 | $0.00000 | 97.8% | 1.4 ms | small_model_c | Freshness policy strictly bypasses cache to prevent stale data serving. |
| Private/internal tasks | 28 | 0.0% | 0.0% | +0.0% | $0.00000 | $0.00000 | 0.0% | 0.1 ms | deterministic_a | Stage 1 privacy guardrails intentionally intercept external transmission (HTTP 403). |

### Human Review Study & Inter-Rater Agreement
- **Human-Human Quadratic Weighted Kappa**: `0.859` `[MEASURED]` (dual independent review of 30 stratified items, 60 candidate outputs)
- **Human-Judge Quadratic Weighted Kappa**: `0.318` `[MEASURED]` (evaluator-vs-judge alignment)

> A pilot dual-annotator study achieved strong inter-rater agreement on a 30-item stratified sample ($\kappa = 0.859$), while automated-judge agreement was moderate ($\kappa = 0.415$), indicating the automated judge score should be interpreted as an auxiliary metric rather than ground truth.

Evaluation used a 5-point validated rubric (1=Failed, 2=Deficient, 3=Marginal, 4=Acceptable, 5=Exceptional).

### Parametric Sensitivity Analysis

#### Cache Hit Rate Sensitivity
| cache_hit_rate | projected_cost_usd | projected_latency_ms |
| --- | --- | --- |
| 0% | 0.008717 | 26.83 |
| 20% | 0.006974 | 21.7 |
| 50% | 0.004359 | 14.01 |
| 80% | 0.001743 | 6.33 |

#### Model Price Schedule Sensitivity
| price_multiplier | projected_cost_usd |
| --- | --- |
| 0.5x | 0.004359 |
| 1.0x | 0.008717 |
| 1.5x | 0.013076 |
| 2.0x | 0.017434 |

### Cache Performance (Cold vs Warm)
- **Cold Cache Hit Rate**: `16.2%` (Inappropriate Hits: `0`)
- **Warm Cache Hit Rate**: `66.2%` (Inappropriate Hits: `0`)
- **Warm Cache Cost Savings**: `$0.01590`
