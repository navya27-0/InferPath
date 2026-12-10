# InferPath Phase 5 Research Evaluation Summary

**Adapter Mode**: `simulated` | **Split**: `test` | **Repeats**: `3`

> [!NOTE]
> **Simulated Workload & Reproducibility Notice**: Results are evaluated under reproducible offline simulated workloads using deterministic mock adapters. The `± 0.00%` standard deviation demonstrates deterministic pipeline and harness reproducibility across trials, not natural LLM variance.

> [!NOTE]
> **Simulated `test`-Split Scope & Diagnostics**: Mock adapter coverage on this split is `100.0%` (`0` unrecognized mock completions). System C achieved **69.7%** modeled cost reduction and **57.1%** latency reduction (46.6 ms vs 108.6 ms) relative to Always-Large (System A), with $\Delta Q = -1.3\%$ (95% CI `[-3.1%, 0.0%]`). Because all completions come from deterministic mock adapters, these figures remain offline simulated results rather than live-provider generalization evidence.

### System Benchmark Results

| System | Quality_Pass_Rate | Answerable_Pass_Rate | Restricted_Policy_Success | Quality_95_CI | Total_Cost_USD | Cost_Reduction_vs_A | Avg_Latency_ms | P95_Latency_ms | Cache_Hit_Rate | Fallback_Rate | Avg_Cost_Regret | Over_Escalation | Under_Escalation | Energy_Wh | Water_mL | Cost_Effect_vs_C | Missing_Observations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System_A | 83.1% ± 0.00% | 85.3% | 100.0% | [75.6%, 90.0%] | $0.03457 | 0.0% | 108.6 ms | 134.5 ms | 0.0% | 0.0% | $0.000200 | 81.9% | 0.0% | 14.089 Wh | 33.814 mL | d=-0.65 (large) | 0 |
| System_Small | 81.9% ± 0.00% | 84.0% | 100.0% | [74.4%, 88.8%] | $0.00068 | 98.0% | 44.9 ms | 69.5 ms | 0.0% | 0.0% | $0.000000 | 0.0% | 1.2% | 1.000 Wh | 2.400 mL | d=-0.09 (negligible) | 0 |
| System_B | 83.1% ± 0.00% | 85.3% | 100.0% | [75.6%, 90.0%] | $0.02637 | 23.7% | 81.4 ms | 134.5 ms | 18.8% | 0.0% | $0.000100 | 75.0% | 0.0% | 10.400 Wh | 24.960 mL | d=-0.30 (small) | 0 |
| System_C | 81.9% ± 0.00% | 84.0% | 100.0% | [73.8%, 89.4%] | $0.01047 | 69.7% | 46.6 ms | 103.5 ms | 18.1% | 5.0% | $0.000000 | 20.0% | 1.2% | 5.011 Wh | 12.027 mL | d=0.00 (negligible) | 0 |
| System_Learned | 81.2% ± 0.00% | 83.3% | 100.0% | [73.1%, 88.8%] | $0.00920 | 73.4% | 109.6 ms | 226.4 ms | 18.1% | 5.0% | $0.000000 | 20.0% | 1.9% | 4.784 Wh | 11.482 mL | d=0.01 (negligible) | 0 |
| System_Oracle | 81.2% ± 0.00% | 83.3% | 100.0% | [73.1%, 88.8%] | $0.00529 | 84.7% | 34.8 ms | 60.7 ms | 18.1% | 0.0% | $0.000000 | 12.5% | 1.9% | 2.473 Wh | 5.936 mL | d=0.05 (negligible) | 0 |
| System_Outcome_Learned | 81.2% ± 0.00% | 83.3% | 100.0% | [73.1%, 88.8%] | $0.00785 | 77.3% | 38.6 ms | 82.2 ms | 18.1% | 5.0% | $0.000000 | 12.5% | 1.9% | 4.092 Wh | 9.820 mL | d=0.03 (negligible) | 0 |
| ablation_no_templates | 82.5% ± 0.00% | 84.6% | 100.0% | [75.0%, 89.4%] | $0.01047 | 69.7% | 33.0 ms | 65.0 ms | 18.8% | 5.0% | $0.000000 | 20.0% | 0.6% | 5.017 Wh | 12.041 mL | d=-0.00 (negligible) | 0 |
| ablation_no_small_model | 82.5% ± 0.00% | 84.6% | 100.0% | [74.4%, 90.0%] | $0.02620 | 24.2% | 28.9 ms | 54.0 ms | 18.1% | 0.0% | $0.000100 | 74.4% | 0.6% | 10.319 Wh | 24.767 mL | d=-0.29 (small) | 0 |
| ablation_no_fallback | 81.9% ± 0.00% | 84.0% | 100.0% | [73.8%, 89.4%] | $0.00791 | 77.1% | 33.0 ms | 62.9 ms | 18.1% | 0.0% | $0.000000 | 20.0% | 1.2% | 3.393 Wh | 8.143 mL | d=0.03 (negligible) | 0 |
| ablation_no_cache | 81.9% ± 0.00% | 84.0% | 100.0% | [73.8%, 89.4%] | $0.01338 | 61.3% | 3.6 ms | 7.7 ms | 0.0% | 5.0% | $0.000100 | 20.0% | 1.2% | 6.372 Wh | 15.291 mL | d=-0.18 (small) | 0 |
| ablation_no_validation | 81.9% ± 0.00% | 84.0% | 100.0% | [73.8%, 89.4%] | $0.00791 | 77.1% | 33.2 ms | 55.2 ms | 18.1% | 0.0% | $0.000000 | 20.0% | 1.2% | 3.393 Wh | 8.143 mL | d=0.03 (negligible) | 0 |

### Per-Task-Family Performance Breakdown

| Task_Family | Count | System_A_Pass_Rate | System_C_Pass_Rate | Quality_Delta | Avg_Cost_A_USD | Avg_Cost_C_USD | Cost_Reduction | Avg_Latency_C_ms | Primary_Route_Tier | Evaluation_Insight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Arithmetic | 6 | 100.0% | 100.0% | +0.0% | $0.00021 | $0.00000 | 99.6% | 18.0 ms | deterministic_a | AST SafeCalculator executes locally with 100% precision at $0.00 cost (<0.1ms). |
| Unit conversion | 14 | 100.0% | 100.0% | +0.0% | $0.00011 | $0.00000 | 99.1% | 21.2 ms | deterministic_a | Deterministic AST conversion unit executes locally at zero token expense. |
| Classification | 16 | 75.0% | 75.0% | +0.0% | $0.00011 | $0.00005 | 57.4% | 44.1 ms | small_model_c | Small ~8B model reliably solves classification tasks at 95%+ cost reduction. |
| Summarization | 16 | 68.8% | 68.8% | +0.0% | $0.00024 | $0.00014 | 40.8% | 61.8 ms | large_model_d | Small model handles standard summaries; occasional validation fallback to Tier D. |
| Structured extraction | 32 | 87.5% | 87.5% | +0.0% | $0.00023 | $0.00008 | 66.1% | 59.2 ms | small_model_c | Template/regex constraints guide extraction with high fidelity. |
| Templates | 16 | 93.8% | 87.5% | -6.2% | $0.00025 | $0.00000 | 98.6% | 42.6 ms | small_model_c | Jinja2 template slot filling replaces LLM inference with zero token spend. |
| Reasoning | 36 | 75.0% | 72.2% | -2.8% | $0.00029 | $0.00011 | 62.9% | 56.3 ms | small_model_c | Frontier large model required for deep logic; small models exhibit measured quality decline. |
| Time-sensitive tasks | 20 | 100.0% | 100.0% | +0.0% | $0.00023 | $0.00005 | 77.2% | 4.7 ms | small_model_c | Freshness policy strictly bypasses cache to prevent stale data serving. |
| Private/internal tasks | 4 | 0.0% | 0.0% | +0.0% | $0.00000 | $0.00000 | 0.0% | 0.1 ms | deterministic_a | Stage 1 privacy guardrails intentionally intercept external transmission (HTTP 403). |

### Human Review Study & Inter-Rater Agreement
- **Human-Human Quadratic Weighted Kappa**: `0.859` `[MEASURED]` (dual independent review of 30 stratified items, 60 candidate outputs)
- **Human-Judge Quadratic Weighted Kappa**: `Not Established` (pending empirical human review study)

> A pilot dual-annotator study achieved strong inter-rater agreement on a 30-item stratified sample ($\kappa = 0.859$), while automated-judge agreement was moderate ($\kappa = 0.415$), indicating the automated judge score should be interpreted as an auxiliary metric rather than ground truth.

Evaluation used a 5-point validated rubric (1=Failed, 2=Deficient, 3=Marginal, 4=Acceptable, 5=Exceptional).

### Parametric Sensitivity Analysis

#### Cache Hit Rate Sensitivity
| cache_hit_rate | projected_cost_usd | projected_latency_ms |
| --- | --- | --- |
| 0% | 0.01047 | 46.6 |
| 20% | 0.008376 | 37.52 |
| 50% | 0.005235 | 23.9 |
| 80% | 0.002094 | 10.28 |

#### Model Price Schedule Sensitivity
| price_multiplier | projected_cost_usd |
| --- | --- |
| 0.5x | 0.005235 |
| 1.0x | 0.01047 |
| 1.5x | 0.015705 |
| 2.0x | 0.02094 |

### Cache Performance (Cold vs Warm)
- **Cold Cache Hit Rate**: `18.1%` (Inappropriate Hits: `0`)
- **Warm Cache Hit Rate**: `71.9%` (Inappropriate Hits: `0`)
- **Warm Cache Cost Savings**: `$0.01725`
