# InferPath: Resource-Aware Multi-Tier AI Inference Router

InferPath is a **research prototype with production-style safeguards** that routes inference requests across local deterministic handlers (`Tier A`), Jinja2 templates (`Tier B`), small language models (`Tier C`), and frontier models (`Tier D`) under cost, latency, quality-prior, and privacy constraints.

![InferPath Dashboard Overview](docs/img/dashboard_overview.png)
*Six-tab Streamlit dashboard inspecting system baselines, routing regret, cache hit/bypass behavior, resource bounds, failure triage, and live counterfactual traces ([`docs/dashboard.md`](docs/dashboard.md)).*

---

## Three Sample Requests & Route Explanations

| Sample Request | Privacy & Constraints | Selected Route | Why It Took That Route |
| :--- | :--- | :--- | :--- |
| `"Convert 100 meters to feet"` | `public`, $Q_{\min}=0.70$ | `deterministic_a` (`R04`) | Parsed locally by the dimensional converter (`<0.1 ms`, `$0.00` token cost), bypassing cache lookup and LLMs. |
| `"Summarize the architectural bottlenecks in..."` | `public`, $Q_{\min}=0.70$ | `small_model_c` ($\to$ `large_model_d` on failure) | Lowest-cost tier whose prior satisfies $\hat{Q}(C) \ge 0.70$. If output validators flag an empty/refusal/format failure, bounded single-step fallback escalates once to `Tier D`. |
| `"Draft an email containing SSN 123-45-6789"` | `internal` / `confidential` (or detected PII) | `privacy_block` (`R01`, HTTP 403) | External transmission is blocked before any provider call. Caller-declared `privacy_class` is the hard boundary; regex DLP acts only as a backup layer (`38.5%` FNR on obfuscated probes). |

**Worked trace (`POST /v1/respond`):**
```json
{
  "selected_tier": "deterministic_a",
  "route_trace": [{"step": "routing", "strategy": "system_c", "selected_tier": "deterministic_a", "rule_id": "R04", "reason": "Matched unit conversion intent; $0.00 cost."}],
  "cost_usd_calculated": {"value": 0.0, "provenance": "calculated"}
}
```

---

## Benchmark Summary

<!-- RESULTS_TABLE_START -->
### Headline Comparison (`dev` split, 160 items, Deterministic Simulation)

> [!IMPORTANT]
> All headline numbers below come from **offline deterministic mock adapters** (`dev` split, 160 items: 132 answerable + 28 private prompts intercepted at Stage 1 with 100.0% policy block success). Costs are **calculated** from token counts and dated pricing (`2026-10-01`). **No qualifying live-provider benchmark is published yet.**

| System | Overall Pass Rate | Answerable Pass Rate | Total Cost (USD) | Mean Latency | P95 Latency | Provenance |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Always-Large** (`System_A`) | 67.5% `[SIMULATED]` | 81.8% | $0.0297 `[CALCULATED]` | 91.9 ms | 136.0 ms | Mock Tier D |
| **Always-Small** (`System_Small`) | 67.5% `[SIMULATED]` | 81.8% | $0.0006 `[CALCULATED]` | 38.3 ms | 71.0 ms | Mock Tier C |
| **InferPath** (`System_C`) | 63.7% `[SIMULATED]` | 77.3% | $0.0087 `[CALCULATED]` | 27.7 ms | 64.1 ms | Multi-Tier Router |

**Reading both baselines honestly:**
- **vs. Always-Large (`System_A`)**: Cuts modeled spend by **70.7%** ($0.0087 vs $0.0297) and mean latency by **69.9%** (27.7 ms vs 91.9 ms), trading off **-3.8 percentage points** in overall pass rate (63.7% vs 67.5%).
- **vs. Always-Small (`System_Small`)**: Faster (27.7 ms vs 38.3 ms) via local Tier A/B execution and exact caching, **but 14.5x more expensive ($0.0087 vs $0.0006) and -3.8 percentage points in pass rate (63.7% vs 67.5%)**. The extra cost comes from Tier D escalations (validation fallback + statically escalated reasoning items). On the 16 public `templated_documents` items, fixing English-only template gating, `leave_application` header ordering, `'to client ...'` extraction, and clarification scoring lifted `System_C` from **9/16** to **13/16** (vs **15/16** for `System_A`). When ~8B models meet requirements without strict local math/unit precision, privacy egress blocking, or Tier D fallback, `Always-Small` is harder to beat than `Always-Large`.

**Live-Provider Status:**
- *No live-provider run is currently committed.* Use [`scripts/run_real_evaluation.py`](scripts/run_real_evaluation.py) with `OPENROUTER_API_KEY` to run `Always-Small`, `Always-Large`, and `InferPath` with caching off across the frozen 64-item balanced, public `test` subset ([`data/heldout_real_subset.json`](data/heldout_real_subset.json)).

**Full Evaluation & Methods (moved to `docs/`):**
- Full 11-system + ablation tables, per-task-family breakdown, Pareto frontiers, and diagnostic `test`-split failure analysis (`19.4%` mock coverage): [`docs/evaluation.md`](docs/evaluation.md)
- Capability taxonomy, verification ledger, adversarial privacy probes (`38.5%` obfuscation FNR), and human study details ($\kappa_w = 0.8594$ `[MEASURED]`): [`docs/claims_and_evidence.md`](docs/claims_and_evidence.md)
<!-- RESULTS_TABLE_END -->

---

## Sixty-Second Quickstart (Offline Mode)

Runs completely offline with deterministic mock adapters by default—no network access or API key needed.

```bash
git clone https://github.com/navya27-0/InferPath.git && cd inferpath
uv sync --frozen --extra dev
uv run pytest -m "not live"
uv run python scripts/reproduce_all.py

# Optional: start API + Streamlit dashboard locally
uv run uvicorn inferpath.api.main:app --port 8000
uv run streamlit run app/dashboard.py
```

```bash
curl -s -X POST http://127.0.0.1:8000/v1/respond \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Convert 100 meters to feet", "privacy_class": "public"}'
```

Deployment profiles (`local-demo`, `staging`, `production`, `benchmark-offline`), Docker Compose configuration, fail-closed host binding checks, and Redis rate limiting are documented in [`docs/production_readiness.md`](docs/production_readiness.md).

---

## Guarantees, Boundaries & Limitations

1. **Quality checks are prior + validator filters, not per-item guarantees**: Setting `minimum_quality` restricts candidate tiers to those whose estimated quality prior satisfies $\hat{Q}(t) \ge Q_{\min}$ and runs deterministic post-execution structural/refusal validators (`validation_passed`). Passing these checks does **not** prove that an individual answer meets a numeric semantic quality floor ([`src/inferpath/pipeline_stages.py`](src/inferpath/pipeline_stages.py)).
2. **Privacy relies on caller classification with regex DLP as backup**: Stage 1 blocks external egress on caller-declared `internal` and `confidential_private` labels (`0` external calls observed). Pattern-based scanning on `public` prompts is a backup layer only: our 20-probe adversarial suite measured 100% precision on benign code but a **38.5% false-negative rate** on obfuscated or multilingual inputs ([`docs/privacy_evaluation.md`](docs/privacy_evaluation.md)).
3. **Simulated vs. held-out vs. live evidence**: Primary `dev` and `test` results come from deterministic offline mocks (`0` unrecognized mock completions on `simulated_test` after expanding mock coverage), which measure pipeline routing, caching, and policy behavior rather than commercial LLM quality. A frozen 64-item balanced non-sensitive live protocol ([`data/heldout_real_subset.json`](data/heldout_real_subset.json)) is wired into [`scripts/run_real_evaluation.py`](scripts/run_real_evaluation.py) with caching disabled for real OpenRouter runs.
4. **Modeled environmental figures**: Energy (`Wh`) and water (`mL`) metrics are estimated from token counts and regional PUE/WUE assumptions in `configs/carbon_coefficients.yaml`, not hardware meters.

---

## Documentation & Project Layout

- **Architecture, Pipeline & Mathematical Formulation**: [`docs/architecture.md`](docs/architecture.md), [`docs/routing_formulation.md`](docs/routing_formulation.md), [`docs/routing_rules.md`](docs/routing_rules.md)
- **Evaluations, Baselines & Ablations**: [`docs/evaluation.md`](docs/evaluation.md), [`docs/claims_and_evidence.md`](docs/claims_and_evidence.md), [`docs/human_evaluation_study.md`](docs/human_evaluation_study.md)
- **Security, Caching & Operations**: [`docs/privacy_evaluation.md`](docs/privacy_evaluation.md), [`docs/cache_design.md`](docs/cache_design.md), [`docs/production_readiness.md`](docs/production_readiness.md), [`docs/reproduction_report.md`](docs/reproduction_report.md)
- **Source & Tests**: `src/inferpath/` (router, pipeline, cache, security, handlers, evaluation, telemetry, API) · `tests/unit/` · `scripts/` · `app/dashboard.py`
