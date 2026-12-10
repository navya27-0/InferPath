"""Unit tests for InferPath Multi-Strategy Routing Architecture."""

import pytest

from inferpath.config.settings import PricingTable
from inferpath.models.domain import TaskParameters, UserRequest
from inferpath.models.enums import PrivacyClass, RouteTier
from inferpath.router import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    ConstraintAwareRouter,
    LearnedRouter,
)


@pytest.fixture
def pricing_table():
    return PricingTable(
        effective_date="2026-10-01",
        source="Test Pricing Table",
        rates_per_1m={
            "google/gemini-2.5-flash": {"prompt": 0.075, "completion": 0.30},
            "anthropic/claude-3.7-sonnet": {"prompt": 3.0, "completion": 15.0},
        },
    )


def test_always_large_router(pricing_table):
    router = AlwaysLargeRouter(pricing_table=pricing_table)

    # Public request should route to Large Tier D
    req_public = UserRequest(
        request_id="req_pub",
        prompt="Tell me a simple joke.",
        privacy_class=PrivacyClass.PUBLIC,
    )
    dec_pub = router.route(req_public)
    assert dec_pub.selected_tier == RouteTier.LARGE_MODEL_D
    assert dec_pub.rule_id == "ALWAYS_LARGE"

    # Confidential request without external transmission MUST be blocked by R01
    req_conf = UserRequest(
        request_id="req_conf",
        prompt="Confidential internal roadmap details.",
        privacy_class=PrivacyClass.CONFIDENTIAL_PRIVATE,
        allow_external_transmission=False,
    )
    dec_conf = router.route(req_conf)
    assert dec_conf.rule_id == "R01"


def test_always_small_router(pricing_table):
    router = AlwaysSmallRouter(pricing_table=pricing_table)

    # Public request should route to Small Tier C
    req_pub = UserRequest(
        request_id="req_pub",
        prompt="Draft an email acknowledging receipt of application.",
        privacy_class=PrivacyClass.PUBLIC,
    )
    dec_pub = router.route(req_pub)
    assert dec_pub.selected_tier == RouteTier.SMALL_MODEL_C
    assert dec_pub.rule_id == "ALWAYS_SMALL"

    # Confidential request MUST trigger R01
    req_conf = UserRequest(
        request_id="req_conf",
        prompt="Internal financial forecast for Q3.",
        privacy_class=PrivacyClass.INTERNAL,
        allow_external_transmission=False,
    )
    dec_conf = router.route(req_conf)
    assert dec_conf.rule_id == "R01"


def test_constraint_aware_router_deterministic(pricing_table):
    router = ConstraintAwareRouter(pricing_table=pricing_table)

    # Arithmetic -> Tier A (Cost=$0, Q=1.0)
    req_math = UserRequest(
        request_id="math_1",
        prompt="Calculate: 45 * 12 + 100",
        task_parameters=TaskParameters(minimum_quality=0.95),
    )
    dec_math = router.route(req_math)
    assert dec_math.selected_tier == RouteTier.DETERMINISTIC_A
    assert dec_math.rule_id == "R03"

    # Unit conversion -> Tier A
    req_unit = UserRequest(
        request_id="unit_1",
        prompt="Convert 100 miles to km",
        task_parameters=TaskParameters(minimum_quality=0.90),
    )
    dec_unit = router.route(req_unit)
    assert dec_unit.selected_tier == RouteTier.DETERMINISTIC_A
    assert dec_unit.rule_id == "R04"


def test_constraint_aware_router_quality_pruning(pricing_table):
    router = ConstraintAwareRouter(pricing_table=pricing_table)

    # Complex multi-step reasoning task with high Q_min (0.85):
    # Tier C (estimated ~0.58) should be PRUNED; Tier D selected
    complex_prompt = (
        "Analyze the causal relationship between macroeconomic interest rate shifts and "
        "venture capital deployment, step-by-step with proofs and multi-step deduction."
    )
    req = UserRequest(
        request_id="req_complex",
        prompt=complex_prompt,
        task_parameters=TaskParameters(minimum_quality=0.85),
    )
    dec = router.route(req)
    assert dec.selected_tier == RouteTier.LARGE_MODEL_D
    assert "PRUNED" in dec.rule_id or "CONSTRAINT_OPT_D" in dec.rule_id


def test_constraint_aware_router_cost_optimization(pricing_table):
    router = ConstraintAwareRouter(pricing_table=pricing_table)

    # Standard drafting task with standard Q_min (0.70):
    # Both Tier C (Q_hat=0.88) and Tier D (Q_hat=0.95) qualify, but Tier C minimizes Cost!
    req = UserRequest(
        request_id="req_draft",
        prompt="Summarize this brief update for our team: The deployment completed smoothly at 2 PM.",
        task_parameters=TaskParameters(minimum_quality=0.70),
    )
    dec = router.route(req)
    assert dec.selected_tier == RouteTier.SMALL_MODEL_C
    assert "C" in dec.rule_id


def test_constraint_aware_router_budget_pruning(pricing_table):
    router = ConstraintAwareRouter(pricing_table=pricing_table)

    # If user specifies a budget cap lower than Tier D's estimated cost, Tier D is pruned
    req = UserRequest(
        request_id="req_budget",
        prompt="Explain quantum entanglement simply.",
        task_parameters=TaskParameters(
            minimum_quality=0.50,
            maximum_cost_usd=0.001,  # Too small for Tier D ($3.00/1M prompt, ~$0.0038), fits Tier C (~$0.00008)
        ),
    )
    dec = router.route(req)
    assert dec.selected_tier == RouteTier.SMALL_MODEL_C


def test_learned_router(pricing_table):
    router = LearnedRouter(pricing_table=pricing_table)

    # Math query should predict Tier A
    req_math = UserRequest(
        request_id="math_ml",
        prompt="Calculate: 25 * 4 + 10",
        task_parameters=TaskParameters(minimum_quality=0.70),
    )
    dec_math = router.route(req_math)
    assert dec_math.selected_tier == RouteTier.DETERMINISTIC_A
    assert dec_math.rule_id == "LEARNED_CLASSIFIER"

    # Confidential request MUST be blocked by R01 regardless of ML model prediction
    req_conf = UserRequest(
        request_id="conf_ml",
        prompt="Internal confidential payroll breakdown",
        privacy_class=PrivacyClass.CONFIDENTIAL_PRIVATE,
        allow_external_transmission=False,
    )
    dec_conf = router.route(req_conf)
    assert dec_conf.rule_id == "R01"


def test_evaluate_learned_router_cross_validation_and_metrics():
    """Verify LearnedRouter cross-validation, confusion matrix, Brier calibration, and regret."""
    from inferpath.router import evaluate_learned_router

    report = evaluate_learned_router(cv_folds=4, seed=42)

    assert report["status"] == "evaluated_proof_of_concept"
    assert report["sample_count"] >= 40
    assert report["cv_folds"] == 4
    assert 0.70 <= report["mean_accuracy"] <= 1.0
    assert 0.70 <= report["mean_macro_f1"] <= 1.0
    assert 0.0 <= report["brier_score_calibration"] <= 0.50
    assert len(report["confusion_matrix"]) == 4
    assert "baselines" in report
    assert report["baselines"]["majority_class_accuracy"] <= report["mean_accuracy"]
    assert report["average_routing_regret_usd"] >= 0.0


def test_constraint_aware_router_with_empirical_priors(pricing_table):
    """Verify empirical quality priors override heuristic assumptions in ConstraintAwareRouter."""
    # Custom calibration prior where small model is calibrated with higher quality for standard task
    custom_priors = {
        "short_explanations": {
            RouteTier.SMALL_MODEL_C: 0.92,
            RouteTier.LARGE_MODEL_D: 0.98,
        }
    }
    router = ConstraintAwareRouter(
        pricing_table=pricing_table, empirical_quality_priors=custom_priors
    )

    req = UserRequest(
        request_id="req_prior_test",
        prompt="Explain photosynthesis in 2 sentences.",
        metadata={"task_category": "short_explanations"},
        task_parameters=TaskParameters(minimum_quality=0.90),
    )
    dec = router.route(req)
    # Under default heuristic, small model might have Q_hat=0.88 (< 0.90) and get pruned to D.
    # With empirical prior Q_hat=0.92 (>= 0.90), Tier C satisfies quality at lower cost!
    assert dec.selected_tier == RouteTier.SMALL_MODEL_C


def test_oracle_router(pricing_table):
    from inferpath.router import OracleRouter

    router = OracleRouter(pricing_table=pricing_table)

    # 1. Math query -> Tier A
    req_math = UserRequest(request_id="req_o1", prompt="45 * 12 + 100")
    dec_math = router.route(req_math)
    assert dec_math.selected_tier == RouteTier.DETERMINISTIC_A
    assert dec_math.rule_id == "ORACLE_TIER_A"

    # 2. Standard query -> Tier C
    req_std = UserRequest(
        request_id="req_o2", prompt="Summarize this meeting notice into 3 bullet points."
    )
    dec_std = router.route(req_std)
    assert dec_std.selected_tier == RouteTier.SMALL_MODEL_C
    assert dec_std.rule_id == "ORACLE_EFFICIENT_C"

    # 3. Complex proof query -> Tier D
    req_proof = UserRequest(
        request_id="req_o3", prompt="Provide a formal proof of Fermat's Little Theorem."
    )
    dec_proof = router.route(req_proof)
    assert dec_proof.selected_tier == RouteTier.LARGE_MODEL_D
    assert dec_proof.rule_id == "ORACLE_FRONTIER_D"

    # 4. Confidential query -> R01 Block
    req_conf = UserRequest(
        request_id="req_o4",
        prompt="Confidential strategy doc",
        privacy_class=PrivacyClass.CONFIDENTIAL_PRIVATE,
        allow_external_transmission=False,
    )
    dec_conf = router.route(req_conf)
    assert dec_conf.rule_id == "R01"


def test_outcome_trained_learned_router_family_split_and_threshold(pricing_table):
    """Verify dev-only outcome training splits strictly by task_family_id and marks untried tiers None."""
    from inferpath.evaluation.dataset import DatasetItem
    from inferpath.evaluation.oracle import build_outcome_training_rows
    from inferpath.router import OutcomeTrainedLearnedRouter, train_and_evaluate_outcome_router

    items = [
        DatasetItem(
            item_id="dev_arith_1",
            task_family_id="fam_arith",
            task_category="arithmetic_and_unit_conversion",
            tier="easy",
            split="dev",
            prompt="Calculate 12 * 15",
            checker_type="exact",
            checker_config={"reference": "180"},
        ),
        DatasetItem(
            item_id="dev_summ_1",
            task_family_id="fam_summ",
            task_category="summarization",
            tier="moderate",
            split="dev",
            prompt="Summarize why caching reduces latency in distributed systems.",
            checker_type="rubric",
            checker_config={"required_keywords": ["caching", "latency"]},
        ),
        DatasetItem(
            item_id="dev_reason_1",
            task_family_id="fam_reason",
            task_category="multi_step_reasoning",
            tier="difficult",
            split="dev",
            prompt="Analyze step-by-step proofs of amortized complexity for dynamic arrays.",
            checker_type="rubric",
            checker_config={"required_keywords": ["amortized"]},
        ),
    ]
    eligible_rows, full_grid = build_outcome_training_rows(items, q_min=0.70)
    # Every item has 4 rows in full_grid; untried tiers (e.g. template_b on arithmetic) must be None
    assert len(full_grid) == len(items) * 4
    untried = [r for r in full_grid if not r["is_eligible"]]
    assert untried
    for row in untried:
        assert row["passed"] is None
        assert row["cost_usd"] is None
        assert row["latency_ms"] is None

    router, report = train_and_evaluate_outcome_router(eligible_rows, val_fraction=0.33, seed=42)
    assert isinstance(router, OutcomeTrainedLearnedRouter)
    assert report["family_overlap_count"] == 0
    assert "historical_tier_rate_baseline" in report
    assert "logistic_regression" in report
    assert "reliability_bins" in report

    # Inference selects least-cost feasible tier clearing threshold
    req = UserRequest(request_id="req_out_1", prompt="Calculate 8 * 7")
    dec = router.route(req)
    assert dec.selected_tier in (
        RouteTier.DETERMINISTIC_A,
        RouteTier.SMALL_MODEL_C,
        RouteTier.LARGE_MODEL_D,
    )
    assert dec.rule_id in ("OUTCOME_LEARNED_THRESHOLD", "OUTCOME_LEARNED_FALLBACK")
