"""Shared routing strategy factory for the API, pipeline, and evaluation harness."""

from __future__ import annotations

import functools
from typing import Any

from inferpath.config.settings import PricingTable, RoutingSettings
from inferpath.router.router import RuleBasedRouter
from inferpath.router.strategies import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    BaseRouter,
    ConfidenceEscalationRouter,
    ConstraintAwareRouter,
    CostOnlyRouter,
    LatencyOnlyRouter,
    LearnedRouter,
    OracleRouter,
    OutcomeTrainedLearnedRouter,
    PromptLengthRouter,
    QualityOnlyRouter,
    RandomConstrainedRouter,
    SemanticSimilarityRouter,
    train_and_evaluate_outcome_router,
)
from inferpath.security.privacy import PrivacyPolicyEnforcer
from inferpath.telemetry.experiment_logger import ExperimentLogger

STRATEGY_ALIASES: dict[str, str] = {
    "system_c": "system_c",
    "constraint_aware": "system_c",
    "system_a": "system_a",
    "always_large": "system_a",
    "router_always_large": "system_a",
    "system_small": "system_small",
    "always_small": "system_small",
    "router_always_small": "system_small",
    "rules": "rules",
    "rule_based": "rules",
    "router_rules": "rules",
    "system_learned": "system_learned",
    "learned": "system_learned",
    "router_learned": "system_learned",
    "system_outcome_learned": "system_outcome_learned",
    "outcome_learned": "system_outcome_learned",
    "router_outcome_learned": "system_outcome_learned",
    "system_oracle": "system_oracle",
    "oracle": "system_oracle",
    "router_oracle": "system_oracle",
    "random_constrained": "random_constrained",
    "system_randomconstrained": "random_constrained",
    "router_random_constrained": "random_constrained",
    "confidence_escalation": "confidence_escalation",
    "system_confidenceescalation": "confidence_escalation",
    "router_confidence_escalation": "confidence_escalation",
    "prompt_length": "prompt_length",
    "system_promptlength": "prompt_length",
    "router_prompt_length": "prompt_length",
    "quality_only": "quality_only",
    "system_qualityonly": "quality_only",
    "router_quality_only": "quality_only",
    "cost_only": "cost_only",
    "system_costonly": "cost_only",
    "router_cost_only": "cost_only",
    "latency_only": "latency_only",
    "system_latencyonly": "latency_only",
    "router_latency_only": "latency_only",
    "semantic_similarity": "semantic_similarity",
    "system_semanticsimilarity": "semantic_similarity",
    "router_semantic_similarity": "semantic_similarity",
}


def normalize_strategy_name(strategy: str | None) -> str:
    """Normalizes a routing strategy identifier into its canonical name."""
    raw = (strategy or "system_c").strip().lower()
    if raw not in STRATEGY_ALIASES:
        raise ValueError(
            f"Unknown routing strategy '{strategy}'. Supported strategies: {sorted(set(STRATEGY_ALIASES.values()))}"
        )
    return STRATEGY_ALIASES[raw]


@functools.lru_cache(maxsize=1)
def _get_outcome_learned_artifacts() -> tuple[Any, float, dict[str, float]]:
    """Trains OutcomeTrainedLearnedRouter once on dev-split OracleEvaluator outcomes."""
    from inferpath.evaluation.dataset import load_pilot_dataset
    from inferpath.evaluation.oracle import build_outcome_training_rows

    dataset = load_pilot_dataset()
    dev_items = dataset.get_split("dev")
    eligible_rows, _ = build_outcome_training_rows(dev_items, q_min=0.70)
    trained, _ = train_and_evaluate_outcome_router(eligible_rows, val_fraction=0.25, seed=42)
    return trained._model, trained.threshold, trained.tier_pass_rates


def build_router_for_strategy(
    strategy: str | None = None,
    routing_settings: RoutingSettings | None = None,
    pricing_table: PricingTable | None = None,
    privacy_enforcer: PrivacyPolicyEnforcer | None = None,
    logger: ExperimentLogger | None = None,
) -> tuple[str, BaseRouter | RuleBasedRouter]:
    """Constructs the canonical router instance for a named strategy."""
    canonical = normalize_strategy_name(strategy)
    kwargs = {
        "routing_settings": routing_settings,
        "privacy_enforcer": privacy_enforcer,
        "logger": logger,
    }
    if canonical == "system_c":
        return canonical, ConstraintAwareRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "rules":
        return canonical, RuleBasedRouter(**kwargs)
    if canonical == "system_a":
        return canonical, AlwaysLargeRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "system_small":
        return canonical, AlwaysSmallRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "system_learned":
        return canonical, LearnedRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "system_outcome_learned":
        model, threshold, tier_rates = _get_outcome_learned_artifacts()
        return canonical, OutcomeTrainedLearnedRouter(
            model=model,
            threshold=threshold,
            tier_pass_rates=tier_rates,
            routing_settings=routing_settings,
            pricing_table=pricing_table,
        )
    if canonical == "system_oracle":
        return canonical, OracleRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "random_constrained":
        return canonical, RandomConstrainedRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "confidence_escalation":
        return canonical, ConfidenceEscalationRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "prompt_length":
        return canonical, PromptLengthRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "quality_only":
        return canonical, QualityOnlyRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "cost_only":
        return canonical, CostOnlyRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "latency_only":
        return canonical, LatencyOnlyRouter(pricing_table=pricing_table, **kwargs)
    if canonical == "semantic_similarity":
        return canonical, SemanticSimilarityRouter(pricing_table=pricing_table, **kwargs)
    raise ValueError(f"Unhandled routing strategy: {canonical}")
