from typing import Protocol, runtime_checkable

from inferpath.models.domain import RoutingDecision, UserRequest
from inferpath.router.analyzer import RequestAnalysis, RequestAnalyzer
from inferpath.router.factory import build_router_for_strategy, normalize_strategy_name
from inferpath.router.formulation import ConstrainedOptimizationPolicy
from inferpath.router.router import RuleBasedRouter
from inferpath.router.strategies import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    BaseRouter,
    ConfidenceEscalationRouter,
    ConstraintAwareRouter,
    ConstraintsUnsatisfiableError,
    CostOnlyRouter,
    LatencyOnlyRouter,
    LearnedRouter,
    OracleRouter,
    OutcomeTrainedLearnedRouter,
    PromptLengthRouter,
    QualityOnlyRouter,
    RandomConstrainedRouter,
    SemanticSimilarityRouter,
    evaluate_learned_router,
    generate_learned_router_calibration_plot,
    train_and_evaluate_outcome_router,
)


@runtime_checkable
class Router(Protocol):
    """Standardized router protocol implemented by all InferPath routing strategies."""

    def route(self, request: UserRequest) -> RoutingDecision: ...


__all__ = [
    "Router",
    "AlwaysLargeRouter",
    "AlwaysSmallRouter",
    "BaseRouter",
    "ConfidenceEscalationRouter",
    "ConstrainedOptimizationPolicy",
    "ConstraintAwareRouter",
    "ConstraintsUnsatisfiableError",
    "CostOnlyRouter",
    "LatencyOnlyRouter",
    "LearnedRouter",
    "OracleRouter",
    "OutcomeTrainedLearnedRouter",
    "PromptLengthRouter",
    "QualityOnlyRouter",
    "RandomConstrainedRouter",
    "RequestAnalysis",
    "RequestAnalyzer",
    "RuleBasedRouter",
    "SemanticSimilarityRouter",
    "build_router_for_strategy",
    "evaluate_learned_router",
    "generate_learned_router_calibration_plot",
    "normalize_strategy_name",
    "train_and_evaluate_outcome_router",
]
