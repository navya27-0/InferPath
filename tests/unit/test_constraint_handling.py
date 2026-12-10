"""Unit tests for multi-constraint handling and fallback budget/latency/quality boundaries.

Verifies:
1. Cost limit plus latency limit evaluated independently (not shadowed by elif).
2. Quality plus cost limit.
3. Quality plus latency limit.
4. All three constraints simultaneously.
5. Impossible constraints (fail fast with CONSTRAINTS_UNSATISFIABLE).
6. Fallback under constrained budgets.
"""

import pytest

from inferpath.cache.exact_cache import ExactCache
from inferpath.config.settings import PricingTable, Settings
from inferpath.handlers.mock_adapter import BaseMockModel, MockLargeModel, MockSmallModel
from inferpath.models.domain import TaskParameters, UserRequest
from inferpath.models.enums import RouteTier
from inferpath.pipeline import RequestPipeline
from inferpath.router.strategies import ConstraintsUnsatisfiableError
from inferpath.security.budget import RunBudgetTracker
from inferpath.validators.base import CompositeValidator
from inferpath.validators.format import FormatValidator


class FailingSmallModel(BaseMockModel):
    """Mock small model that always outputs invalid format to trigger fallback."""

    def _determine_output_text(self, prompt: str) -> str:
        return "Plain text that is not JSON."


class SucceedingLargeModel(BaseMockModel):
    """Mock large model that produces valid JSON."""

    def _determine_output_text(self, prompt: str) -> str:
        return '{"status": "ok", "tier": "large"}'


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


@pytest.fixture
def constraint_pipeline(tmp_path, pricing_table):
    db_path = str(tmp_path / "constraint_test.db")
    settings = Settings()
    settings.database_path = db_path

    small_adapter = FailingSmallModel(
        model_id="google/gemini-2.5-flash",
        prompt_price_per_1m=0.075,
        completion_price_per_1m=0.30,
        simulated_base_latency_ms=80.0,
    )
    large_adapter = SucceedingLargeModel(
        model_id="anthropic/claude-3.7-sonnet",
        prompt_price_per_1m=3.0,
        completion_price_per_1m=15.0,
        simulated_base_latency_ms=450.0,
    )

    validator = CompositeValidator(validators=[FormatValidator()])
    budget_tracker = RunBudgetTracker(max_usd=1.0, pricing_table=pricing_table)

    return RequestPipeline(
        settings=settings,
        pricing_table=pricing_table,
        cache=ExactCache(db_path=db_path),
        routing_strategy="rules",
        validator=validator,
        small_adapter=small_adapter,
        large_adapter=large_adapter,
        budget_tracker=budget_tracker,
    )


def test_cost_limit_satisfied_but_latency_limit_exceeded_blocks_fallback(constraint_pipeline):
    """When cost limit is generous but latency limit is tight, latency constraint must block fallback.

    This directly tests the bug where an 'elif' chain would skip latency evaluation
    if maximum_cost_usd was present and satisfied.
    """
    req = UserRequest(
        request_id="req_cost_ok_lat_tight",
        prompt="Format output as JSON: summary of system logs",
        task_parameters=TaskParameters(
            expected_format="json",
            maximum_cost_usd=0.50,  # Generous budget: Tier D cost (~$0.005) is well within $0.50
            maximum_latency_ms=100.0,  # Tight latency: Tier D takes ~450ms, so 100ms MUST block fallback!
        ),
    )

    result = constraint_pipeline.execute(req)

    # Fallback should be blocked because latency constraint is violated by Tier D
    assert result.fallback_occurred is False
    assert result.validation_passed is False
    trace_steps = [s.get("step") for s in result.route_trace]
    assert "fallback_blocked" in trace_steps
    blocked_reasons = [
        s.get("reason") for s in result.route_trace if s.get("step") == "fallback_blocked"
    ]
    assert "user_latency_constraint" in blocked_reasons


def test_latency_limit_satisfied_but_cost_limit_exceeded_blocks_fallback(constraint_pipeline):
    """When latency limit is generous but cost limit is tight, cost constraint must block fallback."""
    req = UserRequest(
        request_id="req_lat_ok_cost_tight",
        prompt="Format output as JSON: summary of system logs",
        task_parameters=TaskParameters(
            expected_format="json",
            maximum_cost_usd=0.0001,  # Tight budget: Tier D cost (~$0.005) exceeds $0.0001
            maximum_latency_ms=2000.0,  # Generous latency
        ),
    )

    result = constraint_pipeline.execute(req)

    assert result.fallback_occurred is False
    assert result.validation_passed is False
    blocked_reasons = [
        s.get("reason") for s in result.route_trace if s.get("step") == "fallback_blocked"
    ]
    assert "user_budget_constraint" in blocked_reasons


def test_both_cost_and_latency_satisfied_allows_fallback(constraint_pipeline):
    """When both cost and latency limits accommodate Tier D, fallback successfully executes."""
    req = UserRequest(
        request_id="req_both_satisfied",
        prompt="Format output as JSON: summary of system logs",
        task_parameters=TaskParameters(
            expected_format="json",
            maximum_cost_usd=0.50,  # Generous budget
            maximum_latency_ms=1000.0,  # Generous latency
        ),
    )

    result = constraint_pipeline.execute(req)

    assert result.fallback_occurred is True
    assert result.final_tier == RouteTier.LARGE_MODEL_D
    assert result.validation_passed is True
    assert "fallback_success" in result.final_output or "status" in result.final_output


def test_quality_plus_cost_limit_fallback_check(constraint_pipeline):
    """Quality limit above Tier D capability (>0.96) raises ConstraintsUnsatisfiableError."""
    req = UserRequest(
        request_id="req_qual_too_high",
        prompt="Format output as JSON: critical medical diagnostics summary",
        task_parameters=TaskParameters(
            expected_format="json",
            minimum_quality=0.98,  # Beyond Tier D's estimated ceiling of 0.96
            maximum_cost_usd=0.50,
        ),
    )

    with pytest.raises(ConstraintsUnsatisfiableError) as exc_info:
        constraint_pipeline.execute(req)
    assert "quality" in exc_info.value.unsatisfied_constraints or "quality" in str(exc_info.value)


def test_quality_plus_latency_limit_fallback_check(constraint_pipeline):
    """Quality limit ok (0.70) for Tier C, but latency too tight (<450ms) blocks Tier D fallback."""
    req = UserRequest(
        request_id="req_qual_ok_lat_tight",
        prompt="Format output as JSON: fast summary",
        task_parameters=TaskParameters(
            expected_format="json",
            minimum_quality=0.70,
            maximum_latency_ms=150.0,
        ),
    )

    result = constraint_pipeline.execute(req)

    assert result.fallback_occurred is False
    blocked_reasons = [
        s.get("reason") for s in result.route_trace if s.get("step") == "fallback_blocked"
    ]
    assert "user_latency_constraint" in blocked_reasons


def test_all_three_constraints_simultaneously_satisfied(constraint_pipeline):
    """Quality (0.70), cost ($0.50), and latency (1000ms) all satisfied -> fallback executes."""
    req = UserRequest(
        request_id="req_all_three_ok",
        prompt="Format output as JSON: standard extraction",
        task_parameters=TaskParameters(
            expected_format="json",
            minimum_quality=0.70,
            maximum_cost_usd=0.50,
            maximum_latency_ms=1000.0,
        ),
    )

    result = constraint_pipeline.execute(req)

    assert result.fallback_occurred is True
    assert result.final_tier == RouteTier.LARGE_MODEL_D
    assert result.validation_passed is True


def test_impossible_constraints_fail_fast():
    """Impossible constraints (e.g. Q_min=0.99 or budget=$0.0000001) fail fast before model dispatch."""
    settings = Settings()
    pricing = PricingTable(
        effective_date="2026-10-01",
        source="Test",
        rates_per_1m={
            "google/gemini-2.5-flash": {"prompt": 0.075, "completion": 0.30},
            "anthropic/claude-3.7-sonnet": {"prompt": 3.0, "completion": 15.0},
        },
    )

    small_adapter = MockSmallModel(
        model_id="google/gemini-2.5-flash",
        prompt_price_per_1m=0.075,
        completion_price_per_1m=0.30,
    )
    large_adapter = MockLargeModel(
        model_id="anthropic/claude-3.7-sonnet",
        prompt_price_per_1m=3.0,
        completion_price_per_1m=15.0,
    )

    pipeline = RequestPipeline(
        settings=settings,
        pricing_table=pricing,
        small_adapter=small_adapter,
        large_adapter=large_adapter,
    )

    # Impossible quality constraint
    req_impossible_q = UserRequest(
        request_id="req_imp_q",
        prompt="Explain quantum entanglement",
        task_parameters=TaskParameters(minimum_quality=0.99),
    )
    with pytest.raises(ConstraintsUnsatisfiableError) as exc_q:
        pipeline.execute(req_impossible_q)
    assert "quality" in exc_q.value.unsatisfied_constraints or "quality" in str(exc_q.value)

    # Impossible budget constraint
    req_impossible_b = UserRequest(
        request_id="req_imp_b",
        prompt="Explain quantum entanglement",
        task_parameters=TaskParameters(maximum_cost_usd=0.000001),
    )
    with pytest.raises(ConstraintsUnsatisfiableError) as exc_b:
        pipeline.execute(req_impossible_b)
    assert "budget" in exc_b.value.unsatisfied_constraints or "budget" in str(exc_b.value)

    # Impossible latency constraint
    req_impossible_l = UserRequest(
        request_id="req_imp_l",
        prompt="Explain quantum entanglement",
        task_parameters=TaskParameters(maximum_latency_ms=5.0),
    )
    with pytest.raises(ConstraintsUnsatisfiableError) as exc_l:
        pipeline.execute(req_impossible_l)
    assert "latency" in exc_l.value.unsatisfied_constraints or "latency" in str(exc_l.value)


@pytest.mark.asyncio
async def test_async_cost_limit_satisfied_but_latency_limit_exceeded(constraint_pipeline):
    """execute_async also independently evaluates latency constraint when cost is satisfied."""
    req = UserRequest(
        request_id="async_cost_ok_lat_tight",
        prompt="Format output as JSON: async summary",
        task_parameters=TaskParameters(
            expected_format="json",
            maximum_cost_usd=0.50,
            maximum_latency_ms=100.0,
        ),
    )

    result = await constraint_pipeline.execute_async(req)

    assert result.fallback_occurred is False
    assert result.validation_passed is False
    blocked_reasons = [
        s.get("reason") for s in result.route_trace if s.get("step") == "fallback_blocked"
    ]
    assert "user_latency_constraint" in blocked_reasons


def test_zero_latency_constraint_is_evaluated_and_fails_fast(constraint_pipeline):
    """Explicit maximum_latency_ms=0.0 is not ignored as falsy None and fails constraint check."""
    # 1. Test property preservation on UserRequest
    req_tp_zero = UserRequest(
        request_id="req_zero_prop",
        prompt="Explain quantum entanglement",
        task_parameters=TaskParameters(maximum_latency_ms=0.0),
    )
    assert req_tp_zero.maximum_latency_ms == 0.0
    assert req_tp_zero.latency == 0.0
    assert req_tp_zero.preferences["maximum_latency_ms"] == 0.0

    # Legacy max_latency_ms field
    req_legacy_zero = UserRequest(
        request_id="req_legacy_zero_prop",
        prompt="Explain quantum entanglement",
        task_parameters=TaskParameters(max_latency_ms=0.0),
    )
    assert req_legacy_zero.maximum_latency_ms == 0.0
    assert req_legacy_zero.latency == 0.0

    # 2. Pipeline execution must evaluate 0.0ms limit and fail fast with CONSTRAINTS_UNSATISFIABLE
    with pytest.raises(ConstraintsUnsatisfiableError) as exc_info:
        constraint_pipeline.execute(req_tp_zero)
    assert "latency" in exc_info.value.unsatisfied_constraints or "latency" in str(exc_info.value)

    with pytest.raises(ConstraintsUnsatisfiableError) as exc_legacy:
        constraint_pipeline.execute(req_legacy_zero)
    assert "latency" in exc_legacy.value.unsatisfied_constraints or "latency" in str(
        exc_legacy.value
    )


def test_deterministic_and_template_routes_reject_infeasible_latency_constraints(
    constraint_pipeline,
):
    """Local deterministic and template routes must not bypass caller latency constraints."""
    # 1. Arithmetic with zero latency
    req_math_zero = UserRequest(
        request_id="req_math_zero",
        prompt="125 * 8",
        task_parameters=TaskParameters(maximum_latency_ms=0.0),
    )
    with pytest.raises(ConstraintsUnsatisfiableError) as exc_math_zero:
        constraint_pipeline.execute(req_math_zero)
    assert "latency" in exc_math_zero.value.unsatisfied_constraints or "latency" in str(
        exc_math_zero.value
    )

    # 2. Arithmetic with below-estimate latency (0.5ms < 1.5ms prior)
    req_math_sub = UserRequest(
        request_id="req_math_sub",
        prompt="125 * 8",
        task_parameters=TaskParameters(maximum_latency_ms=0.5),
    )
    with pytest.raises(ConstraintsUnsatisfiableError) as exc_math_sub:
        constraint_pipeline.execute(req_math_sub)
    assert "latency" in exc_math_sub.value.unsatisfied_constraints or "latency" in str(
        exc_math_sub.value
    )

    # 3. Unit conversion with zero latency
    req_conv_zero = UserRequest(
        request_id="req_conv_zero",
        prompt="Convert 100 meters to feet",
        task_parameters=TaskParameters(maximum_latency_ms=0.0),
    )
    with pytest.raises(ConstraintsUnsatisfiableError) as exc_conv:
        constraint_pipeline.execute(req_conv_zero)
    assert "latency" in exc_conv.value.unsatisfied_constraints or "latency" in str(exc_conv.value)

    # 4. Template route with below-estimate latency (1.0ms < 2.5ms prior)
    req_tmpl_sub = UserRequest(
        request_id="req_tmpl_sub",
        prompt="Generate standard user profile greeting for Alice with role Admin",
        task_parameters=TaskParameters(maximum_latency_ms=1.0),
    )
    with pytest.raises(ConstraintsUnsatisfiableError) as exc_tmpl:
        constraint_pipeline.execute(req_tmpl_sub)
    assert "latency" in exc_tmpl.value.unsatisfied_constraints or "latency" in str(exc_tmpl.value)

    # 5. Deterministic route with feasible latency limit must succeed
    req_math_feasible = UserRequest(
        request_id="req_math_ok",
        prompt="125 * 8",
        task_parameters=TaskParameters(maximum_latency_ms=50.0),
    )
    res_ok = constraint_pipeline.execute(req_math_feasible)
    assert res_ok.final_tier == RouteTier.DETERMINISTIC_A
    assert res_ok.validation_passed is True
    assert res_ok.final_output.strip() == "1000"


@pytest.mark.asyncio
async def test_async_deterministic_routes_reject_infeasible_latency_constraints(
    constraint_pipeline,
):
    """Async execution of local deterministic routes must fail fast on unsatisfiable latency limits."""
    req_async_zero = UserRequest(
        request_id="req_async_zero",
        prompt="25 + 75",
        task_parameters=TaskParameters(maximum_latency_ms=0.0),
    )
    with pytest.raises(ConstraintsUnsatisfiableError) as exc_async:
        await constraint_pipeline.execute_async(req_async_zero)
    assert "latency" in exc_async.value.unsatisfied_constraints or "latency" in str(exc_async.value)


def test_router_prefers_large_but_budget_allows_only_small_reselects_small_adapter(
    tmp_path, pricing_table
):
    """When router prefers Tier D but budget allows only Tier C, reselect Tier C and call only small_adapter."""
    db_path = str(tmp_path / "reselect.db")
    settings = Settings()
    settings.database_path = db_path
    settings.routing.enable_fallback = False

    small_calls: list[str] = []
    large_calls: list[str] = []

    class RecordingSmall(MockSmallModel):
        def generate(self, prompt: str, max_tokens: int = 512, **kwargs):
            small_calls.append(prompt)
            return super().generate(prompt, max_tokens=max_tokens, **kwargs)

    class RecordingLarge(MockLargeModel):
        def generate(self, prompt: str, max_tokens: int = 512, **kwargs):
            large_calls.append(prompt)
            return super().generate(prompt, max_tokens=max_tokens, **kwargs)

    pipeline = RequestPipeline(
        settings=settings,
        pricing_table=pricing_table,
        cache=ExactCache(db_path=db_path),
        routing_strategy="quality_only",  # Prefers LARGE_MODEL_D
        small_adapter=RecordingSmall(
            model_id="google/gemini-2.5-flash",
            prompt_price_per_1m=0.075,
            completion_price_per_1m=0.30,
        ),
        large_adapter=RecordingLarge(
            model_id="anthropic/claude-3.7-sonnet",
            prompt_price_per_1m=3.0,
            completion_price_per_1m=15.0,
        ),
    )

    req = UserRequest(
        request_id="req_reselect_small",
        prompt="Classify this customer support ticket as billing or technical",
        task_parameters=TaskParameters(
            minimum_quality=0.70,
            maximum_cost_usd=0.0002,  # Allows SMALL_MODEL_C (~$0.00001) but excludes LARGE_MODEL_D (~$0.001)
        ),
    )

    result = pipeline.execute(req)
    assert result.final_tier == RouteTier.SMALL_MODEL_C
    assert len(small_calls) == 1
    assert len(large_calls) == 0
    assert any(step.get("step") == "constraint_reselection" for step in result.route_trace)


def test_neither_model_tier_feasible_makes_zero_adapter_calls(tmp_path, pricing_table):
    """When neither Tier C nor Tier D is feasible, fail fast before calling any adapter."""
    db_path = str(tmp_path / "infeasible_zero_calls.db")
    settings = Settings()
    settings.database_path = db_path

    small_calls: list[str] = []
    large_calls: list[str] = []

    class RecordingSmall(MockSmallModel):
        def generate(self, prompt: str, max_tokens: int = 512, **kwargs):
            small_calls.append(prompt)
            return super().generate(prompt, max_tokens=max_tokens, **kwargs)

    class RecordingLarge(MockLargeModel):
        def generate(self, prompt: str, max_tokens: int = 512, **kwargs):
            large_calls.append(prompt)
            return super().generate(prompt, max_tokens=max_tokens, **kwargs)

    pipeline = RequestPipeline(
        settings=settings,
        pricing_table=pricing_table,
        cache=ExactCache(db_path=db_path),
        routing_strategy="system_c",
        small_adapter=RecordingSmall(
            model_id="google/gemini-2.5-flash",
            prompt_price_per_1m=0.075,
            completion_price_per_1m=0.30,
        ),
        large_adapter=RecordingLarge(
            model_id="anthropic/claude-3.7-sonnet",
            prompt_price_per_1m=3.0,
            completion_price_per_1m=15.0,
        ),
    )

    req = UserRequest(
        request_id="req_neither_feasible",
        prompt="Explain distributed consensus algorithms",
        task_parameters=TaskParameters(
            minimum_quality=0.70,
            maximum_cost_usd=0.0000001,  # Neither Tier C nor Tier D can meet this
        ),
    )

    with pytest.raises(ConstraintsUnsatisfiableError):
        pipeline.execute(req)

    assert len(small_calls) == 0
    assert len(large_calls) == 0
