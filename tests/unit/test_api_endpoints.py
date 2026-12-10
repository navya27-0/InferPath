"""Unit tests for FastAPI REST endpoints (/v1/respond, /v1/health)."""

import pytest
from fastapi.testclient import TestClient

from inferpath.api.main import create_app
from inferpath.cache.exact_cache import ExactCache
from inferpath.config.settings import PricingTable, Settings
from inferpath.handlers.mock_adapter import MockLargeModel, MockSmallModel
from inferpath.pipeline import RequestPipeline
from inferpath.security.budget import RunBudgetTracker


@pytest.fixture
def test_client(tmp_path):
    db_path = str(tmp_path / "api_test.db")
    settings = Settings()
    settings.database_path = db_path

    pricing_table = PricingTable(
        effective_date="2026-10-01",
        source="Test Pricing Table",
        rates_per_1m={
            "google/gemini-2.5-flash": {"prompt": 0.075, "completion": 0.30},
            "anthropic/claude-3.7-sonnet": {"prompt": 3.0, "completion": 15.0},
        },
    )

    small_adapter = MockSmallModel(
        model_id="google/gemini-2.5-flash",
        prompt_price_per_1m=0.075,
        completion_price_per_1m=0.30,
        simulated_base_latency_ms=40.0,
    )
    large_adapter = MockLargeModel(
        model_id="anthropic/claude-3.7-sonnet",
        prompt_price_per_1m=3.0,
        completion_price_per_1m=15.0,
        simulated_base_latency_ms=120.0,
    )

    pipeline = RequestPipeline(
        settings=settings,
        pricing_table=pricing_table,
        cache=ExactCache(db_path=db_path),
        small_adapter=small_adapter,
        large_adapter=large_adapter,
    )

    app = create_app(pipeline=pipeline)
    return TestClient(app)


def test_health_check(test_client):
    response = test_client.get("/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_health_probes(test_client):
    # Liveness probe
    live_resp = test_client.get("/health/live")
    assert live_resp.status_code == 200
    assert live_resp.json()["status"] == "alive"

    # Readiness probe
    ready_resp = test_client.get("/health/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] == "ready"

    # Dependencies probe
    dep_resp = test_client.get("/health/dependencies")
    assert dep_resp.status_code == 200
    dep_data = dep_resp.json()
    assert dep_data["status"] == "healthy"
    assert "cache_database" in dep_data["dependencies"]
    assert dep_data["dependencies"]["cache_database"]["status"] == "ok"
    assert dep_data["dependencies"]["cache_database"]["schema_version"] >= 1


def test_respond_successful_deterministic(test_client):
    payload = {
        "request_id": "api_req_1",
        "prompt": "Convert 25°C to Fahrenheit",
        "privacy_class": "public",
    }
    response = test_client.post("/v1/respond", json=payload)
    assert response.status_code == 200
    assert "X-RateLimit-Limit" in response.headers
    assert "X-RateLimit-Remaining" in response.headers

    data = response.json()
    assert data["request_id"] == "api_req_1"
    assert data["text"] == "77°F"
    assert data["route"] == "deterministic_a"
    assert data["rule_id"] == "R04"
    assert data["validated"] is True
    assert data["cost_usd"] == 0.0
    assert data["cost_provenance"] == "calculated"
    assert data["latency_provenance"] == "measured"
    assert isinstance(data["route_trace"], list)
    assert data["constraints_satisfied"] is True
    assert data["unsatisfied_constraints"] == []
    assert data["actual_calculated_cost_usd"] == 0.0


def test_respond_template_clarification(test_client):
    payload = {
        "request_id": "api_req_2",
        "prompt": "Draft a leave application for Bob for medical leave due to dental surgery",
        "privacy_class": "public",
    }
    response = test_client.post("/v1/respond", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data["needs_clarification"] is True
    assert "start_date" in data["text"]
    assert "end_date" in data["text"]


def test_respond_privacy_rejection(test_client):
    payload = {
        "request_id": "api_req_3",
        "prompt": "Summarize confidential employee contracts",
        "privacy_class": "confidential_private",
    }
    response = test_client.post("/v1/respond", json=payload)
    assert response.status_code == 403
    assert response.json()["code"] == "PRIVACY_BLOCKED"


def test_respond_empty_prompt_bad_request(test_client):
    payload = {
        "request_id": "api_req_4",
        "prompt": "   ",
        "privacy_class": "public",
    }
    response = test_client.post("/v1/respond", json=payload)
    assert response.status_code == 400


def test_respond_budget_cap_exceeded(tmp_path):
    """Budget cap violation returns HTTP 402."""
    db_path = str(tmp_path / "budget_api.db")
    settings = Settings()
    settings.database_path = db_path

    pricing_table = PricingTable(
        effective_date="2026-10-01",
        source="Test Pricing Table",
        rates_per_1m={
            "google/gemini-2.5-flash": {"prompt": 0.075, "completion": 0.30},
            "anthropic/claude-3.7-sonnet": {"prompt": 3.0, "completion": 15.0},
        },
    )

    # Budget tracker with zero remaining budget
    zero_budget = RunBudgetTracker(max_usd=0.000001, pricing_table=pricing_table)
    # Deplete budget
    zero_budget.spent_usd = 0.000001

    pipeline = RequestPipeline(
        settings=settings,
        pricing_table=pricing_table,
        cache=ExactCache(db_path=db_path),
        budget_tracker=zero_budget,
    )

    client = TestClient(create_app(pipeline=pipeline))
    payload = {
        "request_id": "api_req_budget",
        "prompt": "Synthesize deep mathematical concepts",
        "privacy_class": "public",
    }
    response = client.post("/v1/respond", json=payload)
    assert response.status_code == 402
    assert response.json()["code"] == "BUDGET_EXCEEDED"


@pytest.mark.asyncio
async def test_api_runs_same_policy_as_benchmark_system_c_sync_and_async(tmp_path):
    """Default API app must run the identical System_C policy as ExperimentHarness (sync & async)."""
    from inferpath.evaluation.harness import ExperimentHarness
    from inferpath.models.domain import TaskParameters, UserRequest
    from inferpath.models.enums import PrivacyClass

    harness = ExperimentHarness(adapter_mode="simulated", output_base_dir=tmp_path / "harness")
    bench_pipeline = harness._create_pipeline_for_system(
        "System_C", cache_db_path=str(tmp_path / "bench.db")
    )

    # Default API app (no pipeline injected) must default to system_c strategy
    api_app = create_app(deployment_mode="local-demo")
    api_client = TestClient(api_app)

    req_payload = {
        "request_id": "parity_req_1",
        "prompt": "Summarize why exact caching helps repetitive prompts",
        "privacy_class": "public",
        "minimum_quality": 0.70,
        "maximum_cost_usd": 0.05,
        "maximum_latency_ms": 500.0,
    }
    domain_req = UserRequest(
        request_id="parity_req_1",
        prompt=req_payload["prompt"],
        privacy_class=PrivacyClass.PUBLIC,
        task_parameters=TaskParameters(
            minimum_quality=0.70,
            maximum_cost_usd=0.05,
            maximum_latency_ms=500.0,
        ),
    )

    # 1. Synchronous benchmark execution
    bench_sync = bench_pipeline.execute(domain_req)
    # 2. Asynchronous benchmark execution
    bench_async = await bench_pipeline.execute_async(
        domain_req.model_copy(update={"request_id": "parity_req_1_async"})
    )
    # 3. API execution (calls execute_async internally)
    api_resp = api_client.post("/v1/respond", json=req_payload)
    assert api_resp.status_code == 200
    api_data = api_resp.json()

    bench_sync_sel = next(s for s in bench_sync.route_trace if s.get("step") == "route_selection")
    bench_async_sel = next(s for s in bench_async.route_trace if s.get("step") == "route_selection")
    api_sel = next(s for s in api_data["route_trace"] if s.get("step") == "route_selection")

    assert (
        api_sel["strategy"]
        == bench_sync_sel["strategy"]
        == bench_async_sel["strategy"]
        == "system_c"
    )
    assert (
        api_sel["selected_tier"]
        == bench_sync_sel["selected_tier"]
        == bench_async_sel["selected_tier"]
    )
    assert (
        api_data["constraints_satisfied"]
        == bench_sync.constraints_satisfied
        == bench_async.constraints_satisfied
    )
    assert api_data["route"] == bench_sync.final_tier.value == bench_async.final_tier.value
