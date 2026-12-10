"""Unit tests for the balanced held-out live protocol, cache disable flag, and task-level summaries."""

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inferpath.evaluation.dataset import load_pilot_dataset  # noqa: E402
from inferpath.evaluation.harness import ExperimentHarness  # noqa: E402
from inferpath.models.enums import PrivacyClass  # noqa: E402
from scripts.run_real_evaluation import select_heldout_items, summarize_system_logs  # noqa: E402


def test_heldout_real_subset_is_balanced_public_and_unseen():
    """Verify frozen heldout subset uses only unseen non-sensitive test items balanced across tasks."""
    subset_path = REPO_ROOT / "data" / "heldout_real_subset.json"
    assert subset_path.exists()
    manifest = json.loads(subset_path.read_text(encoding="utf-8"))

    item_ids = manifest["item_ids"]
    assert 50 <= len(item_ids) <= 100
    assert len(set(item_ids)) == len(item_ids)

    expected_sha = hashlib.sha256(json.dumps(item_ids).encode("utf-8")).hexdigest()
    assert manifest["item_ids_sha256"] == expected_sha

    dataset = load_pilot_dataset()
    selected = select_heldout_items(dataset, split="test", sample_size=len(item_ids))
    assert len(selected) == len(item_ids)

    # Every item must come strictly from test split and be public
    assert all(item.split == "test" for item in selected)
    assert all(item.privacy_class == PrivacyClass.PUBLIC for item in selected)

    # Balanced across all 8 categories
    cat_counts: dict[str, int] = {}
    for item in selected:
        cat_counts[item.task_category] = cat_counts.get(item.task_category, 0) + 1
    assert len(cat_counts) == 8
    assert all(count == 8 for count in cat_counts.values())


def test_harness_disable_cache_prevents_cache_hits_on_repeated_prompts(tmp_path):
    """Verify disable_cache=True forces cold execution even when prompts repeat."""
    dataset = load_pilot_dataset()
    public_items = [i for i in dataset.get_split("dev") if i.privacy_class == PrivacyClass.PUBLIC][
        :3
    ]
    repeated_items = public_items + public_items  # Repeat exact prompts

    harness = ExperimentHarness(
        adapter_mode="simulated",
        output_base_dir=tmp_path,
        disable_cache=True,
    )
    summary, _, logs = harness.run_evaluation(
        system_id="System_C",
        items=repeated_items,
        run_index=1,
        seed=42,
        split="dev",
    )
    assert summary.cache_hit_rate == 0.0
    assert all(not entry["was_cached"] for entry in logs)


def test_summarize_system_logs_computes_cost_per_success_and_task_breakdown():
    """Verify summarize_system_logs calculates per-task quality, cost/success, and p50/p95 latencies."""
    logs = [
        {
            "item_id": "a1",
            "task_category": "classification",
            "meets_q_min": True,
            "cost_usd_calculated": 0.0001,
            "judge_cost_usd": 0.00005,
            "latency_ms": 100.0,
        },
        {
            "item_id": "a2",
            "task_category": "classification",
            "meets_q_min": False,
            "cost_usd_calculated": 0.0001,
            "judge_cost_usd": 0.00005,
            "latency_ms": 200.0,
        },
        {
            "item_id": "b1",
            "task_category": "summarization",
            "meets_q_min": True,
            "cost_usd_calculated": 0.0004,
            "judge_cost_usd": 0.00005,
            "latency_ms": 400.0,
        },
    ]
    stats = summarize_system_logs(logs)
    assert stats["total_items"] == 3
    assert stats["successful_answers"] == 2
    assert stats["generation_cost_usd"] == 0.0006
    assert stats["cost_per_successful_answer_usd"] == 0.0003
    assert stats["p50_latency_ms"] == 200.0
    assert stats["p95_latency_ms"] >= 380.0
    assert stats["quality_by_task"]["classification"]["quality_pass_rate"] == 0.5
    assert stats["quality_by_task"]["classification"]["cost_per_successful_answer_usd"] == 0.0002
    assert stats["quality_by_task"]["summarization"]["quality_pass_rate"] == 1.0
    assert stats["quality_by_task"]["summarization"]["cost_per_successful_answer_usd"] == 0.0004
