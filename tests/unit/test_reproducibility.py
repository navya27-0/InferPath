"""Unit tests for reproducibility and public manifest module."""

from inferpath.evaluation.reproducibility import (
    compute_dict_sha256,
    compute_file_sha256,
    sanitize_run_manifest,
)


def test_compute_file_sha256():
    # Test on pyproject.toml
    h = compute_file_sha256("pyproject.toml")
    assert len(h) == 64
    assert h != "file_not_found"

    # Non-existent file
    h_none = compute_file_sha256("non_existent_file_xyz.txt")
    assert h_none == "file_not_found"


def test_compute_dict_sha256():
    d1 = {"b": 2, "a": 1}
    d2 = {"a": 1, "b": 2}
    # Deterministic canonical serialization
    assert compute_dict_sha256(d1) == compute_dict_sha256(d2)


def test_sanitize_run_manifest():
    raw = {
        "run_id": "run_test_01",
        "timestamp": "2026-10-19T00:00:00Z",
        "model_id": "test/model",
        "summary_metrics": {"total_items": 10},
    }
    sanitized = sanitize_run_manifest(raw)
    assert sanitized["run_id"] == "run_test_01"
    assert "network_and_transport" in sanitized
    assert "hashes" in sanitized


def test_resolve_frozen_config_changes_hash_on_threshold_change(tmp_path):
    """Changing q_min must yield a distinct configuration identity and fail strict match if unregistered."""
    from inferpath.evaluation.freeze_config import resolve_frozen_config

    reg_path = tmp_path / "reg.json"
    cfg1, hash1, matched1 = resolve_frozen_config(
        q_min=0.70, registry_path=reg_path, register_if_missing=True
    )
    assert matched1 is True
    assert cfg1 is not None and cfg1.config_hash == hash1

    _, hash2, matched2 = resolve_frozen_config(
        q_min=0.85, registry_path=reg_path, register_if_missing=False
    )
    assert hash2 != hash1
    assert matched2 is False


def test_ablation_no_cache_has_zero_hits_on_repeated_prompts(tmp_path):
    """CI regression check: ablation_no_cache must record 0 cache hits on repeated prompts."""
    from inferpath.evaluation.dataset import load_pilot_dataset
    from inferpath.evaluation.harness import ExperimentHarness
    from inferpath.models.enums import PrivacyClass

    ds = load_pilot_dataset()
    public_items = [i for i in ds.get_split("dev") if i.privacy_class == PrivacyClass.PUBLIC][:3]
    repeated = public_items + public_items

    harness = ExperimentHarness(adapter_mode="simulated", output_base_dir=tmp_path)
    summary, manifest, logs = harness.run_evaluation(
        system_id="ablation_no_cache", items=repeated, run_index=1, seed=42, split="dev"
    )
    assert manifest.cache_enabled is False
    assert summary.cache_hit_count == 0
    assert summary.cache_hit_rate == 0.0
    assert all(not entry["was_cached"] for entry in logs)
