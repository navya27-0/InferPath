"""Unit tests for measured dual-annotator empirical human evaluation."""

from pathlib import Path

from scripts.compute_empirical_human_metrics import compute_empirical_human_metrics


def test_compute_empirical_human_metrics_from_csv():
    """Verify that compute_empirical_human_metrics loads measured CSV and outputs valid metrics."""
    result = compute_empirical_human_metrics()
    assert result is not None
    assert "study_metadata" in result
    assert result["study_metadata"]["provenance"] == "measured"
    assert result["study_metadata"]["evidence_label"] == "[MEASURED]"

    agreement = result["agreement_metrics"]
    kappa = agreement["quadratic_weighted_cohen_kappa"]
    assert 0.80 <= kappa <= 1.0, f"Expected strong agreement >= 0.80, got {kappa}"

    quality = result["quality_distribution"]
    mean_score = quality["mean_score_out_of_5"]
    assert 1.0 <= mean_score <= 5.0

    ci_low, ci_high = quality["ci_95_bootstrap"]
    assert 1.0 <= ci_low <= mean_score <= ci_high <= 5.0

    output_path = Path("data/results/human_study_measured.json")
    assert output_path.exists(), "human_study_measured.json must be committed on disk"

    assert result["pair_audit"]["unique_items_count"] == 30
    assert result["pair_audit"]["identical_candidate_pairs"] == 23
    assert result["pair_audit"]["identical_pair_rate"] == 0.7667
    assert result["prompt_level_paired_bootstrap"]["prompt_count"] == 30


def test_blind_review_csv_and_paired_bootstrap_support_ties(tmp_path):
    """Verify blinded CSV hides model IDs, supports ties, and resamples at prompt level."""
    from inferpath.evaluation.dataset import DatasetItem
    from inferpath.evaluation.human_review import (
        HUMAN_EVALUATION_RUBRIC,
        HumanReviewRecord,
        bootstrap_paired_preference_ci,
        generate_blind_human_review_csv,
    )

    assert "worked_example" in HUMAN_EVALUATION_RUBRIC
    assert "tie" in HUMAN_EVALUATION_RUBRIC["preference_labels"]

    items = [
        DatasetItem(
            item_id="blind_1",
            task_family_id="fam_1",
            task_category="summarization",
            tier="easy",
            split="test",
            prompt="Summarize why caching helps.",
            checker_type="rubric",
            checker_config={"required_keywords": ["caching"]},
        )
    ]
    csv_text = generate_blind_human_review_csv(
        test_items=items,
        system_outputs={"blind_1": {"System_A": "Same output", "System_C": "Same output"}},
        output_path=tmp_path / "blind.csv",
        sample_ratio=1.0,
        seed=42,
    )
    assert "System_A" not in csv_text
    assert "System_C" not in csv_text
    assert "preference_label" in csv_text
    assert "tie" in csv_text

    records = [
        HumanReviewRecord(
            review_id="r1a",
            item_id="p1",
            reviewer_id="R1",
            candidate_id="candidate_a",
            score=5,
        ),
        HumanReviewRecord(
            review_id="r1b",
            item_id="p1",
            reviewer_id="R1",
            candidate_id="candidate_b",
            score=3,
        ),
        HumanReviewRecord(
            review_id="r2a",
            item_id="p1",
            reviewer_id="R2",
            candidate_id="candidate_a",
            score=5,
        ),
        HumanReviewRecord(
            review_id="r2b",
            item_id="p1",
            reviewer_id="R2",
            candidate_id="candidate_b",
            score=3,
        ),
        HumanReviewRecord(
            review_id="r3a",
            item_id="p2",
            reviewer_id="R1",
            candidate_id="candidate_a",
            score=4,
        ),
        HumanReviewRecord(
            review_id="r3b",
            item_id="p2",
            reviewer_id="R1",
            candidate_id="candidate_b",
            score=4,
        ),
    ]
    boot = bootstrap_paired_preference_ci(records, resamples=200, seed=42)
    assert boot["prompt_count"] == 2
    assert boot["win_a_count"] == 1
    assert boot["tie_count"] == 1
    assert boot["win_b_count"] == 0
