"""Evaluates the outcome-trained learned router on dev-split OracleEvaluator outcomes."""

from __future__ import annotations

import json
from pathlib import Path

from inferpath.evaluation.dataset import load_pilot_dataset
from inferpath.evaluation.oracle import build_outcome_training_rows
from inferpath.router.strategies import (
    generate_learned_router_calibration_plot,
    train_and_evaluate_outcome_router,
)

OUTPUT_JSON = Path("data/results/learned_router_evaluation.json")
OUTPUT_IMG = Path("docs/img/learned_router_calibration.png")


def main() -> None:
    dataset = load_pilot_dataset()
    dev_items = dataset.get_split("dev")
    eligible_rows, full_grid = build_outcome_training_rows(dev_items, q_min=0.70)
    router, report = train_and_evaluate_outcome_router(eligible_rows, val_fraction=0.25, seed=42)

    report["dev_items_count"] = len(dev_items)
    report["untried_or_ineligible_grid_rows"] = sum(1 for row in full_grid if row["passed"] is None)
    report["frozen_threshold_used_by_router"] = router.threshold

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    generate_learned_router_calibration_plot(report, OUTPUT_IMG)
    print(
        f"Outcome-trained router: val Brier={report['logistic_regression']['val_brier_score']:.4f} "
        f"(tier-rate baseline={report['historical_tier_rate_baseline']['val_brier_score']:.4f}), "
        f"frozen threshold={report['frozen_threshold']:.2f}, "
        f"family overlap={report['family_overlap_count']}"
    )


if __name__ == "__main__":
    main()
