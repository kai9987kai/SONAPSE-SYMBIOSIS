"""Bounded pilot command (`seeds=[11, 29]`) + exports compact event batches for Antigravity review."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonapse_symbiosis.experiments.runner import run_tier_campaign  # noqa: E402


def main() -> None:
    summary = run_tier_campaign(tier="pilot", config_path=ROOT / "configs" / "experiment_budgets.json", resume=False)
    print(f"[PILOT] Completed in {summary['total_campaign_wall_seconds']:.2f}s | seeds={summary['seeds']}")
    for arm, stats in summary["aggregated_arms"].items():
        print(
            f"  {arm:28s} | conn={stats['connected_synergy_acc']['mean']:.3f} "
            f"| disc={stats['disconnected_synergy_acc']['mean']:.3f} "
            f"| ret={stats['native_retention_acc']['mean']:.3f} "
            f"| mt={stats['multitask_acc']['mean']:.3f}"
        )
    print(f"[PILOT] Exported review batches -> results/pilot/pending_ai_review_batches.json")


if __name__ == "__main__":
    main()
