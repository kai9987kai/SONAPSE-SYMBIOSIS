"""Quick smoke-test command (`seed=[7]`) verifying end-to-end execution within budget."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonapse_symbiosis.experiments.runner import run_tier_campaign  # noqa: E402


def main() -> None:
    summary = run_tier_campaign(tier="smoke", config_path=ROOT / "configs" / "experiment_budgets.json", resume=False)
    print(f"[SMOKE] Completed in {summary['total_campaign_wall_seconds']:.2f}s | peak RAM={summary['max_seed_ram_mb']:.1f}MB")
    for arm, stats in summary["aggregated_arms"].items():
        print(
            f"  {arm:28s} | conn={stats['connected_synergy_acc']['mean']:.3f} "
            f"| disc={stats['disconnected_synergy_acc']['mean']:.3f} "
            f"| ret={stats['native_retention_acc']['mean']:.3f}"
        )


if __name__ == "__main__":
    main()
