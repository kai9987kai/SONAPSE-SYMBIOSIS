"""Primary 5-seed preregistered experiment suite (`seeds=[101, 202, 303, 404, 505]`)."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonapse_symbiosis.experiments.runner import run_tier_campaign  # noqa: E402


def main() -> None:
    summary = run_tier_campaign(tier="primary", config_path=ROOT / "configs" / "experiment_budgets.json", resume=True)
    print(f"[PRIMARY] Completed {summary['n_replicates']} seeds in {summary['total_campaign_wall_seconds']:.2f}s")
    for arm, stats in summary["aggregated_arms"].items():
        d_m = stats["disconnected_synergy_acc"]["mean"]
        d_sd = stats["disconnected_synergy_acc"]["sd"]
        c_m = stats["connected_synergy_acc"]["mean"]
        r_m = stats["native_retention_acc"]["mean"]
        mt_m = stats["multitask_acc"]["mean"]
        print(
            f"  {arm:28s} | conn={c_m:.3f} | disc={d_m:.3f}±{d_sd:.3f} "
            f"| ret={r_m:.3f} | mt={mt_m:.3f} | bits={stats['mean_wire_bits']:.0f}"
        )
    print("\n=== Preregistered Statistical Comparisons (Holm-Bonferroni adjusted) ===")
    for comp in summary["statistical_comparisons"]:
        print(
            f"  {comp['comparison']}: diff={comp['mean_diff']:+.4f}, dz={comp['cohens_dz']:.2f}, "
            f"p_raw={comp['p_ttest']:.5f}, p_holm={comp['p_holm_adjusted']:.5f}, sig={comp['significant_alpha_05']}"
        )


if __name__ == "__main__":
    main()
