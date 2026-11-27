"""Resumable campaign continuation command (`--tier smoke|pilot|primary`)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonapse_symbiosis.experiments.runner import run_tier_campaign  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume an interrupted SONAPSE-SYMBIOSIS tier campaign.")
    parser.add_argument("--tier", choices=["smoke", "pilot", "primary"], default="primary")
    args = parser.parse_args()
    summary = run_tier_campaign(tier=args.tier, config_path=ROOT / "configs" / "experiment_budgets.json", resume=True)
    print(f"[RESUME:{args.tier}] Verified all {summary['n_replicates']} seed replicates.")


if __name__ == "__main__":
    main()
