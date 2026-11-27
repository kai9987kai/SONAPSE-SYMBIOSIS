"""CLI for inspecting pending high-uncertainty/disagreement events and applying validated AI review decisions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonapse_symbiosis.core.checkpoint import ImmutableCheckpoint  # noqa: E402
from sonapse_symbiosis.experiments.runner import eval_module_acc  # noqa: E402
from sonapse_symbiosis.minibrains.society import CooperativeMiniBrainSociety  # noqa: E402
from sonapse_symbiosis.supervision.review import ActiveAIReviewManager, CandidateReviewEvent  # noqa: E402
from sonapse_symbiosis.tasks.datasets import NUM_CLASSES, OBS_DIM, build_multi_domain_suite  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or apply Antigravity event-batch review decisions.")
    parser.add_argument("--show", action="store_true", help="Print compact summary of pending pilot review batches")
    parser.add_argument("--decisions-file", type=str, default="", help="Path to JSON file of genuine supervisor decisions")
    args = parser.parse_args()

    pending_path = ROOT / "results" / "pilot" / "pending_ai_review_batches.json"
    if not pending_path.exists():
        print("No pending pilot review batches found. Run `python scripts/run_pilot.py` first.")
        return

    batches = json.loads(pending_path.read_text(encoding="utf-8"))
    if args.show or not args.decisions_file:
        for b in batches:
            print(f"=== Seed {b['seed']} ({len(b['events'])} compact high-priority events) ===")
            for ev in b["events"]:
                print(
                    f"  {ev['event_id']} | reason={ev['priority_reason']:20s} | pred={ev['predicted_class']} "
                    f"| auto_target={ev['automatic_verifier_target']} ({ev['automatic_judgement']}) "
                    f"| uncert={ev['uncertainty']:.3f} | disag_js={ev['disagreement_js']:.3f} | peers={ev['peer_predictions']}"
                )
        if not args.decisions_file:
            return

    dec_payload = json.loads(Path(args.decisions_file).read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs" / "experiment_budgets.json").read_text(encoding="utf-8"))
    splits_cfg = cfg["data_splits"]

    mgr = ActiveAIReviewManager(
        max_batches=2,
        max_events_per_batch=8,
        journal_path=ROOT / "results" / "pilot" / "ai_intervention_journal.jsonl",
    )
    batch_outcomes = []
    for b in batches:
        seed = int(b["seed"])
        seed_decisions = dec_payload.get(str(seed), [])
        if not seed_decisions:
            continue
        events = [CandidateReviewEvent(**ev) for ev in b["events"]]
        ckpt_path = ROOT / "checkpoints" / "pilot" / f"pilot_society_s{seed}.pt"
        society = CooperativeMiniBrainSociety(input_dim=OBS_DIM, num_classes=NUM_CLASSES, latent_dim=48, seed=seed + 100)
        ckpt = ImmutableCheckpoint.load_from_disk(ckpt_path)
        ckpt.restore(society)

        suite = build_multi_domain_suite(
            seed=seed,
            n_train=int(splits_cfg["train_samples_per_domain"]),
            n_val=int(splits_cfg["val_samples_per_domain"]),
            n_test=int(splits_cfg["sealed_test_samples_per_domain"]),
        )
        syn_va = suite["synergy_composite"]["val"]
        outcome = mgr.apply_and_validate_decisions(
            society_module=society,
            events=events,
            decisions=seed_decisions,
            val_obs=syn_va.obs,
            val_labels=syn_va.labels,
            eval_fn=eval_module_acc,
            seed=seed,
        )
        post_ckpt = ImmutableCheckpoint.capture(
            checkpoint_id=f"pilot_society_post_review_s{seed}",
            module=society,
            module_id="cooperative_society",
            seed=seed,
            parent_checkpoint_id=ckpt.checkpoint_id,
            metadata=outcome,
        )
        post_ckpt.save_to_disk(ROOT / "checkpoints" / "pilot" / f"pilot_society_post_review_s{seed}.pt")
        outcome["seed"] = seed
        batch_outcomes.append(outcome)
        print(
            f"[AI-REVIEW seed={seed}] pre_val={outcome['pre_val_accuracy']:.4f} -> "
            f"post_val={outcome['post_val_accuracy']:.4f} | accepted={outcome['validation_accepted']} "
            f"| antigravity_direct={outcome['antigravity_direct_count']} | auto={outcome['automated_count']}"
        )

    summary_out = {
        "batch_outcomes": batch_outcomes,
        "records": [r.to_dict() for r in mgr.records],
        "journal_chain_verified": mgr.journal.verify_chain(),
    }
    (ROOT / "results" / "pilot" / "ai_review_summary.json").write_text(
        json.dumps(summary_out, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
