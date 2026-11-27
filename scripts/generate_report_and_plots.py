"""Generate matplotlib plots from actual experimental measurements and bundle dashboard telemetry."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    primary_path = ROOT / "results" / "primary" / "campaign_summary.json"
    if not primary_path.exists():
        raise FileNotFoundError(f"Primary summary not found at {primary_path}. Run scripts/run_primary.py first.")

    summary = json.loads(primary_path.read_text(encoding="utf-8"))
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    arms_order = [
        "C1_ISOLATED",
        "C2_TEXT_STRUCTURED_COMM",
        "C3_LEARNED_LATENT_COMM",
        "C4_TEMP_JOINT_INFERENCE",
        "C5_TEMP_TEACHER_TRANSFER",
        "C6_JOINT_PLASTICITY",
        "C7_PERMANENT_GRAFT",
        "B1_MONOLITHIC_MATCHED",
        "B2_STANDALONE_DISTILLATION",
    ]
    short_labels = [
        "C1\nIsolated",
        "C2\nTextComm",
        "C3\nLatentComm",
        "C4\nTempTool",
        "C5\nTeacherXfer",
        "C6\nJointPlast",
        "C7\nPermGraft",
        "B1\nMonolithic",
        "B2\nOfflineKD",
    ]
    agg = summary["aggregated_arms"]

    # --- Figure 1: Connected vs Disconnected Synergy Accuracy across all 9 arms ---
    conn_means = [agg[a]["connected_synergy_acc"]["mean"] for a in arms_order]
    conn_sds = [agg[a]["connected_synergy_acc"]["sd"] for a in arms_order]
    disc_means = [agg[a]["disconnected_synergy_acc"]["mean"] for a in arms_order]
    disc_sds = [agg[a]["disconnected_synergy_acc"]["sd"] for a in arms_order]

    x = np.arange(len(arms_order))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 5.0), dpi=160)
    ax.bar(x - w / 2, conn_means, w, yerr=conn_sds, capsize=3, label="While Connected / Active", color="#2563eb", alpha=0.88)
    ax.bar(x + w / 2, disc_means, w, yerr=disc_sds, capsize=3, label="After Complete Disconnection", color="#10b981", alpha=0.88)
    ax.axhline(0.125, color="#64748b", linestyle="--", linewidth=1.0, label="8-Class Uniform Chance (0.125)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylabel("Sealed Test Synergy Accuracy (mean ± SD, N=5 seeds)")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("SONAPSE-SYMBIOSIS: Temporary External Tool Use (C4) vs Durable Post-Disconnect Competence (C5, C7)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_connected_vs_disconnected.png")
    plt.close(fig)

    # --- Figure 2: Native Retention vs Post-Disconnect Synergy Transfer ---
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=160)
    palette = ["#64748b", "#f59e0b", "#3b82f6", "#ef4444", "#059669", "#8b5cf6", "#0d9488", "#dc2626", "#6366f1"]
    for i, a in enumerate(arms_order):
        rx = agg[a]["native_retention_acc"]["mean"]
        ry = agg[a]["disconnected_synergy_acc"]["mean"]
        rx_sd = agg[a]["native_retention_acc"]["sd"]
        ry_sd = agg[a]["disconnected_synergy_acc"]["sd"]
        ax.errorbar(rx, ry, xerr=rx_sd, yerr=ry_sd, fmt="o", markersize=8, capsize=3, color=palette[i], label=short_labels[i].replace("\n", " "))
    ax.set_xlabel("Host Native Skill Retention Accuracy (Math Symbolic)")
    ax.set_ylabel("Post-Disconnection Synergy Composite Accuracy")
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Plasticity-Stability Pareto Frontier: Retention vs Durable Transfer")
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_retention_vs_transfer.png")
    plt.close(fig)

    # --- Figure 3: 6-Mini-Brain Society Routing & Causal Leave-One-Module-Out (LOMO) ---
    seeds_rep = summary["seed_reports"]
    soc_modes = {
        "Learned Router\n(Shared Plast.)": [r["society_and_ablations"]["learned_router_multitask_acc"] for r in seeds_rep],
        "Rule Router\n(Hand-Authored)": [r["society_and_ablations"]["rule_router_multitask_acc"] for r in seeds_rep],
        "Independent\nSpecialists": [r["society_and_ablations"]["independent_specialist_multitask_acc"] for r in seeds_rep],
        "Monolithic\nMatched (B1)": [r["arms"]["B1_MONOLITHIC_MATCHED"]["multitask_acc"] for r in seeds_rep],
        "Shuffled\nMessages": [r["society_and_ablations"]["message_shuffled_multitask_acc"] for r in seeds_rep],
    }
    brain_keys = list(seeds_rep[0]["society_and_ablations"]["lomo_accuracy_drops"].keys())
    lomo_means = [float(np.mean([r["society_and_ablations"]["lomo_accuracy_drops"][bk] for r in seeds_rep])) for bk in brain_keys]
    lomo_sds = [float(np.std([r["society_and_ablations"]["lomo_accuracy_drops"][bk] for r in seeds_rep], ddof=1)) if len(seeds_rep) > 1 else 0.0 for bk in brain_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=160)
    m_lbls = list(soc_modes.keys())
    m_vals = [float(np.mean(soc_modes[k])) for k in m_lbls]
    m_sds = [float(np.std(soc_modes[k], ddof=1)) if len(seeds_rep) > 1 else 0.0 for k in m_lbls]
    ax1.bar(np.arange(len(m_lbls)), m_vals, yerr=m_sds, capsize=3, color=["#059669", "#3b82f6", "#f59e0b", "#6366f1", "#ef4444"])
    ax1.set_xticks(np.arange(len(m_lbls)))
    ax1.set_xticklabels(m_lbls, fontsize=8)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("5-Domain Multi-Task Accuracy")
    ax1.set_title("Cooperative Mini-Brains vs Matched Baselines")
    ax1.grid(axis="y", alpha=0.25)

    clean_bk = [bk.replace("_", "\n") for bk in brain_keys]
    ax2.bar(np.arange(len(brain_keys)), lomo_means, yerr=lomo_sds, capsize=3, color="#7c3aed")
    ax2.axhline(0.0, color="#334155", linewidth=0.8)
    ax2.set_xticks(np.arange(len(brain_keys)))
    ax2.set_xticklabels(clean_bk, fontsize=8)
    ax2.set_ylabel("Multi-Task Accuracy Drop When Removed (Δ)")
    ax2.set_title("Causal Leave-One-Module-Out (LOMO) Contribution")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_minibrains_and_causal_lomo.png")
    plt.close(fig)

    # --- Figure 4: Permanent Graft Alignment Controls & Async Delay Stability ---
    gc = summary["graft_negative_controls"]
    gc_keys = ["none", "scrambled_donor", "shuffled_modes", "random_init_graft"]
    gc_names = ["Aligned Donor\n(Authentic)", "Scrambled\nDonor Units", "Shuffled\nLaplacian Modes", "Random-Init\nGraft"]
    gc_m = [gc[k]["mean"] for k in gc_keys]
    gc_s = [gc[k]["sd"] for k in gc_keys]

    delays = [d["delay_steps"] for d in seeds_rep[0]["async_delay_sweep"]]
    delay_coop_m = [
        float(np.mean([r["async_delay_sweep"][di]["cooperative_accuracy"] for r in seeds_rep]))
        for di in range(len(delays))
    ]
    delay_disc_m = [
        float(np.mean([r["async_delay_sweep"][di]["post_disconnect_host_accuracy"] for r in seeds_rep]))
        for di in range(len(delays))
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    ax1.bar(np.arange(len(gc_keys)), gc_m, yerr=gc_s, capsize=3, color=["#0d9488", "#f97316", "#eab308", "#94a3b8"])
    ax1.set_xticks(np.arange(len(gc_keys)))
    ax1.set_xticklabels(gc_names, fontsize=8.5)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Early Post-Graft Synergy Accuracy")
    ax1.set_title("Circuit Alignment vs Negative Donor Controls")
    ax1.grid(axis="y", alpha=0.25)

    ax2.plot(delays, delay_coop_m, marker="o", linewidth=2.0, color="#2563eb", label="Connected Cooperative Acc")
    ax2.plot(delays, delay_disc_m, marker="s", linestyle="--", linewidth=1.8, color="#dc2626", label="Post-Disconnect Host Baseline")
    ax2.set_xlabel("Asynchronous Signal Delay (Steps)")
    ax2.set_ylabel("Synergy Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Host Stability Under Delayed / Jittered Signals")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_graft_controls_and_delay_sweep.png")
    plt.close(fig)

    # --- Figure 5: Epistemic Hallucination Arbitration & Multi-Hop Error Propagation ---
    ha = summary["hallucination_arbitration"]
    h_keys = [
        "M1_INDEPENDENT_CONFIDENCE",
        "M2_SIMPLE_MAJORITY",
        "M3_EVIDENCE_WEIGHTED",
        "M4_LEARNED_UNCERTAINTY",
        "M5_CALIBRATED_ABSTENTION",
    ]
    h_lbls = ["M1\nIndepConf", "M2\nMajority", "M3\nEvidWeight", "M4\nLearnedUnc", "M5\nCalibAbstain"]
    overall_m = [ha[k]["overall_exact_accuracy"]["mean"] for k in h_keys]
    abstain_m = [ha[k]["unanswerable_abstain_rate"]["mean"] for k in h_keys]
    false_adopt_m = [ha[k]["adversarial_false_claim_adoption"]["mean"] for k in h_keys]

    hops = [1, 2, 3]
    ung_hops = [
        float(np.mean([r["hallucination_study"]["error_propagation"]["unguarded_false_adoption_by_hop"][hi] for r in seeds_rep]))
        for hi in range(3)
    ]
    chk_hops = [
        float(np.mean([r["hallucination_study"]["error_propagation"]["crosschecked_false_adoption_by_hop"][hi] for r in seeds_rep]))
        for hi in range(3)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=160)
    xh = np.arange(len(h_keys))
    wh = 0.26
    ax1.bar(xh - wh, overall_m, wh, label="Overall Epistemic Acc ↑", color="#059669")
    ax1.bar(xh, abstain_m, wh, label="Unanswerable Abstain ↑", color="#3b82f6")
    ax1.bar(xh + wh, false_adopt_m, wh, label="False-Claim Adoption ↓", color="#ef4444")
    ax1.set_xticks(xh)
    ax1.set_xticklabels(h_lbls, fontsize=8)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_title("Epistemic Arbitration Strategies (N=5 Seeds)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    ax2.plot(hops, ung_hops, marker="o", linewidth=2.2, color="#ef4444", label="Unguarded Relay")
    ax2.plot(hops, chk_hops, marker="s", linewidth=2.2, color="#059669", label="Cross-Checked Evidence Gate")
    ax2.set_xticks(hops)
    ax2.set_xticklabels(["Hop 1", "Hop 2", "Hop 3"])
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Adversarial False-Claim Adoption Rate")
    ax2.set_title("Multi-Hop Hallucination Propagation Across Network")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_hallucination_arbitration.png")
    plt.close(fig)

    # --- Bundle real measured telemetry for dashboard/index.html ---
    pilot_rev_path = ROOT / "results" / "pilot" / "ai_review_summary.json"
    pilot_rev = json.loads(pilot_rev_path.read_text(encoding="utf-8")) if pilot_rev_path.exists() else {"records": [], "batch_outcomes": []}

    antipode_sample = []
    antipode_files = sorted((ROOT / "results" / "primary").glob("antipode_negative_s*.jsonl"))
    if antipode_files:
        for line in antipode_files[0].read_text(encoding="utf-8").splitlines()[:20]:
            if line.strip():
                antipode_sample.append(json.loads(line))

    rep0 = seeds_rep[0]
    bundle = {
        "generated_from": "results/primary/campaign_summary.json",
        "n_replicates": summary["n_replicates"],
        "seeds": summary["seeds"],
        "total_campaign_wall_seconds": summary["total_campaign_wall_seconds"],
        "aggregated_arms": summary["aggregated_arms"],
        "statistical_comparisons": summary["statistical_comparisons"],
        "graft_negative_controls": summary["graft_negative_controls"],
        "bidirectional_transfer": summary["bidirectional_transfer"],
        "hallucination_arbitration": summary["hallucination_arbitration"],
        "candidate_breakthroughs_flagged": summary["candidate_breakthroughs_flagged"],
        "sample_seed": {
            "seed": rep0["seed"],
            "lifecycle_timeline": rep0["lifecycle_timeline_sample"],
            "signal_traces": rep0["signal_traces_sample"],
            "async_delay_sweep": rep0["async_delay_sweep"],
            "society_and_ablations": rep0["society_and_ablations"],
            "memory_contamination": rep0["hallucination_study"]["memory_contamination"],
            "claim_logs_sample": rep0["hallucination_study"]["claim_logs_sample"][:15],
        },
        "ai_review_summary": pilot_rev,
        "antipode_sample": antipode_sample,
    }
    dash_bundle_path = ROOT / "dashboard" / "data_bundle.js"
    dash_bundle_path.write_text(
        "window.SONAPSE_SYMBIOSIS_DATA = " + json.dumps(bundle, indent=2) + ";\n",
        encoding="utf-8",
    )
    print(f"[REPORT] Saved 5 measured figures to {fig_dir} and updated {dash_bundle_path}")


if __name__ == "__main__":
    main()
