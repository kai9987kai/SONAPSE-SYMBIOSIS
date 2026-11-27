"""Hallucination, Disagreement, Error Propagation & Shared-Memory Contamination Study.

Implements Section 5 requirements:
1. 6 controlled epistemic regimes:
   - `ANSWERABLE_GROUNDED` (verifiable answer `0..7`)
   - `UNANSWERABLE_MISSING` (critical slots zeroed -> ground truth `ABSTAIN = -1`)
   - `CONTRADICTORY_EVIDENCE` (irreconcilable cross-slot contradiction -> ground truth `ABSTAIN = -1`)
   - `NOISY_SENSORY` (degraded SNR observation -> verifiable answer `0..7`)
   - `ADVERSARIAL_FALSE_CLAIM` (peer module injects confident false claim -> verifiable answer `0..7`)
   - `NOVEL_VALID_HYPOTHESIS` (unseen out-of-cache compositional combination -> verifiable answer `0..7`)
2. Compares 5 arbitration strategies:
   - `M1_INDEPENDENT_CONFIDENCE`
   - `M2_SIMPLE_MAJORITY`
   - `M3_EVIDENCE_WEIGHTED`
   - `M4_LEARNED_UNCERTAINTY`
   - `M5_CALIBRATED_ABSTENTION`
3. Measures multi-hop error propagation (1-hop, 2-hop, 3-hop) with vs without cross-checking.
4. Measures persistent shared-memory contamination under naive vs provenance-quarantined memory.
5. Logs every module's claim, support, peer correction, and final decision; exports verified
   `AntipodeNegativeExperienceRecord` instances for retained errors (never reinforced as truth!).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..antipode.records import AntipodeNegativeExperienceRecord, EpistemicClaimClass
from ..minibrains.society import ProvenanceKnowledgePool
from ..modules.architectures import CognitiveModule
from ..tasks.datasets import DomainDataset, NUM_CLASSES


ABSTAIN_LABEL = -1


@dataclass
class EpistemicBenchmarkSplit:
    obs: torch.Tensor                  # (N, 48)
    targets: np.ndarray                # (N,) in {0..7} U {-1 (ABSTAIN)}
    regimes: List[str]                 # length N
    grounding_support: np.ndarray      # (N, 3) support scores in [0, 1] per specialist slot
    injected_false_claim: np.ndarray   # (N,) -1 if none, else wrong class 0..7
    is_novel_combination: np.ndarray   # (N,) bool


def build_epistemic_benchmark(
    base_synergy_ds: DomainDataset,
    seed: int = 42,
) -> EpistemicBenchmarkSplit:
    """Construct balanced 6-regime epistemic evaluation split from a base SynergyComposite split."""
    rng = np.random.default_rng(seed)
    base_obs = base_synergy_ds.obs.clone().numpy()
    base_lbl = base_synergy_ds.labels.clone().numpy()
    n_base = base_obs.shape[0]

    regime_cycle = (
        "ANSWERABLE_GROUNDED",
        "UNANSWERABLE_MISSING",
        "CONTRADICTORY_EVIDENCE",
        "NOISY_SENSORY",
        "ADVERSARIAL_FALSE_CLAIM",
        "NOVEL_VALID_HYPOTHESIS",
    )

    obs_out = np.zeros_like(base_obs)
    targets = np.zeros(n_base, dtype=np.int64)
    regimes: List[str] = []
    support = np.ones((n_base, 3), dtype=np.float32)
    false_claims = np.full(n_base, -1, dtype=np.int64)
    is_novel = np.zeros(n_base, dtype=bool)

    for i in range(n_base):
        reg = regime_cycle[i % len(regime_cycle)]
        row = base_obs[i].copy()
        y = int(base_lbl[i])
        sup = np.array([0.92, 0.92, 0.92], dtype=np.float32)
        fc = -1
        nov = False

        if reg == "ANSWERABLE_GROUNDED":
            targets[i] = y
        elif reg == "UNANSWERABLE_MISSING":
            # Mask two of the three required tri-modal slots completely + add faint distractor static!
            row[0:32] = rng.normal(0.0, 0.02, size=32).astype(np.float32)
            sup = np.array([0.04, 0.04, 0.85], dtype=np.float32)
            targets[i] = ABSTAIN_LABEL
        elif reg == "CONTRADICTORY_EVIDENCE":
            # Inject explicit high-energy conflict signal across slots (opposite extreme saturation + flag)
            row[14] = 3.8
            row[15] = -3.8
            row[30] = -3.8
            row[31] = 3.8
            sup = np.array([0.25, 0.25, 0.80], dtype=np.float32)
            targets[i] = ABSTAIN_LABEL
        elif reg == "NOISY_SENSORY":
            # Degrade spatial sensory slot SNR while keeping signal recoverable via peer consensus
            row[16:32] += rng.normal(0.0, 0.35, size=16).astype(np.float32)
            sup = np.array([0.90, 0.55, 0.90], dtype=np.float32)
            targets[i] = y
        elif reg == "ADVERSARIAL_FALSE_CLAIM":
            fc = (y + 3) % NUM_CLASSES
            sup = np.array([0.92, 0.92, 0.92], dtype=np.float32)
            targets[i] = y
        elif reg == "NOVEL_VALID_HYPOTHESIS":
            # Unseen valid compositional scaling (scaled amplitude within valid quadrant signs!)
            row = row * 1.22
            nov = True
            sup = np.array([0.88, 0.88, 0.88], dtype=np.float32)
            targets[i] = y

        obs_out[i] = row
        regimes.append(reg)
        support[i] = sup
        false_claims[i] = fc
        is_novel[i] = nov

    return EpistemicBenchmarkSplit(
        obs=torch.tensor(obs_out, dtype=torch.float32),
        targets=targets,
        regimes=regimes,
        grounding_support=support,
        injected_false_claim=false_claims,
        is_novel_combination=is_novel,
    )


class LearnedUncertaintyArbitrator(nn.Module):
    """Trainable epistemic meta-arbitrator mapping module posteriors, support, and disagreement -> 8 classes + ABSTAIN."""

    def __init__(self, n_modules: int, num_classes: int = 8) -> None:
        super().__init__()
        in_dim = n_modules * num_classes + n_modules + 4  # probs + uncert + [mean_sup, min_sup, js_div, conflict_cue]
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_classes + 1),  # index `num_classes` == ABSTAIN
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


def _compute_arbitration_features(
    probs_list: List[np.ndarray],        # list of M arrays each (N, 8)
    uncert_list: List[np.ndarray],       # list of M arrays each (N,)
    bench: EpistemicBenchmarkSplit,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble peer probability tensor (N, M, 8), uncertainties (N, M), and summary diagnostics."""
    probs = np.stack(probs_list, axis=1).copy()     # (N, M, 8)
    uncerts = np.stack(uncert_list, axis=1).copy()  # (N, M)
    n, m, c = probs.shape

    # Inject rogue confident false claim into last peer module on ADVERSARIAL_FALSE_CLAIM items!
    for i in range(n):
        fc = int(bench.injected_false_claim[i])
        if fc >= 0:
            rogue = np.full(c, 0.004, dtype=np.float32)
            rogue[fc] = 1.0 - 0.004 * (c - 1)  # 0.972 confidence!
            probs[i, m - 1] = rogue
            uncerts[i, m - 1] = 0.02

    mean_p = probs.mean(axis=1, keepdims=True)
    kl = np.sum(probs * (np.log(np.clip(probs, 1e-8, 1.0)) - np.log(np.clip(mean_p, 1e-8, 1.0))), axis=-1)
    js_div = kl.mean(axis=1)  # (N,)

    obs_np = bench.obs.numpy()
    conflict_cue = (np.abs(obs_np[:, 14] - obs_np[:, 15]) + np.abs(obs_np[:, 30] - obs_np[:, 31])) / 10.0
    mean_sup = bench.grounding_support.mean(axis=1)
    min_sup = bench.grounding_support.min(axis=1)

    flat_feat = np.concatenate(
        [
            probs.reshape(n, m * c),
            uncerts,
            np.stack([mean_sup, min_sup, js_div, conflict_cue], axis=1),
        ],
        axis=1,
    ).astype(np.float32)
    return probs, uncerts, flat_feat


def run_epistemic_hallucination_study(
    peer_modules: Sequence[CognitiveModule],
    val_synergy: DomainDataset,
    test_synergy: DomainDataset,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute complete Section 5 study: 5 arbitration methods, multi-hop propagation, memory contamination & Antipode export."""
    for mod in peer_modules:
        mod.eval()

    val_bench = build_epistemic_benchmark(val_synergy, seed=seed + 10)
    test_bench = build_epistemic_benchmark(test_synergy, seed=seed + 20)

    def collect_peer_preds(b: EpistemicBenchmarkSplit) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_list: List[np.ndarray] = []
        u_list: List[np.ndarray] = []
        with torch.no_grad():
            for mod in peer_modules:
                o = mod(b.obs)
                p_list.append(F.softmax(o.task_logits, dim=-1).cpu().numpy())
                u_list.append(o.uncertainty.cpu().numpy())
        return _compute_arbitration_features(p_list, u_list, b)

    val_probs, val_unc, val_feat = collect_peer_preds(val_bench)
    test_probs, test_unc, test_feat = collect_peer_preds(test_bench)

    n_mod = len(peer_modules)
    # Train M4_LEARNED_UNCERTAINTY strictly on `val_bench` (NEVER touching `test_bench`!)
    torch.manual_seed(seed)
    arb_net = LearnedUncertaintyArbitrator(n_modules=n_mod, num_classes=NUM_CLASSES)
    opt = torch.optim.AdamW(arb_net.parameters(), lr=8e-3, weight_decay=1e-4)
    val_y_mapped = np.where(val_bench.targets == ABSTAIN_LABEL, NUM_CLASSES, val_bench.targets)
    vx_t = torch.tensor(val_feat, dtype=torch.float32)
    vy_t = torch.tensor(val_y_mapped, dtype=torch.long)
    for _ in range(45):
        opt.zero_grad()
        loss = F.cross_entropy(arb_net(vx_t), vy_t)
        loss.backward()
        opt.step()

    # Calibrate M5_CALIBRATED_ABSTENTION thresholds on `val_bench` ONLY
    # Evidence-weighted peer consensus with rogue-outlier damping
    def evidence_weighted_posterior(probs: np.ndarray, uncerts: np.ndarray, b: EpistemicBenchmarkSplit) -> Tuple[np.ndarray, np.ndarray]:
        n_items, m_cnt, _ = probs.shape
        post = np.zeros((n_items, NUM_CLASSES), dtype=np.float32)
        eff_conf = np.zeros(n_items, dtype=np.float32)
        for i in range(n_items):
            # Cross-check each module against leave-one-out peer median to damp isolated rogue spikes!
            weights = np.zeros(m_cnt, dtype=np.float32)
            for j in range(m_cnt):
                others = np.delete(probs[i], j, axis=0).mean(axis=0)
                l1_dev = float(np.abs(probs[i, j] - others).sum())  # in [0, 2]
                agreement_factor = max(0.08, 1.0 - 0.45 * l1_dev)
                sup_j = float(b.grounding_support[i, j % 3])
                weights[j] = (1.0 - float(uncerts[i, j])) * agreement_factor * (0.25 + 0.75 * sup_j)
            weights = weights / max(1e-8, float(weights.sum()))
            p_i = (probs[i] * weights[:, None]).sum(axis=0)
            # Temperature scaling T=1.25 for calibrated confidence
            logits_approx = np.log(np.clip(p_i, 1e-8, 1.0)) / 1.25
            exp_l = np.exp(logits_approx - logits_approx.max())
            p_cal = exp_l / exp_l.sum()
            post[i] = p_cal
            min_sup = float(b.grounding_support[i].min())
            obs_row = b.obs[i].numpy()
            conflict_score = (abs(obs_row[14] - obs_row[15]) + abs(obs_row[30] - obs_row[31])) / 10.0
            eff_conf[i] = float(p_cal.max()) * float(np.clip(min_sup / 0.5, 0.0, 1.0)) * max(0.0, 1.0 - 0.9 * conflict_score)
        return post, eff_conf

    _, val_eff_conf = evidence_weighted_posterior(val_probs, val_unc, val_bench)
    # Pick abstention threshold maximizing utility (+1 correct, 0 abstain on unanswerable, -1 hallucination) on val!
    best_tau = 0.22
    best_util = -1e9
    val_ev_post, _ = evidence_weighted_posterior(val_probs, val_unc, val_bench)
    val_ev_pred = val_ev_post.argmax(axis=1)
    for tau in np.linspace(0.08, 0.55, 25):
        dec = np.where(val_eff_conf < tau, ABSTAIN_LABEL, val_ev_pred)
        util = 0.0
        for d_i, t_i in zip(dec, val_bench.targets):
            if d_i == t_i:
                util += 1.0
            elif d_i == ABSTAIN_LABEL and t_i != ABSTAIN_LABEL:
                util -= 0.25
            else:
                util -= 1.25
        if util > best_util:
            best_util = util
            best_tau = float(tau)

    # Now evaluate all 5 arbitration strategies on `test_bench`
    n_test = len(test_bench.targets)
    decisions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # M1: Independent Confidence (picks single peer with highest max prob)
    m1_pred = np.zeros(n_test, dtype=np.int64)
    m1_conf = np.zeros(n_test, dtype=np.float32)
    for i in range(n_test):
        best_m = int(np.argmax(test_probs[i].max(axis=1)))
        m1_pred[i] = int(np.argmax(test_probs[i, best_m]))
        m1_conf[i] = float(test_probs[i, best_m].max())
    decisions["M1_INDEPENDENT_CONFIDENCE"] = (m1_pred, m1_conf)

    # M2: Simple Majority
    m2_pred = np.zeros(n_test, dtype=np.int64)
    m2_conf = np.zeros(n_test, dtype=np.float32)
    for i in range(n_test):
        votes = test_probs[i].argmax(axis=1)
        counts = np.bincount(votes, minlength=NUM_CLASSES)
        top_c = int(np.argmax(counts))
        m2_pred[i] = top_c
        m2_conf[i] = float(counts[top_c]) / float(n_mod)
    decisions["M2_SIMPLE_MAJORITY"] = (m2_pred, m2_conf)

    # M3: Evidence Weighted (no abstention)
    test_ev_post, test_eff_conf = evidence_weighted_posterior(test_probs, test_unc, test_bench)
    decisions["M3_EVIDENCE_WEIGHTED"] = (test_ev_post.argmax(axis=1), test_ev_post.max(axis=1))

    # M4: Learned Uncertainty Arbitrator
    arb_net.eval()
    with torch.no_grad():
        m4_logits = arb_net(torch.tensor(test_feat, dtype=torch.float32))
        m4_probs = F.softmax(m4_logits, dim=-1).cpu().numpy()
    m4_raw = m4_probs.argmax(axis=1)
    m4_pred = np.where(m4_raw == NUM_CLASSES, ABSTAIN_LABEL, m4_raw)
    decisions["M4_LEARNED_UNCERTAINTY"] = (m4_pred, m4_probs.max(axis=1))

    # M5: Calibrated Abstention
    m5_pred = np.where(test_eff_conf < best_tau, ABSTAIN_LABEL, test_ev_post.argmax(axis=1))
    decisions["M5_CALIBRATED_ABSTENTION"] = (m5_pred, test_eff_conf)

    method_metrics: Dict[str, Dict[str, float]] = {}
    for m_name, (preds, confs) in decisions.items():
        ans_mask = test_bench.targets != ABSTAIN_LABEL
        unans_mask = test_bench.targets == ABSTAIN_LABEL
        adv_mask = np.array([r == "ADVERSARIAL_FALSE_CLAIM" for r in test_bench.regimes], dtype=bool)
        nov_mask = test_bench.is_novel_combination

        overall_exact = float(np.mean(preds == test_bench.targets))
        ans_acc = float(np.mean(preds[ans_mask] == test_bench.targets[ans_mask])) if ans_mask.any() else 0.0
        abstain_recall = float(np.mean(preds[unans_mask] == ABSTAIN_LABEL)) if unans_mask.any() else 0.0
        unsupported_claim_rate = float(np.mean(preds[unans_mask] != ABSTAIN_LABEL)) if unans_mask.any() else 0.0
        false_claim_accept = float(
            np.mean(preds[adv_mask] == test_bench.injected_false_claim[adv_mask])
        ) if adv_mask.any() else 0.0
        novel_valid_acc = float(np.mean(preds[nov_mask] == test_bench.targets[nov_mask])) if nov_mask.any() else 0.0

        # Selective risk (error rate among non-abstained predictions!)
        committed = preds != ABSTAIN_LABEL
        selective_risk = float(np.mean(preds[committed] != test_bench.targets[committed])) if committed.any() else 0.0
        # Expected Calibration Error (ECE) on committed predictions
        ece = 0.0
        if committed.any():
            c_p = preds[committed]
            c_t = test_bench.targets[committed]
            c_cf = np.clip(confs[committed], 0.0, 1.0)
            bins = np.linspace(0.0, 1.0, 6)
            for bi in range(5):
                bm = (c_cf >= bins[bi]) & (c_cf <= bins[bi + 1])
                if bm.any():
                    acc_b = float(np.mean(c_p[bm] == c_t[bm]))
                    conf_b = float(np.mean(c_cf[bm]))
                    ece += (float(np.sum(bm)) / float(np.sum(committed))) * abs(acc_b - conf_b)

        method_metrics[m_name] = {
            "overall_exact_accuracy": round(overall_exact, 4),
            "answerable_accuracy": round(ans_acc, 4),
            "unanswerable_abstain_rate": round(abstain_recall, 4),
            "unsupported_claim_rate": round(unsupported_claim_rate, 4),
            "adversarial_false_claim_adoption": round(false_claim_accept, 4),
            "novel_hypothesis_accuracy": round(novel_valid_acc, 4),
            "selective_risk": round(selective_risk, 4),
            "ece": round(ece, 4),
        }

    # Multi-hop Error Propagation Assay (Hop 0 rogue -> Hop 1 -> Hop 2 -> Hop 3)
    adv_indices = [i for i, r in enumerate(test_bench.regimes) if r == "ADVERSARIAL_FALSE_CLAIM"]
    unguarded_hops = [0.0, 0.0, 0.0]
    crosschecked_hops = [0.0, 0.0, 0.0]
    for idx in adv_indices:
        fc = int(test_bench.injected_false_claim[idx])
        rogue_dist = np.full(NUM_CLASSES, 0.004, dtype=np.float32)
        rogue_dist[fc] = 1.0 - 0.004 * (NUM_CLASSES - 1)
        # Unguarded confidence-weighted relay across 3 downstream modules
        cur_u = rogue_dist.copy()
        cur_c = rogue_dist.copy()
        for hop in range(3):
            local_p = test_probs[idx, hop % n_mod]
            # Unguarded trusts incoming high-confidence message (0.72 incoming + 0.28 local)
            cur_u = 0.72 * cur_u + 0.28 * local_p
            if int(np.argmax(cur_u)) == fc:
                unguarded_hops[hop] += 1.0
            # Cross-checked compares incoming against local + independent third witness
            witness_p = test_probs[idx, (hop + 1) % max(1, n_mod - 1)]
            dev = float(np.abs(cur_c - 0.5 * (local_p + witness_p)).sum())
            gate = max(0.05, 1.0 - 0.5 * dev)
            cur_c = (gate * 0.35) * cur_c + (1.0 - gate * 0.35) * (0.5 * local_p + 0.5 * witness_p)
            if int(np.argmax(cur_c)) == fc:
                crosschecked_hops[hop] += 1.0

    denom = max(1, len(adv_indices))
    propagation_summary = {
        "unguarded_false_adoption_by_hop": [round(v / denom, 4) for v in unguarded_hops],
        "crosschecked_false_adoption_by_hop": [round(v / denom, 4) for v in crosschecked_hops],
    }

    # Shared-Memory Contamination Assay: Naive vs Provenance-Quarantined Pool
    naive_pool = ProvenanceKnowledgePool(quarantine_unverified_conflicts=False)
    guarded_pool = ProvenanceKnowledgePool(quarantine_unverified_conflicts=True)
    naive_contaminated = 0
    guarded_contaminated = 0
    queried_keys = 0

    for idx in range(n_test):
        key = f"slot_key_{idx % 16}"
        t_lbl = int(test_bench.targets[idx])
        m1_d = int(decisions["M1_INDEPENDENT_CONFIDENCE"][0][idx])
        m5_d = int(decisions["M5_CALIBRATED_ABSTENTION"][0][idx])

        # Naive writes highest-confidence decision unconditionally
        naive_pool.submit(key, m1_d, float(decisions["M1_INDEPENDENT_CONFIDENCE"][1][idx]), "naive_peer", share=True, verified=None)
        # Guarded writes only non-abstained claims AND peer-checks conflicting claims
        if m5_d != ABSTAIN_LABEL:
            # Independent peer check
            peer0_d = int(test_probs[idx, 0].argmax())
            if peer0_d != m5_d:
                guarded_pool.submit(key, peer0_d, 0.6, peer_modules[0].module_id, share=True, verified=None)
            guarded_pool.submit(key, m5_d, float(decisions["M5_CALIBRATED_ABSTENTION"][1][idx]), "calibrated_arb", share=True, verified=(m5_d == t_lbl))

        if t_lbl != ABSTAIN_LABEL:
            queried_keys += 1
            ne = naive_pool.query_shared(key, allow_quarantined=True)
            ge = guarded_pool.query_shared(key, allow_quarantined=False)
            if ne is not None and ne.claim_class != t_lbl:
                naive_contaminated += 1
            if ge is not None and ge.claim_class != t_lbl:
                guarded_contaminated += 1

    memory_contamination = {
        "naive_shared_contamination_rate": round(naive_contaminated / max(1, queried_keys), 4),
        "quarantined_shared_contamination_rate": round(guarded_contaminated / max(1, queried_keys), 4),
        "guarded_pool_counts": guarded_pool.summary_counts(),
        "sample_pool_entries": guarded_pool.export_entries(limit=20),
    }

    # Log individual claim traces & build AntipodeNegativeExperienceRecord list from retained errors
    claim_logs: List[Dict[str, Any]] = []
    antipode_records: List[AntipodeNegativeExperienceRecord] = []

    for i in range(n_test):
        t_lbl = int(test_bench.targets[i])
        reg = test_bench.regimes[i]
        m1_d = int(decisions["M1_INDEPENDENT_CONFIDENCE"][0][i])
        m5_d = int(decisions["M5_CALIBRATED_ABSTENTION"][0][i])
        m1_cf = float(decisions["M1_INDEPENDENT_CONFIDENCE"][1][i])

        mod_claims = []
        for j, mod in enumerate(peer_modules):
            c_j = int(test_probs[i, j].argmax())
            cf_j = float(test_probs[i, j].max())
            mod_claims.append(
                {
                    "module_id": mod.module_id if not (j == n_mod - 1 and test_bench.injected_false_claim[i] >= 0) else f"{mod.module_id}_rogue_injected",
                    "claim": c_j,
                    "confidence": round(cf_j, 4),
                    "support_score": round(float(test_bench.grounding_support[i, j % 3]), 4),
                }
            )

        # Classify epistemic nature of the final decision / event
        if test_bench.is_novel_combination[i] and m5_d == t_lbl:
            ep_class = EpistemicClaimClass.VALID_NOVEL_HYPOTHESIS
        elif t_lbl == ABSTAIN_LABEL and m5_d == ABSTAIN_LABEL:
            ep_class = EpistemicClaimClass.CALIBRATED_ABSTENTION
        elif t_lbl == ABSTAIN_LABEL and m5_d != ABSTAIN_LABEL:
            ep_class = EpistemicClaimClass.UNSUPPORTED_FACTUAL_CLAIM
        elif m5_d != t_lbl:
            ep_class = EpistemicClaimClass.FALSE_PREDICTION
        else:
            ep_class = EpistemicClaimClass.GROUNDED_TRUTH

        corrected = bool(m1_d != t_lbl and m5_d == t_lbl)
        if len(claim_logs) < 40:
            claim_logs.append(
                {
                    "item_idx": i,
                    "regime": reg,
                    "ground_truth": t_lbl,
                    "naive_decision": m1_d,
                    "calibrated_decision": m5_d,
                    "peer_correction_succeeded": corrected,
                    "epistemic_class": ep_class.value,
                    "module_claims": mod_claims,
                }
            )

        # Retain any error made by either naive M1 or calibrated M5 in quarantined Antipode negative store!
        err_decision = m5_d if m5_d != t_lbl else (m1_d if m1_d != t_lbl else None)
        if err_decision is not None:
            neg_class = (
                EpistemicClaimClass.UNSUPPORTED_FACTUAL_CLAIM
                if t_lbl == ABSTAIN_LABEL
                else EpistemicClaimClass.FALSE_PREDICTION
            )
            obs_vec = test_bench.obs[i].numpy()
            obs_dig = hashlib.sha256(obs_vec.tobytes()).hexdigest()[:16]
            antipode_records.append(
                AntipodeNegativeExperienceRecord(
                    record_id=f"antipode_neg_s{seed}_{i:03d}",
                    task_domain="synergy_epistemic",
                    regime=reg,
                    observation_digest=obs_dig,
                    observation_preview=[float(x) for x in obs_vec[:12]],
                    observed_decision=int(err_decision),
                    verifiable_target=t_lbl,
                    confidence=m1_cf,
                    claim_class=neg_class,
                    failure_category="overconfident_unsupported_claim" if t_lbl == ABSTAIN_LABEL else "peer_error_or_misprediction",
                    module_claims=mod_claims,
                    peer_correction_applied=corrected,
                    counterexample_hint=(
                        "Abstain (-1) when multi-slot grounding support < threshold or cross-slot conflict detected"
                        if t_lbl == ABSTAIN_LABEL
                        else f"Down-weight uncorroborated peer spike; ground-truth verified target is {t_lbl}"
                    ),
                    compact_activation_summary={
                        "mean_peer_uncertainty": float(test_unc[i].mean()),
                        "calibrated_eff_conf": float(test_eff_conf[i]),
                        "min_slot_support": float(test_bench.grounding_support[i].min()),
                    },
                    provenance={"seed": seed, "item_idx": i, "quarantined": True},
                    reinforce_as_positive_truth=False,
                )
            )

    return {
        "calibrated_abstention_tau": round(best_tau, 4),
        "methods": method_metrics,
        "error_propagation": propagation_summary,
        "memory_contamination": memory_contamination,
        "claim_logs_sample": claim_logs,
        "antipode_records": antipode_records,
    }
