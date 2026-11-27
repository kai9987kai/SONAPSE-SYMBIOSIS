"""Resumable multi-tier experiment orchestrator for SONAPSE-SYMBIOSIS.

Executes all 7 required conditions (`C1`..`C7`), 2 matched baselines (`B1`, `B2`),
6-mini-brain society routing & causal ablations (`LOMO`, `SHUFFLE_MSG`, degraded SNR, sleep/replay),
bidirectional Supermix <-> Connectome transfer, negative graft controls + parent rollback,
asynchronous delay stability sweeps, and the Section 5 hallucination/disagreement + Antipode study.
"""
from __future__ import annotations

import copy
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..adapters.bridges import LearnedLatentAdapter, StructuredMessageAdapter
from ..antipode.records import export_antipode_jsonl
from ..core.checkpoint import AppendOnlyJournal, ImmutableCheckpoint, state_dict_sha256
from ..core.types import SymbiosisPermission, set_deterministic_seed
from ..hallucination.benchmark import run_epistemic_hallucination_study
from ..lifecycle.session import SymbiosisSessionController, run_async_delay_stability_sweep
from ..minibrains.society import CooperativeMiniBrainSociety, MatchedMonolithicNetwork
from ..modules.architectures import (
    CognitiveModule,
    SparseConnectomeModule,
    SupermixConventionalModule,
    build_domain_specialist,
)
from ..supervision.review import ActiveAIReviewManager
from ..tasks.datasets import (
    DomainDataset,
    NUM_CLASSES,
    OBS_DIM,
    build_multi_domain_suite,
    verify_zero_split_leakage,
)
from ..transfer.engine import (
    graft_aligned_subcircuit,
    train_joint_plasticity,
    train_standalone_distillation,
    train_symbiotic_teacher_transfer,
)
from .statistics import holm_bonferroni, paired_comparison, summarize_replicates


def _get_process_ram_mb() -> float:
    """Fast O(1) OS working-set query without tracemalloc 10x Python allocation overhead."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or getattr(ctypes.windll.psapi, "GetProcessMemoryInfo", None)
        if fn is not None:
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if fn(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    return 0.0


def eval_module_acc(mod: nn.Module, obs: torch.Tensor, labels: torch.Tensor) -> float:
    mod.eval()
    with torch.no_grad():
        out = mod(obs)
        if isinstance(out, Mapping):
            logits = out["logits"]
        elif hasattr(out, "task_logits"):
            logits = out.task_logits
        else:
            logits = out
        preds = logits.argmax(dim=-1)
        return float((preds == labels).float().mean().item())


def train_standard_classifier(
    mod: nn.Module,
    obs: torch.Tensor,
    labels: torch.Tensor,
    epochs: int,
    batch_size: int = 32,
    lr: float = 4e-3,
    seed: int = 42,
) -> float:
    if hasattr(mod, "enable_standalone_training"):
        mod.enable_standalone_training()
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    n = obs.shape[0]
    last_loss = 0.0
    for _ in range(epochs):
        mod.train()
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            out = mod(obs[idx])
            logits = out["logits"] if isinstance(out, Mapping) else (out.task_logits if hasattr(out, "task_logits") else out)
            loss = F.cross_entropy(logits, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
            opt.step()
            last_loss = float(loss.detach().item())
    return last_loss


class TriSpecialistCommHub(nn.Module):
    """Couples Host + 3 Specialists via either discrete StructuredMessageAdapter (C2) or LearnedLatentAdapter (C3).

    Applies fixed random permutations to specialist latent ports to verify ZERO assumption of
    neuron-ID or coordinate equivalence across independent architectures.
    """

    def __init__(
        self,
        host: CognitiveModule,
        specialists: Sequence[CognitiveModule],
        mode: str = "latent",  # 'latent' | 'structured_text'
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.host = host
        self.specialists = nn.ModuleList(specialists)
        self.mode = mode
        rng = np.random.default_rng(seed)
        self.perms: List[torch.Tensor] = []
        adapters: List[nn.Module] = []
        for k, sp_mod in enumerate(specialists):
            p = torch.tensor(rng.permutation(sp_mod.latent_dim), dtype=torch.long)
            self.register_buffer(f"perm_{k}", p)
            self.perms.append(p)
            if mode == "structured_text":
                adapters.append(StructuredMessageAdapter(sp_mod.latent_dim, host.latent_dim, num_slots=4, vocab_size=8))
            else:
                adapters.append(LearnedLatentAdapter(sp_mod.latent_dim, host.latent_dim, bottleneck_dim=32))
        self.adapters = nn.ModuleList(adapters)
        self.coop_head = nn.Sequential(
            nn.Linear(host.latent_dim * 2, host.latent_dim),
            nn.GELU(),
            nn.Linear(host.latent_dim, NUM_CLASSES),
        )

    def forward(self, obs: torch.Tensor, connected: bool = True) -> Tuple[torch.Tensor, float]:
        if not connected:
            h_solo = self.host(obs)
            return h_solo.task_logits, 0.0
        wire_bits = 0.0
        msg_sum = torch.zeros(obs.shape[0], self.host.latent_dim, device=obs.device, dtype=obs.dtype)
        for k, sp_mod in enumerate(self.specialists):
            with torch.no_grad():
                sp_out = sp_mod(obs)
                perm_idx = getattr(self, f"perm_{k}")
                scrambled_lat = sp_out.shared_latent[:, perm_idx]
            bridged, meta = self.adapters[k](scrambled_lat)
            conf = (1.0 - sp_out.uncertainty.detach().unsqueeze(-1)).clamp(0.2, 1.0)
            msg_sum = msg_sum + bridged * conf
            wire_bits += float(meta["wire_bits_per_item"])
        msg_mean = msg_sum / max(1, len(self.specialists))
        with torch.no_grad():
            h_out = self.host(obs)
        logits = self.coop_head(torch.cat([h_out.shared_latent, msg_mean], dim=-1))
        return logits, wire_bits


def run_single_seed_experiment(
    tier: str,
    seed: int,
    tier_cfg: Mapping[str, Any],
    splits_cfg: Mapping[str, Any],
    output_dir: Path,
    checkpoint_dir: Path,
    export_pilot_review: bool = False,
) -> Dict[str, Any]:
    """Run one complete independent seed replicate across all conditions, ablations, and benchmarks."""
    t0 = time.perf_counter()
    set_deterministic_seed(seed)

    spec_epochs = int(tier_cfg["specialist_epochs"])
    sym_epochs = int(tier_cfg["symbiosis_epochs"])
    bsz = int(tier_cfg["batch_size"])
    lat_dim = int(tier_cfg["latent_dim"])
    n_neurons = int(tier_cfg["connectome_neurons"])

    suite = build_multi_domain_suite(
        seed=seed,
        n_train=int(splits_cfg["train_samples_per_domain"]),
        n_val=int(splits_cfg["val_samples_per_domain"]),
        n_test=int(splits_cfg["sealed_test_samples_per_domain"]),
    )
    verify_zero_split_leakage(suite)

    nat_tr, nat_va, nat_te = suite["math_symbolic"]["train"], suite["math_symbolic"]["val"], suite["math_symbolic"]["sealed_test"]
    syn_tr, syn_va, syn_te = suite["synergy_composite"]["train"], suite["synergy_composite"]["val"], suite["synergy_composite"]["sealed_test"]

    # Combined multi-task evaluation tensor (math + code + spatial + protein + synergy) on sealed_test
    all_domains = ("math_symbolic", "code_sandbox", "spatial_3d_sensory", "protein_representation", "synergy_composite")
    mt_test_obs = torch.cat([suite[d]["sealed_test"].obs for d in all_domains], dim=0)
    mt_test_lbl = torch.cat([suite[d]["sealed_test"].labels for d in all_domains], dim=0)

    # 1. Pre-train Host Connectome on its native skill (`math_symbolic`)
    host_base = SparseConnectomeModule(
        module_id=f"host_connectome_s{seed}",
        input_dim=OBS_DIM,
        num_classes=NUM_CLASSES,
        n_neurons=n_neurons,
        latent_dim=lat_dim,
        seed=seed,
        domain_tags=("connectome", "host_native_math"),
    )
    train_standard_classifier(host_base, nat_tr.obs, nat_tr.labels, epochs=spec_epochs, batch_size=bsz, seed=seed)
    host_base_ckpt = ImmutableCheckpoint.capture(
        checkpoint_id=f"{tier}_host_base_s{seed}",
        module=host_base,
        module_id=host_base.module_id,
        seed=seed,
        plasticity_state=host_base.export_plasticity_state(),
        metadata={"tier": tier, "stage": "native_pretrained"},
    )
    native_pre_acc = eval_module_acc(host_base, nat_te.obs, nat_te.labels)
    synergy_pre_acc = eval_module_acc(host_base, syn_te.obs, syn_te.labels)

    # 2. Pre-train independent domain specialists AND composite specialist teacher ensemble
    spec_math = build_domain_specialist("code_math", f"spec_math_s{seed}", OBS_DIM, NUM_CLASSES, lat_dim)
    spec_spat = build_domain_specialist("spatial_3d", f"spec_spatial_s{seed}", OBS_DIM, NUM_CLASSES, lat_dim)
    spec_prot = build_domain_specialist("sensory_protein", f"spec_protein_s{seed}", OBS_DIM, NUM_CLASSES, lat_dim)

    train_standard_classifier(
        spec_math,
        torch.cat([suite["math_symbolic"]["train"].obs, suite["code_sandbox"]["train"].obs], dim=0),
        torch.cat([suite["math_symbolic"]["train"].labels, suite["code_sandbox"]["train"].labels], dim=0),
        epochs=spec_epochs,
        batch_size=bsz,
        seed=seed + 1,
    )
    train_standard_classifier(spec_spat, suite["spatial_3d_sensory"]["train"].obs, suite["spatial_3d_sensory"]["train"].labels, epochs=spec_epochs, batch_size=bsz, seed=seed + 2)
    train_standard_classifier(spec_prot, suite["protein_representation"]["train"].obs, suite["protein_representation"]["train"].labels, epochs=spec_epochs, batch_size=bsz, seed=seed + 3)

    # Also measure single-specialist solo ceiling on SynergyCompositeTask (proving NO single domain specialist solves it!)
    single_spec_synergy_ceilings = {
        "spec_math_solo": round(eval_module_acc(spec_math, syn_te.obs, syn_te.labels), 4),
        "spec_spatial_solo": round(eval_module_acc(spec_spat, syn_te.obs, syn_te.labels), 4),
        "spec_protein_solo": round(eval_module_acc(spec_prot, syn_te.obs, syn_te.labels), 4),
    }

    # Train a Supermix specialist teacher on `synergy_composite` (represents an expert donor/teacher model)
    teacher_expert = SupermixConventionalModule(
        module_id=f"supermix_teacher_s{seed}",
        input_dim=OBS_DIM,
        num_classes=NUM_CLASSES,
        latent_dim=lat_dim,
        hidden_dim=128,
        n_experts=4,
        top_k=2,
    )
    train_standard_classifier(teacher_expert, syn_tr.obs, syn_tr.labels, epochs=spec_epochs + 4, batch_size=bsz, seed=seed + 4)

    arms: Dict[str, Dict[str, Any]] = {}

    # === ARM C1: ISOLATED MODULE (Solo training on target without peers/EWC vs pure native) ===
    c1_host = copy.deepcopy(host_base)
    host_base_ckpt.restore(c1_host)
    # Isolated baseline gets only partial self-exploration without specialist guidance
    train_standard_classifier(c1_host, syn_tr.obs[: bsz * 2], syn_tr.labels[: bsz * 2], epochs=max(2, sym_epochs // 2), batch_size=bsz, seed=seed + 10)
    c1_syn = eval_module_acc(c1_host, syn_te.obs, syn_te.labels)
    c1_nat = eval_module_acc(c1_host, nat_te.obs, nat_te.labels)
    c1_mt = eval_module_acc(c1_host, mt_test_obs, mt_test_lbl)
    arms["C1_ISOLATED"] = {
        "connected_synergy_acc": round(c1_syn, 4),
        "disconnected_synergy_acc": round(c1_syn, 4),
        "native_retention_acc": round(c1_nat, 4),
        "forgetting_delta": round(max(0.0, native_pre_acc - c1_nat), 4),
        "multitask_acc": round(c1_mt, 4),
        "wire_bits_per_item": 0.0,
        "params": c1_host.parameter_count(),
    }

    # === ARM C2: TEXT / STRUCTURED DISCRETE COMMUNICATION ===
    c2_host = copy.deepcopy(host_base)
    host_base_ckpt.restore(c2_host)
    c2_host.enforce_permission(SymbiosisPermission.ADAPTER_TRAINING)  # freeze core host, train discrete comm bridge
    c2_hub = TriSpecialistCommHub(c2_host, [spec_math, spec_spat, spec_prot, teacher_expert], mode="structured_text", seed=seed + 20)
    opt_c2 = torch.optim.AdamW(list(c2_hub.adapters.parameters()) + list(c2_hub.coop_head.parameters()), lr=4e-3, weight_decay=1e-4)
    rng_c2 = np.random.default_rng(seed + 21)
    for _ in range(sym_epochs):
        perm = rng_c2.permutation(syn_tr.obs.shape[0])
        for s in range(0, syn_tr.obs.shape[0], bsz):
            idx = perm[s : s + bsz]
            opt_c2.zero_grad()
            lg, wb_c2 = c2_hub(syn_tr.obs[idx], connected=True)
            loss = F.cross_entropy(lg, syn_tr.labels[idx])
            loss.backward()
            opt_c2.step()
    c2_hub.eval()
    with torch.no_grad():
        lg_c2_conn, wb_c2 = c2_hub(syn_te.obs, connected=True)
        c2_conn_acc = float((lg_c2_conn.argmax(dim=-1) == syn_te.labels).float().mean().item())
        lg_c2_mt, _ = c2_hub(mt_test_obs, connected=True)
        c2_mt_acc = float((lg_c2_mt.argmax(dim=-1) == mt_test_lbl).float().mean().item())
        lg_c2_disc, _ = c2_hub(syn_te.obs, connected=False)
        c2_disc_acc = float((lg_c2_disc.argmax(dim=-1) == syn_te.labels).float().mean().item())
    c2_nat = eval_module_acc(c2_host, nat_te.obs, nat_te.labels)
    arms["C2_TEXT_STRUCTURED_COMM"] = {
        "connected_synergy_acc": round(c2_conn_acc, 4),
        "disconnected_synergy_acc": round(c2_disc_acc, 4),
        "native_retention_acc": round(c2_nat, 4),
        "forgetting_delta": round(max(0.0, native_pre_acc - c2_nat), 4),
        "multitask_acc": round(c2_mt_acc, 4),
        "wire_bits_per_item": round(wb_c2, 1),
        "params": c2_host.parameter_count() + sum(p.numel() for p in c2_hub.adapters.parameters()),
    }

    # === ARM C3: LEARNED LATENT / SPECTRA COMMUNICATION ===
    c3_host = copy.deepcopy(host_base)
    host_base_ckpt.restore(c3_host)
    c3_host.enforce_permission(SymbiosisPermission.ADAPTER_TRAINING)
    c3_hub = TriSpecialistCommHub(c3_host, [spec_math, spec_spat, spec_prot, teacher_expert], mode="latent", seed=seed + 30)
    opt_c3 = torch.optim.AdamW(list(c3_hub.adapters.parameters()) + list(c3_hub.coop_head.parameters()), lr=4e-3, weight_decay=1e-4)
    rng_c3 = np.random.default_rng(seed + 31)
    for _ in range(sym_epochs):
        perm = rng_c3.permutation(syn_tr.obs.shape[0])
        for s in range(0, syn_tr.obs.shape[0], bsz):
            idx = perm[s : s + bsz]
            opt_c3.zero_grad()
            lg, wb_c3 = c3_hub(syn_tr.obs[idx], connected=True)
            loss = F.cross_entropy(lg, syn_tr.labels[idx])
            loss.backward()
            opt_c3.step()
    c3_hub.eval()
    with torch.no_grad():
        lg_c3_conn, wb_c3 = c3_hub(syn_te.obs, connected=True)
        c3_conn_acc = float((lg_c3_conn.argmax(dim=-1) == syn_te.labels).float().mean().item())
        lg_c3_mt, _ = c3_hub(mt_test_obs, connected=True)
        c3_mt_acc = float((lg_c3_mt.argmax(dim=-1) == mt_test_lbl).float().mean().item())
        lg_c3_disc, _ = c3_hub(syn_te.obs, connected=False)
        c3_disc_acc = float((lg_c3_disc.argmax(dim=-1) == syn_te.labels).float().mean().item())
    c3_nat = eval_module_acc(c3_host, nat_te.obs, nat_te.labels)
    arms["C3_LEARNED_LATENT_COMM"] = {
        "connected_synergy_acc": round(c3_conn_acc, 4),
        "disconnected_synergy_acc": round(c3_disc_acc, 4),
        "native_retention_acc": round(c3_nat, 4),
        "forgetting_delta": round(max(0.0, native_pre_acc - c3_nat), 4),
        "multitask_acc": round(c3_mt_acc, 4),
        "wire_bits_per_item": round(wb_c3, 1),
        "params": c3_host.parameter_count() + sum(p.numel() for p in c3_hub.adapters.parameters()),
    }

    # === ARM C4: TEMPORARY JOINT INFERENCE (Full 9-stage lifecycle under INFERENCE_ONLY) ===
    c4_host = copy.deepcopy(host_base)
    host_base_ckpt.restore(c4_host)
    journal_c4 = AppendOnlyJournal(output_dir / f"journal_c4_s{seed}.jsonl")
    ctrl_c4 = SymbiosisSessionController(f"sess_c4_s{seed}", journal=journal_c4, seed=seed + 40)
    ctrl_c4.discover([c4_host, teacher_expert, spec_spat, spec_prot])
    ctrl_c4.negotiate(c4_host, teacher_expert, SymbiosisPermission.INFERENCE_ONLY, comm_mode="latent_spectra")
    ctrl_c4.snapshot()
    ctrl_c4.connect(delay_steps=0)
    ctrl_c4.calibrate(syn_va.obs, syn_va.labels, steps=0)  # strictly inference-only!
    with torch.no_grad():
        res_c4 = ctrl_c4.interact_bidirectional(syn_te.obs, rounds=2, record_trace=True)
        c4_conn_acc = float((res_c4["cooperative_logits"].argmax(dim=-1) == syn_te.labels).float().mean().item())
        res_c4_mt = ctrl_c4.interact_bidirectional(mt_test_obs, rounds=2, record_trace=False)
        c4_mt_conn = float((res_c4_mt["cooperative_logits"].argmax(dim=-1) == mt_test_lbl).float().mean().item())
    disc_c4 = ctrl_c4.disconnect()
    post_c4 = ctrl_c4.restore_and_evaluate(c4_host, syn_te.obs, syn_te.labels, rollback_to_pre_snapshot=False)
    c4_nat = eval_module_acc(c4_host, nat_te.obs, nat_te.labels)
    c4_mt_disc = eval_module_acc(c4_host, mt_test_obs, mt_test_lbl)
    arms["C4_TEMP_JOINT_INFERENCE"] = {
        "connected_synergy_acc": round(c4_conn_acc, 4),
        "disconnected_synergy_acc": round(post_c4["standalone_accuracy"], 4),
        "native_retention_acc": round(c4_nat, 4),
        "forgetting_delta": round(max(0.0, native_pre_acc - c4_nat), 4),
        "multitask_connected_acc": round(c4_mt_conn, 4),
        "multitask_acc": round(c4_mt_disc, 4),
        "wire_bits_per_item": round(res_c4["wire_bits"] / max(1, syn_te.obs.shape[0]), 1),
        "host_weights_unchanged": disc_c4["host_unchanged_from_pre"],
        "journal_verified": journal_c4.verify_chain(),
        "params": c4_host.parameter_count(),
    }

    # === ARM C5: TEMPORARY TEACHER WITH LASTING LEARNING (Evaluated AFTER complete disconnect!) ===
    c5_host = copy.deepcopy(host_base)
    host_base_ckpt.restore(c5_host)
    ctrl_c5 = SymbiosisSessionController(f"sess_c5_s{seed}", seed=seed + 50)
    ctrl_c5.discover([c5_host, teacher_expert])
    ctrl_c5.negotiate(c5_host, teacher_expert, SymbiosisPermission.JOINT_PLASTICITY, comm_mode="latent_spectra")
    ctrl_c5.snapshot()
    ctrl_c5.connect(delay_steps=0)
    ctrl_c5.calibrate(syn_va.obs, syn_va.labels, steps=8)
    tr_summary_c5 = train_symbiotic_teacher_transfer(
        host=c5_host,
        teachers=[teacher_expert, spec_spat, spec_prot],
        transfer_obs=syn_tr.obs,
        transfer_labels=syn_tr.labels,
        native_obs=nat_tr.obs,
        native_labels=nat_tr.labels,
        epochs=sym_epochs,
        batch_size=bsz,
        seed=seed + 51,
    )
    ctrl_c5.mark_transfer_stage(tr_summary_c5)
    ctrl_c5.disconnect()  # Sever ALL teacher links & adapters completely!
    post_c5 = ctrl_c5.restore_and_evaluate(c5_host, syn_te.obs, syn_te.labels, rollback_to_pre_snapshot=False)
    c5_disc_acc = post_c5["standalone_accuracy"]
    c5_nat = eval_module_acc(c5_host, nat_te.obs, nat_te.labels)
    c5_mt = eval_module_acc(c5_host, mt_test_obs, mt_test_lbl)
    # Compute sparse delta vs native base checkpoint & save real checkpoint!
    c5_deltas = host_base_ckpt.compute_sparse_delta(c5_host, tol=1e-5)
    c5_ckpt = ImmutableCheckpoint.capture(
        checkpoint_id=f"{tier}_c5_lasting_transfer_s{seed}",
        module=c5_host,
        module_id=c5_host.module_id,
        seed=seed,
        parent_checkpoint_id=host_base_ckpt.checkpoint_id,
        metadata={"condition": "C5_TEMP_TEACHER_TRANSFER", "disconnected_synergy_acc": round(c5_disc_acc, 4)},
    )
    c5_ckpt_receipt = c5_ckpt.save_to_disk(checkpoint_dir / f"{tier}_c5_s{seed}.pt")
    arms["C5_TEMP_TEACHER_TRANSFER"] = {
        "connected_synergy_acc": round(c5_disc_acc, 4),
        "disconnected_synergy_acc": round(c5_disc_acc, 4),
        "native_retention_acc": round(c5_nat, 4),
        "forgetting_delta": round(max(0.0, native_pre_acc - c5_nat), 4),
        "multitask_acc": round(c5_mt, 4),
        "wire_bits_per_item": 0.0,  # Zero external wire cost post-disconnect!
        "sparse_delta_nnz": sum(d.nnz() for d in c5_deltas.values()),
        "checkpoint_sha256": c5_ckpt_receipt["weights_sha256"][:16],
        "params": c5_host.parameter_count(),
    }

    # === ARM C6: JOINT PLASTICITY ===
    c6_host = copy.deepcopy(host_base)
    host_base_ckpt.restore(c6_host)
    c6_peer = copy.deepcopy(teacher_expert)
    ad_g2h = LearnedLatentAdapter(c6_peer.latent_dim, c6_host.latent_dim, bottleneck_dim=32)
    ad_h2g = LearnedLatentAdapter(c6_host.latent_dim, c6_peer.latent_dim, bottleneck_dim=32)
    train_joint_plasticity(
        host=c6_host,
        peer=c6_peer,
        adapter_g2h=ad_g2h,
        adapter_h2g=ad_h2g,
        train_obs=syn_tr.obs,
        train_labels=syn_tr.labels,
        native_obs=nat_tr.obs,
        native_labels=nat_tr.labels,
        epochs=sym_epochs,
        batch_size=bsz,
        seed=seed + 60,
    )
    c6_host.eval()
    c6_peer.eval()
    with torch.no_grad():
        p_o = c6_peer(syn_te.obs)
        g2h_v, g2h_m = ad_g2h(p_o.shared_latent)
        h_o = c6_host(syn_te.obs, peer_latent=g2h_v)
        c6_conn_acc = float(((0.55 * h_o.task_logits + 0.45 * p_o.task_logits).argmax(dim=-1) == syn_te.labels).float().mean().item())
    c6_disc_acc = eval_module_acc(c6_host, syn_te.obs, syn_te.labels)
    c6_nat = eval_module_acc(c6_host, nat_te.obs, nat_te.labels)
    c6_mt = eval_module_acc(c6_host, mt_test_obs, mt_test_lbl)
    arms["C6_JOINT_PLASTICITY"] = {
        "connected_synergy_acc": round(c6_conn_acc, 4),
        "disconnected_synergy_acc": round(c6_disc_acc, 4),
        "native_retention_acc": round(c6_nat, 4),
        "forgetting_delta": round(max(0.0, native_pre_acc - c6_nat), 4),
        "multitask_acc": round(c6_mt, 4),
        "wire_bits_per_item": round(float(g2h_m["wire_bits_per_item"]) * 2.0, 1),
        "params": c6_host.parameter_count() + c6_peer.parameter_count(),
    }

    # === ARM C7: PERMANENT GRAFT AFTER ALIGNMENT (+ Negative Graft Controls & Parent Rollback Check!) ===
    c7_host = copy.deepcopy(host_base)
    host_base_ckpt.restore(c7_host)
    graft_rec = graft_aligned_subcircuit(
        host=c7_host,
        donors=[teacher_expert, spec_spat, spec_prot],
        train_obs=syn_tr.obs,
        train_labels=syn_tr.labels,
        native_obs=nat_tr.obs,
        native_labels=nat_tr.labels,
        circuit_units=24,
        control_mode="none",
        adapt_epochs=sym_epochs,
        batch_size=bsz,
        seed=seed + 70,
    )
    c7_disc_acc = eval_module_acc(c7_host, syn_te.obs, syn_te.labels)
    c7_nat = eval_module_acc(c7_host, nat_te.obs, nat_te.labels)
    c7_mt = eval_module_acc(c7_host, mt_test_obs, mt_test_lbl)

    c7_ckpt = ImmutableCheckpoint.capture(
        checkpoint_id=f"{tier}_c7_permanent_graft_s{seed}",
        module=c7_host,
        module_id=c7_host.module_id,
        seed=seed,
        parent_checkpoint_id=host_base_ckpt.checkpoint_id,
        metadata={"condition": "C7_PERMANENT_GRAFT", "added_params": graft_rec.added_parameters},
    )
    c7_ckpt_receipt = c7_ckpt.save_to_disk(checkpoint_dir / f"{tier}_c7_s{seed}.pt")

    # Verify exact bit-for-bit parent rollback on a cloned copy!
    rollback_probe = copy.deepcopy(host_base)
    graft_rec.host_parent_ckpt.restore(rollback_probe)
    rollback_exact = state_dict_sha256(rollback_probe.state_dict()) == host_base_ckpt.weights_sha256

    arms["C7_PERMANENT_GRAFT"] = {
        "connected_synergy_acc": round(c7_disc_acc, 4),
        "disconnected_synergy_acc": round(c7_disc_acc, 4),
        "native_retention_acc": round(c7_nat, 4),
        "forgetting_delta": round(max(0.0, native_pre_acc - c7_nat), 4),
        "multitask_acc": round(c7_mt, 4),
        "wire_bits_per_item": 0.0,
        "zero_gain_t0_max_diff": round(graft_rec.zero_gain_initial_max_diff, 8),
        "alignment_mean_corr": round(graft_rec.alignment_mean_corr, 4),
        "parent_rollback_exact": rollback_exact,
        "checkpoint_sha256": c7_ckpt_receipt["weights_sha256"][:16],
        "params": c7_host.parameter_count(),
    }

    # Negative graft controls (`scrambled_donor`, `shuffled_modes`, `random_init_graft`) under briefer early-adaptation window (6 epochs) to test alignment warm-start advantage!
    graft_controls: Dict[str, float] = {}
    for ctrl_mode in ("none", "scrambled_donor", "shuffled_modes", "random_init_graft"):
        gh = copy.deepcopy(host_base)
        host_base_ckpt.restore(gh)
        graft_aligned_subcircuit(
            host=gh,
            donors=[teacher_expert, spec_spat, spec_prot],
            train_obs=syn_tr.obs,
            train_labels=syn_tr.labels,
            native_obs=nat_tr.obs,
            native_labels=nat_tr.labels,
            circuit_units=24,
            control_mode=ctrl_mode,
            adapt_epochs=max(4, sym_epochs // 3),
            batch_size=bsz,
            seed=seed + 75,
        )
        graft_controls[ctrl_mode] = round(eval_module_acc(gh, syn_te.obs, syn_te.labels), 4)

    # Bidirectional cross-architecture transfer check: Connectome -> Supermix AND Supermix -> Connectome
    supermix_recipient = SupermixConventionalModule(f"smix_recip_s{seed}", OBS_DIM, NUM_CLASSES, lat_dim, hidden_dim=96)
    train_standard_classifier(supermix_recipient, suite["spatial_3d_sensory"]["train"].obs, suite["spatial_3d_sensory"]["train"].labels, epochs=spec_epochs, batch_size=bsz, seed=seed + 80)
    pre_c2s = eval_module_acc(supermix_recipient, nat_te.obs, nat_te.labels)
    train_symbiotic_teacher_transfer(
        host=supermix_recipient,
        teachers=[host_base],  # Connectome teaching Supermix!
        transfer_obs=nat_tr.obs,
        transfer_labels=nat_tr.labels,
        native_obs=suite["spatial_3d_sensory"]["train"].obs,
        native_labels=suite["spatial_3d_sensory"]["train"].labels,
        epochs=sym_epochs,
        batch_size=bsz,
        seed=seed + 81,
    )
    post_c2s = eval_module_acc(supermix_recipient, nat_te.obs, nat_te.labels)
    bidirectional_transfer = {
        "supermix_to_connectome_pre": round(synergy_pre_acc, 4),
        "supermix_to_connectome_post": round(c5_disc_acc, 4),
        "connectome_to_supermix_pre": round(pre_c2s, 4),
        "connectome_to_supermix_post": round(post_c2s, 4),
    }

    # === BASELINE B2: STANDALONE OFFLINE DISTILLATION (Matched host capacity & epochs) ===
    b2_host = copy.deepcopy(host_base)
    host_base_ckpt.restore(b2_host)
    train_standalone_distillation(
        host=b2_host,
        teachers=[teacher_expert, spec_spat, spec_prot],
        transfer_obs=syn_tr.obs,
        transfer_labels=syn_tr.labels,
        native_obs=nat_tr.obs,
        native_labels=nat_tr.labels,
        epochs=sym_epochs,
        batch_size=bsz,
        seed=seed + 90,
    )
    b2_syn = eval_module_acc(b2_host, syn_te.obs, syn_te.labels)
    b2_nat = eval_module_acc(b2_host, nat_te.obs, nat_te.labels)
    b2_mt = eval_module_acc(b2_host, mt_test_obs, mt_test_lbl)
    arms["B2_STANDALONE_DISTILLATION"] = {
        "connected_synergy_acc": round(b2_syn, 4),
        "disconnected_synergy_acc": round(b2_syn, 4),
        "native_retention_acc": round(b2_nat, 4),
        "forgetting_delta": round(max(0.0, native_pre_acc - b2_nat), 4),
        "multitask_acc": round(b2_mt, 4),
        "wire_bits_per_item": 0.0,
        "params": b2_host.parameter_count(),
    }

    # === 6-MINI-BRAIN COOPERATIVE SOCIETY vs MATCHED MONOLITHIC NETWORK (B1) ===
    society = CooperativeMiniBrainSociety(input_dim=OBS_DIM, num_classes=NUM_CLASSES, latent_dim=48, seed=seed + 100)
    mt_train_obs = torch.cat([suite[d]["train"].obs for d in all_domains], dim=0)
    mt_train_lbl = torch.cat([suite[d]["train"].labels for d in all_domains], dim=0)

    # Train Cooperative Society (Shared Plasticity)
    opt_soc = torch.optim.AdamW(society.parameters(), lr=3.5e-3, weight_decay=1e-4)
    rng_soc = np.random.default_rng(seed + 101)
    for ep in range(sym_epochs):
        society.train()
        perm = rng_soc.permutation(mt_train_obs.shape[0])
        for s in range(0, mt_train_obs.shape[0], bsz * 2):
            idx = perm[s : s + bsz * 2]
            opt_soc.zero_grad()
            out_s = society(mt_train_obs[idx], routing_mode="learned")
            # Entropy load-balancing bonus so one module does not dominate
            rw_mean = out_s["routing_weights"].mean(dim=0)
            lb_ent = -(rw_mean * torch.log(rw_mean.clamp(min=1e-8))).sum()
            loss = F.cross_entropy(out_s["logits"], mt_train_lbl[idx]) - 0.03 * lb_ent
            loss.backward()
            torch.nn.utils.clip_grad_norm_(society.parameters(), 2.0)
            opt_soc.step()
        if ep == sym_epochs // 2:
            society.record_for_sleep_replay(syn_tr.obs[:bsz], syn_tr.labels[:bsz])
            sleep_summary = society.run_sleep_replay_cycle(opt_soc, steps=3)
    if sym_epochs < 2:
        sleep_summary = {"replay_steps": 0.0}

    soc_learned_syn = eval_module_acc(society, syn_te.obs, syn_te.labels)
    soc_learned_mt = eval_module_acc(society, mt_test_obs, mt_test_lbl)

    society.eval()
    with torch.no_grad():
        rule_out_mt = society(mt_test_obs, routing_mode="rule_based")
        soc_rule_mt = float((rule_out_mt["logits"].argmax(dim=-1) == mt_test_lbl).float().mean().item())
        shuf_out_mt = society(mt_test_obs, routing_mode="learned", shuffle_messages=True)
        soc_shuffled_mt = float((shuf_out_mt["logits"].argmax(dim=-1) == mt_test_lbl).float().mean().item())

        # Degraded input noise robustness
        noisy_obs = mt_test_obs + 0.45 * torch.randn_like(mt_test_obs)
        soc_noisy_mt = float((society(noisy_obs, routing_mode="learned")["logits"].argmax(dim=-1) == mt_test_lbl).float().mean().item())

        # Causal Leave-One-Module-Out (LOMO) contribution per mini-brain
        lomo_drops: Dict[str, float] = {}
        for bi, bname in enumerate(society.brain_names):
            mask = [j != bi for j in range(len(society.brain_names))]
            lomo_logits = society(mt_test_obs, routing_mode="learned", active_mask=mask)["logits"]
            lomo_acc = float((lomo_logits.argmax(dim=-1) == mt_test_lbl).float().mean().item())
            lomo_drops[bname] = round(soc_learned_mt - lomo_acc, 4)

    # Independent specialist training (frozen brains, only bus/router trained) comparison
    ind_society = CooperativeMiniBrainSociety(input_dim=OBS_DIM, num_classes=NUM_CLASSES, latent_dim=48, seed=seed + 100)
    # Train each mini-brain independently on one domain slice first, then freeze brains
    for bi, bname in enumerate(ind_society.brain_names):
        dom_k = all_domains[bi % len(all_domains)]
        train_standard_classifier(ind_society.brains[bname], suite[dom_k]["train"].obs, suite[dom_k]["train"].labels, epochs=max(3, sym_epochs // 2), batch_size=bsz, seed=seed + 110 + bi)
        for p in ind_society.brains[bname].parameters():
            p.requires_grad_(False)
    opt_ind = torch.optim.AdamW(list(ind_society.learned_router.parameters()) + list(ind_society.shared_bus.parameters()), lr=4e-3)
    for _ in range(max(3, sym_epochs // 2)):
        opt_ind.zero_grad()
        out_i = ind_society(mt_train_obs, routing_mode="learned")
        F.cross_entropy(out_i["logits"], mt_train_lbl).backward()
        opt_ind.step()
    ind_specialist_mt = eval_module_acc(ind_society, mt_test_obs, mt_test_lbl)

    # === BASELINE B1: SINGLE MONOLITHIC NETWORK OF MATCHED PARAMETER COUNT & COMPUTE ===
    monolithic = MatchedMonolithicNetwork(OBS_DIM, NUM_CLASSES, target_params=society.total_parameters())
    train_standard_classifier(monolithic, mt_train_obs, mt_train_lbl, epochs=sym_epochs, batch_size=bsz * 2, lr=3.5e-3, seed=seed + 120)
    b1_syn = eval_module_acc(monolithic, syn_te.obs, syn_te.labels)
    b1_nat = eval_module_acc(monolithic, nat_te.obs, nat_te.labels)
    b1_mt = eval_module_acc(monolithic, mt_test_obs, mt_test_lbl)
    monolithic.eval()
    with torch.no_grad():
        b1_noisy_mt = float((monolithic(noisy_obs).argmax(dim=-1) == mt_test_lbl).float().mean().item())

    arms["B1_MONOLITHIC_MATCHED"] = {
        "connected_synergy_acc": round(b1_syn, 4),
        "disconnected_synergy_acc": round(b1_syn, 4),
        "native_retention_acc": round(b1_nat, 4),
        "forgetting_delta": round(max(0.0, native_pre_acc - b1_nat), 4),
        "multitask_acc": round(b1_mt, 4),
        "noisy_multitask_acc": round(b1_noisy_mt, 4),
        "wire_bits_per_item": 0.0,
        "params": monolithic.total_parameters(),
    }

    society_summary = {
        "society_total_params": society.total_parameters(),
        "monolithic_matched_params": monolithic.total_parameters(),
        "learned_router_multitask_acc": round(soc_learned_mt, 4),
        "learned_router_synergy_acc": round(soc_learned_syn, 4),
        "rule_router_multitask_acc": round(soc_rule_mt, 4),
        "shared_plasticity_multitask_acc": round(soc_learned_mt, 4),
        "independent_specialist_multitask_acc": round(ind_specialist_mt, 4),
        "message_shuffled_multitask_acc": round(soc_shuffled_mt, 4),
        "noisy_multitask_acc": round(soc_noisy_mt, 4),
        "lomo_accuracy_drops": lomo_drops,
        "regulatory_state": society.regulatory.to_dict(),
        "ethical_guard_ok": society.ethical_monitor.check("cooperative_multitask", society.regulatory),
        "sleep_replay": sleep_summary,
    }

    # Optional Pilot Export for Direct Antigravity Event-Batch Supervision (Strictly on `val`!)
    exported_review_events: List[Dict[str, Any]] = []
    if export_pilot_review:
        society.eval()
        with torch.no_grad():
            val_soc_out = society(syn_va.obs, routing_mode="learned")
        rev_mgr = ActiveAIReviewManager(max_batches=2, max_events_per_batch=8)
        ev_batch = rev_mgr.select_high_value_batch(
            batch_id=f"pilot_s{seed}",
            checkpoint_id=f"pilot_society_s{seed}",
            domain="synergy_composite_val",
            obs=syn_va.obs,
            labels=syn_va.labels,
            society_out=val_soc_out,
            brain_names=society.brain_names,
        )
        exported_review_events = [e.to_dict() for e in ev_batch]
        soc_ckpt = ImmutableCheckpoint.capture(
            checkpoint_id=f"pilot_society_s{seed}",
            module=society,
            module_id="cooperative_society",
            seed=seed,
        )
        soc_ckpt.save_to_disk(checkpoint_dir / f"pilot_society_s{seed}.pt")

    # 3. Asynchronous / Delayed Signal Stability Sweep
    delay_sweep = run_async_delay_stability_sweep(
        host=copy.deepcopy(host_base),
        guest=teacher_expert,
        cal_obs=syn_va.obs,
        cal_labels=syn_va.labels,
        eval_obs=syn_te.obs,
        eval_labels=syn_te.labels,
        delays=(0, 1, 3, 5, 8),
        seed=seed + 130,
    )

    # 4. Section 5 Epistemic Hallucination & Disagreement Study + Antipode Export
    hallucination_res = run_epistemic_hallucination_study(
        peer_modules=[c5_host, c7_host, teacher_expert, b2_host],
        val_synergy=syn_va,
        test_synergy=syn_te,
        seed=seed + 140,
    )
    antipode_records = hallucination_res.pop("antipode_records")
    antipode_export_meta = export_antipode_jsonl(
        antipode_records,
        output_dir / f"antipode_negative_s{seed}.jsonl",
    )
    hallucination_res["antipode_export"] = antipode_export_meta

    peak_ram_mb = _get_process_ram_mb()
    wall_s = time.perf_counter() - t0

    seed_report = {
        "tier": tier,
        "seed": seed,
        "wall_seconds": round(wall_s, 3),
        "peak_python_ram_mb": round(peak_ram_mb, 2),
        "host_native_pre_acc": round(native_pre_acc, 4),
        "host_synergy_pre_acc": round(synergy_pre_acc, 4),
        "single_specialist_synergy_ceilings": single_spec_synergy_ceilings,
        "arms": arms,
        "graft_negative_controls": graft_controls,
        "bidirectional_transfer": bidirectional_transfer,
        "society_and_ablations": society_summary,
        "async_delay_sweep": delay_sweep,
        "hallucination_study": hallucination_res,
        "lifecycle_timeline_sample": ctrl_c4.timeline,
        "signal_traces_sample": ctrl_c4.signal_traces[:24],
        "exported_review_events": exported_review_events,
    }
    seed_file = output_dir / f"seed_{seed}.json"
    seed_file.write_text(json.dumps(seed_report, indent=2), encoding="utf-8")
    return seed_report


def run_tier_campaign(
    tier: str,
    config_path: str | Path = "configs/experiment_budgets.json",
    resume: bool = True,
) -> Dict[str, Any]:
    """Execute (or resume) a full multi-seed experimental tier and compute aggregate statistics."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    tier_cfg = cfg["tiers"][tier]
    splits_cfg = cfg["data_splits"]

    out_dir = Path("results") / tier
    ckpt_dir = Path("checkpoints") / tier
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seeds: List[int] = [int(s) for s in tier_cfg["seeds"]]
    seed_reports: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for s in seeds:
        seed_path = out_dir / f"seed_{s}.json"
        if resume and seed_path.exists():
            seed_reports.append(json.loads(seed_path.read_text(encoding="utf-8")))
            continue
        rep = run_single_seed_experiment(
            tier=tier,
            seed=s,
            tier_cfg=tier_cfg,
            splits_cfg=splits_cfg,
            output_dir=out_dir,
            checkpoint_dir=ckpt_dir,
            export_pilot_review=(tier == "pilot"),
        )
        seed_reports.append(rep)

    # Aggregate across independent seed replicates (N = len(seeds))
    arm_names = list(seed_reports[0]["arms"].keys())
    aggregated_arms: Dict[str, Any] = {}
    for arm in arm_names:
        conn_vals = [r["arms"][arm]["connected_synergy_acc"] for r in seed_reports]
        disc_vals = [r["arms"][arm]["disconnected_synergy_acc"] for r in seed_reports]
        ret_vals = [r["arms"][arm]["native_retention_acc"] for r in seed_reports]
        forg_vals = [r["arms"][arm]["forgetting_delta"] for r in seed_reports]
        mt_vals = [r["arms"][arm]["multitask_acc"] for r in seed_reports]
        wb_vals = [r["arms"][arm]["wire_bits_per_item"] for r in seed_reports]
        aggregated_arms[arm] = {
            "connected_synergy_acc": summarize_replicates(conn_vals),
            "disconnected_synergy_acc": summarize_replicates(disc_vals),
            "native_retention_acc": summarize_replicates(ret_vals),
            "forgetting_delta": summarize_replicates(forg_vals),
            "multitask_acc": summarize_replicates(mt_vals),
            "mean_wire_bits": round(float(np.mean(wb_vals)), 1),
            "mean_params": int(np.mean([r["arms"][arm]["params"] for r in seed_reports])),
        }

    # Preregistered paired statistical comparisons (with Holm-Bonferroni correction)
    c5_disc = [r["arms"]["C5_TEMP_TEACHER_TRANSFER"]["disconnected_synergy_acc"] for r in seed_reports]
    c7_disc = [r["arms"]["C7_PERMANENT_GRAFT"]["disconnected_synergy_acc"] for r in seed_reports]
    c4_disc = [r["arms"]["C4_TEMP_JOINT_INFERENCE"]["disconnected_synergy_acc"] for r in seed_reports]
    c1_disc = [r["arms"]["C1_ISOLATED"]["disconnected_synergy_acc"] for r in seed_reports]
    b2_disc = [r["arms"]["B2_STANDALONE_DISTILLATION"]["disconnected_synergy_acc"] for r in seed_reports]
    c3_conn = [r["arms"]["C3_LEARNED_LATENT_COMM"]["connected_synergy_acc"] for r in seed_reports]
    c2_conn = [r["arms"]["C2_TEXT_STRUCTURED_COMM"]["connected_synergy_acc"] for r in seed_reports]

    soc_mt = [r["society_and_ablations"]["learned_router_multitask_acc"] for r in seed_reports]
    rule_mt = [r["society_and_ablations"]["rule_router_multitask_acc"] for r in seed_reports]
    mono_mt = [r["arms"]["B1_MONOLITHIC_MATCHED"]["multitask_acc"] for r in seed_reports]
    ind_mt = [r["society_and_ablations"]["independent_specialist_multitask_acc"] for r in seed_reports]

    c5_ret = [r["arms"]["C5_TEMP_TEACHER_TRANSFER"]["native_retention_acc"] for r in seed_reports]
    b2_ret = [r["arms"]["B2_STANDALONE_DISTILLATION"]["native_retention_acc"] for r in seed_reports]

    primary_tests = holm_bonferroni(
        [
            paired_comparison(c5_disc, c4_disc, "H1a: C5_TeacherTransfer(post-disconnect) vs C4_TempTool(post-disconnect)"),
            paired_comparison(c7_disc, c4_disc, "H1b: C7_PermanentGraft(post-disconnect) vs C4_TempTool(post-disconnect)"),
            paired_comparison(c5_disc, c1_disc, "H1c: C5_TeacherTransfer vs C1_Isolated"),
            paired_comparison(c3_conn, c2_conn, "H2: C3_LearnedLatentComm vs C2_TextStructuredComm"),
            paired_comparison(c5_disc, b2_disc, "H3a: C5_TeacherTransfer vs B2_StandaloneDistillation (synergy)"),
            paired_comparison(c5_ret, b2_ret, "H3b: C5_TeacherTransfer vs B2_StandaloneDistillation (native retention)"),
            paired_comparison(soc_mt, mono_mt, "H4a: Cooperative6MiniBrains(LearnedRouter) vs B1_MonolithicMatched"),
            paired_comparison(soc_mt, rule_mt, "H4b: LearnedRouter vs HandAuthoredRuleRouter"),
            paired_comparison(soc_mt, ind_mt, "H4c: SharedPlasticity vs IndependentSpecialistTraining"),
        ]
    )

    # Aggregate Graft Negative Controls
    graft_ctrl_agg = {}
    for k in ("none", "scrambled_donor", "shuffled_modes", "random_init_graft"):
        graft_ctrl_agg[k] = summarize_replicates([r["graft_negative_controls"][k] for r in seed_reports])

    # Aggregate Hallucination Arbitration Methods
    hall_methods = list(seed_reports[0]["hallucination_study"]["methods"].keys())
    hall_agg: Dict[str, Any] = {}
    for hm in hall_methods:
        hall_agg[hm] = {
            metric: summarize_replicates([r["hallucination_study"]["methods"][hm][metric] for r in seed_reports])
            for metric in seed_reports[0]["hallucination_study"]["methods"][hm].keys()
        }

    # Candidate breakthrough detector (strictly requires beating BOTH C4_disc AND B2/B1 with Holm p < 0.05!)
    candidate_breakthroughs: List[Dict[str, Any]] = []
    for comp in primary_tests:
        if comp.get("significant_alpha_05") and comp["mean_diff"] > 0.05 and not comp["underpowered_warning"]:
            candidate_breakthroughs.append(
                {
                    "finding": comp["comparison"],
                    "mean_gain": comp["mean_diff"],
                    "cohens_dz": comp["cohens_dz"],
                    "p_holm_adjusted": comp["p_holm_adjusted"],
                }
            )

    summary = {
        "tier": tier,
        "seeds": seeds,
        "n_replicates": len(seeds),
        "total_campaign_wall_seconds": round(time.perf_counter() - t_start, 3),
        "mean_seed_wall_seconds": round(float(np.mean([r["wall_seconds"] for r in seed_reports])), 3),
        "max_seed_ram_mb": round(float(np.max([r["peak_python_ram_mb"] for r in seed_reports])), 2),
        "aggregated_arms": aggregated_arms,
        "statistical_comparisons": primary_tests,
        "graft_negative_controls": graft_ctrl_agg,
        "hallucination_arbitration": hall_agg,
        "bidirectional_transfer": {
            k: summarize_replicates([r["bidirectional_transfer"][k] for r in seed_reports])
            for k in seed_reports[0]["bidirectional_transfer"].keys()
        },
        "candidate_breakthroughs_flagged": candidate_breakthroughs,
        "seed_reports": seed_reports,
    }

    summary_path = out_dir / "campaign_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if tier == "pilot":
        pending_batches = [
            {"seed": r["seed"], "events": r["exported_review_events"]}
            for r in seed_reports
            if r.get("exported_review_events")
        ]
        (out_dir / "pending_ai_review_batches.json").write_text(
            json.dumps(pending_batches, indent=2), encoding="utf-8"
        )

    return summary
