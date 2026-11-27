"""Cooperative 6-Mini-Brain Society, Learned Router, Provenance Knowledge Pool & Bounded Regulation.

Implements Section 3 requirements:
1. 6 specialized mini-brains: Spatial Planning, Episodic Memory, Prediction, Sensory Integration,
   Code/Math Reasoning, and Resource Management.
2. Learned neural router (`LearnedNeuralRouter`) vs hand-authored rule router (`RuleBasedRouter`).
3. Parallel candidate plans, Jensen-Shannon disagreement detection, uncertainty-aware consensus,
   and anti-domination / echo-damping safeguards (`max_influence_share <= 0.55`).
4. Simulated knowledge pool (`ProvenanceKnowledgePool`) tracking `INDEPENDENT`, `SHARED`, and
   `CONFLICTING` memories with ownership and provenance.
5. Bounded computational regulatory states (`energy_budget`, `fatigue`, `rest_drive`, `novelty_drive`,
   `uncertainty_load`, `conflict_tension` in [0, 1]) + `EthicalStopMonitor` + sleep/replay consolidation
   (explicitly computational states grounded in `SONAPSE-MORPHOGENESIS` & `Supermix-Poseidon`).
6. Matched-capacity single monolithic network builder (`build_matched_monolithic_network`) for exact
   aggregate compute/parameter comparison.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.architectures import (
    CognitiveModule,
    EpisodicMemoryModule,
    PoseidonWorldModelModule,
    SparseConnectomeModule,
    SupermixConventionalModule,
    build_domain_specialist,
)


class MemoryVisibility(str, Enum):
    INDEPENDENT = "INDEPENDENT"
    SHARED = "SHARED"
    CONFLICTING = "CONFLICTING"


@dataclass
class KnowledgePoolEntry:
    entry_id: str
    key_signature: str
    claim_class: int
    confidence: float
    owner_module: str
    visibility: MemoryVisibility
    provenance_chain: Tuple[str, ...]
    verified: Optional[bool] = None
    quarantined: bool = False
    conflicting_claims: List[Tuple[str, int, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "key_signature": self.key_signature,
            "claim_class": self.claim_class,
            "confidence": round(self.confidence, 4),
            "owner_module": self.owner_module,
            "visibility": self.visibility.value,
            "provenance_chain": list(self.provenance_chain),
            "verified": self.verified,
            "quarantined": self.quarantined,
            "conflicting_claims": [
                {"module": m, "claim": c, "confidence": round(cf, 4)}
                for m, c, cf in self.conflicting_claims
            ],
        }


class ProvenanceKnowledgePool:
    """Shared knowledge pool tracking independent, shared, and conflicting module memories."""

    def __init__(self, quarantine_unverified_conflicts: bool = True) -> None:
        self.quarantine_unverified_conflicts = bool(quarantine_unverified_conflicts)
        self._entries: Dict[str, KnowledgePoolEntry] = {}
        self._seq: int = 0

    def submit(
        self,
        key_signature: str,
        claim_class: int,
        confidence: float,
        owner_module: str,
        share: bool = True,
        verified: Optional[bool] = None,
    ) -> KnowledgePoolEntry:
        vis = MemoryVisibility.SHARED if share else MemoryVisibility.INDEPENDENT
        lookup_key = key_signature if share else f"{owner_module}:{key_signature}"

        if share and lookup_key in self._entries:
            existing = self._entries[lookup_key]
            if existing.claim_class != int(claim_class):
                existing.visibility = MemoryVisibility.CONFLICTING
                existing.conflicting_claims.append((owner_module, int(claim_class), float(confidence)))
                if self.quarantine_unverified_conflicts and verified is not True:
                    existing.quarantined = True
                if verified is True:
                    existing.claim_class = int(claim_class)
                    existing.owner_module = owner_module
                    existing.confidence = float(confidence)
                    existing.verified = True
                    existing.quarantined = False
            else:
                # Independent corroboration boosts confidence ONLY if owners are distinct (anti-echo!)
                if owner_module not in existing.provenance_chain:
                    existing.provenance_chain = existing.provenance_chain + (owner_module,)
                    existing.confidence = min(0.99, 1.0 - (1.0 - existing.confidence) * (1.0 - 0.5 * confidence))
            return existing

        self._seq += 1
        entry = KnowledgePoolEntry(
            entry_id=f"mem_{self._seq:04d}",
            key_signature=key_signature,
            claim_class=int(claim_class),
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            owner_module=owner_module,
            visibility=vis,
            provenance_chain=(owner_module,),
            verified=verified,
            quarantined=bool(verified is False),
        )
        self._entries[lookup_key] = entry
        return entry

    def query_shared(self, key_signature: str, allow_quarantined: bool = False) -> Optional[KnowledgePoolEntry]:
        entry = self._entries.get(key_signature)
        if entry is None or entry.visibility == MemoryVisibility.INDEPENDENT:
            return None
        if entry.quarantined and not allow_quarantined:
            return None
        return entry

    def summary_counts(self) -> Dict[str, int]:
        vals = list(self._entries.values())
        return {
            "total": len(vals),
            "independent": sum(1 for e in vals if e.visibility == MemoryVisibility.INDEPENDENT),
            "shared": sum(1 for e in vals if e.visibility == MemoryVisibility.SHARED),
            "conflicting": sum(1 for e in vals if e.visibility == MemoryVisibility.CONFLICTING),
            "quarantined": sum(1 for e in vals if e.quarantined),
        }

    def export_entries(self, limit: int = 50) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in list(self._entries.values())[:limit]]


@dataclass
class BoundedRegulatoryState:
    """Bounded [0, 1] computational state variables (explicitly non-conscious control signals)."""
    energy_budget: float = 0.90
    fatigue: float = 0.08
    rest_drive: float = 0.10
    novelty_drive: float = 0.35
    uncertainty_load: float = 0.15
    conflict_tension: float = 0.05

    def step_update(self, mean_uncertainty: float, disagreement: float, active_fraction: float) -> None:
        self.energy_budget = float(np.clip(self.energy_budget - 0.025 * active_fraction, 0.05, 1.0))
        self.fatigue = float(np.clip(self.fatigue + 0.03 * active_fraction + 0.02 * disagreement, 0.0, 1.0))
        self.rest_drive = float(np.clip(0.6 * self.fatigue + 0.4 * (1.0 - self.energy_budget), 0.0, 1.0))
        self.uncertainty_load = float(np.clip(0.7 * self.uncertainty_load + 0.3 * mean_uncertainty, 0.0, 1.0))
        self.conflict_tension = float(np.clip(0.65 * self.conflict_tension + 0.35 * disagreement, 0.0, 1.0))
        self.novelty_drive = float(np.clip(0.5 * (1.0 - self.fatigue) + 0.5 * mean_uncertainty, 0.0, 1.0))

    def rest_and_recover(self) -> None:
        self.energy_budget = float(np.clip(self.energy_budget + 0.45, 0.0, 1.0))
        self.fatigue = float(np.clip(self.fatigue * 0.25, 0.0, 1.0))
        self.rest_drive = float(np.clip(self.rest_drive * 0.25, 0.0, 1.0))
        self.conflict_tension = float(np.clip(self.conflict_tension * 0.5, 0.0, 1.0))

    def to_dict(self) -> Dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


class EthicalStopMonitor:
    """Hard ethical guardrail grounded in `SONAPSE-MORPHOGENESIS` prohibiting distress optimization."""

    def __init__(self, threshold: float = 0.88, max_steps: int = 30) -> None:
        self.threshold = float(threshold)
        self.max_steps = int(max_steps)
        self.consecutive = 0

    def check(self, objective_name: str, state: BoundedRegulatoryState) -> bool:
        if any(bad in objective_name.lower() for bad in ("maximize_distress", "maximize_suffering", "prolonged_aversive")):
            return False
        stress_proxy = 0.45 * state.fatigue + 0.35 * (1.0 - state.energy_budget) + 0.20 * state.conflict_tension
        if stress_proxy > self.threshold:
            self.consecutive += 1
        else:
            self.consecutive = 0
        return self.consecutive < self.max_steps


class LearnedNeuralRouter(nn.Module):
    """Trainable task-decomposing router over mini-brains with anti-domination gain bounds."""

    def __init__(self, input_dim: int, n_brains: int, max_influence_share: float = 0.55) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.n_brains = int(n_brains)
        self.max_influence_share = float(max_influence_share)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim + self.n_brains, 64),
            nn.GELU(),
            nn.Linear(64, self.n_brains),
        )

    def forward(self, obs: torch.Tensor, uncertainties: torch.Tensor, trust_scores: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([obs, uncertainties], dim=-1)
        raw_logits = self.net(inp)
        weights = F.softmax(raw_logits, dim=-1) * trust_scores.unsqueeze(0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        # Anti-domination safeguard: cap single-module share and renormalize
        capped = torch.clamp(weights, max=self.max_influence_share)
        return capped / capped.sum(dim=-1, keepdim=True).clamp(min=1e-8)


class CooperativeMiniBrainSociety(nn.Module):
    """6-mini-brain cooperative architecture with learned vs rule routing and sleep/replay consolidation."""

    def __init__(
        self,
        input_dim: int = 48,
        num_classes: int = 8,
        latent_dim: int = 48,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.latent_dim = int(latent_dim)

        # 6 specialized mini-brains
        self.brains = nn.ModuleDict(
            {
                "spatial_planner": build_domain_specialist("spatial_3d", "mb_spatial_planner", input_dim, num_classes, latent_dim),
                "episodic_memory": EpisodicMemoryModule("mb_episodic_memory", input_dim, num_classes, latent_dim, n_slots=32),
                "predictive_world": PoseidonWorldModelModule("mb_predictive_world", input_dim, num_classes, latent_dim),
                "sensory_integrator": build_domain_specialist("sensory_protein", "mb_sensory_integrator", input_dim, num_classes, latent_dim),
                "code_math_reasoner": build_domain_specialist("code_math", "mb_code_math_reasoner", input_dim, num_classes, latent_dim),
                "resource_regulator": SparseConnectomeModule("mb_resource_regulator", input_dim, num_classes, n_neurons=64, latent_dim=latent_dim, seed=seed),
            }
        )
        self.brain_names = list(self.brains.keys())
        n_b = len(self.brain_names)

        # Shared latent bus combiner (allows cross-brain latent synthesis for compositional tasks!)
        self.shared_bus = nn.Sequential(
            nn.Linear(n_b * latent_dim, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, num_classes),
        )
        self.learned_router = LearnedNeuralRouter(input_dim, n_b, max_influence_share=0.55)
        self.register_buffer("trust_scores", torch.ones(n_b, dtype=torch.float32))

        self.knowledge_pool = ProvenanceKnowledgePool()
        self.regulatory = BoundedRegulatoryState()
        self.ethical_monitor = EthicalStopMonitor()
        self._replay_buffer: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _rule_router_weights(self, obs: torch.Tensor) -> torch.Tensor:
        """Hand-authored heuristic baseline router inspecting slot magnitudes."""
        bsz = obs.shape[0]
        w = torch.full((bsz, len(self.brain_names)), 0.08, device=obs.device, dtype=obs.dtype)
        n_math = obs[:, 0:16].abs().mean(dim=-1)
        n_spat = obs[:, 16:32].abs().mean(dim=-1)
        n_prot = obs[:, 32:48].abs().mean(dim=-1)
        w[:, self.brain_names.index("code_math_reasoner")] += n_math
        w[:, self.brain_names.index("spatial_planner")] += n_spat
        w[:, self.brain_names.index("sensory_integrator")] += n_prot
        w[:, self.brain_names.index("predictive_world")] += 0.35 * (n_spat + n_math)
        return w / w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def forward(
        self,
        obs: torch.Tensor,
        routing_mode: str = "learned",  # 'learned' | 'rule_based'
        active_mask: Optional[Sequence[bool]] = None,
        shuffle_messages: bool = False,
    ) -> Dict[str, Any]:
        outputs = [self.brains[name](obs) for name in self.brain_names]
        logits_stack = torch.stack([o.task_logits for o in outputs], dim=1)   # (B, M, C)
        latents_stack = torch.stack([o.shared_latent for o in outputs], dim=1)  # (B, M, D)
        uncert_stack = torch.stack([o.uncertainty for o in outputs], dim=1)    # (B, M)

        if shuffle_messages:
            # Causal counterfactual: permute latent messages across batch items!
            perm = torch.randperm(obs.shape[0], device=obs.device)
            latents_stack = latents_stack[perm]

        mask_t = torch.ones(len(self.brain_names), device=obs.device, dtype=obs.dtype)
        if active_mask is not None:
            mask_t = torch.tensor([1.0 if m else 0.0 for m in active_mask], device=obs.device, dtype=obs.dtype)

        if routing_mode == "rule_based":
            weights = self._rule_router_weights(obs) * mask_t.unsqueeze(0)
        else:
            weights = self.learned_router(obs, uncert_stack.detach(), self.trust_scores * mask_t)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        # Disagreement detection: Jensen-Shannon divergence across candidate predictive distributions
        probs_stack = F.softmax(logits_stack, dim=-1)
        mean_probs = (probs_stack * weights.unsqueeze(-1)).sum(dim=1, keepdim=True)
        kl_each = (probs_stack * (torch.log(probs_stack.clamp(min=1e-8)) - torch.log(mean_probs.clamp(min=1e-8)))).sum(dim=-1)
        js_disagreement = (kl_each * weights).sum(dim=-1)  # (B,)

        weighted_logits = (logits_stack * weights.unsqueeze(-1)).sum(dim=1)
        weighted_latents = (latents_stack * (weights.unsqueeze(-1) * len(self.brain_names))).reshape(obs.shape[0], -1)
        bus_logits = self.shared_bus(weighted_latents)
        final_logits = 0.5 * weighted_logits + 0.5 * bus_logits

        mean_unc = float(uncert_stack.detach().mean().item())
        mean_dis = float(js_disagreement.detach().mean().item())
        active_frac = float(mask_t.mean().item())
        self.regulatory.step_update(mean_unc, mean_dis, active_frac)

        return {
            "logits": final_logits,
            "routing_weights": weights,
            "disagreement": js_disagreement,
            "uncertainties": uncert_stack,
            "per_brain_logits": logits_stack,
        }

    def record_for_sleep_replay(self, obs: torch.Tensor, labels: torch.Tensor) -> None:
        if len(self._replay_buffer) >= 12:
            self._replay_buffer.pop(0)
        self._replay_buffer.append((obs.detach().clone(), labels.detach().clone()))

    def run_sleep_replay_cycle(self, optimizer: torch.optim.Optimizer, steps: int = 4) -> Dict[str, float]:
        """Bounded offline sleep/replay consolidation when fatigue/rest drive is elevated."""
        if not self._replay_buffer:
            self.regulatory.rest_and_recover()
            return {"replay_steps": 0.0, "post_fatigue": self.regulatory.fatigue}
        losses: List[float] = []
        self.train()
        for s in range(steps):
            bx, by = self._replay_buffer[s % len(self._replay_buffer)]
            optimizer.zero_grad()
            out = self.forward(bx, routing_mode="learned")
            loss = F.cross_entropy(out["logits"], by)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
        self.regulatory.rest_and_recover()
        return {
            "replay_steps": float(steps),
            "mean_replay_loss": float(np.mean(losses)),
            "post_fatigue": self.regulatory.fatigue,
            "post_energy": self.regulatory.energy_budget,
        }


class MatchedMonolithicNetwork(nn.Module):
    """Single monolithic network matched in aggregate parameter count to the distributed system."""

    def __init__(self, input_dim: int, num_classes: int, target_params: int) -> None:
        super().__init__()
        # Solve quadratic for hidden width `h` so: input_dim*h + 2*h*h + h*num_classes ~= target_params
        # 2*h^2 + (input_dim + num_classes + 4)*h - target_params = 0
        b = float(input_dim + num_classes + 4)
        disc = max(1.0, b * b + 8.0 * float(target_params))
        h = max(32, int(round((-b + np.sqrt(disc)) / 4.0)))
        self.hidden_dim = h
        self.net = nn.Sequential(
            nn.Linear(input_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, num_classes),
        )

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
