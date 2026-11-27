"""Interoperable Cognitive Module base interface and all 7 specialized module families."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.types import (
    ClockSpec,
    ModuleFamily,
    ModuleManifest,
    ModuleStepOutput,
    PortSpec,
    RepresentationKind,
    ResourceCostSpec,
    StatePartitionSpec,
    SymbiosisPermission,
    SymbiosisSecurityError,
)


ALL_PERMISSIONS = (
    SymbiosisPermission.INFERENCE_ONLY,
    SymbiosisPermission.READ_ONLY_MEMORY,
    SymbiosisPermission.ADAPTER_TRAINING,
    SymbiosisPermission.JOINT_PLASTICITY,
    SymbiosisPermission.PERMANENT_FUSION,
)


class CognitiveModule(nn.Module):
    """Abstract base class for all interoperable SONAPSE-SYMBIOSIS cognitive modules.

    Enforces:
    1. Explicit `ModuleManifest` declaration of I/O shapes, representations, clock, uncertainty,
       resource costs, and plasticity permissions.
    2. Strict isolation between `_private_recurrent_state` (never readable/writable externally)
       and `_shared_port_state` (exported typed readouts/uncertainties).
    3. Runtime enforcement of plasticity locks (`freeze_core_parameters` vs authorized training).
    """

    def __init__(self, module_id: str, family: ModuleFamily, latent_dim: int, num_classes: int) -> None:
        super().__init__()
        self.module_id = str(module_id)
        self.family = family
        self.latent_dim = int(latent_dim)
        self.num_classes = int(num_classes)
        self._private_recurrent_state: Dict[str, torch.Tensor] = {}
        self._shared_port_state: Dict[str, torch.Tensor] = {}
        self._active_permission: SymbiosisPermission = SymbiosisPermission.INFERENCE_ONLY
        self._homeostatic_trace: float = 0.0
        self.cumulative_flops: int = 0

    @property
    def manifest(self) -> ModuleManifest:
        raise NotImplementedError

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def reset_state(self, batch_size: int = 1, device: Optional[torch.device] = None) -> None:
        self._private_recurrent_state.clear()
        self._shared_port_state.clear()
        _ = (batch_size, device)

    def get_shared_state_snapshot(self) -> Dict[str, torch.Tensor]:
        """Return detached copies of shared port states ONLY (private recurrent state is sealed)."""
        return {k: v.detach().clone() for k, v in self._shared_port_state.items()}

    def export_plasticity_state(self) -> Dict[str, Any]:
        return {
            "homeostatic_trace": float(self._homeostatic_trace),
            "active_permission": self._active_permission.value,
        }

    def load_plasticity_state(self, state: Mapping[str, Any]) -> None:
        self._homeostatic_trace = float(state.get("homeostatic_trace", 0.0))
        perm_val = state.get("active_permission", SymbiosisPermission.INFERENCE_ONLY.value)
        self._active_permission = SymbiosisPermission(perm_val)

    def enforce_permission(self, perm: SymbiosisPermission) -> None:
        if not self.manifest.supports_permission(perm):
            raise SymbiosisSecurityError(
                f"Module '{self.module_id}' denied requested permission {perm.value}"
            )
        self._active_permission = perm
        allow_core_grad = perm in (SymbiosisPermission.JOINT_PLASTICITY, SymbiosisPermission.PERMANENT_FUSION)
        for p in self.parameters():
            p.requires_grad_(allow_core_grad)

    def enable_standalone_training(self) -> None:
        """Enable gradient updates for local standalone or consolidated host training."""
        for p in self.parameters():
            p.requires_grad_(True)


class SparseConnectomeModule(CognitiveModule):
    """Dale's-law sparse recurrent multi-compartment connectome (NEVER uses dense N x N stepping).

    Private recurrent state: `v_soma`, `v_dend`, `adaptation_w` (multi-soma/compartment dynamics).
    Shared port state: `shared_latent`, `uncertainty`, `signed_currents`.
    """

    def __init__(
        self,
        module_id: str,
        input_dim: int,
        num_classes: int,
        n_neurons: int = 96,
        latent_dim: int = 64,
        edge_density: float = 0.16,
        recurrent_steps: int = 3,
        excitatory_ratio: float = 0.80,
        seed: int = 42,
        domain_tags: Tuple[str, ...] = ("connectome", "general"),
    ) -> None:
        super().__init__(module_id, ModuleFamily.CONNECTOME, latent_dim, num_classes)
        self.input_dim = int(input_dim)
        self.n_neurons = int(n_neurons)
        self.recurrent_steps = int(recurrent_steps)
        self.domain_tags = tuple(domain_tags)

        rng = np.random.default_rng(seed)
        n_exc = int(round(self.n_neurons * excitatory_ratio))
        dale = np.ones(self.n_neurons, dtype=np.float32)
        dale[n_exc:] = -1.0
        self.register_buffer("dale_signs", torch.tensor(dale, dtype=torch.float32))

        # Construct sparse small-world + modular directed topology (strictly sparse edge list!)
        src_list: List[int] = []
        dst_list: List[int] = []
        target_edges = max(self.n_neurons * 2, int(self.n_neurons * self.n_neurons * edge_density))
        # Ring backbone for guaranteed connectivity
        for i in range(self.n_neurons):
            src_list.append(i)
            dst_list.append((i + 1) % self.n_neurons)
            src_list.append(i)
            dst_list.append((i + 3) % self.n_neurons)
        seen = set(zip(src_list, dst_list))
        while len(src_list) < target_edges:
            u = int(rng.integers(0, self.n_neurons))
            v = int(rng.integers(0, self.n_neurons))
            if u != v and (u, v) not in seen:
                seen.add((u, v))
                src_list.append(u)
                dst_list.append(v)

        self.num_edges = len(src_list)
        self.register_buffer("edge_src", torch.tensor(src_list, dtype=torch.long))
        self.register_buffer("edge_dst", torch.tensor(dst_list, dtype=torch.long))

        # Non-negative raw synaptic magnitudes -> signed via softplus(raw) * dale_signs[edge_src]
        init_mag = rng.uniform(-2.2, -1.0, size=self.num_edges).astype(np.float32)
        self.synapse_raw = nn.Parameter(torch.tensor(init_mag, dtype=torch.float32))

        self.sensory_in = nn.Linear(self.input_dim, self.n_neurons)
        self.peer_in = nn.Linear(self.latent_dim, self.n_neurons, bias=False)
        self.dend_to_soma = nn.Parameter(torch.full((self.n_neurons,), 0.65, dtype=torch.float32))
        self.leak_logit = nn.Parameter(torch.full((self.n_neurons,), 0.40, dtype=torch.float32))
        self.soma_norm = nn.LayerNorm(self.n_neurons)

        self.readout_latent = nn.Linear(self.n_neurons, self.latent_dim)
        self.classifier = nn.Linear(self.latent_dim, self.num_classes)
        self.uncertainty_head = nn.Linear(self.latent_dim, 1)

        # Optional permanently grafted sub-circuit slots (populated ONLY under PERMANENT_FUSION)
        self.grafted_circuits = nn.ModuleList()

    def sparse_adjacency_numpy(self) -> np.ndarray:
        """Export signed adjacency strictly for offline spectral analysis / Laplacian mode setup."""
        with torch.no_grad():
            mags = F.softplus(self.synapse_raw) * (1.0 / np.sqrt(max(1.0, self.num_edges / self.n_neurons)))
            signed_w = (mags * self.dale_signs[self.edge_src]).cpu().numpy()
            adj = np.zeros((self.n_neurons, self.n_neurons), dtype=np.float32)
            adj[self.edge_src.cpu().numpy(), self.edge_dst.cpu().numpy()] = signed_w
        return adj

    @property
    def manifest(self) -> ModuleManifest:
        flops = self.recurrent_steps * (4 * self.num_edges + 2 * self.input_dim * self.n_neurons) + 2 * self.n_neurons * self.latent_dim
        return ModuleManifest(
            module_id=self.module_id,
            family=self.family,
            version="0.1.0",
            input_port=PortSpec("obs_in", (self.input_dim,), RepresentationKind.LATENT_VECTOR),
            output_port=PortSpec("task_out", (self.num_classes,), RepresentationKind.LATENT_VECTOR),
            latent_port_dim=self.latent_dim,
            clock=ClockSpec(clock_domain="connectome_1ms", dt_ms=1.0, async_tolerance_steps=4),
            uncertainty_mode="learned_sigmoid_epistemic_head",
            resource_cost=ResourceCostSpec(
                parameter_count=self.parameter_count(),
                sparse_edge_count=self.num_edges,
                estimated_flops_per_step=flops,
                state_memory_bytes=3 * self.n_neurons * 4,
                wire_bits_per_message=self.latent_dim * 16 + 64,
            ),
            state_partition=StatePartitionSpec(
                private_recurrent_keys=("v_soma", "v_dend", "adaptation_w"),
                shared_port_keys=("shared_latent", "uncertainty", "signed_currents"),
            ),
            allowed_permissions=ALL_PERMISSIONS,
            domain_tags=self.domain_tags,
        )

    def forward(
        self,
        obs: torch.Tensor,
        peer_latent: Optional[torch.Tensor] = None,
        direct_neuron_current: Optional[torch.Tensor] = None,
        retain_recurrent: bool = False,
    ) -> ModuleStepOutput:
        bsz = obs.shape[0]
        device = obs.device
        dtype = obs.dtype

        if retain_recurrent and "v_soma" in self._private_recurrent_state and self._private_recurrent_state["v_soma"].shape[0] == bsz:
            v_soma = self._private_recurrent_state["v_soma"]
            v_dend = self._private_recurrent_state["v_dend"]
            adapt_w = self._private_recurrent_state["adaptation_w"]
        else:
            v_soma = torch.zeros(bsz, self.n_neurons, device=device, dtype=dtype)
            v_dend = torch.zeros(bsz, self.n_neurons, device=device, dtype=dtype)
            adapt_w = torch.zeros(bsz, self.n_neurons, device=device, dtype=dtype)

        drive = self.sensory_in(obs)
        if peer_latent is not None:
            drive = drive + self.peer_in(peer_latent)
        if direct_neuron_current is not None:
            drive = drive + direct_neuron_current

        scale = 1.0 / float(np.sqrt(max(1.0, self.num_edges / self.n_neurons)))
        signed_w = F.softplus(self.synapse_raw) * scale * self.dale_signs[self.edge_src]
        alpha = torch.sigmoid(self.leak_logit).unsqueeze(0)  # membrane integration rate
        g_ds = torch.sigmoid(self.dend_to_soma).unsqueeze(0)

        for _ in range(self.recurrent_steps):
            rates = torch.tanh(v_soma)
            # Sparse edge scatter-add (O(E) complexity, zero dense N x N matrix!)
            edge_currents = rates[:, self.edge_src] * signed_w.unsqueeze(0)  # (B, E)
            syn_in = torch.zeros(bsz, self.n_neurons, device=device, dtype=dtype)
            syn_in.index_add_(1, self.edge_dst, edge_currents)

            v_dend = 0.65 * v_dend + 0.35 * (drive + syn_in)
            v_soma = (1.0 - alpha) * v_soma + alpha * (g_ds * v_dend - 0.25 * adapt_w)
            v_soma = torch.clamp(v_soma, -6.0, 6.0)
            adapt_w = 0.85 * adapt_w + 0.15 * F.relu(v_soma)

        # Update private recurrent state (strictly isolated from shared state)
        self._private_recurrent_state["v_soma"] = v_soma.detach()
        self._private_recurrent_state["v_dend"] = v_dend.detach()
        self._private_recurrent_state["adaptation_w"] = adapt_w.detach()
        self._homeostatic_trace = 0.95 * self._homeostatic_trace + 0.05 * float(v_soma.detach().abs().mean().item())

        final_rates = torch.tanh(v_soma)
        shared_lat = F.gelu(self.readout_latent(self.soma_norm(final_rates)))

        # Apply any permanently grafted sub-circuits
        for graft in self.grafted_circuits:
            shared_lat = shared_lat + graft(obs, shared_lat)

        logits = self.classifier(shared_lat)
        # Combine learned epistemic uncertainty with predictive normalized entropy
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1) / float(np.log(max(2, self.num_classes)))
        uncert = 0.5 * torch.sigmoid(self.uncertainty_head(shared_lat)).squeeze(-1) + 0.5 * ent.detach()

        signed_curr = final_rates * self.dale_signs.unsqueeze(0)
        self._shared_port_state["shared_latent"] = shared_lat.detach()
        self._shared_port_state["uncertainty"] = uncert.detach()
        self._shared_port_state["signed_currents"] = signed_curr.detach()

        flops = bsz * self.manifest.resource_cost.estimated_flops_per_step
        self.cumulative_flops += flops
        return ModuleStepOutput(
            module_id=self.module_id,
            task_logits=logits,
            shared_latent=shared_lat,
            uncertainty=uncert,
            signed_currents=signed_curr,
            flops_used=flops,
        )


class GraftCircuitModule(nn.Module):
    """Compact aligned sub-circuit (`k` units) spliced into a host during `PERMANENT_FUSION`.

    Uses zero-gain boundary initialization (`boundary_gate = 0.0` at t=0) so splicing initially
    preserves exact parent output before bounded post-graft adaptation.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        circuit_units: int = 24,
        inherited_in_weight: Optional[torch.Tensor] = None,
        inherited_rec_weight: Optional[torch.Tensor] = None,
        inherited_out_weight: Optional[torch.Tensor] = None,
        zero_gain_boundary: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.circuit_units = int(circuit_units)
        self.aff_obs = nn.Linear(self.input_dim, self.circuit_units)
        self.aff_lat = nn.Linear(self.latent_dim, self.circuit_units, bias=False)
        self.internal = nn.Linear(self.circuit_units, self.circuit_units)
        self.eff_lat = nn.Linear(self.circuit_units, self.latent_dim)
        self.boundary_gate = nn.Parameter(torch.tensor(0.0 if zero_gain_boundary else 0.25, dtype=torch.float32))

        with torch.no_grad():
            if inherited_in_weight is not None and inherited_in_weight.shape == self.aff_obs.weight.shape:
                self.aff_obs.weight.copy_(inherited_in_weight)
            if inherited_rec_weight is not None and inherited_rec_weight.shape == self.internal.weight.shape:
                self.internal.weight.copy_(inherited_rec_weight)
            if inherited_out_weight is not None and inherited_out_weight.shape == self.eff_lat.weight.shape:
                self.eff_lat.weight.copy_(inherited_out_weight)

    def forward(self, obs: torch.Tensor, host_latent: torch.Tensor) -> torch.Tensor:
        if float(self.boundary_gate.detach().abs().item()) == 0.0 and not self.boundary_gate.requires_grad:
            return torch.zeros_like(host_latent)
        h = torch.tanh(self.aff_obs(obs) + 0.3 * self.aff_lat(host_latent))
        h2 = F.gelu(h + 0.5 * self.internal(h))
        # Use gate directly around 0 so gradients flow cleanly even when initialized at 0.0!
        return torch.tanh(self.boundary_gate) * self.eff_lat(h2)


class SupermixConventionalModule(CognitiveModule):
    """Supermix-inspired gated Sparse-MoE conventional neural specialist."""

    def __init__(
        self,
        module_id: str,
        input_dim: int,
        num_classes: int,
        latent_dim: int = 64,
        hidden_dim: int = 96,
        n_experts: int = 4,
        top_k: int = 2,
        family: ModuleFamily = ModuleFamily.CONVENTIONAL_NET,
        domain_tags: Tuple[str, ...] = ("supermix", "conventional"),
    ) -> None:
        super().__init__(module_id, family, latent_dim, num_classes)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_experts = int(n_experts)
        self.top_k = min(int(top_k), self.n_experts)
        self.domain_tags = tuple(domain_tags)

        self.enc = nn.Linear(self.input_dim, self.latent_dim)
        self.peer_proj = nn.Linear(self.latent_dim, self.latent_dim, bias=False)
        self.router = nn.Linear(self.latent_dim, self.n_experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.latent_dim, self.hidden_dim),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim, self.latent_dim),
                )
                for _ in range(self.n_experts)
            ]
        )
        self.norm = nn.LayerNorm(self.latent_dim)
        self.classifier = nn.Linear(self.latent_dim, self.num_classes)
        self.uncertainty_head = nn.Linear(self.latent_dim, 1)
        self.grafted_circuits = nn.ModuleList()

    @property
    def manifest(self) -> ModuleManifest:
        flops = (
            2 * self.input_dim * self.latent_dim
            + self.top_k * 4 * self.latent_dim * self.hidden_dim
            + 2 * self.latent_dim * self.num_classes
        )
        return ModuleManifest(
            module_id=self.module_id,
            family=self.family,
            version="0.1.0",
            input_port=PortSpec("obs_in", (self.input_dim,), RepresentationKind.LATENT_VECTOR),
            output_port=PortSpec("task_out", (self.num_classes,), RepresentationKind.LATENT_VECTOR),
            latent_port_dim=self.latent_dim,
            clock=ClockSpec(clock_domain="sync_main", dt_ms=1.0, async_tolerance_steps=4),
            uncertainty_mode="moe_router_dispersion_plus_entropy",
            resource_cost=ResourceCostSpec(
                parameter_count=self.parameter_count(),
                sparse_edge_count=0,
                estimated_flops_per_step=flops,
                state_memory_bytes=self.latent_dim * 4,
                wire_bits_per_message=self.latent_dim * 16 + 64,
            ),
            state_partition=StatePartitionSpec(
                private_recurrent_keys=("expert_gate_ema",),
                shared_port_keys=("shared_latent", "uncertainty"),
            ),
            allowed_permissions=ALL_PERMISSIONS,
            domain_tags=self.domain_tags,
        )

    def forward(
        self,
        obs: torch.Tensor,
        peer_latent: Optional[torch.Tensor] = None,
    ) -> ModuleStepOutput:
        bsz = obs.shape[0]
        x = F.gelu(self.enc(obs))
        if peer_latent is not None:
            x = x + 0.4 * self.peer_proj(peer_latent)

        gate_logits = self.router(x)
        gate_probs = F.softmax(gate_logits, dim=-1)
        topk_vals, topk_idx = torch.topk(gate_probs, k=self.top_k, dim=-1)
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        all_exp = torch.stack([exp(x) for exp in self.experts], dim=1)  # (B, E, D)
        sel_idx = topk_idx.unsqueeze(-1).expand(-1, -1, self.latent_dim)
        chosen = torch.gather(all_exp, 1, sel_idx)
        moe_out = (chosen * topk_vals.unsqueeze(-1)).sum(dim=1)

        shared_lat = self.norm(x + moe_out)
        for graft in self.grafted_circuits:
            shared_lat = shared_lat + graft(obs, shared_lat)

        self._private_recurrent_state["expert_gate_ema"] = gate_probs.detach().mean(dim=0)
        logits = self.classifier(shared_lat)
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1) / float(np.log(max(2, self.num_classes)))
        uncert = 0.5 * torch.sigmoid(self.uncertainty_head(shared_lat)).squeeze(-1) + 0.5 * ent.detach()

        self._shared_port_state["shared_latent"] = shared_lat.detach()
        self._shared_port_state["uncertainty"] = uncert.detach()
        flops = bsz * self.manifest.resource_cost.estimated_flops_per_step
        self.cumulative_flops += flops
        return ModuleStepOutput(
            module_id=self.module_id,
            task_logits=logits,
            shared_latent=shared_lat,
            uncertainty=uncert,
            flops_used=flops,
        )


class PoseidonWorldModelModule(CognitiveModule):
    """Predictive world model estimating next observation/consequence and task logits."""

    def __init__(self, module_id: str, input_dim: int, num_classes: int, latent_dim: int = 64) -> None:
        super().__init__(module_id, ModuleFamily.WORLD_MODEL, latent_dim, num_classes)
        self.input_dim = int(input_dim)
        self.state_enc = nn.Sequential(
            nn.Linear(self.input_dim, self.latent_dim),
            nn.GELU(),
            nn.Linear(self.latent_dim, self.latent_dim),
        )
        self.transition = nn.GRUCell(self.latent_dim, self.latent_dim)
        self.next_obs_pred = nn.Linear(self.latent_dim, self.input_dim)
        self.classifier = nn.Linear(self.latent_dim, self.num_classes)
        self.uncertainty_head = nn.Linear(self.latent_dim, 1)

    @property
    def manifest(self) -> ModuleManifest:
        flops = 6 * self.latent_dim * self.latent_dim + 4 * self.input_dim * self.latent_dim
        return ModuleManifest(
            module_id=self.module_id,
            family=self.family,
            version="0.1.0",
            input_port=PortSpec("obs_in", (self.input_dim,), RepresentationKind.LATENT_VECTOR),
            output_port=PortSpec("pred_out", (self.num_classes,), RepresentationKind.LATENT_VECTOR),
            latent_port_dim=self.latent_dim,
            clock=ClockSpec("world_model_clock", dt_ms=1.0, async_tolerance_steps=6),
            uncertainty_mode="prediction_surprise_plus_head",
            resource_cost=ResourceCostSpec(self.parameter_count(), 0, flops, self.latent_dim * 4, self.latent_dim * 16 + 64),
            state_partition=StatePartitionSpec(("gru_hidden",), ("shared_latent", "uncertainty", "predicted_next_obs")),
            allowed_permissions=ALL_PERMISSIONS,
            domain_tags=("world_model", "prediction", "spatial"),
        )

    def forward(self, obs: torch.Tensor, peer_latent: Optional[torch.Tensor] = None) -> ModuleStepOutput:
        bsz = obs.shape[0]
        z = self.state_enc(obs)
        if peer_latent is not None:
            z = z + 0.35 * peer_latent
        h0 = torch.zeros(bsz, self.latent_dim, device=obs.device, dtype=obs.dtype)
        h1 = self.transition(z, h0)
        self._private_recurrent_state["gru_hidden"] = h1.detach()
        pred_obs = self.next_obs_pred(h1)
        logits = self.classifier(h1)
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1) / float(np.log(max(2, self.num_classes)))
        uncert = 0.5 * torch.sigmoid(self.uncertainty_head(h1)).squeeze(-1) + 0.5 * ent.detach()
        self._shared_port_state["shared_latent"] = h1.detach()
        self._shared_port_state["uncertainty"] = uncert.detach()
        self._shared_port_state["predicted_next_obs"] = pred_obs.detach()
        flops = bsz * self.manifest.resource_cost.estimated_flops_per_step
        self.cumulative_flops += flops
        return ModuleStepOutput(
            module_id=self.module_id,
            task_logits=logits,
            shared_latent=h1,
            uncertainty=uncert,
            flops_used=flops,
            metadata={"predicted_next_obs": pred_obs},
        )


class EpisodicMemoryModule(CognitiveModule):
    """Associative episodic memory module with explicit read-only vs write permission enforcement."""

    def __init__(self, module_id: str, input_dim: int, num_classes: int, latent_dim: int = 64, n_slots: int = 48) -> None:
        super().__init__(module_id, ModuleFamily.MEMORY_SYSTEM, latent_dim, num_classes)
        self.input_dim = int(input_dim)
        self.n_slots = int(n_slots)
        self.query_proj = nn.Linear(self.input_dim, self.latent_dim)
        self.slot_keys = nn.Parameter(torch.randn(self.n_slots, self.latent_dim) * 0.15)
        self.slot_vals = nn.Parameter(torch.randn(self.n_slots, self.latent_dim) * 0.15)
        self.out_norm = nn.LayerNorm(self.latent_dim)
        self.classifier = nn.Linear(self.latent_dim, self.num_classes)
        self.register_buffer("write_ptr", torch.tensor(0, dtype=torch.long))

    @property
    def manifest(self) -> ModuleManifest:
        flops = 2 * self.input_dim * self.latent_dim + 4 * self.n_slots * self.latent_dim
        return ModuleManifest(
            module_id=self.module_id,
            family=self.family,
            version="0.1.0",
            input_port=PortSpec("query_in", (self.input_dim,), RepresentationKind.LATENT_VECTOR),
            output_port=PortSpec("recall_out", (self.num_classes,), RepresentationKind.LATENT_VECTOR),
            latent_port_dim=self.latent_dim,
            clock=ClockSpec("memory_clock", dt_ms=1.0, async_tolerance_steps=8),
            uncertainty_mode="retrieval_attention_entropy",
            resource_cost=ResourceCostSpec(self.parameter_count(), 0, flops, self.n_slots * self.latent_dim * 8, self.latent_dim * 16 + 64),
            state_partition=StatePartitionSpec(("last_attn_weights",), ("shared_latent", "uncertainty")),
            allowed_permissions=ALL_PERMISSIONS,
            domain_tags=("episodic_memory", "recall"),
        )

    def write_episodic_trace(self, key_vec: torch.Tensor, val_vec: torch.Tensor) -> None:
        if self._active_permission in (SymbiosisPermission.INFERENCE_ONLY, SymbiosisPermission.READ_ONLY_MEMORY):
            raise SymbiosisSecurityError(
                f"Episodic write blocked under permission {self._active_permission.value}!"
            )
        with torch.no_grad():
            idx = int(self.write_ptr.item()) % self.n_slots
            self.slot_keys.data[idx] = F.normalize(key_vec.detach().mean(dim=0), dim=-1)
            self.slot_vals.data[idx] = val_vec.detach().mean(dim=0)
            self.write_ptr.add_(1)

    def forward(self, obs: torch.Tensor, peer_latent: Optional[torch.Tensor] = None) -> ModuleStepOutput:
        bsz = obs.shape[0]
        q = self.query_proj(obs)
        if peer_latent is not None:
            q = q + 0.35 * peer_latent
        scores = (q @ self.slot_keys.t()) / float(np.sqrt(self.latent_dim))
        attn = F.softmax(scores, dim=-1)
        recalled = self.out_norm(q + attn @ self.slot_vals)
        self._private_recurrent_state["last_attn_weights"] = attn.detach()
        logits = self.classifier(recalled)
        ent = -(attn * torch.log(attn.clamp(min=1e-8))).sum(dim=-1) / float(np.log(max(2, self.n_slots)))
        uncert = ent.clamp(0.0, 1.0)
        self._shared_port_state["shared_latent"] = recalled.detach()
        self._shared_port_state["uncertainty"] = uncert.detach()
        flops = bsz * self.manifest.resource_cost.estimated_flops_per_step
        self.cumulative_flops += flops
        return ModuleStepOutput(
            module_id=self.module_id,
            task_logits=logits,
            shared_latent=recalled,
            uncertainty=uncert,
            flops_used=flops,
        )


class CompactLanguageModule(CognitiveModule):
    """TidalCore-inspired compact discrete-token & structured-message language specialist."""

    def __init__(self, module_id: str, input_dim: int, num_classes: int, latent_dim: int = 64, vocab_size: int = 64) -> None:
        super().__init__(module_id, ModuleFamily.LANGUAGE_MODEL, latent_dim, num_classes)
        self.input_dim = int(input_dim)
        self.vocab_size = int(vocab_size)
        self.obs_to_tokens = nn.Linear(self.input_dim, 8 * self.vocab_size)
        self.token_embed = nn.Embedding(self.vocab_size, self.latent_dim)
        self.seq_mixer = nn.TransformerEncoderLayer(
            d_model=self.latent_dim,
            nhead=4,
            dim_feedforward=self.latent_dim * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.classifier = nn.Linear(self.latent_dim, self.num_classes)

    @property
    def manifest(self) -> ModuleManifest:
        flops = 8 * 4 * self.latent_dim * self.latent_dim + 2 * self.input_dim * (8 * self.vocab_size)
        return ModuleManifest(
            module_id=self.module_id,
            family=self.family,
            version="0.1.0",
            input_port=PortSpec("token_or_obs_in", (self.input_dim,), RepresentationKind.DISCRETE_TOKENS, vocab_size=self.vocab_size),
            output_port=PortSpec("token_logits_out", (self.num_classes,), RepresentationKind.STRUCTURED_MESSAGE),
            latent_port_dim=self.latent_dim,
            clock=ClockSpec("language_clock", dt_ms=2.0, async_tolerance_steps=4),
            uncertainty_mode="token_predictive_entropy",
            resource_cost=ResourceCostSpec(self.parameter_count(), 0, flops, 8 * self.latent_dim * 4, 8 * 8 + 64),
            state_partition=StatePartitionSpec(("token_ids_cache",), ("shared_latent", "uncertainty")),
            allowed_permissions=ALL_PERMISSIONS,
            domain_tags=("language", "structured_message"),
        )

    def forward(self, obs: torch.Tensor, peer_latent: Optional[torch.Tensor] = None) -> ModuleStepOutput:
        bsz = obs.shape[0]
        if obs.dtype in (torch.int32, torch.int64):
            seq = self.token_embed(obs.clamp(0, self.vocab_size - 1))
            tok_ids = obs
        else:
            tok_logits = self.obs_to_tokens(obs).view(bsz, 8, self.vocab_size)
            probs = F.softmax(tok_logits, dim=-1)
            tok_ids = probs.argmax(dim=-1)
            seq = probs @ self.token_embed.weight
        if peer_latent is not None:
            seq = seq + 0.3 * peer_latent.unsqueeze(1)
        mixed = self.seq_mixer(seq)
        pooled = mixed.mean(dim=1)
        self._private_recurrent_state["token_ids_cache"] = tok_ids.detach()
        logits = self.classifier(pooled)
        p_out = F.softmax(logits, dim=-1)
        uncert = -(p_out * torch.log(p_out.clamp(min=1e-8))).sum(dim=-1) / float(np.log(max(2, self.num_classes)))
        self._shared_port_state["shared_latent"] = pooled.detach()
        self._shared_port_state["uncertainty"] = uncert.detach()
        flops = bsz * self.manifest.resource_cost.estimated_flops_per_step
        self.cumulative_flops += flops
        return ModuleStepOutput(
            module_id=self.module_id,
            task_logits=logits,
            shared_latent=pooled,
            uncertainty=uncert,
            flops_used=flops,
        )


def build_domain_specialist(
    specialist_kind: str,
    module_id: str,
    input_dim: int,
    num_classes: int,
    latent_dim: int = 64,
) -> SupermixConventionalModule:
    """Factory for specialized 3D/spatial, code/math, and sensory/protein modules."""
    mapping = {
        "spatial_3d": (ModuleFamily.SPECIALIST_SPATIAL_3D, ("spatial_3d", "navigation", "geometry")),
        "code_math": (ModuleFamily.SPECIALIST_CODE_MATH, ("code", "math", "symbolic")),
        "sensory_protein": (ModuleFamily.SPECIALIST_SENSORY_PROTEIN, ("sensory", "protein", "sequence")),
    }
    if specialist_kind not in mapping:
        raise ValueError(f"Unknown specialist_kind: {specialist_kind}")
    fam, tags = mapping[specialist_kind]
    return SupermixConventionalModule(
        module_id=module_id,
        input_dim=input_dim,
        num_classes=num_classes,
        latent_dim=latent_dim,
        hidden_dim=112,
        n_experts=4,
        top_k=2,
        family=fam,
        domain_tags=tags,
    )
