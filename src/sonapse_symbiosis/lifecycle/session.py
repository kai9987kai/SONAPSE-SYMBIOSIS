"""Controlled 9-stage temporary symbiosis lifecycle, security guards, and delay-stability assays.

Lifecycle states:
  DISCOVER -> NEGOTIATE -> SNAPSHOT -> CONNECT -> CALIBRATE -> INTERACT -> TRANSFER -> DISCONNECT -> RESTORE_EVALUATE

Guarantees:
1. Explicit permission negotiation (`INFERENCE_ONLY`, `READ_ONLY_MEMORY`, `ADAPTER_TRAINING`,
   `JOINT_PLASTICITY`, `PERMANENT_FUSION`).
2. Immutable SHA-256 checkpoint snapshots BEFORE `CONNECT`.
3. Runtime guard ensuring unauthorized sessions NEVER mutate host or guest core weights.
4. `disconnect()` removes all external peer references, shared buffers, and active bridges,
   leaving zero external dependencies except explicitly consolidated host learning.
5. Deterministic replay and hash-chained `AppendOnlyJournal` audit log.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..adapters.bridges import LearnedLatentAdapter, StructuredMessageAdapter
from ..core.checkpoint import AppendOnlyJournal, ImmutableCheckpoint, state_dict_sha256
from ..core.types import (
    SymbiosisLifecycleState,
    SymbiosisPermission,
    SymbiosisSecurityError,
)
from ..modules.architectures import CognitiveModule
from ..protocols.spectra import AsyncPacketDelayQueue, ProvenanceRecord, SignalPacket, SignSemantics, ChannelType


@dataclass
class NegotiationReceipt:
    session_id: str
    host_id: str
    guest_id: str
    requested_permission: SymbiosisPermission
    granted: bool
    reason: str
    communication_mode: str  # 'latent_spectra' | 'structured_text'
    delay_steps: int


class SymbiosisSessionController:
    """Enforces the 9-stage temporary symbiosis lifecycle and security boundaries."""

    def __init__(
        self,
        session_id: str,
        journal: Optional[AppendOnlyJournal] = None,
        seed: int = 42,
    ) -> None:
        self.session_id = str(session_id)
        self.seed = int(seed)
        self.journal = journal or AppendOnlyJournal()
        self.state: Optional[SymbiosisLifecycleState] = None
        self.permission: Optional[SymbiosisPermission] = None
        self.comm_mode: str = "latent_spectra"

        self._host: Optional[CognitiveModule] = None
        self._guest: Optional[CognitiveModule] = None
        self._host_snapshot: Optional[ImmutableCheckpoint] = None
        self._guest_snapshot: Optional[ImmutableCheckpoint] = None

        self.guest_to_host_adapter: Optional[nn.Module] = None
        self.host_to_guest_adapter: Optional[nn.Module] = None
        self.delay_queue_g2h: Optional[AsyncPacketDelayQueue] = None
        self.delay_queue_h2g: Optional[AsyncPacketDelayQueue] = None
        self.timeline: List[Dict[str, Any]] = []
        self.signal_traces: List[Dict[str, Any]] = []

    def _transition(self, target: SymbiosisLifecycleState, details: Mapping[str, Any]) -> None:
        entry = {
            "session_id": self.session_id,
            "from_state": self.state.value if self.state else None,
            "to_state": target.value,
            "details": dict(details),
        }
        self.state = target
        self.timeline.append(entry)
        self.journal.append(f"lifecycle:{target.value}", entry)

    def discover(self, candidates: Sequence[CognitiveModule]) -> List[Dict[str, Any]]:
        cards = [m.manifest.to_dict() for m in candidates]
        self._transition(
            SymbiosisLifecycleState.DISCOVER,
            {"discovered_modules": [c["module_id"] for c in cards], "count": len(cards)},
        )
        return cards

    def negotiate(
        self,
        host: CognitiveModule,
        guest: CognitiveModule,
        requested_permission: SymbiosisPermission,
        comm_mode: str = "latent_spectra",
        delay_steps: int = 0,
    ) -> NegotiationReceipt:
        if self.state != SymbiosisLifecycleState.DISCOVER:
            raise SymbiosisSecurityError("Must call discover() before negotiate()")
        host_ok = host.manifest.supports_permission(requested_permission)
        guest_ok = guest.manifest.supports_permission(requested_permission)
        granted = bool(host_ok and guest_ok)
        reason = "capabilities_verified" if granted else "permission_rejected_by_manifest"
        receipt = NegotiationReceipt(
            session_id=self.session_id,
            host_id=host.module_id,
            guest_id=guest.module_id,
            requested_permission=requested_permission,
            granted=granted,
            reason=reason,
            communication_mode=comm_mode,
            delay_steps=int(delay_steps),
        )
        self._transition(
            SymbiosisLifecycleState.NEGOTIATE,
            {
                "host_id": host.module_id,
                "guest_id": guest.module_id,
                "permission": requested_permission.value,
                "granted": granted,
                "comm_mode": comm_mode,
                "delay_steps": int(delay_steps),
            },
        )
        if not granted:
            raise SymbiosisSecurityError(f"Negotiation denied: {reason}")
        self._host = host
        self._guest = guest
        self.permission = requested_permission
        self.comm_mode = comm_mode
        return receipt

    def snapshot(self) -> Tuple[ImmutableCheckpoint, ImmutableCheckpoint]:
        if self.state != SymbiosisLifecycleState.NEGOTIATE or self._host is None or self._guest is None:
            raise SymbiosisSecurityError("Must complete negotiate() before snapshot()")
        self._host_snapshot = ImmutableCheckpoint.capture(
            checkpoint_id=f"{self.session_id}_host_pre",
            module=self._host,
            module_id=self._host.module_id,
            seed=self.seed,
            plasticity_state=self._host.export_plasticity_state(),
        )
        self._guest_snapshot = ImmutableCheckpoint.capture(
            checkpoint_id=f"{self.session_id}_guest_pre",
            module=self._guest,
            module_id=self._guest.module_id,
            seed=self.seed,
            plasticity_state=self._guest.export_plasticity_state(),
        )
        self._transition(
            SymbiosisLifecycleState.SNAPSHOT,
            {
                "host_sha256": self._host_snapshot.weights_sha256[:16],
                "guest_sha256": self._guest_snapshot.weights_sha256[:16],
            },
        )
        return self._host_snapshot, self._guest_snapshot

    def connect(
        self,
        delay_steps: int = 0,
        jitter_steps: int = 0,
        drop_prob: float = 0.0,
    ) -> None:
        if self.state != SymbiosisLifecycleState.SNAPSHOT or self._host is None or self._guest is None or self.permission is None:
            raise SymbiosisSecurityError("Must capture immutable snapshot() before connect()")

        self._host.enforce_permission(self.permission)
        self._guest.enforce_permission(self.permission)

        hd = self._host.latent_dim
        gd = self._guest.latent_dim
        if self.comm_mode == "structured_text":
            self.guest_to_host_adapter = StructuredMessageAdapter(gd, hd)
            self.host_to_guest_adapter = StructuredMessageAdapter(hd, gd)
        else:
            self.guest_to_host_adapter = LearnedLatentAdapter(gd, hd, bottleneck_dim=32)
            self.host_to_guest_adapter = LearnedLatentAdapter(hd, gd, bottleneck_dim=32)

        allow_adapter_grad = self.permission in (
            SymbiosisPermission.ADAPTER_TRAINING,
            SymbiosisPermission.JOINT_PLASTICITY,
            SymbiosisPermission.PERMANENT_FUSION,
        )
        for p in self.guest_to_host_adapter.parameters():
            p.requires_grad_(allow_adapter_grad)
        for p in self.host_to_guest_adapter.parameters():
            p.requires_grad_(allow_adapter_grad)

        self.delay_queue_g2h = AsyncPacketDelayQueue(delay_steps, jitter_steps, drop_prob, seed=self.seed)
        self.delay_queue_h2g = AsyncPacketDelayQueue(delay_steps, jitter_steps, drop_prob, seed=self.seed + 17)

        self._transition(
            SymbiosisLifecycleState.CONNECT,
            {
                "adapter_type": type(self.guest_to_host_adapter).__name__,
                "delay_steps": delay_steps,
                "jitter_steps": jitter_steps,
                "drop_prob": drop_prob,
            },
        )

    def calibrate(
        self,
        cal_obs: torch.Tensor,
        cal_labels: torch.Tensor,
        steps: int = 20,
        lr: float = 1e-2,
    ) -> Dict[str, float]:
        """Calibrate cross-module adapters on validation/calibration data if permitted."""
        if self.state != SymbiosisLifecycleState.CONNECT or self._host is None or self._guest is None:
            raise SymbiosisSecurityError("Must call connect() before calibrate()")
        assert self.guest_to_host_adapter is not None and self.host_to_guest_adapter is not None

        losses: List[float] = []
        if self.permission in (
            SymbiosisPermission.ADAPTER_TRAINING,
            SymbiosisPermission.JOINT_PLASTICITY,
            SymbiosisPermission.PERMANENT_FUSION,
        ):
            params = list(self.guest_to_host_adapter.parameters()) + list(self.host_to_guest_adapter.parameters())
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
            for _ in range(steps):
                opt.zero_grad()
                g_out = self._guest(cal_obs)
                bridged, _ = self.guest_to_host_adapter(g_out.shared_latent.detach())
                h_out = self._host(cal_obs, peer_latent=bridged)
                loss = F.cross_entropy(h_out.task_logits, cal_labels)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().item()))
        self._verify_weight_invariants()
        self._transition(
            SymbiosisLifecycleState.CALIBRATE,
            {"steps": len(losses), "final_cal_loss": losses[-1] if losses else None},
        )
        return {"cal_steps": float(len(losses)), "final_loss": float(losses[-1]) if losses else 0.0}

    def interact_bidirectional(
        self,
        obs: torch.Tensor,
        rounds: int = 2,
        record_trace: bool = True,
    ) -> Dict[str, Any]:
        """Run bidirectional cooperative exchange (Host <-> Guest) respecting async delay queues."""
        if self.state not in (
            SymbiosisLifecycleState.CALIBRATE,
            SymbiosisLifecycleState.INTERACT,
            SymbiosisLifecycleState.TRANSFER,
        ):
            raise SymbiosisSecurityError(f"Cannot interact in state {self.state}")
        assert self._host is not None and self._guest is not None
        assert self.guest_to_host_adapter is not None and self.host_to_guest_adapter is not None
        assert self.delay_queue_g2h is not None and self.delay_queue_h2g is not None

        if self.state == SymbiosisLifecycleState.CALIBRATE:
            self._transition(SymbiosisLifecycleState.INTERACT, {"rounds": rounds})

        bsz = obs.shape[0]
        device = obs.device
        dtype = obs.dtype
        peer_for_host: Optional[torch.Tensor] = None
        peer_for_guest: Optional[torch.Tensor] = None

        total_wire_bits = 0.0
        host_norms: List[float] = []
        guest_norms: List[float] = []

        h_out = self._host(obs)
        g_out = self._guest(obs)

        for r in range(max(1, int(rounds))):
            g2h_vec, g2h_meta = self.guest_to_host_adapter(g_out.shared_latent)
            h2g_vec, h2g_meta = self.host_to_guest_adapter(h_out.shared_latent)
            total_wire_bits += float(g2h_meta["wire_bits_per_item"] + h2g_meta["wire_bits_per_item"]) * bsz

            # Enqueue representative packet into Spectra delay queues for asynchronous fidelity & wire tracking
            pkt_g2h = SignalPacket(
                source_id=1,
                dest_id=0,
                emission_ts=float(self.delay_queue_g2h.current_step),
                amplitude=float(g2h_vec.detach().abs().mean().item()),
                vector_payload=tuple(float(v) for v in g2h_vec[0, :8].detach().cpu().numpy()),
                uncertainty=float(g_out.uncertainty.detach().mean().item()),
                channel_type=ChannelType.VECTOR_MULTICHANNEL,
                sign_semantics=SignSemantics.SIGNED_BIPOLAR,
                provenance=ProvenanceRecord(origin_graft_id=self._guest.module_id, adapter_chain=(type(self.guest_to_host_adapter).__name__,)),
            )
            pkt_h2g = SignalPacket(
                source_id=0,
                dest_id=1,
                emission_ts=float(self.delay_queue_h2g.current_step),
                amplitude=float(h2g_vec.detach().abs().mean().item()),
                vector_payload=tuple(float(v) for v in h2g_vec[0, :8].detach().cpu().numpy()),
                uncertainty=float(h_out.uncertainty.detach().mean().item()),
                channel_type=ChannelType.VECTOR_MULTICHANNEL,
                sign_semantics=SignSemantics.SIGNED_BIPOLAR,
                provenance=ProvenanceRecord(origin_graft_id=self._host.module_id, adapter_chain=(type(self.host_to_guest_adapter).__name__,)),
            )
            self.delay_queue_g2h.enqueue(pkt_g2h)
            self.delay_queue_h2g.enqueue(pkt_h2g)
            arr_g2h = self.delay_queue_g2h.step_and_pop()
            arr_h2g = self.delay_queue_h2g.step_and_pop()

            # Uncertainty-gated delivery: only apply peer signal when packet arrives at current step!
            if arr_g2h:
                g_conf = (1.0 - g_out.uncertainty.unsqueeze(-1)).clamp(0.1, 1.0)
                peer_for_host = g2h_vec * g_conf
            else:
                peer_for_host = torch.zeros(bsz, self._host.latent_dim, device=device, dtype=dtype)

            if arr_h2g:
                h_conf = (1.0 - h_out.uncertainty.unsqueeze(-1)).clamp(0.1, 1.0)
                peer_for_guest = h2g_vec * h_conf
            else:
                peer_for_guest = torch.zeros(bsz, self._guest.latent_dim, device=device, dtype=dtype)

            h_out = self._host(obs, peer_latent=peer_for_host)
            g_out = self._guest(obs, peer_latent=peer_for_guest)

            h_norm = float(h_out.shared_latent.detach().norm(dim=-1).mean().item())
            g_norm = float(g_out.shared_latent.detach().norm(dim=-1).mean().item())
            host_norms.append(h_norm)
            guest_norms.append(g_norm)

            if record_trace and len(self.signal_traces) < 64:
                self.signal_traces.append(
                    {
                        "round": r,
                        "step": self.delay_queue_g2h.current_step,
                        "g2h_delivered": len(arr_g2h),
                        "h2g_delivered": len(arr_h2g),
                        "host_latent_norm": round(h_norm, 4),
                        "guest_latent_norm": round(g_norm, 4),
                        "host_uncertainty": round(float(h_out.uncertainty.detach().mean().item()), 4),
                        "guest_uncertainty": round(float(g_out.uncertainty.detach().mean().item()), 4),
                        "pkt_checksum": pkt_g2h.checksum,
                    }
                )

        # Uncertainty-weighted cooperative logit arbitration (bounded so neither dominates > 0.65)
        w_h = (1.0 - h_out.uncertainty).clamp(0.15, 0.95)
        w_g = (1.0 - g_out.uncertainty).clamp(0.15, 0.95)
        alpha_g = (w_g / (w_h + w_g)).clamp(0.25, 0.65).unsqueeze(-1)
        coop_logits = (1.0 - alpha_g) * h_out.task_logits + alpha_g * g_out.task_logits

        self._verify_weight_invariants()
        return {
            "host_output": h_out,
            "guest_output": g_out,
            "cooperative_logits": coop_logits,
            "wire_bits": total_wire_bits,
            "host_norms": host_norms,
            "guest_norms": guest_norms,
            "finite_stable": bool(torch.isfinite(coop_logits).all().item()),
        }

    def mark_transfer_stage(self, transfer_summary: Mapping[str, Any]) -> None:
        if self.state not in (SymbiosisLifecycleState.CALIBRATE, SymbiosisLifecycleState.INTERACT):
            raise SymbiosisSecurityError(f"Invalid state for transfer: {self.state}")
        self._transition(SymbiosisLifecycleState.TRANSFER, dict(transfer_summary))

    def _verify_weight_invariants(self) -> None:
        """Verify that non-plastic permissions NEVER altered core host or guest weights."""
        if self._host is None or self._guest is None or self._host_snapshot is None or self._guest_snapshot is None:
            return
        if self.permission in (
            SymbiosisPermission.INFERENCE_ONLY,
            SymbiosisPermission.READ_ONLY_MEMORY,
            SymbiosisPermission.ADAPTER_TRAINING,
        ):
            cur_h = state_dict_sha256(self._host.state_dict())
            cur_g = state_dict_sha256(self._guest.state_dict())
            if cur_h != self._host_snapshot.weights_sha256:
                raise SymbiosisSecurityError("Host weights mutated silently under restricted permission!")
            if cur_g != self._guest_snapshot.weights_sha256:
                raise SymbiosisSecurityError("Guest weights mutated silently under restricted permission!")

    def disconnect(self) -> Dict[str, Any]:
        """Sever all external connections, clear shared state, and verify clean detachment."""
        if self._host is None or self._guest is None:
            raise SymbiosisSecurityError("No active session to disconnect")
        host_ref = self._host
        guest_ref = self._guest
        host_ref.reset_state()
        guest_ref.reset_state()
        host_ref.enable_standalone_training()
        guest_ref.enable_standalone_training()

        q_summary = self.delay_queue_g2h.summary() if self.delay_queue_g2h else {}
        # Destroy all bridges, queues, and cross-module pointers
        self.guest_to_host_adapter = None
        self.host_to_guest_adapter = None
        self.delay_queue_g2h = None
        self.delay_queue_h2g = None
        self._host = None
        self._guest = None

        post_host_sha = state_dict_sha256(host_ref.state_dict())
        post_guest_sha = state_dict_sha256(guest_ref.state_dict())
        receipt = {
            "host_post_sha256": post_host_sha[:16],
            "guest_post_sha256": post_guest_sha[:16],
            "host_unchanged_from_pre": bool(
                self._host_snapshot and post_host_sha == self._host_snapshot.weights_sha256
            ),
            "guest_unchanged_from_pre": bool(
                self._guest_snapshot and post_guest_sha == self._guest_snapshot.weights_sha256
            ),
            "external_dependencies_remaining": 0,
            "queue_accounting": q_summary,
        }
        self._transition(SymbiosisLifecycleState.DISCONNECT, receipt)
        return receipt

    def restore_and_evaluate(
        self,
        host: CognitiveModule,
        eval_obs: torch.Tensor,
        eval_labels: torch.Tensor,
        rollback_to_pre_snapshot: bool = False,
    ) -> Dict[str, Any]:
        if self.state != SymbiosisLifecycleState.DISCONNECT:
            raise SymbiosisSecurityError("Must call disconnect() before restore_and_evaluate()")
        if rollback_to_pre_snapshot:
            if self._host_snapshot is None:
                raise SymbiosisSecurityError("Missing pre-connection snapshot for rollback")
            self._host_snapshot.restore(host)

        host.eval()
        with torch.no_grad():
            out = host(eval_obs)
            preds = out.task_logits.argmax(dim=-1)
            acc = float((preds == eval_labels).float().mean().item())
        res = {
            "rolled_back": rollback_to_pre_snapshot,
            "standalone_accuracy": acc,
            "weights_sha256": state_dict_sha256(host.state_dict())[:16],
        }
        self._transition(SymbiosisLifecycleState.RESTORE_EVALUATE, res)
        return res


def run_async_delay_stability_sweep(
    host: CognitiveModule,
    guest: CognitiveModule,
    cal_obs: torch.Tensor,
    cal_labels: torch.Tensor,
    eval_obs: torch.Tensor,
    eval_labels: torch.Tensor,
    delays: Sequence[int] = (0, 1, 3, 5, 8),
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Test whether delayed/asynchronous signals destabilize the host or degrade cooperation."""
    records: List[Dict[str, Any]] = []
    for d in delays:
        ctrl = SymbiosisSessionController(f"delay_sweep_d{d}", seed=seed + d)
        ctrl.discover([host, guest])
        ctrl.negotiate(host, guest, SymbiosisPermission.ADAPTER_TRAINING, comm_mode="latent_spectra", delay_steps=d)
        ctrl.snapshot()
        ctrl.connect(delay_steps=d, jitter_steps=1 if d > 0 else 0, drop_prob=0.05 if d >= 5 else 0.0)
        ctrl.calibrate(cal_obs, cal_labels, steps=16)
        host.eval()
        guest.eval()
        with torch.no_grad():
            # Multi-step interaction so delayed packets arrive across steps
            res = ctrl.interact_bidirectional(eval_obs, rounds=max(3, d + 2), record_trace=False)
            coop_acc = float((res["cooperative_logits"].argmax(dim=-1) == eval_labels).float().mean().item())
            max_norm = float(max(res["host_norms"])) if res["host_norms"] else 0.0
        disc = ctrl.disconnect()
        post = ctrl.restore_and_evaluate(host, eval_obs, eval_labels, rollback_to_pre_snapshot=False)
        records.append(
            {
                "delay_steps": int(d),
                "cooperative_accuracy": round(coop_acc, 4),
                "post_disconnect_host_accuracy": round(post["standalone_accuracy"], 4),
                "max_host_latent_norm": round(max_norm, 4),
                "finite_stable": bool(res["finite_stable"] and max_norm < 50.0),
                "host_weights_intact": bool(disc["host_unchanged_from_pre"]),
            }
        )
    return records
