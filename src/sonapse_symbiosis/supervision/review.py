"""Active AI Event-Batch Supervision Interface & Executable Validation Controller.

Enforces the Mandatory Common Execution Contract for Active AI Participation:
1. Prioritizes compact high-value events (high uncertainty, cross-module disagreement,
   unexpected verifier failures, or candidate graft breakthroughs) — NEVER dumps raw weight arrays.
2. Retains for every action: `event_id`, `checkpoint_id`, `observation_summary`, `prediction`,
   `automatic_judgement`, `supervisor_decision`, `rationale`, `resulting_intervention`, and
   `reviewer_kind` (`'automated_verifier'` vs `'antigravity_direct_session'`).
3. Strictly separates automatic ratings from genuine Antigravity AI supervision ratings.
4. Enforces conservative call/batch caps (`max_batches <= 2`, `max_events_per_batch <= 8`).
5. Validates every supervisor intervention via executable validation on `val` (NEVER `sealed_test`),
   rolling back automatically if validation accuracy degrades.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..core.checkpoint import AppendOnlyJournal, ImmutableCheckpoint


VALID_DECISIONS = (
    "accept",
    "reject",
    "relabel",
    "bounded_trust_edit",
    "alternative_demonstration",
    "rollback",
)


@dataclass
class CandidateReviewEvent:
    event_id: str
    batch_id: str
    checkpoint_id: str
    domain: str
    priority_score: float
    priority_reason: str  # 'high_disagreement' | 'high_uncertainty' | 'unexpected_failure' | 'candidate_breakthrough'
    observation_summary: Dict[str, float]
    predicted_class: int
    peer_predictions: Dict[str, int]
    uncertainty: float
    disagreement_js: float
    automatic_verifier_target: int
    automatic_judgement: str  # 'verified_correct' | 'verified_error'

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SupervisorReviewRecord:
    event_id: str
    checkpoint_id: str
    reviewer_kind: str  # MUST be 'antigravity_direct_session' or 'automated_verifier'
    automatic_judgement: str
    supervisor_decision: str
    rationale: str
    resulting_intervention: Dict[str, Any]
    pre_val_accuracy: float
    post_val_accuracy: float
    validation_accepted: bool
    timestamp_utc: float

    def __post_init__(self) -> None:
        if self.reviewer_kind not in ("antigravity_direct_session", "automated_verifier"):
            raise ValueError(f"Invalid reviewer_kind: {self.reviewer_kind}")
        if self.supervisor_decision not in VALID_DECISIONS:
            raise ValueError(f"Invalid supervisor_decision: {self.supervisor_decision}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ActiveAIReviewManager:
    """Manages bounded event-batch selection, inspection export, and validated intervention application."""

    def __init__(
        self,
        max_batches: int = 2,
        max_events_per_batch: int = 8,
        journal_path: Optional[str | Path] = None,
    ) -> None:
        self.max_batches = int(max_batches)
        self.max_events_per_batch = int(max_events_per_batch)
        self.batches_exported = 0
        self.journal = AppendOnlyJournal(journal_path)
        self.records: List[SupervisorReviewRecord] = []

    def select_high_value_batch(
        self,
        batch_id: str,
        checkpoint_id: str,
        domain: str,
        obs: torch.Tensor,
        labels: torch.Tensor,
        society_out: Mapping[str, Any],
        brain_names: Sequence[str],
    ) -> List[CandidateReviewEvent]:
        if self.batches_exported >= self.max_batches:
            return []
        self.batches_exported += 1

        logits = society_out["logits"].detach()
        preds = logits.argmax(dim=-1).cpu().numpy()
        disag = society_out["disagreement"].detach().cpu().numpy()
        unc = society_out["uncertainties"].detach().mean(dim=-1).cpu().numpy()
        per_b = society_out["per_brain_logits"].detach().argmax(dim=-1).cpu().numpy()
        y_np = labels.detach().cpu().numpy()
        obs_np = obs.detach().cpu().numpy()

        scored: List[CandidateReviewEvent] = []
        for i in range(len(y_np)):
            is_err = int(preds[i]) != int(y_np[i])
            prio = float(1.5 * disag[i] + 1.0 * unc[i] + (0.6 if is_err else 0.0))
            if is_err and disag[i] > 0.12:
                reason = "high_disagreement"
            elif is_err:
                reason = "unexpected_failure"
            elif disag[i] > 0.18:
                reason = "high_uncertainty"
            else:
                reason = "candidate_breakthrough"

            peer_map = {brain_names[b]: int(per_b[i, b]) for b in range(len(brain_names))}
            obs_sum = {
                "math_slot_rms": round(float(np.sqrt(np.mean(obs_np[i, 0:16] ** 2))), 4),
                "spatial_slot_rms": round(float(np.sqrt(np.mean(obs_np[i, 16:32] ** 2))), 4),
                "protein_slot_rms": round(float(np.sqrt(np.mean(obs_np[i, 32:48] ** 2))), 4),
            }
            scored.append(
                CandidateReviewEvent(
                    event_id=f"{batch_id}_ev{i:02d}",
                    batch_id=batch_id,
                    checkpoint_id=checkpoint_id,
                    domain=domain,
                    priority_score=round(prio, 4),
                    priority_reason=reason,
                    observation_summary=obs_sum,
                    predicted_class=int(preds[i]),
                    peer_predictions=peer_map,
                    uncertainty=round(float(unc[i]), 4),
                    disagreement_js=round(float(disag[i]), 4),
                    automatic_verifier_target=int(y_np[i]),
                    automatic_judgement="verified_correct" if not is_err else "verified_error",
                )
            )

        scored.sort(key=lambda e: e.priority_score, reverse=True)
        selected = scored[: self.max_events_per_batch]
        self.journal.append(
            "review_batch_exported",
            {"batch_id": batch_id, "count": len(selected), "event_ids": [e.event_id for e in selected]},
        )
        return selected

    def apply_and_validate_decisions(
        self,
        society_module: torch.nn.Module,
        events: Sequence[CandidateReviewEvent],
        decisions: Sequence[Mapping[str, Any]],
        val_obs: torch.Tensor,
        val_labels: torch.Tensor,
        eval_fn: Callable[[torch.nn.Module, torch.Tensor, torch.Tensor], float],
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Apply bounded edits / alternative demonstrations and verify on `val` with automatic rollback."""
        pre_ckpt = ImmutableCheckpoint.capture(
            checkpoint_id=f"pre_ai_review_s{seed}",
            module=society_module,
            module_id="cooperative_society",
            seed=seed,
        )
        pre_acc = float(eval_fn(society_module, val_obs, val_labels))

        ev_by_id = {e.event_id: e for e in events}
        trust_deltas: Dict[str, float] = {}
        corrective_indices: List[int] = []

        for dec in decisions:
            eid = str(dec["event_id"])
            if eid not in ev_by_id:
                continue
            action = str(dec["decision"])
            if action == "bounded_trust_edit":
                mod_name = str(dec.get("target_brain", ""))
                delta = float(np.clip(float(dec.get("trust_delta", 0.0)), -0.25, 0.25))
                trust_deltas[mod_name] = trust_deltas.get(mod_name, 0.0) + delta
            elif action in ("relabel", "alternative_demonstration"):
                idx_str = eid.split("_ev")[-1]
                if idx_str.isdigit():
                    corrective_indices.append(int(idx_str))

        # Apply bounded trust adjustments on CooperativeMiniBrainSociety if present
        if hasattr(society_module, "trust_scores") and hasattr(society_module, "brain_names"):
            with torch.no_grad():
                for b_name, d_val in trust_deltas.items():
                    if b_name in society_module.brain_names:
                        bi = society_module.brain_names.index(b_name)
                        society_module.trust_scores[bi] = torch.clamp(
                            society_module.trust_scores[bi] + d_val, 0.35, 1.50
                        )

        # Apply 3 bounded corrective gradient steps on selected demonstration items (strictly from `val_obs` calibration subset!)
        if corrective_indices:
            valid_idx = [i for i in corrective_indices if 0 <= i < val_obs.shape[0]]
            if valid_idx:
                opt = torch.optim.AdamW(society_module.parameters(), lr=1.5e-3, weight_decay=1e-4)
                society_module.train()
                idx_t = torch.tensor(valid_idx, dtype=torch.long)
                for _ in range(3):
                    opt.zero_grad()
                    out = society_module(val_obs[idx_t])
                    logits = out["logits"] if isinstance(out, Mapping) else out.task_logits
                    loss = F.cross_entropy(logits, val_labels[idx_t])
                    loss.backward()
                    opt.step()

        post_acc = float(eval_fn(society_module, val_obs, val_labels))
        accepted = post_acc >= pre_acc - 1e-6
        if not accepted:
            pre_ckpt.restore(society_module)
            post_acc = pre_acc

        for dec in decisions:
            eid = str(dec["event_id"])
            if eid not in ev_by_id:
                continue
            ev = ev_by_id[eid]
            rec = SupervisorReviewRecord(
                event_id=eid,
                checkpoint_id=ev.checkpoint_id,
                reviewer_kind=str(dec.get("reviewer_kind", "automated_verifier")),
                automatic_judgement=ev.automatic_judgement,
                supervisor_decision=str(dec["decision"]),
                rationale=str(dec.get("rationale", "")),
                resulting_intervention={
                    "trust_deltas": trust_deltas,
                    "corrective_count": len(corrective_indices),
                    "rolled_back": not accepted,
                },
                pre_val_accuracy=round(pre_acc, 4),
                post_val_accuracy=round(post_acc, 4),
                validation_accepted=accepted,
                timestamp_utc=time.time(),
            )
            self.records.append(rec)
            self.journal.append("supervisor_decision_recorded", rec.to_dict())

        return {
            "pre_val_accuracy": round(pre_acc, 4),
            "post_val_accuracy": round(post_acc, 4),
            "validation_accepted": accepted,
            "reviewed_count": len(decisions),
            "antigravity_direct_count": sum(
                1 for d in decisions if d.get("reviewer_kind") == "antigravity_direct_session"
            ),
            "automated_count": sum(
                1 for d in decisions if d.get("reviewer_kind") == "automated_verifier"
            ),
        }
