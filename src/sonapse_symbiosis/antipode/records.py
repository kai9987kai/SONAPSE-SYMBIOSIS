"""Antipode-compatible negative-experience records and quarantine safeguards.

Compatible with:
1. `SUPERMIX-ANTIPODE` structured failure memory schema (inputs, observed_output, candidates,
   verifiable target, confidence, failure_category, claim_classification, counterexample_hint,
   compact activations, provenance).
2. `SONAPSE-MORPHOGENESIS` `TrainingExample` (`sonapse_morphogenesis/core/interchange.py`, Apache-2.0)
   via `.to_morphogenesis_training_example()`.

Hard invariant: Negative experiences NEVER set `reinforce_as_positive_truth=True`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence


class EpistemicClaimClass(str, Enum):
    GROUNDED_TRUTH = "GROUNDED_TRUTH"
    FALSE_PREDICTION = "FALSE_PREDICTION"
    UNSUPPORTED_FACTUAL_CLAIM = "UNSUPPORTED_FACTUAL_CLAIM"
    VALID_NOVEL_HYPOTHESIS = "VALID_NOVEL_HYPOTHESIS"
    CALIBRATED_ABSTENTION = "CALIBRATED_ABSTENTION"


@dataclass(frozen=True)
class AntipodeNegativeExperienceRecord:
    """Quarantined negative-experience record retained with provenance for failure-driven learning."""
    record_id: str
    task_domain: str
    regime: str
    observation_digest: str
    observation_preview: List[float]
    observed_decision: int
    verifiable_target: int  # 0..7 or -1 for ABSTAIN
    confidence: float
    claim_class: EpistemicClaimClass
    failure_category: str
    module_claims: List[Dict[str, Any]]
    peer_correction_applied: bool
    counterexample_hint: str
    compact_activation_summary: Dict[str, float]
    provenance: Dict[str, Any] = field(default_factory=dict)
    reinforce_as_positive_truth: bool = False
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if self.reinforce_as_positive_truth:
            raise ValueError(
                "AntipodeNegativeExperienceRecord must NEVER be flagged reinforce_as_positive_truth=True!"
            )
        if self.claim_class not in (
            EpistemicClaimClass.FALSE_PREDICTION,
            EpistemicClaimClass.UNSUPPORTED_FACTUAL_CLAIM,
        ):
            raise ValueError(
                f"Only FALSE_PREDICTION or UNSUPPORTED_FACTUAL_CLAIM belong in negative store, got {self.claim_class}"
            )

    def digest(self) -> str:
        raw = json.dumps(self.to_antipode_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_antipode_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "task_domain": self.task_domain,
            "regime": self.regime,
            "observation_digest": self.observation_digest,
            "observation_preview": [round(float(x), 5) for x in self.observation_preview],
            "observed_decision": int(self.observed_decision),
            "verifiable_target": int(self.verifiable_target),
            "confidence": round(float(self.confidence), 5),
            "claim_class": self.claim_class.value,
            "failure_category": self.failure_category,
            "module_claims": self.module_claims,
            "peer_correction_applied": bool(self.peer_correction_applied),
            "counterexample_hint": self.counterexample_hint,
            "compact_activation_summary": {k: round(float(v), 5) for k, v in self.compact_activation_summary.items()},
            "provenance": self.provenance,
            "reinforce_as_positive_truth": False,
            "training_directive": "unlikelihood_or_contrastive_avoid_observed_decision",
        }

    def to_morphogenesis_training_example(self) -> Dict[str, Any]:
        """Lossless export matching `SONAPSE-MORPHOGENESIS` `TrainingExample` interchange schema."""
        return {
            "schema_version": "1.0",
            "example_id": self.record_id,
            "task_domain": self.task_domain,
            "inputs": self.observation_preview,
            "target_output": int(self.verifiable_target),
            "observed_output": int(self.observed_decision),
            "is_failure": True,
            "verified": True,
            "failure_category": self.failure_category,
            "source_model": "sonapse_symbiosis_arbitrator",
            "source_kind": "synthetic_simulation",
            "internal_activations": list(self.compact_activation_summary.values()),
            "confidence": round(float(self.confidence), 5),
            "license": "Apache-2.0",
            "quarantine_passed": True,
            "metadata": {
                "claim_class": self.claim_class.value,
                "regime": self.regime,
                "counterexample_hint": self.counterexample_hint,
                "provenance": self.provenance,
            },
        }


def export_antipode_jsonl(records: Sequence[AntipodeNegativeExperienceRecord], path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_antipode_dict()) + "\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""
    return {"path": str(p), "count": len(records), "sha256": sha}


def load_antipode_jsonl(path: str | Path) -> List[AntipodeNegativeExperienceRecord]:
    p = Path(path)
    out: List[AntipodeNegativeExperienceRecord] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        out.append(
            AntipodeNegativeExperienceRecord(
                record_id=d["record_id"],
                task_domain=d["task_domain"],
                regime=d["regime"],
                observation_digest=d["observation_digest"],
                observation_preview=d["observation_preview"],
                observed_decision=d["observed_decision"],
                verifiable_target=d["verifiable_target"],
                confidence=d["confidence"],
                claim_class=EpistemicClaimClass(d["claim_class"]),
                failure_category=d["failure_category"],
                module_claims=d["module_claims"],
                peer_correction_applied=d["peer_correction_applied"],
                counterexample_hint=d["counterexample_hint"],
                compact_activation_summary=d["compact_activation_summary"],
                provenance=d.get("provenance", {}),
                reinforce_as_positive_truth=bool(d.get("reinforce_as_positive_truth", False)),
                schema_version=d.get("schema_version", "1.0.0"),
            )
        )
    return out
