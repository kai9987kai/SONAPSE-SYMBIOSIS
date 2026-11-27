"""Core types, manifests, permissions, and deterministic utilities for SONAPSE-SYMBIOSIS."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch


class SymbiosisSecurityError(PermissionError):
    """Raised when a module or session violates explicit plasticity, memory, or isolation permissions."""


class SignalInvariantError(ValueError):
    """Raised when a signal packet violates numerical finiteness, sign, or protocol invariants."""


class RepresentationKind(str, Enum):
    DISCRETE_TOKENS = "DISCRETE_TOKENS"
    LATENT_VECTOR = "LATENT_VECTOR"
    SPIKE_EVENT_STREAM = "SPIKE_EVENT_STREAM"
    STRUCTURED_MESSAGE = "STRUCTURED_MESSAGE"


class ModuleFamily(str, Enum):
    CONNECTOME = "CONNECTOME"
    GRAFT_CIRCUIT = "GRAFT_CIRCUIT"
    CONVENTIONAL_NET = "CONVENTIONAL_NET"
    WORLD_MODEL = "WORLD_MODEL"
    MEMORY_SYSTEM = "MEMORY_SYSTEM"
    LANGUAGE_MODEL = "LANGUAGE_MODEL"
    SPECIALIST_SPATIAL_3D = "SPECIALIST_SPATIAL_3D"
    SPECIALIST_CODE_MATH = "SPECIALIST_CODE_MATH"
    SPECIALIST_SENSORY_PROTEIN = "SPECIALIST_SENSORY_PROTEIN"


class SymbiosisPermission(str, Enum):
    INFERENCE_ONLY = "INFERENCE_ONLY"
    READ_ONLY_MEMORY = "READ_ONLY_MEMORY"
    ADAPTER_TRAINING = "ADAPTER_TRAINING"
    JOINT_PLASTICITY = "JOINT_PLASTICITY"
    PERMANENT_FUSION = "PERMANENT_FUSION"


class SymbiosisLifecycleState(str, Enum):
    DISCOVER = "DISCOVER"
    NEGOTIATE = "NEGOTIATE"
    SNAPSHOT = "SNAPSHOT"
    CONNECT = "CONNECT"
    CALIBRATE = "CALIBRATE"
    INTERACT = "INTERACT"
    TRANSFER = "TRANSFER"
    DISCONNECT = "DISCONNECT"
    RESTORE_EVALUATE = "RESTORE_EVALUATE"


@dataclass(frozen=True)
class PortSpec:
    """Declares an input or output port shape and representation."""
    port_name: str
    shape: Tuple[int, ...]
    representation: RepresentationKind
    signed: bool = True
    vocab_size: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "port_name": self.port_name,
            "shape": list(self.shape),
            "representation": self.representation.value,
            "signed": self.signed,
            "vocab_size": self.vocab_size,
        }


@dataclass(frozen=True)
class ClockSpec:
    """Declares temporal stepping cadence and asynchronous tolerance."""
    clock_domain: str = "sync_main"
    dt_ms: float = 1.0
    phase_offset_ms: float = 0.0
    async_tolerance_steps: int = 4

    def __post_init__(self) -> None:
        if self.dt_ms <= 0.0 or not math.isfinite(self.dt_ms):
            raise ValueError(f"dt_ms must be positive and finite, got {self.dt_ms}")
        if self.async_tolerance_steps < 0:
            raise ValueError("async_tolerance_steps must be >= 0")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResourceCostSpec:
    """Declares static and per-step computational costs."""
    parameter_count: int
    sparse_edge_count: int
    estimated_flops_per_step: int
    state_memory_bytes: int
    wire_bits_per_message: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StatePartitionSpec:
    """Explicitly separates private recurrent state from shared communication ports."""
    private_recurrent_keys: Tuple[str, ...]
    shared_port_keys: Tuple[str, ...]

    def __post_init__(self) -> None:
        overlap = set(self.private_recurrent_keys) & set(self.shared_port_keys)
        if overlap:
            raise SymbiosisSecurityError(
                f"Private recurrent state keys must never overlap shared port keys: {overlap}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "private_recurrent_keys": list(self.private_recurrent_keys),
            "shared_port_keys": list(self.shared_port_keys),
        }


@dataclass(frozen=True)
class ModuleManifest:
    """Complete capability card declared by every interoperable cognitive module."""
    module_id: str
    family: ModuleFamily
    version: str
    input_port: PortSpec
    output_port: PortSpec
    latent_port_dim: int
    clock: ClockSpec
    uncertainty_mode: str  # e.g., 'learned_logvar_head', 'predictive_entropy', 'ensemble_spread'
    resource_cost: ResourceCostSpec
    state_partition: StatePartitionSpec
    allowed_permissions: Tuple[SymbiosisPermission, ...]
    domain_tags: Tuple[str, ...] = ()
    license: str = "Apache-2.0"

    def supports_permission(self, perm: SymbiosisPermission) -> bool:
        return perm in self.allowed_permissions

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module_id": self.module_id,
            "family": self.family.value,
            "version": self.version,
            "input_port": self.input_port.to_dict(),
            "output_port": self.output_port.to_dict(),
            "latent_port_dim": self.latent_port_dim,
            "clock": self.clock.to_dict(),
            "uncertainty_mode": self.uncertainty_mode,
            "resource_cost": self.resource_cost.to_dict(),
            "state_partition": self.state_partition.to_dict(),
            "allowed_permissions": [p.value for p in self.allowed_permissions],
            "domain_tags": list(self.domain_tags),
            "license": self.license,
        }


@dataclass
class ModuleStepOutput:
    """Typed output emitted on a forward step without leaking private recurrent state."""
    module_id: str
    task_logits: torch.Tensor
    shared_latent: torch.Tensor
    uncertainty: torch.Tensor  # shape (B,) in [0, 1] or non-negative epistemic scale
    signed_currents: Optional[torch.Tensor] = None
    spike_events: Optional[torch.Tensor] = None
    flops_used: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _json_normalize(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _json_normalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_json_normalize(x) for x in obj]
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (np.floating, float)):
        if not math.isfinite(float(obj)):
            return str(obj)
        return round(float(obj), 8)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_normalize(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return _json_normalize(obj.detach().cpu().numpy().tolist())
    return obj


def canonical_digest(obj: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over normalized JSON content."""
    raw = json.dumps(_json_normalize(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
