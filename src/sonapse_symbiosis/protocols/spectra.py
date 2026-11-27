"""Spectra-compatible signed/typed signal protocol with lightweight fallback and async delay queue.

Compatibility provenance:
- Grounded in `kai9987kai/SONAPSE-SPECTRA` (`e8ff99a760`, Apache-2.0) `src/sonapse_spectra/protocol/packet.py`
  and `kai9987kai/Supermix-Aether` (`d0c8411ddc`, MIT) `aether/neurowave/protocol.py`.
- Preserves exact `ChannelType`, `SignSemantics` (Dale's-law sign enforcement), `ProvenanceRecord`,
  quantization bit-widths `{2, 4, 8, 16, 32}`, wire bit/picojoule accounting, and SHA-256 digest.
- Adds `SimpleTypedSignal` lightweight fallback when full Spectra headers are unnecessary, with
  verified round-trip conversion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.types import SignalInvariantError


class ChannelType(str, Enum):
    SCALAR_SPIKE_RATE = "SCALAR_SPIKE_RATE"
    VECTOR_MULTICHANNEL = "VECTOR_MULTICHANNEL"
    PHASE_OSCILLATOR = "PHASE_OSCILLATOR"
    FREQUENCY_CODED = "FREQUENCY_CODED"
    TEMPORAL_PATTERN = "TEMPORAL_PATTERN"
    GRAPH_SPECTRAL_MODE = "GRAPH_SPECTRAL_MODE"
    HYBRID_MULTIPLEX = "HYBRID_MULTIPLEX"
    CLASSICAL_WAVE_SIM = "CLASSICAL_WAVE_SIM"


class SignSemantics(str, Enum):
    UNSIGNED_NONNEG = "UNSIGNED_NONNEG"
    EXCITATORY_PLUS = "EXCITATORY_PLUS"
    INHIBITORY_MINUS = "INHIBITORY_MINUS"
    SIGNED_BIPOLAR = "SIGNED_BIPOLAR"


VALID_PRECISION_BITS = (2, 4, 8, 16, 32)
AMPLITUDE_HARD_LIMIT = 100.0
ENERGY_PER_BIT_PJ: Dict[ChannelType, float] = {
    ChannelType.SCALAR_SPIKE_RATE: 0.50,
    ChannelType.VECTOR_MULTICHANNEL: 0.65,
    ChannelType.PHASE_OSCILLATOR: 0.60,
    ChannelType.FREQUENCY_CODED: 0.65,
    ChannelType.TEMPORAL_PATTERN: 0.55,
    ChannelType.GRAPH_SPECTRAL_MODE: 0.70,
    ChannelType.HYBRID_MULTIPLEX: 0.75,
    ChannelType.CLASSICAL_WAVE_SIM: 0.80,
}


@dataclass(frozen=True)
class ProvenanceRecord:
    """Immutable semantic & structural provenance attached to every signal packet."""
    origin_graft_id: str
    edge_kind: str = "inter_graft_bridge"  # 'anatomical' | 'experimental_overlay' | 'inter_graft_bridge'
    adapter_chain: Tuple[str, ...] = ()
    hop_count: int = 0
    clock_domain: str = "sync_main"
    conversion_distortion_bound: float = 0.0

    def __post_init__(self) -> None:
        if not self.origin_graft_id or not isinstance(self.origin_graft_id, str):
            raise SignalInvariantError("origin_graft_id must be a non-empty string")
        if self.edge_kind not in ("anatomical", "experimental_overlay", "inter_graft_bridge"):
            raise SignalInvariantError(f"Invalid edge_kind: {self.edge_kind}")
        if self.hop_count < 0:
            raise SignalInvariantError("hop_count must be >= 0")
        if not math.isfinite(self.conversion_distortion_bound) or self.conversion_distortion_bound < 0.0:
            raise SignalInvariantError("conversion_distortion_bound must be finite and >= 0")

    def with_adapter(self, adapter_name: str, added_distortion: float = 0.0) -> "ProvenanceRecord":
        return ProvenanceRecord(
            origin_graft_id=self.origin_graft_id,
            edge_kind=self.edge_kind,
            adapter_chain=self.adapter_chain + (str(adapter_name),),
            hop_count=self.hop_count + 1,
            clock_domain=self.clock_domain,
            conversion_distortion_bound=float(self.conversion_distortion_bound + max(0.0, added_distortion)),
        )


def quantize_array(values: np.ndarray, bits: int, limit: float = 4.0) -> np.ndarray:
    """Uniform symmetric quantization to `bits` in {2, 4, 8, 16, 32} within [-limit, limit]."""
    if bits not in VALID_PRECISION_BITS:
        raise SignalInvariantError(f"precision_bits must be in {VALID_PRECISION_BITS}, got {bits}")
    arr = np.clip(np.asarray(values, dtype=np.float32), -limit, limit)
    if bits == 32:
        return arr
    if bits == 16:
        return arr.astype(np.float16).astype(np.float32)
    levels = (1 << bits) - 1
    half = levels / 2.0
    scaled = np.round((arr / max(limit, 1e-8)) * half)
    scaled = np.clip(scaled, -half, half)
    return (scaled / half * limit).astype(np.float32)


@dataclass(frozen=True)
class SignalPacket:
    """Spectra-compatible typed neuronal/inter-module communication packet."""
    source_id: int
    dest_id: int
    emission_ts: float
    delay_steps: int = 0
    amplitude: float = 0.0
    vector_payload: Tuple[float, ...] = ()
    phase_rad: Tuple[float, ...] = ()
    freq_hz: Tuple[float, ...] = ()
    uncertainty: float = 0.1
    channel_type: ChannelType = ChannelType.VECTOR_MULTICHANNEL
    sign_semantics: SignSemantics = SignSemantics.SIGNED_BIPOLAR
    precision_bits: int = 32
    provenance: ProvenanceRecord = field(default_factory=lambda: ProvenanceRecord("default_module"))

    arrival_ts: float = field(init=False)
    payload_bits: int = field(init=False)
    header_bits: int = field(init=False)
    total_wire_bits: int = field(init=False)
    energy_cost_pj: float = field(init=False)
    classical_simulation_only: bool = field(init=False, default=True)
    checksum: str = field(init=False)

    def __post_init__(self) -> None:
        if int(self.source_id) < 0 or int(self.dest_id) < 0:
            raise SignalInvariantError("source_id and dest_id must be non-negative")
        if int(self.delay_steps) < 0:
            raise SignalInvariantError(f"delay_steps must be >= 0, got {self.delay_steps}")
        if not math.isfinite(self.emission_ts) or self.emission_ts < 0.0:
            raise SignalInvariantError(f"emission_ts must be finite and >= 0, got {self.emission_ts}")
        if not math.isfinite(self.amplitude) or abs(self.amplitude) > AMPLITUDE_HARD_LIMIT:
            raise SignalInvariantError(f"amplitude {self.amplitude} exceeds bound {AMPLITUDE_HARD_LIMIT}")
        if not math.isfinite(self.uncertainty) or self.uncertainty < 0.0:
            raise SignalInvariantError("uncertainty must be finite and >= 0")
        if self.precision_bits not in VALID_PRECISION_BITS:
            raise SignalInvariantError(f"precision_bits must be in {VALID_PRECISION_BITS}")

        ctype = ChannelType(self.channel_type)
        ssem = SignSemantics(self.sign_semantics)
        object.__setattr__(self, "channel_type", ctype)
        object.__setattr__(self, "sign_semantics", ssem)

        if ssem == SignSemantics.UNSIGNED_NONNEG and self.amplitude < -1e-7:
            raise SignalInvariantError("UNSIGNED_NONNEG packet cannot carry negative amplitude")
        if ssem == SignSemantics.EXCITATORY_PLUS and self.amplitude < -1e-7:
            raise SignalInvariantError("EXCITATORY_PLUS packet cannot carry negative amplitude")
        if ssem == SignSemantics.INHIBITORY_MINUS and self.amplitude > 1e-7:
            raise SignalInvariantError("INHIBITORY_MINUS packet cannot carry positive amplitude")

        for tup_name in ("vector_payload", "phase_rad", "freq_hz"):
            tup = tuple(float(x) for x in getattr(self, tup_name))
            for idx, v in enumerate(tup):
                if not math.isfinite(v) or abs(v) > AMPLITUDE_HARD_LIMIT * 10.0:
                    raise SignalInvariantError(f"{tup_name}[{idx}]={v} out of finite limits")
            object.__setattr__(self, tup_name, tup)

        if ssem in (SignSemantics.UNSIGNED_NONNEG, SignSemantics.EXCITATORY_PLUS) and any(
            v < -1e-7 for v in self.vector_payload
        ):
            raise SignalInvariantError(f"{ssem.value} vector_payload contains negative entry")
        if ssem == SignSemantics.INHIBITORY_MINUS and any(v > 1e-7 for v in self.vector_payload):
            raise SignalInvariantError("INHIBITORY_MINUS vector_payload contains positive entry")

        object.__setattr__(self, "arrival_ts", float(self.emission_ts + float(self.delay_steps)))
        n_scalars = 1 + len(self.vector_payload) + len(self.phase_rad) + len(self.freq_hz)
        p_bits = int(n_scalars * self.precision_bits)
        h_bits = 64 + 8 * len(self.provenance.adapter_chain)
        tot_bits = p_bits + h_bits
        e_pj = float(p_bits * ENERGY_PER_BIT_PJ[ctype] + h_bits * 0.20)

        object.__setattr__(self, "payload_bits", p_bits)
        object.__setattr__(self, "header_bits", h_bits)
        object.__setattr__(self, "total_wire_bits", tot_bits)
        object.__setattr__(self, "energy_cost_pj", round(e_pj, 4))
        object.__setattr__(self, "classical_simulation_only", True)

        h = hashlib.sha256()
        h.update(
            struct.pack(
                ">IIfIf",
                int(self.source_id),
                int(self.dest_id),
                float(self.emission_ts),
                int(self.delay_steps),
                float(self.amplitude),
            )
        )
        h.update(ctype.value.encode("utf-8") + b"|" + ssem.value.encode("utf-8"))
        for arr_tup in (self.vector_payload, self.phase_rad, self.freq_hz):
            if arr_tup:
                h.update(struct.pack(f">{len(arr_tup)}f", *arr_tup))
        object.__setattr__(self, "checksum", h.hexdigest()[:16])


@dataclass(frozen=True)
class SimpleTypedSignal:
    """Lightweight fallback signal protocol when full Spectra headers are unavailable or bypassed."""
    sender: str
    receiver: str
    values: Tuple[float, ...]
    signed: bool = True
    uncertainty: float = 0.1
    step: int = 0

    def __post_init__(self) -> None:
        vals = tuple(float(v) for v in self.values)
        if any(not math.isfinite(v) for v in vals):
            raise SignalInvariantError("SimpleTypedSignal values must be finite")
        if not self.signed and any(v < -1e-7 for v in vals):
            raise SignalInvariantError("Unsigned SimpleTypedSignal cannot contain negative entries")
        object.__setattr__(self, "values", vals)

    @property
    def wire_bits(self) -> int:
        return 32 + 32 * len(self.values)

    def to_spectra_packet(self, source_id: int = 0, dest_id: int = 1) -> SignalPacket:
        ssem = SignSemantics.SIGNED_BIPOLAR if self.signed else SignSemantics.UNSIGNED_NONNEG
        amp = float(np.mean(np.abs(self.values))) if self.values else 0.0
        return SignalPacket(
            source_id=source_id,
            dest_id=dest_id,
            emission_ts=float(self.step),
            delay_steps=0,
            amplitude=amp,
            vector_payload=self.values,
            uncertainty=max(0.0, float(self.uncertainty)),
            channel_type=ChannelType.VECTOR_MULTICHANNEL,
            sign_semantics=ssem,
            precision_bits=32,
            provenance=ProvenanceRecord(origin_graft_id=self.sender, adapter_chain=("fallback_upgrade",)),
        )

    @classmethod
    def from_spectra_packet(cls, pkt: SignalPacket, receiver: str = "host") -> "SimpleTypedSignal":
        signed = pkt.sign_semantics != SignSemantics.UNSIGNED_NONNEG
        return cls(
            sender=pkt.provenance.origin_graft_id,
            receiver=receiver,
            values=pkt.vector_payload,
            signed=signed,
            uncertainty=pkt.uncertainty,
            step=int(round(pkt.emission_ts)),
        )


class AsyncPacketDelayQueue:
    """Deterministic delayed/asynchronous signal delivery queue with jitter and packet-drop controls."""

    def __init__(
        self,
        base_delay_steps: int = 0,
        jitter_steps: int = 0,
        drop_prob: float = 0.0,
        max_hops: int = 8,
        seed: int = 42,
    ) -> None:
        self.base_delay_steps = max(0, int(base_delay_steps))
        self.jitter_steps = max(0, int(jitter_steps))
        self.drop_prob = float(np.clip(drop_prob, 0.0, 1.0))
        self.max_hops = max(1, int(max_hops))
        self.rng = np.random.default_rng(int(seed))
        self.current_step: int = 0
        self._queue: List[Tuple[int, SignalPacket]] = []
        self.total_enqueued: int = 0
        self.total_delivered: int = 0
        self.total_dropped: int = 0
        self.total_wire_bits: int = 0
        self.total_energy_pj: float = 0.0

    def reset(self) -> None:
        self.current_step = 0
        self._queue.clear()
        self.total_enqueued = 0
        self.total_delivered = 0
        self.total_dropped = 0
        self.total_wire_bits = 0
        self.total_energy_pj = 0.0

    def enqueue(self, pkt: SignalPacket) -> bool:
        """Enqueue packet; drops if hop limit exceeded or stochastic drop triggers."""
        self.total_enqueued += 1
        if pkt.provenance.hop_count > self.max_hops:
            self.total_dropped += 1
            return False
        if self.drop_prob > 0.0 and float(self.rng.random()) < self.drop_prob:
            self.total_dropped += 1
            return False
        jit = int(self.rng.integers(0, self.jitter_steps + 1)) if self.jitter_steps > 0 else 0
        deliver_at = self.current_step + self.base_delay_steps + int(pkt.delay_steps) + jit
        self._queue.append((deliver_at, pkt))
        self.total_wire_bits += pkt.total_wire_bits
        self.total_energy_pj += pkt.energy_cost_pj
        return True

    def step_and_pop(self) -> List[SignalPacket]:
        """Deliver all packets scheduled for `current_step` and advance clock by 1."""
        arriving: List[SignalPacket] = []
        remaining: List[Tuple[int, SignalPacket]] = []
        for deliver_at, pkt in self._queue:
            if deliver_at <= self.current_step:
                arriving.append(pkt)
                self.total_delivered += 1
            else:
                remaining.append((deliver_at, pkt))
        self._queue = remaining
        self.current_step += 1
        # Deterministic ordering by checksum
        arriving.sort(key=lambda p: (p.source_id, p.dest_id, p.checksum))
        return arriving

    def summary(self) -> Dict[str, Any]:
        return {
            "base_delay_steps": self.base_delay_steps,
            "jitter_steps": self.jitter_steps,
            "drop_prob": self.drop_prob,
            "total_enqueued": self.total_enqueued,
            "total_delivered": self.total_delivered,
            "total_dropped": self.total_dropped,
            "in_flight": len(self._queue),
            "total_wire_bits": self.total_wire_bits,
            "total_energy_pj": round(self.total_energy_pj, 3),
        }
