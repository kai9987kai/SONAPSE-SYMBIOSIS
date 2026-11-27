"""Cross-representation adapters and normalized-Laplacian modal bridges.

Guarantees:
1. Supports discrete tokens, continuous latent vectors, signed spike/event streams, and
   quantized structured messages.
2. Makes ZERO assumption that neuron IDs or latent dimensions match across independent
   architectures; adapters learn explicit projections across mismatched dimensions and
   permuted neuron indices.
3. Implements `compute_graph_modes` and `ModalLaplacianBridge` grounded in
   `kai9987kai/Sonapse-LAB` (`synapse/aether_graft_bridge.py`, Apache-2.0) with:
   - zero-gain bit-for-bit identity (`gamma == 0.0` -> exact zero current)
   - negative donor controls (`'none'`, `'scrambled'`, `'shuffled_modes'`, `'zero_donor'`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..protocols.spectra import (
    ChannelType,
    ProvenanceRecord,
    SignalPacket,
    SignSemantics,
    quantize_array,
)


def compute_graph_modes(
    adjacency: np.ndarray | sp.spmatrix,
    mode_count: int = 16,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sorted eigenvalues and orthonormal normalized-Laplacian modes with canonical signs."""
    arr = adjacency.toarray() if sp.issparse(adjacency) else np.asarray(adjacency, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Adjacency must be square 2D, got {arr.shape}")
    n = arr.shape[0]
    k = min(max(1, int(mode_count)), n)
    sym = 0.5 * (arr + arr.T)
    np.fill_diagonal(sym, 0.0)
    deg = np.sum(np.abs(sym), axis=1)
    inv_sqrt = np.zeros(n, dtype=np.float64)
    nz = deg > 1e-12
    inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
    l_sym = np.eye(n, dtype=np.float64) - (inv_sqrt[:, None] * sym * inv_sqrt[None, :])
    evals, evecs = np.linalg.eigh(l_sym)
    idx = np.argsort(evals)
    evals = evals[idx][:k]
    evecs = evecs[:, idx][:, :k]
    for c in range(k):
        col = evecs[:, c]
        max_i = int(np.argmax(np.abs(col)))
        if col[max_i] < 0.0:
            evecs[:, c] = -col
    _ = seed  # deterministic canonicalization above requires no stochastic tie-break for dense eigh
    return evals.astype(np.float32), evecs.astype(np.float32)


class LearnedLatentAdapter(nn.Module):
    """Trainable norm-bounded adapter mapping between arbitrary source and target latent spaces."""

    def __init__(
        self,
        src_dim: int,
        dst_dim: int,
        bottleneck_dim: int = 32,
        max_norm: float = 2.5,
        zero_gain_init: bool = False,
    ) -> None:
        super().__init__()
        self.src_dim = int(src_dim)
        self.dst_dim = int(dst_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.max_norm = float(max_norm)
        self.norm_in = nn.LayerNorm(self.src_dim)
        self.down = nn.Linear(self.src_dim, self.bottleneck_dim)
        self.up = nn.Linear(self.bottleneck_dim, self.dst_dim)
        self.skip = nn.Linear(self.src_dim, self.dst_dim, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.0 if zero_gain_init else 0.5, dtype=torch.float32))
        if zero_gain_init:
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        if float(self.gate.detach().abs().item()) == 0.0:
            return torch.zeros(x.shape[0], self.dst_dim, device=x.device, dtype=x.dtype), {
                "wire_bits_per_item": 0.0,
                "active_norm": 0.0,
            }
        xn = self.norm_in(x)
        h = F.gelu(self.down(xn))
        raw = self.up(h) + 0.35 * self.skip(xn)
        scaled = torch.tanh(self.gate) * raw
        norms = scaled.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        clip_scale = torch.clamp(self.max_norm / norms, max=1.0)
        out = scaled * clip_scale
        wire_bits = float(self.bottleneck_dim * 16 + 64)
        return out, {
            "wire_bits_per_item": wire_bits,
            "active_norm": float(out.detach().norm(dim=-1).mean().item()),
        }

    def to_spectra_packet(
        self,
        x_row: torch.Tensor,
        source_id: int = 0,
        dest_id: int = 1,
        origin_id: str = "peer",
        uncertainty: float = 0.1,
        step: int = 0,
    ) -> SignalPacket:
        with torch.no_grad():
            xn = self.norm_in(x_row.unsqueeze(0))
            code = F.gelu(self.down(xn)).squeeze(0).cpu().numpy()
            q_code = quantize_array(code, bits=16, limit=4.0)
        return SignalPacket(
            source_id=source_id,
            dest_id=dest_id,
            emission_ts=float(step),
            amplitude=float(np.mean(np.abs(q_code))),
            vector_payload=tuple(float(v) for v in q_code),
            uncertainty=max(0.0, float(uncertainty)),
            channel_type=ChannelType.VECTOR_MULTICHANNEL,
            sign_semantics=SignSemantics.SIGNED_BIPOLAR,
            precision_bits=16,
            provenance=ProvenanceRecord(origin_graft_id=origin_id, adapter_chain=("LearnedLatentAdapter",)),
        )


class StructuredMessageAdapter(nn.Module):
    """Quantized discrete symbol/structured message adapter (models text/structured bottleneck C2).

    Projects continuous representations into `num_slots` discrete symbol logits over `vocab_size`
    using straight-through Gumbel/argmax quantization and 8-bit scalar confidence tags.
    """

    def __init__(
        self,
        src_dim: int,
        dst_dim: int,
        num_slots: int = 6,
        vocab_size: int = 16,
        max_norm: float = 2.5,
    ) -> None:
        super().__init__()
        self.src_dim = int(src_dim)
        self.dst_dim = int(dst_dim)
        self.num_slots = int(num_slots)
        self.vocab_size = int(vocab_size)
        self.max_norm = float(max_norm)
        self.encoder = nn.Linear(self.src_dim, self.num_slots * self.vocab_size)
        self.decoder = nn.Linear(self.num_slots * self.vocab_size, self.dst_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz = x.shape[0]
        logits = self.encoder(x).view(bsz, self.num_slots, self.vocab_size)
        probs = F.softmax(logits, dim=-1)
        idx = probs.argmax(dim=-1)
        one_hot = F.one_hot(idx, num_classes=self.vocab_size).to(probs.dtype)
        # Straight-through discrete bottleneck: forward uses exact discrete tokens!
        discrete = one_hot + (probs - probs.detach())
        decoded = torch.tanh(self.decoder(discrete.reshape(bsz, -1))) * (0.75 * self.max_norm)
        bits_per_symbol = int(np.ceil(np.log2(max(2, self.vocab_size))))
        wire_bits = float(self.num_slots * bits_per_symbol + 32)
        return decoded, {
            "wire_bits_per_item": wire_bits,
            "symbol_indices": idx.detach(),
            "active_norm": float(decoded.detach().norm(dim=-1).mean().item()),
        }


class DiscreteTokenAdapter(nn.Module):
    """Embeds discrete token sequences into latent vectors and decodes latents back to token logits."""

    def __init__(self, vocab_size: int, latent_dim: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.latent_dim = int(latent_dim)
        self.embed = nn.Embedding(self.vocab_size, self.latent_dim)
        self.readout = nn.Linear(self.latent_dim, self.vocab_size)

    def encode_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (B, L) -> pooled (B, D)
        emb = self.embed(token_ids.clamp(0, self.vocab_size - 1))
        return emb.mean(dim=1)

    def decode_logits(self, latent: torch.Tensor) -> torch.Tensor:
        return self.readout(latent)


class SpikeEventAdapter(nn.Module):
    """Converts continuous latent states <-> signed excitatory/inhibitory spike event streams."""

    def __init__(self, latent_dim: int, n_channels: int = 32, time_bins: int = 4) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_channels = int(n_channels)
        self.time_bins = int(time_bins)
        self.to_rates = nn.Linear(self.latent_dim, self.n_channels)
        self.from_spikes = nn.Linear(self.n_channels * 2, self.latent_dim)

    def encode_spikes(self, latent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (exc_spikes, inh_spikes) each of shape (B, T, C) with straight-through rates."""
        signed_drive = torch.tanh(self.to_rates(latent))
        exc_rate = F.relu(signed_drive)
        inh_rate = F.relu(-signed_drive)
        thresholds = torch.linspace(0.15, 0.75, self.time_bins, device=latent.device, dtype=latent.dtype)
        exc_hard = (exc_rate.unsqueeze(1) > thresholds.view(1, -1, 1)).to(latent.dtype)
        inh_hard = (inh_rate.unsqueeze(1) > thresholds.view(1, -1, 1)).to(latent.dtype)
        exc_st = exc_hard + (exc_rate.unsqueeze(1) - exc_rate.unsqueeze(1).detach())
        inh_st = inh_hard + (inh_rate.unsqueeze(1) - inh_rate.unsqueeze(1).detach())
        return exc_st, inh_st

    def decode_spikes(self, exc_spikes: torch.Tensor, inh_spikes: torch.Tensor) -> torch.Tensor:
        kernel = torch.exp(-torch.arange(exc_spikes.shape[1], device=exc_spikes.device, dtype=exc_spikes.dtype) * 0.4)
        kernel = kernel / kernel.sum()
        exc_filt = (exc_spikes * kernel.view(1, -1, 1)).sum(dim=1)
        inh_filt = (inh_spikes * kernel.view(1, -1, 1)).sum(dim=1)
        cat = torch.cat([exc_filt, inh_filt], dim=-1)
        return self.from_spikes(cat)

    def forward(self, latent: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        exc, inh = self.encode_spikes(latent)
        out = self.decode_spikes(exc, inh)
        spike_count = float((exc.detach().sum() + inh.detach().sum()).item() / max(1, latent.shape[0]))
        return out, {
            "wire_bits_per_item": float(2 * self.n_channels * self.time_bins + 32),
            "mean_spikes_per_item": spike_count,
        }


class ModalLaplacianBridge(nn.Module):
    """Normalized-Laplacian modal carrier bridge between donor and recipient connectomes/modules.

    Grounded in `Sonapse-LAB:synapse/aether_graft_bridge.py`:
    - Projects donor activity onto orthonormal donor Laplacian modes
    - Applies trainable modal mixing matrix `M`
    - Synthesizes recipient current via recipient Laplacian modes
    - Strictly enforces zero-gain identity (`gamma == 0.0` -> bit-exact zero current)
    - Supports negative donor controls: `'none'`, `'scrambled'`, `'shuffled_modes'`, `'zero_donor'`.
    """

    def __init__(
        self,
        donor_adj: np.ndarray,
        recipient_adj: np.ndarray,
        mode_count: int = 12,
        gamma_init: float = 0.35,
        negative_control: str = "none",
        seed: int = 42,
    ) -> None:
        super().__init__()
        if negative_control not in ("none", "scrambled", "shuffled_modes", "zero_donor"):
            raise ValueError(f"Unsupported negative_control: {negative_control}")
        self.negative_control = negative_control
        self.mode_count = int(mode_count)
        _, donor_modes = compute_graph_modes(donor_adj, mode_count=self.mode_count, seed=seed)
        _, recip_modes = compute_graph_modes(recipient_adj, mode_count=self.mode_count, seed=seed + 1)
        kd = donor_modes.shape[1]
        kr = recip_modes.shape[1]
        self.register_buffer("donor_modes", torch.tensor(donor_modes, dtype=torch.float32))
        self.register_buffer("recip_modes", torch.tensor(recip_modes, dtype=torch.float32))

        rng = np.random.default_rng(seed)
        perm_units = rng.permutation(donor_modes.shape[0])
        perm_modes = rng.permutation(kd)
        self.register_buffer("perm_units", torch.tensor(perm_units, dtype=torch.long))
        self.register_buffer("perm_modes", torch.tensor(perm_modes, dtype=torch.long))

        self.modal_mixer = nn.Linear(kd, kr, bias=False)
        nn.init.eye_(self.modal_mixer.weight[: min(kd, kr), : min(kd, kr)])
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init), dtype=torch.float32))

    def forward(self, donor_state: torch.Tensor) -> torch.Tensor:
        # Zero-gain bit-for-bit identity guarantee
        if float(self.gamma.detach().item()) == 0.0 or self.negative_control == "zero_donor":
            return torch.zeros(
                donor_state.shape[0],
                self.recip_modes.shape[0],
                device=donor_state.device,
                dtype=donor_state.dtype,
            )
        ds = donor_state
        if self.negative_control == "scrambled":
            ds = ds[:, self.perm_units]
        modal_coeffs = ds @ self.donor_modes  # (B, kd)
        if self.negative_control == "shuffled_modes":
            modal_coeffs = modal_coeffs[:, self.perm_modes]
        mixed = self.modal_mixer(modal_coeffs)  # (B, kr)
        recip_current = mixed @ self.recip_modes.t()  # (B, N_recip)
        return torch.tanh(self.gamma) * recip_current
