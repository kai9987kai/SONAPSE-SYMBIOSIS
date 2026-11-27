"""Unit & numerical-stability tests for Spectra protocol, fallback signals, and cross-representation adapters."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sonapse_symbiosis.adapters import (
    DiscreteTokenAdapter,
    LearnedLatentAdapter,
    ModalLaplacianBridge,
    SpikeEventAdapter,
    StructuredMessageAdapter,
    compute_graph_modes,
)
from sonapse_symbiosis.core import SignalInvariantError, set_deterministic_seed
from sonapse_symbiosis.protocols import (
    AsyncPacketDelayQueue,
    ChannelType,
    ProvenanceRecord,
    SignalPacket,
    SignSemantics,
    SimpleTypedSignal,
    quantize_array,
)


def test_spectra_packet_sign_invariants_and_checksum() -> None:
    pkt = SignalPacket(
        source_id=1,
        dest_id=2,
        emission_ts=3.0,
        delay_steps=2,
        amplitude=0.75,
        vector_payload=(0.2, 0.5, 0.1),
        uncertainty=0.12,
        channel_type=ChannelType.VECTOR_MULTICHANNEL,
        sign_semantics=SignSemantics.EXCITATORY_PLUS,
        precision_bits=16,
        provenance=ProvenanceRecord(origin_graft_id="donor_a"),
    )
    assert pkt.arrival_ts == 5.0
    assert pkt.total_wire_bits > pkt.payload_bits > 0
    assert len(pkt.checksum) == 16

    # Dale's-law violation must raise SignalInvariantError
    with pytest.raises(SignalInvariantError):
        SignalPacket(
            source_id=0,
            dest_id=1,
            emission_ts=0.0,
            amplitude=-0.4,
            sign_semantics=SignSemantics.EXCITATORY_PLUS,
        )

    with pytest.raises(SignalInvariantError):
        SignalPacket(
            source_id=0,
            dest_id=1,
            emission_ts=0.0,
            amplitude=0.4,
            sign_semantics=SignSemantics.INHIBITORY_MINUS,
        )


def test_simple_fallback_roundtrip_and_quantization() -> None:
    sig = SimpleTypedSignal(sender="mod_a", receiver="mod_b", values=(-0.5, 0.25, 1.25), signed=True, uncertainty=0.15, step=4)
    pkt = sig.to_spectra_packet(source_id=3, dest_id=7)
    recovered = SimpleTypedSignal.from_spectra_packet(pkt, receiver="mod_b")
    assert recovered.sender == "mod_a"
    assert np.allclose(recovered.values, sig.values, atol=1e-6)

    q8 = quantize_array(np.array([-5.0, -0.5, 0.0, 0.5, 5.0], dtype=np.float32), bits=8, limit=4.0)
    assert np.all(np.abs(q8) <= 4.0 + 1e-6)


def test_async_delay_queue_determinism_and_hop_guard() -> None:
    q = AsyncPacketDelayQueue(base_delay_steps=2, jitter_steps=0, drop_prob=0.0, max_hops=3, seed=7)
    p = SignalPacket(source_id=0, dest_id=1, emission_ts=0.0, amplitude=0.5, vector_payload=(0.1, 0.2))
    assert q.enqueue(p) is True
    assert len(q.step_and_pop()) == 0  # step 0
    assert len(q.step_and_pop()) == 0  # step 1
    arrived = q.step_and_pop()         # step 2
    assert len(arrived) == 1
    assert arrived[0].checksum == p.checksum

    # Excess hop count dropped safely (anti-echo loop)
    prov = ProvenanceRecord("m0", hop_count=5)
    p_echo = SignalPacket(source_id=0, dest_id=1, emission_ts=3.0, amplitude=0.1, provenance=prov)
    assert q.enqueue(p_echo) is False


def test_all_four_adapters_and_laplacian_zero_gain_identity() -> None:
    set_deterministic_seed(42)
    x = torch.randn(8, 20)

    lat_ad = LearnedLatentAdapter(src_dim=20, dst_dim=32, bottleneck_dim=12, zero_gain_init=True)
    y_zero, meta_z = lat_ad(x)
    assert float(y_zero.abs().max().item()) == 0.0
    assert meta_z["wire_bits_per_item"] == 0.0

    lat_ad_active = LearnedLatentAdapter(src_dim=20, dst_dim=32, bottleneck_dim=12, zero_gain_init=False)
    y_lat, meta_l = lat_ad_active(x)
    assert y_lat.shape == (8, 32)
    assert meta_l["wire_bits_per_item"] > 0

    msg_ad = StructuredMessageAdapter(src_dim=20, dst_dim=32, num_slots=4, vocab_size=8)
    y_msg, meta_m = msg_ad(x)
    assert y_msg.shape == (8, 32)
    assert meta_m["wire_bits_per_item"] < meta_l["wire_bits_per_item"]

    spk_ad = SpikeEventAdapter(latent_dim=20, n_channels=16, time_bins=4)
    y_spk, _ = spk_ad(x)
    assert y_spk.shape == (8, 20)

    tok_ad = DiscreteTokenAdapter(vocab_size=32, latent_dim=20)
    toks = torch.randint(0, 32, (8, 6))
    z_tok = tok_ad.encode_tokens(toks)
    logits_tok = tok_ad.decode_logits(z_tok)
    assert logits_tok.shape == (8, 32)

    # ModalLaplacianBridge zero-gain bit-for-bit identity & orthonormal modes
    rng = np.random.default_rng(11)
    adj_d = rng.normal(0.0, 0.2, size=(24, 24)).astype(np.float32)
    adj_r = rng.normal(0.0, 0.2, size=(30, 30)).astype(np.float32)
    evals, evecs = compute_graph_modes(adj_d, mode_count=8)
    gram = evecs.T @ evecs
    assert np.allclose(gram, np.eye(8), atol=1e-4)

    bridge_zero = ModalLaplacianBridge(adj_d, adj_r, mode_count=8, gamma_init=0.0)
    donor_s = torch.randn(4, 24)
    cur0 = bridge_zero(donor_s)
    assert torch.equal(cur0, torch.zeros_like(cur0))
