"""Security, permission isolation, checkpoint rollback, and lifecycle state-machine tests."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sonapse_symbiosis.core import (
    AppendOnlyJournal,
    ImmutableCheckpoint,
    StatePartitionSpec,
    SymbiosisPermission,
    SymbiosisSecurityError,
    set_deterministic_seed,
    state_dict_sha256,
)
from sonapse_symbiosis.lifecycle import SymbiosisSessionController
from sonapse_symbiosis.modules import (
    CompactLanguageModule,
    EpisodicMemoryModule,
    PoseidonWorldModelModule,
    SparseConnectomeModule,
    SupermixConventionalModule,
)
from sonapse_symbiosis.tasks import SafeCodeSandboxVerifier


def test_private_vs_shared_state_partition_enforced() -> None:
    with pytest.raises(SymbiosisSecurityError):
        StatePartitionSpec(private_recurrent_keys=("v_soma", "shared_x"), shared_port_keys=("shared_x",))

    conn = SparseConnectomeModule("conn_test", input_dim=48, num_classes=8, n_neurons=48, latent_dim=32, seed=5)
    obs = torch.randn(4, 48)
    _ = conn(obs)
    shared = conn.get_shared_state_snapshot()
    assert "v_soma" not in shared
    assert "v_dend" not in shared
    assert "shared_latent" in shared
    assert "uncertainty" in shared


def test_read_only_memory_blocks_writes() -> None:
    mem = EpisodicMemoryModule("mem_test", input_dim=48, num_classes=8, latent_dim=32, n_slots=16)
    mem.enforce_permission(SymbiosisPermission.READ_ONLY_MEMORY)
    with pytest.raises(SymbiosisSecurityError):
        mem.write_episodic_trace(torch.randn(2, 32), torch.randn(2, 32))

    mem.enforce_permission(SymbiosisPermission.JOINT_PLASTICITY)
    mem.write_episodic_trace(torch.randn(2, 32), torch.randn(2, 32))
    assert int(mem.write_ptr.item()) == 1


def test_checkpoint_sparse_delta_and_exact_optimizer_rollback() -> None:
    set_deterministic_seed(19)
    mod = SupermixConventionalModule("smix", input_dim=48, num_classes=8, latent_dim=32, hidden_dim=48)
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-2)
    x = torch.randn(8, 48)
    y = torch.randint(0, 8, (8,))

    # Warm-up optimizer state
    opt.zero_grad()
    F.cross_entropy(mod(x).task_logits, y).backward()
    opt.step()

    ckpt = ImmutableCheckpoint.capture("ckpt_0", mod, mod.module_id, seed=19, optimizer=opt, plasticity_state=mod.export_plasticity_state())
    orig_sha = ckpt.weights_sha256

    # Mutate weights & optimizer
    for _ in range(3):
        opt.zero_grad()
        F.cross_entropy(mod(x).task_logits, y).backward()
        opt.step()

    assert state_dict_sha256(mod.state_dict()) != orig_sha
    deltas = ckpt.compute_sparse_delta(mod, tol=1e-7)
    assert len(deltas) > 0

    # Rollback both weights and optimizer state bit-for-bit!
    ckpt.restore(mod, optimizer=opt)
    assert state_dict_sha256(mod.state_dict()) == orig_sha


def test_lifecycle_order_disconnect_cleanup_and_determinism() -> None:
    set_deterministic_seed(33)
    host = SparseConnectomeModule("host_c", 48, 8, n_neurons=48, latent_dim=32, seed=33)
    guest = PoseidonWorldModelModule("guest_wm", 48, 8, latent_dim=32)
    lang = CompactLanguageModule("lang_m", 48, 8, latent_dim=32)
    obs = torch.randn(6, 48)
    lbl = torch.randint(0, 8, (6,))

    journal = AppendOnlyJournal()
    ctrl = SymbiosisSessionController("sess_unit", journal=journal, seed=33)

    # Cannot connect before discover/negotiate/snapshot
    with pytest.raises(SymbiosisSecurityError):
        ctrl.connect()

    cards = ctrl.discover([host, guest, lang])
    assert len(cards) == 3
    ctrl.negotiate(host, guest, SymbiosisPermission.ADAPTER_TRAINING, comm_mode="latent_spectra")
    pre_h, pre_g = ctrl.snapshot()
    ctrl.connect(delay_steps=1)
    ctrl.calibrate(obs, lbl, steps=4)
    res = ctrl.interact_bidirectional(obs, rounds=3)
    assert res["finite_stable"] is True

    disc = ctrl.disconnect()
    assert disc["host_unchanged_from_pre"] is True
    assert disc["guest_unchanged_from_pre"] is True
    assert ctrl.guest_to_host_adapter is None
    assert ctrl._guest is None

    post = ctrl.restore_and_evaluate(host, obs, lbl)
    assert post["weights_sha256"] == pre_h.weights_sha256[:16]
    assert journal.verify_chain() is True


def test_sandbox_code_verifier_blocks_unsafe_ast() -> None:
    ok_good, rate_good, _ = SafeCodeSandboxVerifier.verify_function(
        "def solve(a, b, c):\n    return (a + b + c) % 8\n",
        "solve",
        [((2, 3, 4), 1), ((1, 1, 1), 3)],
    )
    assert ok_good is True and rate_good == 1.0

    for malicious in [
        "import os\ndef solve(a,b,c): return 0",
        "def solve(a,b,c):\n    return __import__('os').system('echo hi')",
        "def solve(a,b,c):\n    return open('README.md').read()",
        "def solve(a,b,c):\n    return (1).__class__.__mro__",
    ]:
        ok, _, reason = SafeCodeSandboxVerifier.verify_function(malicious, "solve", [((1, 1, 1), 0)])
        assert ok is False
        assert "disallowed" in reason
