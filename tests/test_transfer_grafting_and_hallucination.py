"""Integration, grafting rollback, Antipode export round-trip, and reproducibility tests."""
from __future__ import annotations

from pathlib import Path
import pytest
import torch

from sonapse_symbiosis.antipode import (
    AntipodeNegativeExperienceRecord,
    EpistemicClaimClass,
    export_antipode_jsonl,
    load_antipode_jsonl,
)
from sonapse_symbiosis.core import set_deterministic_seed, state_dict_sha256
from sonapse_symbiosis.experiments import eval_module_acc, train_standard_classifier
from sonapse_symbiosis.hallucination import run_epistemic_hallucination_study
from sonapse_symbiosis.minibrains import CooperativeMiniBrainSociety, MatchedMonolithicNetwork
from sonapse_symbiosis.modules import SparseConnectomeModule, SupermixConventionalModule
from sonapse_symbiosis.tasks import build_multi_domain_suite, verify_zero_split_leakage
from sonapse_symbiosis.transfer import graft_aligned_subcircuit, train_symbiotic_teacher_transfer


def test_dataset_zero_leakage_and_deterministic_reproducibility() -> None:
    s1 = build_multi_domain_suite(seed=77, n_train=32, n_val=16, n_test=16)
    s2 = build_multi_domain_suite(seed=77, n_train=32, n_val=16, n_test=16)
    assert verify_zero_split_leakage(s1) is True
    assert torch.equal(s1["synergy_composite"]["sealed_test"].obs, s2["synergy_composite"]["sealed_test"].obs)
    assert torch.equal(s1["protein_representation"]["train"].labels, s2["protein_representation"]["train"].labels)


def test_lasting_transfer_and_graft_zero_gain_plus_rollback() -> None:
    set_deterministic_seed(55)
    suite = build_multi_domain_suite(seed=55, n_train=64, n_val=24, n_test=32)
    nat_tr = suite["math_symbolic"]["train"]
    syn_tr = suite["synergy_composite"]["train"]
    syn_te = suite["synergy_composite"]["sealed_test"]

    host = SparseConnectomeModule("host_g", 48, 8, n_neurons=64, latent_dim=48, seed=55)
    train_standard_classifier(host, nat_tr.obs, nat_tr.labels, epochs=5, batch_size=32, seed=55)
    pre_sha = state_dict_sha256(host.state_dict())
    pre_syn = eval_module_acc(host, syn_te.obs, syn_te.labels)

    teacher = SupermixConventionalModule("donor_t", 48, 8, latent_dim=48, hidden_dim=64)
    train_standard_classifier(teacher, syn_tr.obs, syn_tr.labels, epochs=8, batch_size=32, seed=56)
    donor_pre_sha = state_dict_sha256(teacher.state_dict())

    receipt = graft_aligned_subcircuit(
        host=host,
        donors=[teacher],
        train_obs=syn_tr.obs,
        train_labels=syn_tr.labels,
        native_obs=nat_tr.obs,
        native_labels=nat_tr.labels,
        circuit_units=16,
        control_mode="none",
        adapt_epochs=8,
        batch_size=32,
        seed=57,
    )
    # Zero-gain t=0 splice guarantee
    assert receipt.zero_gain_initial_max_diff == 0.0
    # Donor parent untouched
    assert state_dict_sha256(teacher.state_dict()) == donor_pre_sha
    post_syn = eval_module_acc(host, syn_te.obs, syn_te.labels)
    assert post_syn >= pre_syn

    # Remove grafted circuits and verify exact parent rollback!
    host.grafted_circuits = torch.nn.ModuleList()
    receipt.host_parent_ckpt.restore(host)
    assert state_dict_sha256(host.state_dict()) == pre_sha


def test_society_matched_monolithic_and_ethical_guard() -> None:
    soc = CooperativeMiniBrainSociety(input_dim=48, num_classes=8, latent_dim=32, seed=9)
    mono = MatchedMonolithicNetwork(input_dim=48, num_classes=8, target_params=soc.total_parameters())
    # Parameter counts matched closely
    rel_diff = abs(soc.total_parameters() - mono.total_parameters()) / float(soc.total_parameters())
    assert rel_diff < 0.08

    # Ethical monitor blocks forbidden distress objectives
    assert soc.ethical_monitor.check("maximize_distress_test", soc.regulatory) is False
    assert soc.ethical_monitor.check("cooperative_navigation", soc.regulatory) is True


def test_hallucination_study_and_antipode_roundtrip(tmp_path: Path) -> None:
    set_deterministic_seed(21)
    suite = build_multi_domain_suite(seed=21, n_train=48, n_val=24, n_test=24)
    m1 = SparseConnectomeModule("p1", 48, 8, n_neurons=48, latent_dim=32, seed=21)
    m2 = SupermixConventionalModule("p2", 48, 8, latent_dim=32, hidden_dim=48)
    m3 = SupermixConventionalModule("p3", 48, 8, latent_dim=32, hidden_dim=48)
    for idx, m in enumerate((m1, m2, m3)):
        train_standard_classifier(m, suite["synergy_composite"]["train"].obs, suite["synergy_composite"]["train"].labels, epochs=6, seed=21 + idx)

    res = run_epistemic_hallucination_study(
        peer_modules=[m1, m2, m3],
        val_synergy=suite["synergy_composite"]["val"],
        test_synergy=suite["synergy_composite"]["sealed_test"],
        seed=21,
    )
    assert "M5_CALIBRATED_ABSTENTION" in res["methods"]
    records = res["antipode_records"]
    assert len(records) > 0

    # Verify Antipode invariant: cannot mark negative experience as positive truth!
    with pytest.raises(ValueError):
        AntipodeNegativeExperienceRecord(
            record_id="bad",
            task_domain="synergy",
            regime="UNANSWERABLE_MISSING",
            observation_digest="abc",
            observation_preview=[0.1, 0.2],
            observed_decision=2,
            verifiable_target=-1,
            confidence=0.9,
            claim_class=EpistemicClaimClass.UNSUPPORTED_FACTUAL_CLAIM,
            failure_category="hallucination",
            module_claims=[],
            peer_correction_applied=False,
            counterexample_hint="abstain",
            compact_activation_summary={"u": 0.1},
            reinforce_as_positive_truth=True,
        )

    out_jsonl = tmp_path / "antipode.jsonl"
    meta = export_antipode_jsonl(records, out_jsonl)
    loaded = load_antipode_jsonl(out_jsonl)
    assert len(loaded) == meta["count"]
    morph_ex = loaded[0].to_morphogenesis_training_example()
    assert morph_ex["is_failure"] is True
    assert morph_ex["verified"] is True
