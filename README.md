# SONAPSE-SYMBIOSIS (`v0.1.0`)

**Cooperative Connectomes, Temporary Symbiosis, Aligned Circuit Grafting, and Cross-Model Knowledge Transfer**

`SONAPSE-SYMBIOSIS` is a standalone, CPU-first Python/PyTorch research laboratory (`Apache-2.0`) investigating whether multiple learned neural architectures—sparse Dale's-law multi-compartment connectomes, Supermix-style gated Sparse-MoE specialists, Poseidon world models, and episodic memory banks—can temporarily connect, cooperate, transfer verifiable skills, and disconnect cleanly **without destroying their native capabilities**.

> **Evidence Boundary:** All results in this repository come from genuine, deterministic local executions across $N=5$ paired primary seeds (`seeds=[101, 202, 303, 404, 505]`), a 2-seed pilot (`[11, 29]`), and a smoke test (`[7]`). Models operate at compact CPU scale (`N=96` connectome neurons, `~18.6K–245K` parameters). Bounded regulatory states (`fatigue`, `rest_drive`, `energy_budget`, sleep/replay) are strictly $[0, 1]$ computational control variables, and the `CC-BY-4.0` UniProt task evaluates sequence physicochemical representations rather than clinical or 3D structure prediction.

---

## Key Empirical Findings (`N = 5` Paired Seeds, Sealed Test Split)

| Condition / Baseline | Connected Synergy Acc | Post-Disconnect Synergy Acc | Native Skill Retention | Forgetting $\Delta$ | Wire Bits |
|---|---|---|---|---|---|
| `C1_ISOLATED` | `0.425 ± 0.060` | `0.425 ± 0.060` | `0.356 ± 0.097` | `0.497` | `0` |
| `C2_TEXT_STRUCTURED_COMM` | `0.625 ± 0.044` | `0.213 ± 0.065` | `0.853 ± 0.044` | `0.000` | `176` |
| `C3_LEARNED_LATENT_COMM` | `0.631 ± 0.055` | `0.213 ± 0.065` | `0.853 ± 0.044` | `0.000` | `2,304` |
| `C4_TEMP_JOINT_INFERENCE` | `0.353 ± 0.044` | `0.213 ± 0.065` | `0.853 ± 0.044` | `0.000` | `2,304` |
| **`C5_TEMP_TEACHER_TRANSFER`** | **`0.556 ± 0.045`** | **`0.556 ± 0.045`** | **`0.838 ± 0.043`** | **`0.019`** | **`0`** |
| `C6_JOINT_PLASTICITY` | `0.622 ± 0.038` | `0.613 ± 0.055` | `0.375 ± 0.073` | `0.478` | `1,152` |
| **`C7_PERMANENT_GRAFT`** | **`0.516 ± 0.072`** | **`0.516 ± 0.072`** | **`0.863 ± 0.032`** | **`0.006`** | **`0`** |
| `B2_STANDALONE_DISTILLATION` | `0.538 ± 0.041` | `0.538 ± 0.041` | `0.809 ± 0.051` | `0.044` | `0` |
| `B1_MONOLITHIC_MATCHED` | `0.519 ± 0.036` | `0.519 ± 0.036` | `0.741 ± 0.057` | `0.116` | `0` |

- **Primary Claim Confirmed (`H1`):** Temporary inference-only tool attachment (`C4`) reverts immediately to `0.213` upon disconnection, whereas online symbiotic teacher transfer (`C5`: `+0.344`, Cohen's $d_z = 5.42$, $p_{\text{Holm}} = 0.0024$) and zero-gain circuit grafting (`C7`: `+0.303`, $d_z = 2.64$, $p_{\text{Holm}} = 0.0287$) persist as standalone host competence with `83.8%–86.3%` native retention and verified bit-exact parent rollback.
- **Learned Routing & Epistemic Safety (`H4b`, `H6`):** Learned neural routing beats hand-authored rule routing by `+14.4%` ($p_{\text{Holm}} = 0.0172$); cross-checked evidence gating cuts 3-hop false-claim propagation from `100%` to `2%–8%` and reduces shared-memory contamination from `78.6%` to `10.0%`.
- **Transparent Negative & Boundary Findings:** Discrete `176`-bit structured messages (`C2`) match `2,304`-bit latent vectors (`C3`) on 8-class compositional gates; offline KD (`B2`) and matched monolithic training (`B1`) remain strong competitive baselines when pooled offline logits/data exist; and plastic post-graft adaptation equalizes aligned vs scrambled/random graft initializations (`research/LIMITATIONS.md`).

---

## Repository Structure

```text
├── configs/experiment_budgets.json      # Preregistered Smoke, Pilot, and Primary budgets & splits
├── data/cached/                         # Cached CC-BY-4.0 UniProtKB release 2026_04 fixture + SHA-256
├── src/sonapse_symbiosis/
│   ├── core/                            # Manifests, permissions, ImmutableCheckpoint, SparseTensorDelta, Journal
│   ├── protocols/                       # SONAPSE-SPECTRA SignalPacket + SimpleTypedSignal + AsyncDelayQueue
│   ├── adapters/                        # Discrete, Latent, Spike, StructuredMessage & ModalLaplacianBridge
│   ├── modules/                         # 7 cognitive module families (SparseConnectome, Supermix, Poseidon, etc.)
│   ├── lifecycle/                       # 9-stage SymbiosisSessionController + delay stability sweep
│   ├── minibrains/                      # 6-Mini-Brain society, LearnedNeuralRouter, ProvenanceKnowledgePool
│   ├── transfer/                        # Online symbiotic transfer, EWC, offline KD, zero-gain circuit grafting
│   ├── tasks/                           # Math, SafeCodeSandboxVerifier, 3D Spatial, UniProt, SynergyComposite
│   ├── hallucination/                   # 6-regime epistemic benchmark, M1..M5 arbitrators, hop propagation
│   ├── antipode/                        # AntipodeNegativeExperienceRecord + Morphogenesis TrainingExample export
│   ├── supervision/                     # ActiveAIReviewManager (bounded event-batch CLI & val rollback guard)
│   └── experiments/                     # Resumable 9-arm campaign runner & Holm-Bonferroni statistics
├── scripts/                             # Runnable CLI entrypoints (smoke, pilot, review, primary, resume, plots, UI)
├── tests/                               # 13 unit, numerical, security, determinism, and round-trip tests
├── dashboard/                           # Self-contained 6-panel observatory (index.html + data_bundle.js)
├── checkpoints/                         # Saved immutable PyTorch checkpoints (.pt) + SHA-256 JSON receipts
├── results/                             # Raw seed JSONs, campaign summaries, Antipode JSONLs, and PNG figures
└── research/                            # PROTOCOL.md, PROVENANCE.md, LEDGER.md, RESULTS.md, LIMITATIONS.md, PAPER.md
```

---

## Quickstart & Reproducible Commands

```powershell
# 1. Run unit, security, determinism, and integration test suite
python -m pytest -v

# 2. Quick end-to-end smoke test (~22s on CPU, seed=[7])
python scripts/run_smoke.py

# 3. Bounded pilot campaign (~108s, seeds=[11, 29]) + inspect exported review batches
python scripts/run_pilot.py
python scripts/review_events.py --show
python scripts/review_events.py --decisions-file results/pilot/antigravity_decisions.json

# 4. Full 5-seed preregistered primary campaign (seeds=[101, 202, 303, 404, 505])
python scripts/run_primary.py

# 5. Resume an interrupted run without recomputing finished seeds
python scripts/run_resume.py --tier primary

# 6. Regenerate publication plots & dashboard telemetry bundle
python scripts/generate_report_and_plots.py

# 7. Launch local interactive 6-panel observatory dashboard (http://127.0.0.1:18765)
python scripts/serve_dashboard.py --port 18765
```

---

## Licence & Provenance

Released under **Apache License 2.0** (`LICENSE`). See `research/PROVENANCE.md` for commit-level upstream inspections of `Sonapse-LAB`, `SONAPSE-SPECTRA`, `SONAPSE-MORPHOGENESIS`, `Supermix-Aether`, `Supermix-Poseidon`, `Supermix-Expanse-v2` (code interfaces only; OpenRAIL-M weights excluded), `NEUROWEAVE-LAB`, `Graft-brain`, `NEUROGRAFT` (excluded), `CORTEX-ECCNR` (population evolution deferred), `CROSSWIRE`, and `FAULTLINE`.
