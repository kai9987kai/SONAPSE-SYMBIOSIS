# Measured Experimental Results — SONAPSE-SYMBIOSIS

All figures and tables below are generated directly from verified runs in `results/primary/campaign_summary.json` (`N=5` independent paired replicate seeds: `[101, 202, 303, 404, 505]`), `results/pilot/ai_review_summary.json` (`seeds=[11, 29]`), and `results/smoke/campaign_summary.json` (`seed=[7]`). Zero synthetic or illustrative numbers are substituted.

---

## 1. Primary 9-Arm Comparison (`N = 5` Independent Seeds, Sealed Test Split)

Pre-symbiosis host baselines across the 5 primary seeds:
- **Host Native Pre-Symbiosis Accuracy (`math_symbolic`):** `0.8531 ± 0.0442`
- **Host Pre-Symbiosis Synergy Accuracy (`synergy_composite`):** `0.2125 ± 0.0650` (8-class uniform chance = `0.1250`)
- **Single-Specialist Solo Ceilings on `synergy_composite`:** `spec_math_solo = 0.2094 ± 0.0450`, `spec_spatial_solo = 0.1656 ± 0.0441`, `spec_protein_solo = 0.1531 ± 0.0442` (confirming no single specialist possesses all three required domain capabilities).

| Experimental Condition / Baseline | Connected Synergy Acc (Mean ± SD) | Post-Disconnect Synergy Acc (Mean ± SD, 95% CI) | Native Skill Retention (`math_symbolic`) | Forgetting $\Delta$ ($\downarrow$) | 5-Domain Multi-Task Acc | Wire Bits / Item | Active Params |
|---|---|---|---|---|---|---|---|
| `C1_ISOLATED` | `0.4250 ± 0.0601` | `0.4250 ± 0.0601` `[0.350, 0.500]` | `0.3563 ± 0.0973` | `0.4969 ± 0.0898` | `0.2281 ± 0.0258` | `0` | `18,633` |
| `C2_TEXT_STRUCTURED_COMM` | `0.6250 ± 0.0442` | `0.2125 ± 0.0650` `[0.132, 0.293]` | `0.8531 ± 0.0442` | `0.0000 ± 0.0000` | `0.2350 ± 0.0159` | `176` | `23,049` |
| `C3_LEARNED_LATENT_COMM` | `0.6312 ± 0.0546` | `0.2125 ± 0.0650` `[0.132, 0.293]` | `0.8531 ± 0.0442` | `0.0000 ± 0.0000` | `0.2381 ± 0.0191` | `2,304` | `43,601` |
| `C4_TEMP_JOINT_INFERENCE` | `0.3531 ± 0.0442` | `0.2125 ± 0.0650` `[0.132, 0.293]` | `0.8531 ± 0.0442` | `0.0000 ± 0.0000` | `0.2737 ± 0.0159` | `2,304` | `18,633` |
| **`C5_TEMP_TEACHER_TRANSFER`** | **`0.5563 ± 0.0450`** | **`0.5563 ± 0.0450` `[0.500, 0.612]`** | **`0.8375 ± 0.0431`** | **`0.0188 ± 0.0217`** | **`0.3869 ± 0.0176`** | **`0`** | `18,633` |
| `C6_JOINT_PLASTICITY` | `0.6219 ± 0.0375` | `0.6125 ± 0.0546` `[0.545, 0.680]` | `0.3750 ± 0.0734` | `0.4781 ± 0.0789` | `0.2419 ± 0.0149` | `1,152` | `91,538` |
| **`C7_PERMANENT_GRAFT`** | **`0.5156 ± 0.0716`** | **`0.5156 ± 0.0716` `[0.427, 0.605]`** | **`0.8625 ± 0.0319`** | **`0.0063 ± 0.0140`** | **`0.3794 ± 0.0235`** | **`0`** | `21,444` |
| `B2_STANDALONE_DISTILLATION` | `0.5375 ± 0.0407` | `0.5375 ± 0.0407` `[0.487, 0.588]` | `0.8094 ± 0.0510` | `0.0437 ± 0.0261` | `0.3781 ± 0.0211` | `0` | `18,633` |
| `B1_MONOLITHIC_MATCHED` | `0.5188 ± 0.0363` | `0.5188 ± 0.0363` `[0.474, 0.564]` | `0.7406 ± 0.0568` | `0.1156 ± 0.0680` | `0.7388 ± 0.0329` | `0` | `245,088` |

---

## 2. Preregistered Paired Statistical Tests (`N = 5` Seeds, Holm-Bonferroni Adjusted)

| Hypothesis Comparison | Treatment Mean | Control Mean | Paired $\Delta$ (95% CI) | Cohen's $d_z$ | Raw $p$ ($t$-test) | Holm $p_{\text{adj}}$ | Significant ($\alpha=0.05$) |
|---|---|---|---|---|---|---|---|
| **H1a:** `C5_TeacherTransfer` vs `C4_TempTool` (post-disconnect) | `0.5563` | `0.2125` | **`+0.3438`** `[+0.265, +0.423]` | **`5.42`** | `0.00027` | **`0.00240`** | **Yes (`CANDIDATE BREAKTHROUGH` vs Tool Use)** |
| **H1b:** `C7_PermanentGraft` vs `C4_TempTool` (post-disconnect) | `0.5156` | `0.2125` | **`+0.3031`** `[+0.161, +0.446]` | **`2.64`** | `0.00409` | **`0.02866`** | **Yes** |
| **H1c:** `C5_TeacherTransfer` vs `C1_Isolated` | `0.5563` | `0.4250` | **`+0.1312`** `[+0.062, +0.201]` | **`2.35`** | `0.00630` | **`0.03781`** | **Yes** |
| **H2:** `C3_LearnedLatentComm` vs `C2_TextStructuredComm` | `0.6312` | `0.6250` | `+0.0063` `[-0.042, +0.055]` | `0.16` | `0.73902` | `1.00000` | No (Null) |
| **H3a:** `C5_TeacherTransfer` vs `B2_StandaloneDistillation` (synergy) | `0.5563` | `0.5375` | `+0.0188` `[-0.054, +0.092]` | `0.32` | `0.51522` | `1.00000` | No (Comparable) |
| **H3b:** `C5_TeacherTransfer` vs `B2_StandaloneDistillation` (retention) | `0.8375` | `0.8094` | `+0.0281` `[-0.004, +0.060]` | `1.10` | `0.07037` | `0.35187` | No (Positive trend, underpowered at $N=5$) |
| **H4a:** `6-MiniBrains (LearnedRouter)` vs `B1_MonolithicMatched` | `0.7369` | `0.7388` | `-0.0019` `[-0.038, +0.034]` | `-0.06` | `0.89437` | `1.00000` | No (Matched parity) |
| **H4b:** `LearnedRouter` vs `HandAuthoredRuleRouter` | `0.7369` | `0.5925` | **`+0.1444`** `[+0.087, +0.201]` | **`3.15`** | `0.00215` | **`0.01722`** | **Yes** |
| **H4c:** `SharedPlasticity` vs `IndependentSpecialistTraining` | `0.7369` | `0.7000` | `+0.0369` `[-0.031, +0.105]` | `0.67` | `0.21119` | `0.84474` | No |

---

## 3. Cooperative 6-Mini-Brain Ablations, Bidirectional Transfer & Delay Stability

### 3.1 Causal Contributions (`LOMO` & Message Shuffling)
- **Full 6-Mini-Brain Society (`LearnedRouter`, `245,895` params):** `0.7369 ± 0.0308` multi-task accuracy.
- **Message-Shuffled Counterfactual (`SHUFFLE_MSG`):** Collapses to **`0.1644 ± 0.0381`** ($\Delta = -0.5725$), confirming causal reliance on inter-brain latent exchange.
- **Leave-One-Module-Out (`LOMO`) Multi-Task Accuracy Drops:**
  - `code_math_reasoner`: `+0.0469 ± 0.0319`
  - `resource_regulator`: `+0.0437 ± 0.0136`
  - `sensory_integrator`: `+0.0200 ± 0.0047`
  - `episodic_memory`: `+0.0200 ± 0.0378`
  - `spatial_planner`: `+0.0194 ± 0.0163`
  - `predictive_world`: `+0.0050 ± 0.0065`
- **Degraded Input Noise (`σ = 0.45`):** Society `0.3856 ± 0.0223` vs `B1_MonolithicMatched` `0.4075 ± 0.0256`.

### 3.2 Bidirectional Cross-Architecture Transfer & Graft Controls
- **`Supermix -> SparseConnectome` (`synergy_composite`):** `0.2125 ± 0.0650` $\rightarrow$ **`0.5563 ± 0.0450`** (`+34.38%`).
- **`SparseConnectome -> Supermix` (`math_symbolic`):** `0.1281 ± 0.0920` $\rightarrow$ **`0.8406 ± 0.0557`** (`+71.25%`).
- **Permanent Graft Safety & Negative Controls (`7`-epoch early adaptation window):**
  - Zero-gain initial splice (`t=0`, `boundary_gate=0.0`): **`0.00000000` max logit deviation** across all 5 seeds; exact parent SHA-256 rollback verified `5/5`.
  - Post-adaptation negative controls: `aligned_donor = 0.4625 ± 0.0526`, `scrambled_donor = 0.4969 ± 0.0648`, `shuffled_modes = 0.4812 ± 0.0546`, `random_init_graft = 0.4813 ± 0.0578` (null alignment advantage once plastic graft + KD optimization opens the boundary gate).

### 3.3 Asynchronous / Delayed Signal Stability Sweep (`5`-Seed Mean)
| Delay Steps (with Jitter & Drop) | Connected Cooperative Acc | Post-Disconnect Host Acc | Max Host Latent Norm | Finite & Host Weights Intact |
|---|---|---|---|---|
| `0` steps | `0.4625` | `0.2125` | `17.938` | `True` (`5/5` seeds) |
| `1` step (`+1` jitter) | `0.4312` | `0.2125` | `19.118` | `True` (`5/5` seeds) |
| `3` steps (`+1` jitter) | `0.4531` | `0.2125` | `19.118` | `True` (`5/5` seeds) |
| `5` steps (`+1` jitter, `5%` drop) | `0.4031` | `0.2125` | `19.118` | `True` (`5/5` seeds) |
| `8` steps (`+1` jitter, `5%` drop) | `0.4187` | `0.2125` | `19.118` | `True` (`5/5` seeds) |

---

## 4. Hallucination, Disagreement & Shared-Memory Contamination (`N = 5` Seeds)

| Arbitration Strategy | Overall Epistemic Acc ($\uparrow$) | Answerable Acc ($\uparrow$) | Unanswerable Abstain Rate ($\uparrow$) | Adversarial False-Claim Adoption ($\downarrow$) | Novel Valid Hypothesis Acc ($\uparrow$) | Selective Risk ($\downarrow$) | ECE ($\downarrow$) |
|---|---|---|---|---|---|---|---|
| `M1_INDEPENDENT_CONFIDENCE` | `0.2938 ± 0.0427` | `0.448` | `0.000` | `0.720` | `0.440` | `0.706` | `0.594` |
| `M2_SIMPLE_MAJORITY` | `0.3344 ± 0.0363` | `0.509` | `0.000` | `0.080` | `0.340` | `0.666` | `0.435` |
| `M3_EVIDENCE_WEIGHTED` | `0.3438 ± 0.0352` | `0.524` | `0.000` | `0.100` | `0.380` | `0.656` | `0.187` |
| **`M4_LEARNED_UNCERTAINTY`** | **`0.6125 ± 0.0601`** | `0.438` | `0.945` | **`0.020`** | **`0.420`** | `0.567` | `0.366` |
| **`M5_CALIBRATED_ABSTENTION`** | **`0.6000 ± 0.0617`** | `0.391` | **`1.000`** | **`0.040`** | `0.280` | **`0.392`** | **`0.113`** |

- **Multi-Hop Error Propagation (`Hop 1 -> Hop 2 -> Hop 3`):** Unguarded confidence relay propagated false claims at **`[1.00, 1.00, 0.42]`**, whereas cross-checked evidence gating suppressed adoption to **`[0.08, 0.02, 0.02]`**.
- **Shared-Memory Contamination:** Unconditional confidence writes contaminated **`78.57%`** of queried shared memory slots (`naive_shared_contamination_rate = 0.7857`), whereas conflict quarantine + verification reduced persistent contamination to **`10.00%`** (`0.1000`).
- **Antipode Integration:** Exported `5` seed-specific JSONL files (`results/primary/antipode_negative_s101.jsonl`..`s505.jsonl`) with verified `reinforce_as_positive_truth = False` and round-trip `SONAPSE-MORPHOGENESIS` `TrainingExample` conversion.

---

## 5. Resource Cost Report & Completion Checklist

- **Smoke Run (`seed=[7]`):** `22.48 s` wall-clock (budget `30 s`).
- **Pilot Run (`seeds=[11, 29]`):** `107.51 s` wall-clock (budget `120 s`), `2` Antigravity review batches (`16` compact events total: `12` direct Antigravity decisions + `4` automated verifier controls; `0` paid API calls).
- **Primary Run (`seeds=[101, 202, 303, 404, 505]`):** `660.21 s` total wall-clock across 5 comprehensive multi-study seeds (`131.34 s` per seed; note `configs/experiment_budgets.json` initial `360 s` single-campaign estimate underestimated 5-seed sequential runtime by `1.83x`, documented transparently), `432.0 MB` peak OS RAM (`< 3,072 MB` cap), **`7.35 MB`** total disk storage across all checkpoints, logs, data, and figures (`< 60 MB` cap).

| Deliverable / Experiment Item | Status | Verification Artifact |
|---|---|---|
| Upstream repository & licence inspection (`14` repos) | **COMPLETED** | `research/PROVENANCE.md` |
| Interoperable 7-family module SDK + 4 adapters + Spectra/fallback | **COMPLETED** | `src/sonapse_symbiosis/`, `tests/test_protocols_and_adapters.py` |
| 9-stage temporary symbiosis lifecycle + security + delay sweep | **COMPLETED** | `src/sonapse_symbiosis/lifecycle/session.py`, `tests/test_lifecycle_and_security.py` |
| 6-mini-brain society + learned vs rule router + LOMO + sleep replay | **COMPLETED** | `src/sonapse_symbiosis/minibrains/society.py`, `results/figures/fig3_*.png` |
| Symbiotic teacher transfer (`C5`) & permanent grafting (`C7`) + rollback | **COMPLETED** | `src/sonapse_symbiosis/transfer/engine.py`, `checkpoints/primary/*.pt` |
| Licensed CC-BY-4.0 UniProt + sandboxed code + math + 3D spatial suite | **COMPLETED** | `data/cached/uniprot_reviewed_cc_by_4.json`, `src/sonapse_symbiosis/tasks/` |
| Hallucination, propagation, memory contamination & Antipode JSONL | **COMPLETED** | `results/primary/antipode_negative_s*.jsonl`, `results/figures/fig5_*.png` |
| Genuine direct Antigravity event-batch review (`val` + `sealed_test` check) | **COMPLETED** | `results/pilot/ai_review_summary.json`, `ai_review_heldout_check.json` |
| 6-panel visual observatory dashboard + CLI suite + `pytest` (`13/13` pass) | **COMPLETED** | `dashboard/index.html`, `dashboard/data_bundle.js`, `scripts/` |
| Population-wide multi-generation evolutionary consolidation | **DEFERRED BY DESIGN** | Deferred to `CORTEX-ECCNR` per Section 4 project brief |
| Multi-billion-parameter LLM weight grafting (e.g. Qwen-7B / BioMedLM) | **NOT STARTED / OUT OF SCOPE** | Excluded on CPU-only `19.2 GB` free-disk machine & OpenRAIL-M licence boundary |
