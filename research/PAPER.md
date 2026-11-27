# Cooperative Connectomes, Temporary Symbiosis, and Durable Cross-Model Knowledge Transfer

**Authors:** SONAPSE-SYMBIOSIS Research Engineering Suite (with disclosed Antigravity AI Engineering & Bounded Event-Batch Supervision)  
**Version:** `0.1.0` (`2026-11-27`) · **Licence:** `Apache-2.0`

---

## Abstract

When heterogeneous neural architectures—such as sparse Dale's-law recurrent connectomes and conventional Sparse-MoE networks—cooperate on tasks that no single specialist can solve alone, a central scientific question arises: *does attaching a peer model merely act as a transient external tool whose benefits vanish upon disconnection, or can controlled temporary symbiosis and circuit grafting become a durable extension of the host's own competence without destroying native skills?* We present **SONAPSE-SYMBIOSIS**, a standalone, CPU-reproducible research platform implementing (1) a typed capability-card and permission-guarded interface across seven cognitive module families with `SONAPSE-SPECTRA`-compatible signed signal packets and fallback framing; (2) a nine-stage connection lifecycle (`DISCOVER` through `RESTORE_EVALUATE`) with cryptographic checkpoint verification; (3) a six-mini-brain cooperative society with learned uncertainty-aware routing, provenance-tracked shared memory, and bounded computational rest/replay cycles; (4) online symbiotic teacher transfer and zero-gain sub-circuit grafting with diagonal Elastic Weight Consolidation (EWC) and native replay; and (5) a six-regime epistemic hallucination, multi-hop error-propagation, and `SUPERMIX-ANTIPODE` negative-experience benchmark. Across $N=5$ preregistered paired seeds on a sealed cross-domain composite benchmark combining modular mathematics, AST-sandboxed code verification, 3D spatial hazard routing, and `CC-BY-4.0` reviewed UniProt sequence representations, inference-only symbiosis (`C4`) boosts accuracy while attached (`0.353`) but collapses immediately upon disconnection (`0.213 ± 0.065`). In contrast, temporary teacher transfer (`C5`) retains **`0.556 ± 0.045`** post-disconnection accuracy ($\Delta = +0.344$, Cohen's $d_z = 5.42$, Holm-adjusted $p = 0.0024$) while preserving `83.8%` of native host skill, and permanent zero-gain circuit grafting (`C7`) retains **`0.516 ± 0.072`** post-disconnection ($d_z = 2.64$, $p_{\text{Holm}} = 0.0287$) with `86.3%` native retention and exact bit-for-bit parent rollback. We equally report four negative and boundary findings: discrete structured messages (`176` bits) match continuous latent vectors (`2,304` bits) on 8-class compositional gates; standalone offline distillation (`B2`, `0.538`) is statistically comparable to online symbiotic transfer (`C5`) when cached teacher logits and replay are available; a matched-parameter monolithic network (`B1`, `0.739`) matches the six-mini-brain society (`0.737`) under pooled clean training; and post-graft gradient adaptation erases initial donor-alignment advantages over random-initialized graft slots. Finally, cross-checked evidence-gated arbitration (`M4`/`M5`) cuts three-hop hallucination propagation from `100%` to `2%–8%` and reduces persistent shared-memory contamination from `78.6%` to `10.0%`.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    subgraph Specialists["Independent Specialist & Donor Architectures"]
        SM["Code/Math Specialist\n(Supermix Sparse-MoE)"]
        SS["Spatial 3D Specialist\n(Supermix Sparse-MoE)"]
        SP["Sensory/Protein Specialist\n(CC-BY-4.0 UniProt Features)"]
        WM["Predictive World & Memory\n(Poseidon GRU / Episodic Slots)"]
    end

    subgraph Bridge["Permission-Guarded Symbiosis & Spectra Bus"]
        LC["9-Stage Lifecycle Controller\nDISCOVER -> SNAPSHOT -> CONNECT -> DISCONNECT"]
        AD["Adapters: Discrete / Latent / Spike /\nNormalized-Laplacian Modal Bridge"]
        DQ["Async Delay & Hop-Guard Queue\n(SHA-256 Checksum + Bit/pJ Accounting)"]
    end

    subgraph Host["Host Sparse Connectome (N=96, Sparse COO/CSR)"]
        PR["Private Recurrent State\n(v_soma, v_dend, adaptation_w) [SEALED]"]
        SH["Shared Port State\n(64-D Latent, Uncertainty, Signed Currents)"]
        GC["Zero-Gain Graft Slot (k=24)\n(Exact Parent Rollback Verified)"]
        EWC["Normalized EWC Anchor + Native Replay"]
    end

    subgraph Epistemic["Epistemic Arbitration & Antipode Quarantine"]
        ARB["M1..M5 Arbitrators\n(Calibrated Abstention & Outlier Gate)"]
        KP["Provenance Knowledge Pool\n(Independent / Shared / Quarantined)"]
        ANT["Antipode Negative-Experience JSONL\n(reinforce_as_positive_truth = False)"]
    end

    SM & SS & SP & WM --> AD --> DQ --> LC
    LC --> SH
    PR <--> SH
    GC --> SH
    EWC -. protects .-> PR
    SH --> ARB --> KP
    ARB --> ANT
```

---

## 2. Related Work

Cross-model cooperation and persistent skill acquisition span five primary research threads:
1. **Knowledge Distillation & Continual Retention:** Temperature-scaled soft-target distillation transfers dark knowledge from teacher ensembles into compact students (Hinton et al., 2015, `arXiv:1503.02531v1`), while Learning without Forgetting (Li & Hoiem, 2017, `arXiv:1606.09282v3`) and Elastic Weight Consolidation (Kirkpatrick et al., 2017, `DOI:10.1073/pnas.1611835114`) constrain parameter drift along high-Fisher directions of prior tasks.
2. **Model Stitching, Permutation Alignment & Sparse Experts:** Model stitching demonstrates that internal representations of independently trained networks can be bridged by lightweight linear/residual adapters (Bansal et al., 2021, `arXiv:2106.07682v1`), while Git Re-Basin formalizes permutation-symmetry matching across neurons prior to weight merging (Ainsworth et al., 2023, `arXiv:2209.04836v6`). Sparsely-gated Mixture-of-Experts layers route inputs across specialized subnetworks under load-balancing regularizers (Shazeer et al., 2017, `arXiv:1701.06538v1`).
3. **Learned Multi-Agent Communication & Debate:** Differentiable continuous communication buses enable cooperating agents to synthesize distributed observations (Sukhbaatar et al., 2016, `arXiv:1605.07736v2`), and multi-agent cross-examination reduces factual hallucinations compared to single-model decoding (Du et al., 2023, `arXiv:2305.14325v1`).
4. **Calibration & Selective Prediction:** Modern neural networks exhibit miscalibrated raw confidence curable via post-hoc temperature scaling (Guo et al., 2017, `arXiv:1706.04599v2`), enabling selective classification with calibrated abstention bounds (Geifman & El-Yaniv, 2017, `arXiv:1705.08500v2`).
5. **Connectome-Constrained Neural Architectures:** Empirical connectome reconstructions in larval and adult *Drosophila* (Winding et al., 2023, `DOI:10.1126/science.add9330`; Dorkenwald et al., 2024, `DOI:10.1038/s41586-024-07558-y`) motivate sparse, sign-constrained (Dale's law) recurrent graph topologies explored computationally in upstream `Sonapse-LAB`, `SONAPSE-SPECTRA`, `SONAPSE-MORPHOGENESIS`, and `Supermix-Aether`.

---

## 3. Hypotheses

Prior to pilot and primary runs (`research/PROTOCOL.md`), six hypotheses were preregistered:
- **H1 (Primary Claim — Durable Extension vs Tool Use):** Post-disconnection performance of `C5_TEMP_TEACHER_TRANSFER` and `C7_PERMANENT_GRAFT` exceeds disconnected inference-only tool use (`C4`) and isolated learning (`C1`) while retaining native host skill.
- **H2 (Latent vs Discrete Communication):** Continuous `Spectra` latent vectors (`C3`) outperform discrete quantized structured messages (`C2`) under matched step budgets.
- **H3 (Online Symbiotic Transfer vs Offline KD):** Interactive symbiotic transfer (`C5`) matches or exceeds standalone offline distillation (`B2`) under matched teacher queries.
- **H4 (Distributed Mini-Brains vs Monolithic & Rule Routing):** A 6-mini-brain society with a learned router outperforms hand-authored rule routing and matches/exceeds a parameter-matched monolithic baseline (`B1`).
- **H5 (Circuit Alignment vs Negative Graft Controls):** Hungarian/Laplacian-aligned donor sub-circuits outperform `scrambled_donor`, `shuffled_modes`, and `random_init_graft` controls while guaranteeing zero-gain $t=0$ splicing and exact parent rollback.
- **H6 (Epistemic Cross-Checking & Quarantine):** Evidence-weighted and calibrated-abstention arbitration (`M4`/`M5`) suppress multi-hop error propagation and shared-memory contamination relative to naive confidence selection (`M1`).

---

## 4. Methods, Datasets & Controls

### 4.1 Interoperable Module Contract & Lifecycle Security
Every `CognitiveModule` exposes a `ModuleManifest` declaring port shapes, representation (`DISCRETE_TOKENS`, `LATENT_VECTOR`, `SPIKE_EVENT_STREAM`, `STRUCTURED_MESSAGE`), clock cadence, uncertainty head, parameter/FLOP/wire-bit costs, and strict state partitioning (`private_recurrent_keys` vs `shared_port_keys`). `SparseConnectomeModule` steps $N=96$ Dale's-law neurons (`80%` excitatory, `20%` inhibitory, `1,474` sparse directed edges) using $O(E)$ scatter-add operations without dense $N \times N$ matrices, sealing somatic/dendritic membrane states (`v_soma`, `v_dend`, `adaptation_w`) inside `_private_recurrent_state`.

`SymbiosisSessionController` enforces nine sequential states: `DISCOVER -> NEGOTIATE -> SNAPSHOT -> CONNECT -> CALIBRATE -> INTERACT -> TRANSFER -> DISCONNECT -> RESTORE_EVALUATE`. Under `INFERENCE_ONLY`, `READ_ONLY_MEMORY`, and `ADAPTER_TRAINING`, SHA-256 digests of `state_dict()` are verified before and after interaction; any unauthorized weight mutation or episodic write raises `SymbiosisSecurityError`. Upon `DISCONNECT`, all external adapter references and `AsyncPacketDelayQueue` buffers are destroyed.

### 4.2 Verified Multi-Domain Task Suite & Anti-Leakage Controls
All comparison arms receive identical `48-D` observations and predict `8` verified classes across five tasks (`160` train, `48` validation, `64` sealed test items per domain per seed):
1. **`math_symbolic` (Host Native Skill):** Quadratic and linear algebraic sign invariants in slots `[0:16]`.
2. **`code_sandbox`:** Eight algorithmic Python micro-functions verified via `SafeCodeSandboxVerifier` (an AST-whitelisted evaluator blocking imports, attributes, dunders, and I/O).
3. **`spatial_3d_sensory`:** 3D target/hazard/delayed-cue geometry in slots `[16:32]`.
4. **`protein_representation`:** Real reviewed `CC-BY-4.0` protein sequences from UniProtKB (`release=2026_04`, `48` entries across *H. sapiens*, *D. melanogaster*, and *E. coli*, `15.6 KB` cached in `data/cached/uniprot_reviewed_cc_by_4.json`) partitioned into **disjoint UniProt accessions** across `train`, `val`, and `sealed_test` to prevent sequence homology leakage.
5. **`synergy_composite`:** Tri-modal mission combining a math gate $g_m \in \{0,1\}$, 3D spatial corridor $g_s \in \{0,1\}$, and biophysical polarity $g_p \in \{0,1\}$ into $y = 4g_m + 2g_s + g_p \in \{0,\dots,7\}$. Single domain specialists achieve only `0.153`–`0.209` solo accuracy, whereas every comparison arm receives the full `48-D` input.

### 4.3 Transfer, Zero-Gain Grafting & Statistical Protocol
- **Online Symbiotic Transfer (`C5`):** Combines ground-truth demonstrations, temperature-scaled soft targets ($T=2.0$), reverse latent alignment heads (discarded at disconnect so standalone inference requires zero external modules), normalized-Laplacian modal guidance (`ModalLaplacianBridge`), native replay, and parameter-normalized diagonal EWC.
- **Permanent Grafting (`C7`):** Computes standardized stimulus-response cross-correlations between donor and host units, solves Hungarian assignment (`linear_sum_assignment`), splices three `8`-unit (`k=24` total) `GraftCircuitModule` blocks with `boundary_gate = 0.0` (guaranteeing exact zero perturbation at $t=0$), and adapts under EWC protection while archiving immutable parent checkpoints.
- **Statistical Analysis:** Each primary seed (`[101, 202, 303, 404, 505]`, $N=5$) is one independent replicate. Paired two-sided $t$-tests, Wilcoxon signed-rank tests, 95% confidence intervals, paired Cohen's $d_z$, and step-down Holm-Bonferroni corrections are computed across the nine preregistered comparisons.

---

## 5. Measured Experimental Results

### 5.1 Durable Competence Extension vs External Tool Use (`C1`–`C7`, `B1`, `B2`)
![Connected vs Disconnected Synergy Accuracy](../results/figures/fig1_connected_vs_disconnected.png)

Across the 5 sealed-test replicates (`research/RESULTS.md` Table 1):
- **External Cooperation Drops to Baseline Upon Detachment:** `C2_TEXT_STRUCTURED_COMM` (`0.625 -> 0.213`), `C3_LEARNED_LATENT_COMM` (`0.631 -> 0.213`), and `C4_TEMP_JOINT_INFERENCE` (`0.353 -> 0.213`) improve accuracy only while specialists remain attached, reverting to the pre-symbiosis host baseline (`0.213 ± 0.065`) immediately after `DISCONNECT` (`100%` SHA-256 host weight invariance verified).
- **Durable Post-Disconnect Competence (`H1` Confirmed):** `C5_TEMP_TEACHER_TRANSFER` achieves **`0.556 ± 0.045`** standalone post-disconnect accuracy ($\Delta = +0.344$ over disconnected `C4`, $d_z = 5.42$, $p_{\text{Holm}} = 0.0024$; $\Delta = +0.131$ over `C1_ISOLATED`, $d_z = 2.35$, $p_{\text{Holm}} = 0.0378$) while retaining **`0.838 ± 0.043`** native `math_symbolic` accuracy (forgetting `0.019` vs `0.497` in `C1_ISOLATED`). `C7_PERMANENT_GRAFT` achieves **`0.516 ± 0.072`** post-disconnect ($d_z = 2.64$, $p_{\text{Holm}} = 0.0287$) with **`0.863 ± 0.032`** native retention (`0.000` max logit shift at $t=0$ splice; `5/5` bit-exact parent rollbacks).
- **Bidirectional Cross-Architecture Transfer:** Symbiotic transfer operated effectively in both directions: `Supermix -> SparseConnectome` improved synergy accuracy from `0.213` to `0.556` (`+34.4%`), and `SparseConnectome -> Supermix` improved math accuracy from `0.128` to `0.841` (`+71.3%`).
- **Asynchronous Signal Resilience:** Across packet delays of `0, 1, 3, 5, 8` steps with jitter and `5%` packet loss (`results/figures/fig4_graft_controls_and_delay_sweep.png`), host dynamics remained strictly bounded (`max_latent_norm <= 19.12`, zero NaNs, `5/5` weight hashes intact), with connected accuracy degrading gracefully from `0.463` (`0` delay) to `0.419` (`8`-step delay).

### 5.2 Cooperative Mini-Brains, Learned Routing & Causal Ablations
![Mini-Brain Society and Causal LOMO](../results/figures/fig3_minibrains_and_causal_lomo.png)

- **Learned vs Hand-Authored Routing (`H4b` Confirmed):** `LearnedNeuralRouter` (`0.737 ± 0.031` 5-domain accuracy) outperformed `RuleBasedRouter` (`0.593 ± 0.029`) by **`+0.144`** ($d_z = 3.15$, $p_{\text{Holm}} = 0.0172$).
- **Causal Verification:** Shuffling inter-brain latent messages (`SHUFFLE_MSG`) collapsed accuracy from `0.737` to **`0.164 ± 0.038`** (`-57.3%`), and Leave-One-Module-Out (`LOMO`) ablations showed positive causal contributions across all six brains (`code_math_reasoner: +0.047`, `resource_regulator: +0.044`, `sensory_integrator: +0.020`, `episodic_memory: +0.020`, `spatial_planner: +0.019`, `predictive_world: +0.005`).

### 5.3 Hallucination Propagation, Shared-Memory Contamination & Antipode Export
![Epistemic Arbitration and Multi-Hop Propagation](../results/figures/fig5_hallucination_arbitration.png)

- **Arbitration Comparison (`H6` Confirmed):** Under adversarial false-claim injection (`confidence = 0.972`), naive `M1_INDEPENDENT_CONFIDENCE` adopted the hallucination `72.0%` of the time (`overall_exact_acc = 0.294`, `ECE = 0.594`). `M4_LEARNED_UNCERTAINTY` (`overall_exact_acc = 0.613 ± 0.060`, `false_adopt = 0.020`) and `M5_CALIBRATED_ABSTENTION` (`overall_exact_acc = 0.600 ± 0.062`, `abstain = 1.000`, `false_adopt = 0.040`, `selective_risk = 0.392`, `ECE = 0.113`) more than doubled epistemic accuracy.
- **Network Propagation & Memory Contamination:** Cross-checked evidence gating reduced 3-hop false-claim propagation from `[1.00, 1.00, 0.42]` to **`[0.08, 0.02, 0.02]`**, and provenance-quarantined memory cut persistent shared-slot contamination from **`78.6%` to `10.0%`**. Retained errors were exported with full provenance to `results/primary/antipode_negative_s*.jsonl`.

---

## 6. Negative Results, Limitations & Threats to Validity

1. **Null Advantage of Continuous Latent over Discrete Messaging on 8-Class Gates (`H2`):** `C3` (`0.631`) did not beat `C2` (`0.625`, $p_{\text{Holm}}=1.00$), showing `176`-bit structured symbol frames suffice when target task cardinality is low.
2. **Parity with Offline Distillation (`B2`) and Matched Monolithic (`B1`) (`H3a`, `H4a`):** Standalone offline KD (`B2`: `0.538` synergy, `0.809` retention) performed within statistical noise of online `C5` (`0.556` synergy, `0.838` retention; retention $d_z=1.10$, $p_{\text{Holm}}=0.352$), and `B1_MONOLITHIC_MATCHED` (`0.739`) matched the 6-mini-brain society (`0.737`) when all training domains were simultaneously available.
3. **Null Inherited-Weight Advantage Under Plastic Graft Adaptation (`H5`):** Post-graft gradient + KD updates equalized `aligned_donor` (`0.463`) and negative controls (`0.481`–`0.497`), showing alignment matters primarily before or without extensive post-splice plasticity.
4. **Over-Cautious Novelty Filtering in `M5`:** `M5`'s strict support threshold reduced recall on scaled valid novel combinations (`0.280` vs `0.420` in `M4`).
5. **Forgetting in Unconstrained Co-Plasticity (`C6`):** `C6` achieved `0.613` synergy accuracy but lost `47.8%` of native host accuracy (`0.853 -> 0.375`).
6. **Power & Scale:** $N=5$ seeds underpowers moderate effects ($d_z \approx 0.6$–$1.2$), and compact CPU connectomes (`N=96` neurons) do not establish behaviour at foundation-model or biological fly-brain scale (`research/LIMITATIONS.md`).

---

## 7. Reproducibility & Recommended Next Research Experiment

All experiments run deterministically offline on CPU (`requirements-lock.txt`):
```powershell
python -m pytest -v
python scripts/run_smoke.py
python scripts/run_pilot.py
python scripts/review_events.py --decisions-file results/pilot/antigravity_decisions.json
python scripts/run_primary.py
python scripts/generate_report_and_plots.py
```

**Recommended Next Experiment (with Resource Estimate):** To resolve the underpowered retention delta between online symbiotic transfer (`C5`) and offline KD (`B2`, observed $d_z = 1.10$) AND test whether `H2` (continuous `Spectra` latents vs discrete tokens) separates on **continuous 3D trajectory regression** (`R^6` continuous motor torques rather than 8-way classification) with **frozen-internal-weight grafts** (`H5`), run a $N = 20$ paired-seed expansion (`seeds = 1001..1020`, providing $>95\%$ power at $d_z = 0.90$) at $N = 512$ sparse connectome neurons. Estimated CPU cost on Snapdragon X Plus: `~20 seeds × 4.5 min = ~90 minutes` wall-clock, `< 800 MB` RAM, `< 45 MB` disk, `$0` cloud cost.

---

## 8. AI Assistance Disclosure

This repository, codebase, test suite, and manuscript were engineered with **Antigravity** (Google DeepMind agentic engineering assistant). During the pilot phase (`seeds=[11, 29]`), Antigravity also acted as the bounded direct event-batch supervisor (`reviewer_kind="antigravity_direct_session"`, `12` events reviewed across `2` batches; `4` events logged separately as `"automated_verifier"` controls in `results/pilot/ai_intervention_journal.jsonl`), diagnosing mode-collapse in `predictive_world` (Seed 11) and stale memory bias in `episodic_memory` (Seed 29). Interventions were validated exclusively on `val` (`+18.75%` and `+8.33%` `val` gains; `+0.00%` and `+3.12%` on unseen `sealed_test`), and zero AI interventions were applied during the 5-seed primary campaign. All experimental metrics are genuine code execution measurements.
