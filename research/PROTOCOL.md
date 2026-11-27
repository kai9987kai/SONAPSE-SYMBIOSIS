# Preregistered Research Protocol — SONAPSE-SYMBIOSIS

**Status:** Locked prior to pilot and primary experimental execution (`2026-11-27T13:36:00Z`)  
**Repository:** `SONAPSE-SYMBIOSIS` (`v0.1.0`)

---

## 1. Hardware Profile & Resource Budgets

Measured directly on the host machine prior to implementation:
- **CPU:** Qualcomm Snapdragon X Plus (8 cores / 8 logical processors @ 3.30 GHz, `ARM64` Windows 11)
- **RAM:** `15.61 GB` physical memory
- **Storage:** `19.20 GB` free on `C:` (strictly enforcing compact sparse checkpoints and `< 60 MB` total project artifact footprint)
- **Accelerators:** PyTorch `2.11.0+cpu` (`CUDA` unavailable; Qualcomm Adreno X1-45 GPU present without CUDA backend; CPU-first vectorized PyTorch + SciPy sparse implementation)
- **Micro-benchmark baseline:**
  - Dense forward pass (`32 x 128 -> 256 -> 128`): `0.233 ms/step`
  - Sparse CSR connectome step (`N=256, E=6,500, B=16`): `0.149 ms/step`

### Per-Tier Resource & Supervision Caps (`configs/experiment_budgets.json`)

| Tier | Independent Replicate Seeds | Epochs (Specialist / Symbiosis) | Wall-Clock Cap | RAM Cap | Storage Cap | Direct Antigravity AI Review Cap |
|---|---|---|---|---|---|---|
| **Smoke** | `1` (`[7]`) | `4 / 4` | `30 s` | `1.0 GB` | `10 MB` | `0` batches (automated pipeline check) |
| **Pilot** | `2` (`[11, 29]`) | `14 / 14` | `120 s` | `2.0 GB` | `25 MB` | Max `2` batches $\times \le 8$ events (`\le 16` events, validated on `val` only) |
| **Primary** | `5` (`[101, 202, 303, 404, 505]`) | `22 / 22` | `360 s` | `3.0 GB` | `60 MB` | Frozen policy/hyperparameters from pilot; **zero** interventions on sealed test |

---

## 2. Preregistered Hypotheses

- **H1 (Durable Competence Extension vs External Tool Use — Primary Claim):** A host connectome trained with a temporarily attached specialist teacher via symbiotic latent/modal alignment + EWC retention (`C5_TEMP_TEACHER_TRANSFER`) or aligned structural sub-circuit grafting (`C7_PERMANENT_GRAFT`) achieves significantly higher post-disconnection accuracy on the sealed `SynergyCompositeTask` and target specialist domains than both isolated host training (`C1_ISOLATED`) and disconnected inference-only symbiosis (`C4_TEMP_JOINT_INFERENCE` after detachment), while preserving $\ge 95\%$ of native host competence (forgetting $\le 0.05$).
- **H2 (Latent/Spectra Communication vs Discrete Text/Structured Messaging):** Under matched step budgets, learned continuous latent/Spectra vector adapters (`C3_LEARNED_LATENT_COMM`) outperform quantized discrete text/structured message passing (`C2_TEXT_STRUCTURED_COMM`) on continuous multi-domain integration tasks, at a measured wire-bit trade-off.
- **H3 (Symbiotic Modal/Activity Transfer vs Standalone Offline Distillation):** Under matched teacher query budgets and identical host parameter capacity, interactive symbiotic transfer (`C5_TEMP_TEACHER_TRANSFER`) and aligned circuit grafting (`C7_PERMANENT_GRAFT`) match or exceed standalone offline soft-target distillation (`B2_STANDALONE_DISTILLATION`); if offline distillation performs comparably on specific domains, this will be reported transparently as a boundary condition rather than suppressed.
- **H4 (Distributed Cooperative Mini-Brains vs Matched Monolithic Network):** On compositional multi-specialist tasks (`SynergyCompositeTask`) and module-degradation stress tests, a 6-mini-brain society with a learned uncertainty-aware router outperforms a single monolithic network (`B1_MONOLITHIC_MATCHED`) of matched total parameter count and training exposure, and outperforms hand-authored rule routing.
- **H5 (Alignment & Inherited Weights in Permanent Grafting):** Aligned donor sub-circuit grafting (`C7_PERMANENT_GRAFT`) outperforms negative graft controls (`scrambled_donor` unit permutation, `shuffled_modes` Laplacian mode permutation, and `random_init_graft` matched extra capacity) under identical post-graft adaptation steps, while guaranteeing exact bit-for-bit parent rollback.
- **H6 (Epistemic Arbitration & Shared-Memory Contamination):** When a peer module emits high-confidence false claims (`ADVERSARIAL_FALSE_CLAIM`) or faces unanswerable/contradictory inputs, naive `INDEPENDENT_CONFIDENCE` and unquarantined shared memory suffer persistent error propagation and memory contamination, whereas `EVIDENCE_WEIGHTED` + `CALIBRATED_ABSTENTION` arbitration with provenance quarantine reduces accepted hallucinations and calibrated selective risk.

---

## 3. Experimental Conditions & Matched Controls

All 9 arms receive **identical task inputs** (including full multi-domain observations on `SynergyCompositeTask`), seed-paired initialization where applicable, and tracked FLOPs / parameter / wire-bit / supervision accounting:

1. `C1_ISOLATED`: Host connectome operating alone without peer attachment (trained on host native curriculum + standard target exposure baseline).
2. `C2_TEXT_STRUCTURED_COMM`: Host + specialists exchanging discrete token/structured messages via `StructuredMessageAdapter` (8-bit discrete symbol frames).
3. `C3_LEARNED_LATENT_COMM`: Host + specialists exchanging continuous typed `SpectraSignalPacket` vectors via trained `LearnedLatentAdapter` (with permutation-scrambled neuron ordering between independent modules to verify zero ID-equivalence assumption).
4. `C4_TEMP_JOINT_INFERENCE`: Symbiotic session under `INFERENCE_ONLY` permission; evaluated **both while connected** (`C4_connected`) and **immediately after disconnection** (`C4_disconnected`).
5. `C5_TEMP_TEACHER_TRANSFER`: Temporary symbiotic teacher under `ADAPTER_TRAINING` + host synaptic consolidation (combining behavioral demonstrations, temperature-scaled soft targets, latent cosine alignment, normalized-Laplacian modal guidance, and EWC + replay retention); evaluated **after complete teacher disconnection** (`C5_disconnected`).
6. `C6_JOINT_PLASTICITY`: Bidirectional co-adaptation of host and specialist under `JOINT_PLASTICITY` permission with anti-domination gain caps and anchor regularization; evaluated both connected and disconnected.
7. `C7_PERMANENT_GRAFT`: Extraction of a compact (`k=24` unit) donor sub-circuit, stimulus-response correspondence + Laplacian alignment, exact valid internal weight inheritance, zero-gain boundary splice initialization, and bounded adaptation; evaluated standalone post-splice with bit-exact parent rollback verification.
8. `B1_MONOLITHIC_MATCHED`: Single unified network matched to the aggregate parameter count and total gradient updates of the cooperative system, trained directly on all domains simultaneously.
9. `B2_STANDALONE_DISTILLATION`: Offline knowledge distillation from cached teacher logits (`T=2.0`) into the exact same host architecture using identical supervision episode counts, without symbiotic state calibration or Laplacian modal guidance.

---

## 4. Statistical Analysis & Anti-Leakage Rules

- **Independent Replicate Unit:** Each random seed (`n = 5` in primary: `[101, 202, 303, 404, 505]`) constitutes **one** independent replicate (`N=5`), never inflating sample size across episodes or test items.
- **Primary Comparison (Preregistered):** Paired comparison of post-disconnection multi-task + synergy composite accuracy between `C5_TEMP_TEACHER_TRANSFER` (and `C7_PERMANENT_GRAFT`) vs `C4_TEMP_JOINT_INFERENCE (disconnected)` and `B2_STANDALONE_DISTILLATION`, reporting mean $\pm$ SD, 95% $t$-distribution / bootstrap confidence intervals, paired two-sided $t$-test $p$-values, paired Cohen's $d_z$, and Holm-Bonferroni multiplicity adjustment across primary family comparisons. Sample size limitation (`N=5` seeds provides 80% power only for large paired effects $d_z \gtrsim 1.68$ at $\alpha=0.05$) will be explicitly noted alongside any non-significant small differences.
- **Strict Sealed Test Separation:** Dataset seeds for `train` (`offset + 1000`), `val` (`offset + 2000`), and `sealed_test` (`offset + 3000`) are algebraically disjoint and verified for zero item hash overlap. Router training, adapter calibration, EWC Fisher estimation, and direct Antigravity AI batch reviews operate strictly on `train` / `val`. `sealed_test` is evaluated once per frozen checkpoint during final reporting.

---

## 5. Verified Primary Literature References

All citations verified via arXiv and Crossref metadata APIs on `2026-11-27`:

1. **Hinton, G., Vinyals, O., & Dean, J. (2015).** *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531v1. https://arxiv.org/abs/1503.02531
2. **Kirkpatrick, J., et al. (2017).** *Overcoming catastrophic forgetting in neural networks.* Proceedings of the National Academy of Sciences (PNAS), 114(13), 3521–3526. DOI: `10.1073/pnas.1611835114`
3. **Li, Z., & Hoiem, D. (2017).** *Learning without Forgetting.* arXiv:1606.09282v3 (IEEE TPAMI). https://arxiv.org/abs/1606.09282
4. **Ainsworth, S. K., Hayase, J., & Srinivasa, S. (2023).** *Git Re-Basin: Merging Models modulo Permutation Symmetries.* ICLR 2023, arXiv:2209.04836v6. https://arxiv.org/abs/2209.04836
5. **Bansal, Y., Nakkiran, P., & Barak, B. (2021).** *Revisiting Model Stitching to Compare Neural Representations.* NeurIPS 2021, arXiv:2106.07682v1. https://arxiv.org/abs/2106.07682
6. **Shazeer, N., et al. (2017).** *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR 2017, arXiv:1701.06538v1. https://arxiv.org/abs/1701.06538
7. **Sukhbaatar, S., Szlam, A., & Fergus, R. (2016).** *Learning Multiagent Communication with Backpropagation.* NeurIPS 2016, arXiv:1605.07736v2. https://arxiv.org/abs/1605.07736
8. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017, arXiv:1706.04599v2. https://arxiv.org/abs/1706.04599
9. **Geifman, Y., & El-Yaniv, R. (2017).** *Selective Classification for Deep Neural Networks.* NeurIPS 2017, arXiv:1705.08500v2. https://arxiv.org/abs/1705.08500
10. **Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2023).** *Improving Factuality and Reasoning in Language Models through Multiagent Debate.* ICML 2024, arXiv:2305.14325v1. https://arxiv.org/abs/2305.14325
11. **Winding, M., et al. (2023).** *The connectome of an insect brain.* Science, 379(6636), eadd9330. DOI: `10.1126/science.add9330`
12. **Dorkenwald, S., et al. (2024).** *Neuronal wiring diagram of an adult brain.* Nature, 634, 124–138. DOI: `10.1038/s41586-024-07558-y`
