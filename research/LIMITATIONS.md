# Limitations, Negative Findings & Threats to Validity — SONAPSE-SYMBIOSIS

---

## 1. Documented Negative & Null Findings

1. **Latent Vector vs Discrete Structured Communication (`H2` — Null Difference at 8-Class Resolution):**
   - Continuous 16-bit `Spectra` latent vectors (`C3`: `0.6312 ± 0.0546`, `2,304 bits/item`) did not significantly outperform 4-slot $\times$ 8-symbol quantized structured messages (`C2`: `0.6250 ± 0.0442`, `176 bits/item`, $p_{\text{Holm}}=1.00$). When compositional sub-decisions are low-cardinality (`3` binary modality gates $\rightarrow 8$ composite classes), compact discrete messaging achieves near-equivalent accuracy at $13.1\times$ lower wire bandwidth. Continuous latent communication is expected to show clearer gains on high-dimensional continuous regression or fine-grained trajectory control rather than discrete classification.
2. **Symbiotic Transfer (`C5`) vs Standalone Offline Distillation (`B2`) (`H3` — Comparable Under Matched Replay):**
   - When cached teacher soft logits and light native replay are available offline (`B2`), standalone distillation achieved `0.5375 ± 0.0407` synergy accuracy and `0.8094 ± 0.0510` native retention, closely tracking `C5_TEMP_TEACHER_TRANSFER` (`0.5563 ± 0.0450` synergy, `0.8375 ± 0.0431` retention; retention Cohen's $d_z = 1.10$, raw $p = 0.070$, Holm $p = 0.352$). Thus, `C5`'s primary verified advantage is **architectural and operational** (acquiring competence online during bounded live interaction without pre-materializing offline teacher datasets, plus stronger EWC retention stability), rather than a statistically decisive accuracy margin over well-tuned offline KD at $N=5$ seeds.
3. **Distributed 6-Mini-Brain Society vs Matched Monolithic Network (`H4a` — Parity on Clean Multi-Task Accuracy):**
   - Under simultaneous clean access to all 5 training domains and matched parameter budgets (`245,895` vs `245,088` parameters), the 6-mini-brain society (`0.7369 ± 0.0308`) matched rather than exceeded `B1_MONOLITHIC_MATCHED` (`0.7388 ± 0.0329`, $p = 0.894$). Distributed specialization becomes necessary when capabilities originate in **pre-existing separate checkpoints** that cannot be retrained monolithically from scratch on pooled raw data.
4. **Donor Circuit Alignment vs Scrambled/Random Graft Controls Under Plastic Adaptation (`H5` — Null Warm-Start Advantage):**
   - Although Hungarian correlation alignment achieved mean unit-to-feature correlation `0.38–0.44` and zero-gain splicing guaranteed `0.0` initial perturbation, subsequent plastic gradient + KD adaptation (`7`–`22` epochs) allowed `scrambled_donor` (`0.4969`), `shuffled_modes` (`0.4812`), and `random_init_graft` (`0.4813`) to match `aligned_donor` (`0.4625`). Inherited internal weights only dominate when post-splice plasticity is tightly frozen or severely data-limited (`0`–`1` adaptation epochs).
5. **Over-Cautious Novelty Suppression Under Strict Calibrated Abstention (`M5`):**
   - `M5_CALIBRATED_ABSTENTION` achieved `100%` abstention on unanswerable/contradictory inputs and the lowest selective risk (`0.392`) and ECE (`0.113`), but reduced recall on valid out-of-scale novel compositional combinations (`0.280` vs `0.420` for `M4_LEARNED_UNCERTAINTY`). Strict support-gated thresholds trade away sensitivity to valid out-of-distribution hypotheses.
6. **Catastrophic Forgetting Under Unconstrained Joint Plasticity (`C6`):**
   - Bidirectional co-adaptation (`C6`) reached `0.6125` post-disconnect synergy accuracy but degraded native host `math_symbolic` accuracy from `0.8531` to `0.3750` (`-47.8%` forgetting), demonstrating that joint plasticity without strong asymmetric host anchoring destabilizes prior skills.

---

## 2. Statistical Power & Scale Limitations

- **Sample Size (`N = 5` Independent Seeds):** With $N=5$ paired replicates ($\text{df}=4$) and 9 Holm-Bonferroni family comparisons, two-sided $\alpha=0.05$ tests only have $\ge 80\%$ statistical power for large paired effect sizes ($d_z \gtrsim 2.1$ after multiplicity adjustment). Moderate effects such as `H3b` ($d_z = 1.10$, raw $p=0.070$) and `H4c` ($d_z = 0.67$, raw $p=0.211$) are explicitly marked **underpowered** rather than claimed as true nulls or confirmed effects.
- **Compact CPU Model Scale:** To execute full 9-arm training, grafting, LOMO ablations, delay sweeps, and epistemic benchmarks reproducibly on an 8-core Snapdragon X Plus laptop CPU (`19.2 GB` free disk, zero GPU/CUDA), individual connectomes used `N=96` sparse neurons (`~18.6K` parameters) and societies used `~245K` parameters over `48-D` structured observations. Findings establish **mechanistic and algorithmic properties at compact neural scale**; they do **not** establish scaling behaviour on billion-parameter foundation models or biological whole-brain connectomes.
- **Scientific Domain Scope:** The `CC-BY-4.0` UniProt benchmark (`data/cached/uniprot_reviewed_cc_by_4.json`) evaluates sequence-level physicochemical feature representations (Kyte-Doolittle hydropathy, pH 7.4 charge, secondary-structure propensity). It does **not** constitute a validated 3D protein folding, clinical, or pharmacological predictor.
- **Computational Regulatory States Only:** `BoundedRegulatoryState` (`fatigue`, `rest_drive`, `energy_budget`, `conflict_tension`) and `run_sleep_replay_cycle()` are strictly bounded $[0, 1]$ control heuristics; zero claims of biological sleep physiology or subjective affect are made.

---

## 3. Threats to Validity

- **Internal Validity:** Addressed via algebraically disjoint dataset seeds, disjoint UniProt accession pools across `train` / `val` / `sealed_test`, verified zero observation-hash leakage (`verify_zero_split_leakage`), SHA-256 checkpoint integrity verification, and strict restriction of hyperparameter/threshold/AI-review calibration to `val`.
- **Construct Validity:** `SynergyCompositeTask` enforces equal input access across all 9 arms (`48-D` observations), eliminating unfair partial-observability handicaps on monolithic or isolated baselines. However, mapping all tasks into a unified 8-way classification head compresses continuous control nuances.
- **External Validity:** Results on synthetic modular math, AST-sandboxed micro-functions, 3D octant routing, and compact UniProt windows may differ when transferred to autoregressive natural-language generation or high-dimensional visual streams.
