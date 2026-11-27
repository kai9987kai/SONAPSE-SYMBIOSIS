# Hypothesis Backlog, Experiment Ledger, Model Cards & Intervention Log

**Project:** `SONAPSE-SYMBIOSIS` (`v0.1.0`)  
**Hardware:** Qualcomm Snapdragon X Plus (8-core ARM64 @ 3.30 GHz), 15.61 GB RAM, Windows 11, Python `3.12.10`, PyTorch `2.11.0+cpu`

---

## 1. Hypothesis Backlog & Outcome Registry

| ID | Preregistered Hypothesis | Primary Metric | Outcome Status | Empirical Verdict (`N=5` Primary Seeds) |
|---|---|---|---|---|
| **H1** | Symbiotic teacher transfer (`C5`) and permanent aligned grafting (`C7`) create durable post-disconnection competence exceeding disconnected external tool use (`C4`) and isolated learning (`C1`) while retaining native skill. | Post-disconnect `synergy_composite` accuracy & `math_symbolic` retention | **CONFIRMED** | `C5` (`0.556 ± 0.045`, $p_{\text{Holm}}=0.0024$, $d_z=5.42$) and `C7` (`0.516 ± 0.072`, $p_{\text{Holm}}=0.0287$, $d_z=2.64$) beat disconnected `C4` (`0.212 ± 0.065`) with native retention `0.838` (`C5`) and `0.863` (`C7`) vs `0.356` (`C1`). |
| **H2** | Continuous learned latent/Spectra vectors (`C3`) outperform discrete text/structured messages (`C2`) at matched step budgets. | Connected `synergy_composite` accuracy vs wire bits | **NULL / NEGATIVE** | `C3` (`0.631`, `2,304 bits`) vs `C2` (`0.625`, `176 bits`): $\Delta = +0.0063$, $p_{\text{Holm}}=1.00$. Discrete 4-slot $\times$ 8-symbol structured messages suffice for 8-class compositional gates at $13.1\times$ lower wire cost. |
| **H3** | Interactive symbiotic transfer (`C5`) outperforms standalone offline KD (`B2`) at matched supervision steps. | Post-disconnect synergy & native retention | **INCONCLUSIVE / TREND ONLY** | `C5` edged out `B2` slightly on synergy (`0.556` vs `0.537`, $p_{\text{Holm}}=1.00$) and native retention (`0.838` vs `0.809`, $d_z=1.10$, $p_{\text{raw}}=0.070$, $p_{\text{Holm}}=0.352$); underpowered at $N=5$ for small deltas. |
| **H4** | 6-mini-brain society with learned routing outperforms hand-authored rule routing and matched monolithic network (`B1`). | 5-domain `multitask_acc` | **PARTIALLY CONFIRMED** | Learned router strongly beats hand-authored rule router (`0.737` vs `0.593`, $\Delta=+0.1444$, $p_{\text{Holm}}=0.0172$, $d_z=3.15$), while matching `B1_MONOLITHIC_MATCHED` (`0.737` vs `0.739`, $p=0.894$). |
| **H5** | Hungarian/Laplacian donor weight alignment in `C7` beats scrambled/shuffled/random graft controls under post-graft adaptation. | Early post-graft `synergy_composite` accuracy & parent rollback | **NULL ON ACCURACY / VERIFIED ON SAFETY** | Zero-gain $t=0$ splicing (`max_diff = 0.0`) and bit-exact parent rollback (`5/5` seeds) verified; however, post-graft gradient+KD adaptation equalized `aligned` (`0.463`), `scrambled` (`0.497`), `shuffled` (`0.481`), and `random_init` (`0.481`). |
| **H6** | Cross-checked evidence-weighted / calibrated abstention arbitration (`M4`/`M5`) suppresses error propagation and shared-memory contamination compared to independent confidence (`M1`). | Epistemic accuracy, false-claim adoption, hop propagation, pool contamination | **CONFIRMED (WITH NOVELTY TRADE-OFF)** | False-claim adoption fell from `0.720` (`M1`) to `0.020` (`M4`) / `0.040` (`M5`); Hop-1/2 propagation dropped from `1.00` to `0.08`/`0.02`; memory contamination dropped from `0.786` to `0.100`. Strict `M5` abstention lowered novel hypothesis recall (`0.280` vs `0.420` in `M4`). |

---

## 2. Chronological Engineering & Calibration Ledger

1. **`2026-11-27T13:36Z` — Preregistration & Dataset Cache:** Locked `configs/experiment_budgets.json`, `research/PROTOCOL.md`, and cached 48 reviewed `CC-BY-4.0` UniProt proteins (`release=2026_04`, `sha256=ca5cb3ccd15d8f81...`, `15.6 KB`).
2. **`2026-11-27T14:06Z` — Initial Smoke Diagnostic (`seed=[7]`):** All 13 `pytest` checks passed (`16.83s`). Initial 4-epoch smoke run took `42.81s` and exposed three engineering bottlenecks prior to any pilot/primary run:
   - Python `tracemalloc` slowed PyTorch autograd $\approx 2\times$–$10\times$; replaced with $O(1)$ OS `K32GetProcessMemoryInfo` working-set query.
   - `EWCAnchorRegularizer` summed raw gradients across ~18K parameters without element-count normalization, over-clamping host weights; normalized Fisher trace by parameter count.
   - `C2` and `C3` hubs ran 1 full-batch step per epoch instead of `batch_size=32` mini-batches and fed frozen untrained `peer_in` weights; aligned mini-batch stepping across all arms and concatenated `[host_shared_latent, msg_mean]` into `coop_head` while keeping core host weights 100% frozen.
3. **`2026-11-27T14:10Z` — Verified Smoke Run (`seed=[7]`):** Completed in `22.48s` (`< 30s` budget), confirming clean learning across all 9 arms.
4. **`2026-11-27T14:12Z` — Bounded Pilot (`seeds=[11, 29]`):** Completed in `107.51s` (`< 120s` budget). Exported `2` compact batches $\times 8 = 16$ high-disagreement validation events (`results/pilot/pending_ai_review_batches.json`).
5. **`2026-11-27T14:13Z` — Genuine Direct Antigravity Event-Batch Supervision:** Antigravity inspected all 16 compact validation events (`12` logged as `antigravity_direct_session`, `4` logged separately as `automated_verifier` controls in `results/pilot/ai_intervention_journal.jsonl`):
   - **Seed 11:** Diagnosed `predictive_world` mode-collapsing onto class `7` across `7/8` error events (`ev16`, `ev21`, `ev23`, `ev29`, `ev36`, `ev41`, `ev04`), overriding accurate predictions by `spatial_planner` (`ev16`), `code_math_reasoner` (`ev36`), and `resource_regulator` (`ev29`). Applied bounded trust edits (`-0.20` on `predictive_world`, `+0.15` on `code_math_reasoner`, `+0.10` on `resource_regulator`) + 3 calibration steps -> `val` accuracy rose from **`0.3750` to `0.5625`** (`accepted=True`); held-out `sealed_test` remained neutral (`0.3906 -> 0.3906`, zero degradation).
   - **Seed 29:** Diagnosed `episodic_memory` emitting stale class `7` on `5/8` error events while `spatial_planner` hit exact ground truth on `5/8` (`ev29`, `ev17`, `ev23`, `ev31`, `ev12`). Applied bounded trust edits (`+0.20` on `spatial_planner`, `-0.20` on `episodic_memory`) + 3 calibration steps -> `val` accuracy rose from **`0.5417` to `0.6250`** (`accepted=True`), and held-out `sealed_test` generalized from **`0.5312` to `0.5625` (`+3.12%`)**.
6. **`2026-11-27T14:25Z` — Primary 5-Seed Campaign (`seeds=[101, 202, 303, 404, 505]`):** Completed all 5 independent replicates (`660.21s` wall-clock across 5 full multi-study seeds = `131.3s/seed`, `432.0 MB` peak OS RAM, `7.35 MB` total repository artifact storage). Verified resumability (`scripts/run_resume.py --tier primary` completed in `3.01s`).

---

## 3. Model Cards & Significant Checkpoint Digests

| Model / Checkpoint | Architecture & State Partition | Parameters | Primary Checkpoints & `weights_sha256` Prefix | Intended Scope & Permissions |
|---|---|---|---|---|
| **Host Connectome (`SparseConnectomeModule`)** | `N=96` Dale's-law sparse neurons (`80%` exc / `20%` inh, `1,474` sparse directed edges), 3-step dendritic-somatic integration. Private: `v_soma`, `v_dend`, `adaptation_w`. Shared: `64-D` latent + uncertainty + signed currents. | `18,633` (base) | `checkpoints/primary/primary_c5_s101.pt`..`s505.pt` (e.g. `s101` consolidated transfer) | Host substrate for isolated, cooperative, teacher-transferred (`C5`), and grafted (`C7`) evaluation. |
| **Grafted Host (`SparseConnectome + GraftCircuit`)** | Host connectome + `3` aligned `8`-unit (`k=24` total) `GraftCircuitModule` splices initialized with `boundary_gate = 0.0` at $t=0$. | `21,444` (`+2,811` graft params) | `checkpoints/primary/primary_c7_s101.pt`..`s505.pt` | Standalone post-fusion execution with verified bit-exact rollback to `host_base`. |
| **Supermix Specialist (`SupermixConventionalModule`)** | `64-D` encoder + `4`-expert `top-2` gated `SparseMoE` (`hidden=112..128`) + epistemic uncertainty head. | `64,589` – `72,905` | Trained per seed (`spec_math`, `spec_spatial`, `spec_protein`, `supermix_teacher`) | Domain specialists and non-mutated teacher donors. |
| **6-Mini-Brain Society (`CooperativeMiniBrainSociety`)** | `SpatialPlanner`, `EpisodicMemory`, `PredictiveWorld` (`GRU`), `SensoryIntegrator`, `CodeMathReasoner`, `ResourceRegulator` (`64`-neuron connectome) + `LearnedNeuralRouter` + `shared_bus`. | `245,895` | `checkpoints/pilot/pilot_society_s11.pt`, `pilot_society_post_review_s29.pt` | Multi-specialist compositional routing, LOMO causal testing, and bounded regulatory/sleep replay. |
| **Matched Monolithic Baseline (`MatchedMonolithicNetwork`)** | 4-layer `LayerNorm + GELU` dense network sized via quadratic parameter solver to match the 6-mini-brain society. | `245,088` (`-0.33%` delta vs Society) | Evaluated per seed (`B1_MONOLITHIC_MATCHED`) | Matched-parameter single-network control. |
