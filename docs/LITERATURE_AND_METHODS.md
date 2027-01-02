# Survey of 26 RL Papers (2018–2025) & 17 Experimental Methods on Multi-Floor Maze

This document synthesizes key findings from **26 reinforcement learning papers (2018–2025)**—20 foundational papers across Waves 2–7 and 6 SOTA 2024–2025 papers in Wave 8—spanning procedurally generated mazes, emergent model-free planning, and scalable deep RL (MiniGrid, MiniHack/NetHack, Procgen, Sokoban, Atari, POMDPs). Each technique maps directly onto measured bottlenecks on `maze_v1`, yielding **17 methods (`M1`–`M17`) plus `D4-TTA`** evaluated on the same benchmark: **90 `maze_v1:test` maps**, **270 unseen BSP maps**, and **270 OOD Cellular Automata maps**.

---

## Part 1 — 26 Reference Papers Across 6 Technical Axes

### Axis 1: Spatial, Relational & Implicit Planning Architectures
1. **Espeholt et al. (ICML 2018)** — *IMPALA*: Residual CNN stem (`_ResBlock`) stabilizes gradient flow in visual RL encoders.
2. **Liu et al. (NeurIPS 2018)** — *CoordConv*: Appending normalized `(dx, dy) ∈ [-1, 1]` coordinate channels breaks translation invariance so the CNN encodes exact relative geometry around the agent.
3. **Zambaldi et al. (ICLR 2019)** — *Relational Deep Reinforcement Learning* (Box-World): Combines CNNs with Multi-Head Self-Attention over spatial cells to reason about long-range key–door–stair–enemy relationships.
4. **Parisotto et al. (ICML 2020)** — *GTrXL (Stabilizing Transformers for RL)*: Pre-LayerNorm (`norm_first=True`) and gated residuals enable stable policy-gradient optimization in Transformer blocks.
5. **Guez et al. (ICML 2019)** & **Bush et al. (ICLR 2025 Oral)** — *Deep Repeated Conv / Interpreting Emergent Planning in Model-Free RL*: Iterating a weight-tied gated residual conv block for `T=5` ticks with input injection propagates paths across the full `9×9` window, producing implicit planning and stronger OOD topology generalization.
6. **Lee et al. (ICLR 2025)** — *SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL*: Residual-LayerNorm MLP blocks (`x + Linear(ReLU(Linear(LN(x))))`) scale PPO capacity without collapse or overfitting.
7. **Cobbe et al. (ICML 2021)** — *PPG (Phasic Policy Gradient)* & **Garcin et al. (ICLR 2024)** — *Studying the Interplay Between Actor and Critic Representations*: Decoupling Actor and Critic encoders (`share_features_extractor=False`) prevents large value errors on hard levels (`death = -18`) from corrupting navigation features in the Actor.

### Axis 2: Action Space Constraints & Geometric Symmetry
8. **Huang & Ontañón (FLAIRS 2022)** — *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms*: Proves that masking illegal actions prior to softmax (`MaskablePPO`) preserves unbiased gradients and outperforms negative reward penalties (especially when `action 9` for stairs is legal on only one tile per floor).
9. **Laskin et al. (NeurIPS 2020)** — *RAD*, **Raileanu et al. (NeurIPS 2021)** — *DrAC*, & **Van der Pol et al. (NeurIPS 2020)** — *MDP Homomorphic Networks*: Exploiting the 2D dihedral symmetry group **$D_4$ (4 rotations × 2 reflections = 8×)** with exact action-direction permutation expands 720 training maps into **5,760 isomorphic layouts** without data leakage.

### Axis 3: Memory for Multi-Floor POMDPs (`9×9` Partial View)
10. **Parisotto & Salakhutdinov (ICLR 2018)** — *Neural Map*: Demonstrates that feedforward policies lose orientation in large mazes and benefit from recurrent spatial memory.
11. **Ni et al. (ICML 2022)** — *Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs*: Properly tuned model-free RNNs with separate Actor/Critic LSTMs (`RecurrentPPO`) form strong POMDP baselines.
12. **Samvelyan et al. (NeurIPS 2021)** — *MiniHack* & **Hambro et al. (NeurIPS 2022)** — *NetHack Challenge*: Highlight symbolic/state features combined with short-term memory (FrameStack / LSTM) in multi-room dungeons with moving enemies.

### Axis 4: Directed Exploration (Key–Door Hard Exploration)
13. **Ng, Harada & Russell (ICML 1999)** — *Potential-Based Reward Shaping*: Proves exact potential differences $\Phi(s')-\Phi(s)$ preserve optimal policies (the theoretical fix for Step 8 Dash reward hacking).
14. **Raileanu & Rocktäschel (ICLR 2020)** — *RIDE*: Episodic intrinsic exploration for procedurally generated MiniGrid tasks.
15. **Zhang et al. (ICLR 2021)** — *BeBold: Exploration Beyond the Boundary of Explored Regions*: Controlled boundary bonus $\max(1/\sqrt{N(s')} - 1/\sqrt{N(s)}, 0)$ drives exploration beyond visited rooms without infinite cycling; conditioning counts on inventory `(x, y, floor, keys_collected, doors_opened)` incentivizes revisiting corridors after collecting a key to unlock doors.
16. **Henaff et al. (NeurIPS 2022)** — *E3B (Exploration via Elliptical Episodic Bonuses)*: Confirms the effectiveness of episodic novelty bonuses on MiniGrid/MiniHack.

### Axis 5: Automatic Curricula, Anti-Forgetting & Train-Only Imitation
17. **Portelas et al. (CoRL 2019)** — *ALP-GMM*: Automated task sampling driven by Absolute Learning Progress.
18. **Jiang et al. (ICML 2021)** — *Prioritized Level Replay (PLR)*: Prioritizes training levels with high L1 value error and staleness to induce a curriculum and improve generalization.
19. **Rolnick et al. (NeurIPS 2019)** — *CLEAR* & **Klink et al. (NeurIPS 2020)** — *Self-Paced Deep RL*: Anti-forgetting rehearsal prioritizes mastered levels whose validation win rate regresses while expanding the difficulty frontier smoothly.
20. **Hessel et al. (AAAI 2019)** — *PopArt* / **Hafner et al. (Nature 2025)** — *DreamerV3*, **Oh et al. (ICML 2018)** — *Self-Imitation Learning*, **Ecoffet et al. (Nature 2021)** — *Go-Explore*, & **Piterbarg, Pinto & Fergus (NeurIPS 2023)** — *NetHack is Hard to Hack*: Multi-scale reward stabilization (`symlog`, 1% `Unimix`), self-imitation of winning trajectories, and train-only Behavioral Cloning warm-starts followed by RL fine-tuning.

### Axis 6: 2024–2025 SOTA Breakthroughs for Pure RL from Scratch (Wave 8: `M14`–`M17` & `D4-TTA`)
21. **Xie et al. (ICML 2025)** — *Simple Policy Optimization (SPO)*: Replaces PPO's hard ratio clipping (zero gradient outside $\epsilon$) with a smooth quadratic Total-Variation penalty $-\frac{|A|}{2\epsilon}(r - 1)^2$, preserving informative gradients under large advantages.
22. **Farebrother et al. (ICML 2024)** — *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL (HL-Gauss)*: Trains the critic via 51-bin Gaussian-smoothed cross-entropy in `symlog` space, eliminating MSE gradient noise and `VecNormalize` drift under bimodal returns (`-18` death vs `+25` win).
23. **Lee et al. (ICML 2025 Spotlight)** — *Hyperspherical Normalization for Scalable Deep Reinforcement Learning (SimBaV2)*: Projects all features onto the unit $L_2$ hypersphere, replaces additive residuals with learnable spherical LERP ($\tilde{h} = \text{norm}(h + \alpha (y - h))$), and applies row-wise weight projection (`project_weights_`) after every optimizer step to prevent rank collapse and dormant neurons.
24. **Gallici et al. (ICLR 2025)** — *Simplifying Deep Temporal Difference Learning (PQN)*: Online parallel $Q(\lambda)$ learning **without a target network or replay buffer**, using LayerNorm to stabilize the Deadly Triad in value-based TD learning.
25. **Clark et al. (ICML 2025)** — *Beyond The Rainbow (BTR)* & **Vieillard et al. (NeurIPS 2020)** — *Munchausen RL*: Combines `SpectralNorm`, implicit soft-policy Munchausen bonuses ($\tau \log \pi_{\text{soft}}$), and 51-bin HL-Gauss distributional $Q(s,a)$; paired with $D_4$-8× large-margin self-anchoring (`ExIt-Q`), this creates a strong value-based alternative to policy gradients.
26. **Anthony et al. (NeurIPS 2017)** — *Expert Iteration (ExIt)* & **Gulcehre et al. (2023)** — *Reinforced Self-Training (ReST)* with on-GPU $D_4$ symmetry & **D4-TTA**: Each shortest self-discovered winning trajectory on the training split is augmented 8× on GPU across the full $D_4$ group during self-distillation, paired with exact 8-fold equivariant probability averaging (`D4-TTA`) at inference.

---

## Part 2 — Summary of the 17 Experimental Methods (`M1`–`M17`) & `D4-TTA`

All methods share identical game mechanics and evaluation suites: `maze_v1:test` (90 maps), Unseen BSP (270 maps), and OOD Cellular Automata (270 maps). **Pure RL (`M1`–`M9`, `M10a`, `M11`–`M17`)** uses zero expert trajectories; **Imitation-Bootstrapped RL (`M10b`)** is tracked separately and uses only `train`-split demonstrations.

| ID | Method | Key References | Core Hypothesis Tested |
|---|---|---|---|
| **M1** | `CoordSpatial + Rehearsal PPO` | IMPALA + CoordConv + CLEAR | Fix spatial blindness (`AdaptiveAvgPool2d(1)`) and prevent catastrophic forgetting (unmasked) |
| **M2** | `MaskablePPO + CoordSpatial + PLR` | Huang & Ontañón (2022) + Jiang et al. (2021) | Mask invalid actions + prioritize maps by L1 value error |
| **M3** | `MaskablePPO + CoordSpatial + Rehearsal` | M1 + M2 | Combine M1 rehearsal stability with M2 action masking |
| **M4** | `Relational MHSA + MaskablePPO + Rehearsal` | Zambaldi et al. (2019) + GTrXL (2020) | Self-attention over all `9×9` cells + vector CLS token for long-range key–door–enemy reasoning |
| **M5** | `SimBa + Decoupled Actor-Critic + MaskablePPO` | Lee et al. (ICLR 2025) + Garcin et al. (ICLR 2024) | Decoupled Actor/Critic encoders + SimBa residual-LN blocks resisting L7–L9 gradient noise |
| **M6** | `FrameStack(4) + D4 Symmetry (8×) + MaskablePPO` | RAD / MDP Homomorphic (2020) + MiniHack | 4-frame motion history for enemy/projectile velocity + 8× dihedral $D_4$ augmentation |
| **M7** | `BeBold Inventory Exploration + MaskablePPO` | Zhang et al. (ICLR 2021) + E3B (2022) | Inventory-conditioned boundary exploration bonus `(keys, doors)` for multi-floor unlocking |
| **M8** | `RecurrentPPO (LSTM) + CoordSpatial + Rehearsal` | Ni et al. (ICML 2022) + Neural Map | Recurrent LSTM memory for 2–3 floor POMDP corridors and dead ends |
| **M9** | `Deep Repeated Conv Planning (T=5) + D4 + Decoupled MaskablePPO` | Bush et al. (ICLR 2025 Oral) + Guez (2019) + Garcin (2024) | Weight-tied `T=5` iterative planning conv block + $D_4$ + decoupled Actor-Critic |
| **M10a** | `ZPD + SIL + BeBold + DRC/SimBa + FS4 + D4 + Decoupled MaskablePPO` | M1–M9 + Oh et al. (ICML 2018 SIL) + ZPD | Combined **Pure RL** architecture with ZPD frontier pacing and self-imitation of wins |
| **M10b** | `BC (train-only, D4 8×) + MaskablePPO (DRC Planning + FS4)` | Ecoffet (Nature 2021) + Piterbarg et al. (NeurIPS 2023) | Separate **Imitation-Bootstrapped RL** branch (strictly `train`-split solutions, zero val/test leakage) |
| **M11** | `M10a + Stratified Per-Level SIL + Enemy-Aware Shoot Mask` | Oh et al. (ICML 2018) + Huang & Ontañón (FLAIRS 2022) | Per-level SIL buffer (`L1..L9`) so rare `L7–L9` wins are never evicted; mask shooting when no enemy is visible |
| **M12** | `M11 + ZPD-FullReach` | ProCuRL / ZPD + Stratified SIL | Open `L7–L9` frontier sampling earlier after mastering `L1–L5` to seed the SIL buffer |
| **M13** | `ExIt-SIL (Per-Scenario Best-Win Self-Distillation) + True Cosine LR` | Anthony et al. (NeurIPS 2017 ExIt) + Gulcehre et al. (2023 ReST) + Andrychowicz et al. (ICLR 2021) | **100% Pure RL**: store only the shortest self-discovered win per training `scenario_id`, distill via NLL, and use continuous global cosine LR decay |
| **M14** | `SPO + 51-bin Symlog HL-Gauss + Unimix 1% + DRC (T=5) + D4-8× ExIt-SIL + EMA` | Xie et al. (ICML 2025) + Farebrother et al. (ICML 2024) + DreamerV3 (Nature 2025) + Bush et al. (ICLR 2025) | **100% Pure RL SOTA (Wave 8 Champion)**: drop `VecNormalize` and PPO clipping for SPO + 51-bin HL-Gauss critic + on-GPU $D_4$-8× self-distillation + AdamW + Polyak EMA ($\tau=0.92$) |
| **M15** | `SimBaV2 (Hyperspherical LERP + Weight Proj.) + SPO + HL-Gauss + D4-8× ExIt-SIL` | Lee et al. (ICML 2025 Spotlight) + Xie et al. (ICML 2025) + Farebrother et al. (ICML 2024) | **100% Pure RL**: swap iterative DRC for hyperspherical SimBaV2 ($L_2$-normalized features + post-step weight projection) |
| **M16** | `PQN + BTR Munchausen + SpectralDRC + 10×51 HL-Gauss Q(λ) + D4-8× ExIt-Q` | Gallici et al. (ICLR 2025) + Clark et al. (ICML 2025) + Farebrother et al. (ICML 2024) | **100% Pure RL Value-Based (no policy gradient, target net, or replay buffer)**: parallel 16-env $Q(\lambda)$ with Munchausen reward and large-margin `ExIt-Q` |
| **M17** | `Recurrent DRC-GRU (BPTT L=32) + SPO + HL-Gauss + Trajectory-Consistent D4 ExIt-SIL` | Bush et al. (ICLR 2025) + Ni et al. (ICML 2022) + Xie et al. (ICML 2025) | **100% Pure RL Recurrent**: attach 128-dim `GRU` (reset via `1-d_t`) atop DRC (`T=5`) with chunked `L=32` BPTT and sequence-consistent $D_4$ self-distillation |
| **D4-TTA** | `Exact 8-Fold Dihedral Equivariant Test-Time Augmentation` | Van der Pol et al. (NeurIPS 2020) | Average action probabilities across all 8 $D_4$ rotations/reflections (maintaining 8 parallel hidden states for `M17`) at inference time—no extra training |
