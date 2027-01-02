# Methods and Checkpoints

Run from `multi_floor_maze/` after syncing `outputs/champions/`.

```sh
python -m mfm.models.organize_checkpoints
```

This creates relative symlinks under `outputs/checkpoints/<method>/`. Each `seed-N`
points to a run directory containing both weights and `summary.json`. The `best`
alias selects the highest validation win rate, breaking ties by validation SPL
(when available) and then by lower seed index. Original run directories remain
usable directly. `outputs/` is a local artifact store excluded from Git.

| Group | Method | Local Seeds | Best Seed | Best Validation |
| --- | --- | --- | --- | --- |
| `m1` | CoordSpatial + Rehearsal | 0 | 0 | 53.3% |
| `m2` | MaskablePPO + CoordSpatial + PLR | 0 | 0 | 51.1% |
| `m3` | MaskablePPO + CoordSpatial + Rehearsal | 0 | 0 | 60.0% |
| `m4` | Relational Attention + Action Masking | 0 | 0 | 56.7% |
| `m5` | SimBa + MaskablePPO | 0 | 0 | 62.2% |
| `m6` | Frame Stack + D4 + CoordSpatial | 0 | 0 | 61.1% |
| `m7` | BeBold + CoordSpatial | 0 | 0 | 54.4% |
| `m8` | RecurrentPPO · LSTM | 0 | 0 | 53.3% |
| `m9` | DRC Planning + D4 | 0 | 0 | 60.0% |
| `m10a` | ZPD + SIL · DRC | 0 | 0 | 78.9% |
| `m10b` | Behavioral Cloning + RL · DRC | 0, 1, 2 | 1 | 98.9% |
| `m11-drc` | Stratified SIL + Enemy Mask · DRC | 0 | 0 | 72.2% |
| `m11-simba` | Stratified SIL + Enemy Mask · SimBa | 0, 1 | 0 | 71.1% |
| `m12-drc` | ZPD-FullReach + Stratified SIL · DRC | 0 | 0 | 76.7% |
| `m12-simba` | ZPD-FullReach + Stratified SIL · SimBa | 0 | 0 | 71.1% |
| `m13-drc` | ExIt-SIL · DRC | 0, 1 | 1 | 80.0% |
| `m13-simba` | ExIt-SIL · SimBa | 0 | 0 | 78.9% |
| `m14` | SPO + HL-Gauss · DRC | 0, 1, 2 | 0 | 96.7% |
| `m15` | SPO + HL-Gauss · SimBaV2 | 0, 1 | 0 | 92.2% |
| `m16` | PQN + BTR · Spectral DRC | 0, 2 | 0 | 98.9% |
| `m17` | SPO + HL-Gauss · DRC-GRU | 0, 1 | 1 | 92.2% |
| `m18` | Action-Risk Reranker for M14 | Reuses M14 | `base` → M14 seed 0 | [M18 Study](M18_ACTION_RISK_EXPERIMENT.md) |

The benchmark CLI accepts either a method alias or an explicit run path and
reads frame stack, action masking, and architecture flags from run metadata.
On systems without symlink support, pass run directories under `outputs/champions/` directly.

```sh
python -m mfm.evaluation.benchmark --models m14 m16 --procedural-maps 0
python -m mfm.evaluation.benchmark --models outputs/checkpoints/m14/seed-1 --procedural-maps 0
python -m mfm.evaluation.benchmark --models outputs/checkpoints/m18/base --procedural-maps 0 \
  --labels m18 --risk-head outputs/checkpoints/m18/head.pt --risk-strength 2
```

Regenerate the Level 9 GIF for M14 (written to `outputs/demos/m14.gif`):

```sh
python -m mfm.rendering.gifs --model m14 --scenario L09_S0009 --label m14 \
  --seed 0 --frame-skip 2 --duration 150
```

`outputs/champions/` stores 30 policy checkpoints covering M1–M17. M18 reuses
the frozen M14 checkpoints together with a separate risk-head checkpoint.
`outputs/run_summaries/` stores training histories, `outputs/evals/` stores
benchmark JSONs, and `outputs/single_map/` stores single-map diagnostic runs.
[Level 9 GIF rollout log](figures/demos/rollouts.json)

## Training Entry Points

| Methods | Source |
| --- | --- |
| M1–M9, M10a, M11–M13 | [Research Lab](../multi_floor_maze/mfm/training/research_lab.py) |
| M10b | [BC + RL](../multi_floor_maze/mfm/training/bc_rl.py) |
| M14, M15, M17 | [SPO](../multi_floor_maze/mfm/training/sota_rl.py) |
| M16 | [PQN-BTR](../multi_floor_maze/mfm/training/pqn_btr.py) |
| M18 | [Action Risk](../multi_floor_maze/mfm/training/action_risk.py) |
