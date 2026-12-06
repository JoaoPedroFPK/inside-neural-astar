# Rotation experiment

Does a planner give the same answer when the whole problem is turned by a
quarter turn? A **configuration** is a map with a start `S` and a goal `G`.
Turning map, `S` and `G` together by 0°, 90°, 180° or 270° gives the same
planning problem: the grid graph is mapped onto itself, every move still costs
1 and upstream's heuristic (Chebyshev + 0.001 x Euclidean) does not change.

- **Assumption I** - classical A* returns an optimal path on every turned copy.
- **Assumption II** - its node counts vary only through tie-breaking (row-major
  cell order), so very little.

Neural A* runs the same search on a cost map from a learned CNN that nothing
forces to be rotation-equivariant; any extra variation is the encoder's. The
experiment measures it on 10 000 configurations x 4 rotations, for classical
A* and for two Neural A* models:

| model | key in files and commands | what |
|---|---|---|
| **original model** | `A` | checkpoint released by the authors (Yonetani et al., ICML 2021), `neural-astar/model/mazes_032_moore_c8`, unchanged |
| **rotation-resistant model** | `C` | the authors' training recipe, with the train/valid maps in all four quarter turns (`rotated_dataset.py`, `train.py --model C`) |

A third model, `B` (the recipe retrained by us on the original data, to
separate "who trained it" from "rotated data"), is supported by the scripts
(`--model B`) but is not part of the study.

Both models are in the browser demo (`scripts/demo.py`), with a switch at the top of the page.

Scope: the uniform-cost 32x32 maze benchmark (`mazes_032_moore_c8`, 1000 maps:
800 train, 100 valid, 100 test), free/blocked cells only - no image-derived maps.

## What is measured

Every **execution** (one configuration at one rotation) is planned from scratch
on the turned map; nothing is computed at 0° and turned afterwards.

| column | meaning |
|---|---|
| `ID` | base configuration (0-9999; 10 per map) |
| `ROT` | rotation in degrees, counter-clockwise (`np.rot90`) |
| `MAP` | global map id: train 0-799, valid 800-899, test 900-999 |
| `S`, `G` | start and goal `(row, col)` in the turned map |
| `O` | opened nodes: expanded nodes plus their free 8-neighbours (the goal opens none), same formula for every planner |
| `E` | expanded nodes, start and goal included (as upstream counts them) |
| `L` | moves on the returned path; with unit move costs this *is* the path cost, so the optimum is the smallest `L` (`D_OPT` in the configuration file) |
| `P` | the path, `(r, c), (r, c), ...` from `S` to `G`, in the turned map |

How configurations are drawn (`make_configs.py`, seed 0): candidates are the free
cells of a regular lattice with stride 3 (121 points, 11.8 % of the cells, the
regular lattice closest to 10 %) with a random offset per map; 10 pairs per map
are drawn uniformly without replacement among candidate pairs that are
connected and at least 10 moves apart; a coin decides which end is `S`.

## Layout

```
rotation_experiment/
  core.py                sampling, instrumented A*, O/E/L/P, resumable CSV writer
  make_configs.py        step 1: the 10 000 configurations
  run.py                 step 2: A* or Neural A* (model A/B/C) on 40 000 executions
  analysis.py            step 3: statistics of one planner/model vs A* (--splits test)
  rotated_dataset.py     Model C's training data (four turns of train/valid)
  train.py               train the rotation-resistant model (C) with the authors' training script
  compare_models.py      original vs rotation-resistant (--splits test)
  windows/               one-click .bat files for Windows (conda env "nastar"): run_model_A, train_rotation_resistant, run_demo
  tests/                 unit tests (numpy only)
  results/               configurations, CSVs, reports (.md/.json), figures
  checkpoints/           the rotation-resistant model used in the study (versioned)
  models/, data/         local training runs and the rotated training data (not versioned)
  NOTES.md               design decisions, results so far, open topics
```

## 1. Set up (once)

```bash
git submodule update --init --recursive     # upstream code, the 1000 maps, Model A's checkpoint
```

Python **3.10** (upstream pins torch 1.12.1, which has no wheels for 3.11+).

*Linux / macOS / WSL*: `make env && source .venv/bin/activate`.

*Windows*, in the **Anaconda Prompt** from the repository root:

```bat
conda create -n nastar python=3.10 -y
conda activate nastar
python -m pip install pip==24.2
python -m pip install -e "./neural-astar[dev]" -r requirements.txt
mkdir data
copy neural-astar\planning-datasets\data\mpd\mazes_032_moore_c8.npz data\
```

Check (from the repository root):

```bash
python -c "import torch, numpy; print(torch.__version__, numpy.__version__)"   # 1.12.1 1.26.4
python -m pytest rotation_experiment/tests tests/test_planner_pretrained.py
```

(`tests/test_env.py` expects the `.venv` folder and fails under conda; ignore it there.)

## 2. Model A and classical A*

| step | command | time (laptop CPU) |
|---|---|---|
| configurations | `python rotation_experiment/make_configs.py --seed 0` | ~2 min |
| classical A* | `python rotation_experiment/run.py --planner astar` | < 1 min |
| Neural A*, smoke test | `python rotation_experiment/run.py --planner neural --limit 50 --out rotation_experiment/results/neural_A_smoke.csv` | seconds |
| Neural A*, full | `python rotation_experiment/run.py --planner neural` | ~7 min |
| analysis | `python rotation_experiment/analysis.py` and `... --splits test` | seconds |

The smoke test's `.json` must show `"no_path": []`; `check_mismatch` lists
executions where the planner and the numpy replica of its search (run on the
same cost map) disagree - expect none or a handful of float ties with the same
`E` and `L`. Every run writes to disk every 100 executions and **resumes** if
interrupted (run the same command again; `--overwrite` starts over).

On Windows all of this is `windows\run_model_A.bat` (double-click; it runs the original model).
With make: `make rotation`.

## 3. The rotation-resistant model (C)

**The trained model is versioned**: `checkpoints/rotation_resistant.ckpt`
(1.5 MB, weights only; recipe, data, best epoch and sha256 in
`checkpoints/rotation_resistant.json`). `run.py --model C`, the analysis and
the demo use it directly, so nothing below has to be run to use the model.
A finished local training run (`models/C_seed1234`) takes precedence over it.
To reproduce it from scratch:

| step | command | time (laptop CPU) |
|---|---|---|
| Model C's data | `python rotation_experiment/rotated_dataset.py` | seconds |
| train C | `python rotation_experiment/train.py --model C` | ~1.5-2 h (4x the maps per epoch) |
| run | `python rotation_experiment/run.py --planner neural --model C` | ~7 min |
| analyse | `python rotation_experiment/analysis.py --model C` (and `--splits test`) | seconds |
| compare original vs rotation-resistant | `python rotation_experiment/compare_models.py` and `... --splits test` | seconds |

On Windows: `windows\train_rotation_resistant.bat` (after `run_model_A.bat`);
with make: `make rotation-models`. Training is skipped when the model already has a finished run; an interrupted
run (which leaves a 1-epoch checkpoint behind) is moved aside and retrained.

**How it is trained.** `train.py` calls the authors' own
`neural-astar/scripts/train.py` with their `scripts/config/train.yaml`,
unchanged: seed 1234, 50 epochs, batch 100, RMSprop lr 1e-3, `Tmax` 0.25, CNN
encoder of depth 4 on map + start/goal, L1 loss between the search history and
the optimal path, checkpoint with the best validation `h_mean` - the recipe
behind the original model (its checkpoint, `epoch=33-step=272`, is 34 epochs x
8 batches of the 800 training maps). Only the data differ: every train and
valid map in its four quarter turns (3200 and 400 maps), test maps unchanged.
The optimal policy stored with each map is a direction per cell; turning the
map turns the directions too, so the eight channels are permuted, and every
turned map is checked (each reachable cell must step one move closer to the
goal) before the file is written. Validation is turned as well, otherwise the
checkpoint would be chosen for its 0° performance. Same epochs as the recipe,
so it makes 4x the gradient steps; `--epochs` gives a same-steps variant. Only
the output folders are overridden, so the submodule is never written to.

**All maps vs test maps.** The rotation-resistant model was trained on all four
turns of the 800 train maps, so on those it has seen every rotated copy. The
`--splits test` reports use only the 100 test maps, never seen in any
orientation by either model: that is the clean comparison.

## Outputs (`results/`)

| file | content |
|---|---|
| `configurations.csv` / `.json` | `ID;MAP;SPLIT;MAP_INDEX;S;G;D_OPT;...` and the sampling summary |
| `astar_rotation_experiment.csv` | classical A*, 40 000 rows |
| `neural_astar_rotation_experiment.csv` | original model, 40 000 rows (`neural_astar_C_...`: rotation-resistant model) |
| `*.json` beside each CSV | run metadata: checkpoint, cross-check mismatches, executions without a path |
| `rotation_analysis[_C][_test].md` / `.json` | per-model statistics: per-rotation descriptives, paired differences vs 0° (bootstrap CI, Wilcoxon + Holm), Friedman + Kendall's W, invariance and dispersion, optimality, route identity, strata by split and distance |
| `compare_models[_test].md` / `.json` | original vs rotation-resistant: Opt/Exp/Hmean per rotation, quarter-turn gap `mean(90°,270°) - mean(0°,180°)` and half-turn gap, paired tests between models |
| `figures*/` | ECDF of the within-configuration spread, mean change vs 0°, models per rotation |

All files are `;`-separated; cells are `(row, col)`.

## Reproducibility

- Seeds: configurations seed 0; training seed 1234 (upstream's); the analysis
  bootstrap seed 0. Same inputs give byte-identical configuration files.
- Every Neural A* execution is cross-checked against an independent numpy
  replica of the search on the same cost map (`--no-check` to skip).
- The classical A* is the project's numpy replica of upstream's search,
  validated against upstream's `VanillaAstar` (`make step2`), and checked again
  by the tests here (`astar_trace` vs `src.exact_solver.solve_astar`).
- Tests: `python -m pytest rotation_experiment/tests` (numpy only, ~1 min).

## Results so far

See `NOTES.md` and `results/rotation_analysis.md`. In short (Model A): classical
A* is optimal on every rotation and its counts change in ~5 % of the
configurations by a fraction of a percent; Neural A* shows a two-fold pattern,
0° ≈ 180° and 90° ≈ 270°, expanding ~56 % more nodes and finding fewer optimal
routes at 90°/270° - on the test maps as on all maps.

## In the demo

```bash
python scripts/demo.py                              # opens http://127.0.0.1:8765/
python scripts/demo.py --model rotation_resistant   # start on the rotation-resistant model
```

The switch at the top of the page (*Original model* / *Rotation-resistant
model*) re-plans the maze board and the drawing board with the chosen model;
*Turn the map* (key `t`) and the *Rotation spread* layer show the effect of
this experiment on one map at a time.
