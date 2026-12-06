# Rotation experiment - design notes, results and open topics

## Design (decided 2026-12-03)

- Scenario: uniform-cost 32x32 grids with free/blocked cells, maze benchmark
  `mazes_032_moore_c8` (no WarCraft / image-derived maps).
- Maps: all 1000 mazes (train 0-799, valid 800-899, test 900-999 in the global
  `MAP` numbering), 10 base configurations each -> 10 000 IDs, x 4 rotations ->
  40 000 executions per planner.
- Candidates for S/G: free cells of a regular lattice, stride 3 (11x11 = 121
  points = 11.8 % of the cells, the closest regular lattice to 10 %), random
  offset per map.
- Pairs: drawn uniformly without replacement among unordered candidate pairs
  that are connected and at least 10 moves apart (exact 8-connected BFS);
  orientation (which end is S) by a fair coin. Seed 0.
- Rotations: 0/90/180/270 degrees counter-clockwise (`np.rot90`); S, G and P
  are written in the rotated frame, cells as `(row, col)`.
- O = closed U free 8-neighbours of closed nodes (goal excluded as a parent),
  computed identically for both planners (upstream does not return its open
  list). E = closed nodes, start and goal included. L = moves.
- Classical A*: numpy replica of upstream's search (validated by `make step2`).
  Neural A*: upstream module on the encoder's cost map; every execution is
  cross-checked against the numpy replica run on the same cost map.

## Results so far (Model A, 2026-12-03)

- Configurations: 10 000; D_OPT 10-57 (median 18); every map had >= 340 valid pairs.
- Classical A*: L optimal and equal on all four rotations in 100 % of the
  configurations, same cells in 100 % (Assumption I); E identical in 94.6 %, O
  in 95.2 %, mean relative range of E 0.25 %; no rotation favoured.
- Neural A* (Model A): two-fold pattern, 0° ≈ 180° and 90° ≈ 270°. E 35.7 at
  0°/180° vs 55.8 at 90°/270°; optimal routes 90.0 % vs 73.4 %; E / E(A*) 0.76
  vs 1.01. Same on the test maps alone (E +18.7 at 90°, p = 4e-89), so not a
  seen-in-training effect. 2 of 40 000 executions differ from the numpy
  replica (same E and L, a different equally short route: a float tie).
- Two candidate causes, both flipped by a 90° turn and preserved by 180°:
  (1) the training mazes have more vertical than horizontal obstacle runs
  (0.81 horizontal per vertical adjacent pair); (2) the training targets
  (optimal policy walked from a random start) use vertical moves more than
  horizontal ones (up+down 21 % vs left+right 15 % of the actions). Model C
  removes both at once; separating them would need a further model.

## Results, Models B and C (runs of 2026-12-04)

Naming decided 2026-12-06: Model A = **original model**, Model C =
**rotation-resistant model**. Model B is dropped from the study (scripts keep
`--model B`).

- **Model C** (rotated data, 60 min, best checkpoint = last epoch 49). Test maps:
  Opt 0.912 / 0.914 / 0.918 / 0.909 at 0/90/180/270 (A: 0.914 / 0.737 /
  0.901 / 0.743); Exp 0.264-0.267 at every rotation (A: 0.268 at 0°/180°, 0.134
  at 90°/270°); E / E(A*) 0.76 at every rotation. Quarter-turn gap of E -0.25
  [-0.54, +0.06] (A +18.74), Kendall's W 0.001 (A 0.380). All maps: the same.
  Per-configuration spread of E remains (relative range 11.8 %, A 41 %,
  classical A* 0.2 %) but has no preferred orientation.
- **Model B - first run invalid.** Training was interrupted after one epoch;
  upstream's checkpoint callback had already saved `epoch=0`, and `train.py`
  took that as a finished model. Its results are kept in
  `results/_invalid_B_1epoch/` and must not be used. `train.py` now requires a
  finished run (`run.json`, return code 0) and moves incomplete runs aside;
  B was later dropped from the study (see naming above).
- Caveats: one seed per model; C made 4x the gradient steps of the recipe.

## Open topics

1. **Literature for Assumptions I and II.** Find the formal basis for:
   (I) A* with an admissible/consistent heuristic returns an optimal path on
   every rotated copy (rotation is a graph automorphism; Chebyshev + Euclidean
   tie-break is rotation-invariant); (II) the number of opened/expanded nodes
   varies only through tie-breaking among equal-f nodes (search for results on
   A* node-count bounds, the "surely expanded" set f < C*, and the effect of
   tie-breaking within f = C*; e.g. Dechter & Pearl 1985 on A* optimality,
   work on tie-breaking in A* such as Asai & Fukunaga 2016).
2. **Seen-in-training confound.** Check whether Neural A*'s better (or worse)
   configurations are on maps seen during training (train split, 800 of the
   1000 maps) - the analysis already splits by `SPLIT`; a dedicated test should
   compare train vs valid+test with matched D_OPT, and consider that the
   training orientation is always 0 degrees (rotated train maps are unseen
   inputs).
3. **Retraining: models A, B and C** - *implemented 2026-12-03*
   (`rotated_dataset.py`, `train.py`, `compare_models.py`,
   `windows/train_rotation_resistant.bat`; see README). Model A is the checkpoint
   released with the paper; B retrains with the paper's recipe (does it
   reproduce A and A's orientation bias?); C uses the same recipe on all four
   quarter turns of the train/valid maps (does augmentation remove the bias?).
   Compared on Opt/Exp/Hmean and on the rotation experiment, on all maps and on
   the test maps only (the clean comparison: C has seen every turn of the train
   maps). Open: one seed per model; more seeds (`train.py --seed`) would show
   whether B-vs-A differences exceed seed-to-seed variation.
