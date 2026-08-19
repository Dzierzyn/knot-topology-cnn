# What changed relative to the 2023 code, and why

The original scripts are preserved in [`original/`](../original). Nothing there was
edited; `src/` is a separate, cleaned implementation. This document is the diff in prose.

## Defects fixed

### 1. Hardcoded absolute paths
Every one of the six scripts began with some form of
`folder_path = '/home/daniel/PycharmProjects/Magisterka/new_128_21'`.
The code could not run on any other machine, including mine three years later.

`src/knots/data.py` resolves the data directory from an argument, then `$KNOT_DATA_DIR`,
then `./data`.

### 2. Four copies of the same loading preamble
`mlp_keras_tuner.py`, `mlp_best_hyperparameters.py`, `mlp_evaluate.py` and both CNN scripts
each carried a near-identical 30-line block building `knot_files`, `pdb_files`,
`trajectories`, then flattening and labelling. The copies had already drifted apart — the
CNN scripts centre the data and the MLP scripts do not, which means the two families of
result are not directly comparable and nothing in the repository said so.

One `load_trajectories()` now covers all of it, with centring as an explicit flag.

### 3. Scaler fitted before the split
The MLP scripts do:

```python
scaler = StandardScaler()
data = scaler.fit_transform(data)                      # <- whole dataset
X_train, X_test, ... = train_test_split(data, labels)  # <- split afterwards
```

Test-set statistics leak into the training transform. The CNN scripts got this right; `src/`
fits on train only, always.

### 4. Dead code that named the repository
Both CNN scripts define `residual_block(...)` and never call it. The repository was named
`CNN-ResNet-3D-knot-structure-recognition`, but **no reported result used a residual
connection**. Worse, in `model2_cnn_closed_knots.py` the function references `Add` without
importing it, so calling it would have raised `NameError`.

`src/knots/models.py` offers `build_resnet_cnn` as a real, working option, documented as
never having produced a reported number.

### 5. A shared hyper-parameter name in the tuner
```python
model.add(Dense(hp.Int('units', min_value=32,  max_value=256, step=32), ...))
model.add(Dense(hp.Int('units', min_value=32,  max_value=128, step=32), ...))
```
Both layers declare a hyper-parameter called `units`. keras-tuner registers the name once,
so the two layers were tied to a single shared value and the second range was ignored — the
search never explored independent layer widths. `results/tuner_trials.csv` confirms it:
one `units` column, one value per trial.

Also: `mlp_best_hyperparameters.py` hardcodes `units=256, dropout=0.5/0.5, lr=1e-4`, which is
**not** the winning trial (`units=256, dropout=0.2/0.1, lr=3.63e-4`). The "best
hyperparameters" script did not use the best hyperparameters.

### 6. Repository hygiene
The original repo committed `.idea/` (PyCharm configuration), 76 MB of `.xtc` trajectories,
32 MB of keras-tuner checkpoints across 30 trials, three `.h5` model files and a 1.6 MB `.tga`
render — 91 MB of artefacts, against roughly 20 KB of actual source. The README was one line.

## The defect not fixed, but measured

Frame-level leakage, described in the main README. It is not "fixed" because it cannot be:
the data is five single trajectories, so there is no independent simulation to hold out.
The best available answer is a contiguous split with an embargo wide enough to cover the
decorrelation time, and an honest statement of what the resulting number means.

## What was deliberately not changed

- Architecture shapes, filter counts, kernel sizes, dropout rates and learning rates are as
  they were. This is a cleanup, not a re-tuning.
- The 2023 results are reported as recorded. They are not re-runs and are not adjusted.
- The six-class variant (`original/model1_cnn.py`, including `6_1`) is preserved but not
  carried into `src/`, which follows the five-class experiment that was actually reported.
