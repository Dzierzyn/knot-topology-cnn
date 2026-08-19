# Knot topology classification from molecular-dynamics trajectories

Deep-learning recognition of **knot type in coarse-grained polymer chains**, from raw 3D
coordinates. This was the empirical core of my MSc thesis (SGH Warsaw, 2024), carried out
with the Sułkowska group at the Interdisciplinary Lab of Biological Systems Modelling,
University of Warsaw.

The repository contains the original 2023 thesis code, a cleaned-up and runnable version
of it, and — added in 2026 — **a follow-up analysis showing that the evaluation in the
thesis was leaking, and by how much.** That last part is the reason this repository is
worth reading.

---

## The problem

A 128-bead chain is simulated by molecular dynamics; each frame is a snapshot of where
those beads are in space. The chain is tied in one of five closed knots, and the task is
to recover which one from the coordinates alone:

| Label | Knot | |
|---|---|---|
| `0_1` | unknot | trivial loop |
| `3_1` | trefoil | simplest non-trivial knot |
| `4_1` | figure-eight | |
| `5_1` | Solomon's seal | |
| `5_2` | three-twist | |

Knot type is a **global topological invariant** — it cannot be read off any local
neighbourhood of the chain, which is what makes it an interesting target for a network
that only ever sees coordinates.

## Data

| | |
|---|---|
| Chain | 128 coarse-grained beads (one per residue) |
| Frame | 128 × 3 = **384** features, flattened |
| Frames per class | 20,001 |
| Total | **100,005 frames × 384** |
| Format | GROMACS `.xtc` trajectories + `.pdb` topology, read with `mdtraj` |

Topology files are in [`data/topology/`](data/topology). The trajectories themselves
(~76 MB) are **not** committed — they belong to the lab's simulation output. Place them in
`data/trajectories/` as `{knot}_128_traj.xtc` (or point `$KNOT_DATA_DIR` elsewhere) to run
anything here.

## Architectures

All in [`src/knots/models.py`](src/knots/models.py), preserving the shapes and
hyper-parameters of the originals:

- **`cnn`** — two `Conv1D` blocks (128 then 256 filters, kernel 5) each with batch norm and
  max-pooling, then dense 512 and a softmax over 5 classes. This produced the reported results.
- **`mlp`** — two dense layers, tuned by a 30-trial random search. Defaults are the winning
  trial: 256 units, dropout 0.2 / 0.1, lr 3.63e-4.
- **`resnet`** — the residual block that the original scripts *defined but never called*,
  actually wired up. **No reported number comes from this**; it is here for comparison only.

## Results

### Hyper-parameter search (2023, as recorded)

30 random-search trials, full table in [`results/tuner_trials.csv`](results/tuner_trials.csv).
These are the values recorded by keras-tuner at the time, not re-runs.

| trial | val_accuracy | units | dropout 1 | dropout 2 | lr |
|---|---|---|---|---|---|
| trial_07 | **0.9773** | 256 | 0.2 | 0.1 | 3.63e-4 |
| trial_11 | 0.9701 | 224 | 0.1 | 0.2 | 1.45e-4 |
| trial_01 | 0.9664 | 256 | 0.2 | 0.3 | 1.36e-4 |
| … | … | | | | |
| trial_27 | 0.2077 | 224 | 0.4 | 0.5 | 9.70e-3 |

### The evaluation was leaking (2026 follow-up)

**The ~0.97 above is not a measure of knot recognition.** It is largely a measure of how
well the model can recognise a frame it has already nearly seen.

Molecular-dynamics frames are strongly autocorrelated — consecutive snapshots of the same
chain are almost the same configuration. Measured on this data:

| lag (frames) | 1 | 2 | 5 | 10 | 50 | 100 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|
| correlation | **+0.883** | +0.832 | +0.748 | +0.661 | +0.328 | +0.161 | −0.053 | −0.063 |

The original scripts shuffle all 100,005 frames and then hold out 10%. With a correlation of
0.88 at lag 1, essentially every test frame has a near-duplicate of itself sitting in the
training set. Correlation only reaches zero at a lag of roughly **500 frames**.

[`experiments/split_comparison.py`](experiments/split_comparison.py) trains one fixed model
twice, changing nothing but the split:

| Split | Accuracy |
|---|---|
| **A** — every frame shuffled, then 90/10 *(what the thesis did)* | **0.966** |
| **B** — contiguous blocks per trajectory, 500-frame embargo between train and test | **0.602** |
| | **−36.3 pp** |

Per class, under the honest split:

| | 0_1 | 3_1 | 4_1 | 5_1 | 5_2 |
|---|---|---|---|---|---|
| F1, random split | 0.983 | 0.955 | 0.963 | 0.967 | 0.959 |
| F1, blocked split | **0.901** | 0.637 | 0.498 | 0.509 | 0.453 |

This breakdown is more informative than the headline. The unknot stays separable — it really
does look different from everything else. Distinguishing the *knotted* classes from one
another, which is the actually hard part of the problem, drops to barely above the 0.2 chance
level. The thesis number concealed that entirely.

> Note on method: the follow-up uses a scikit-learn MLP rather than the Keras CNN, because it
> trains in seconds and still reproduces the reported accuracy closely (0.966 vs 0.977). The
> quantity being measured is the *gap between splits*, which is a property of the data and the
> split, not of the architecture. Re-running the CNN under both splits would sharpen the
> numbers; it would not change the direction or the order of magnitude.

### Why this is kept in the repository rather than quietly fixed

The correct split is the same purged-and-embargoed logic used for financial time series:
train on a contiguous block, throw away enough of the boundary that the two sides cannot
share a correlated neighbourhood, test on what is left. The failure mode is identical too —
`train_test_split(shuffle=True)` on autocorrelated data produces a number that is real
arithmetic and worthless as a prediction of out-of-sample behaviour.

I would rather show a 0.60 I can defend than a 0.97 I cannot.

## Reproducing

```bash
python -m venv .venv && ./.venv/bin/pip install -r requirements.txt
export KNOT_DATA_DIR=data           # expects data/trajectories/*.xtc

# the leakage analysis (seconds)
./.venv/bin/python experiments/split_comparison.py --out results/split_comparison.json

# train a model — note the split is an explicit, required choice
PYTHONPATH=src ./.venv/bin/python -m knots.train --arch cnn --split blocked --epochs 50
PYTHONPATH=src ./.venv/bin/python -m knots.train --arch cnn --split random --epochs 50
```

## Layout

```
src/knots/          data loading, both split strategies, models, training CLI
experiments/        split_comparison.py — the leakage measurement
original/           2023 thesis scripts, preserved verbatim
results/            tuner_trials.csv (2023, recorded), split_comparison.json (2026)
data/topology/      .pdb topology files; trajectories not distributed
docs/methodology.md what was fixed relative to the original, and why
```

## Known limitations

- The blocked split tests on the **tail** of each trajectory. If a simulation drifts over
  time, that penalises the model for distribution shift on top of removing leakage; a
  k-fold blocked scheme would separate those two effects. Not done here.
- Each class comes from a **single** trajectory, so there is no way to hold out an
  independent simulation. This is the strongest available split given the data, not a
  strong split in absolute terms.
- `original/model1_cnn.py` subtracts the per-class mean structure. That removes precisely
  the between-class mean differences a classifier would key on; it is off by default in
  `src/`, and `--center` restores the original behaviour.
- The 2023 MLP scripts fit `StandardScaler` on the full dataset before splitting — scaler
  leakage on top of frame leakage. The CNN scripts fixed this; `src/` fits on train only.
- In the tuner script both dense layers were declared with the hyper-parameter name
  `units`, so keras-tuner treated them as one shared value rather than two independent ones.
  The recorded trials confirm it: there is a single `units` per trial.
