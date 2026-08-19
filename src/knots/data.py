"""Loading and splitting of molecular-dynamics trajectories.

One module instead of the four near-identical copy-pasted preambles the original
thesis scripts each carried. Crucially, it offers *two* splitting strategies, because
which one you pick changes the reported accuracy by ~36 percentage points — see
`experiments/split_comparison.py` and the Evaluation section of the README.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# The five closed-knot topologies used in the final experiments, in label order.
# Notation is Alexander-Briggs: 0_1 is the unknot, 3_1 the trefoil, and so on.
KNOTS: tuple[str, ...] = ("0_1", "3_1", "4_1", "5_1", "5_2")

N_BEADS = 128        # coarse-grained chain: one bead per residue
N_COORDS = 3
N_FEATURES = N_BEADS * N_COORDS   # 384, a flattened frame

# Frames this far apart are effectively uncorrelated; measured empirically in
# experiments/split_comparison.py (correlation 0.88 at lag 1, ~0 by lag 500).
DECORRELATION_FRAMES = 500


def data_root(explicit: str | os.PathLike | None = None) -> Path:
    """Resolve the trajectory directory.

    Order of precedence: explicit argument, then $KNOT_DATA_DIR, then ./data.
    The original scripts hardcoded /home/daniel/PycharmProjects/Magisterka, which
    made them unrunnable anywhere else.
    """
    if explicit is not None:
        return Path(explicit)
    return Path(os.environ.get("KNOT_DATA_DIR", "data"))


def load_trajectories(
    root: str | os.PathLike | None = None,
    knots: tuple[str, ...] = KNOTS,
    center: bool = False,
) -> dict[str, np.ndarray]:
    """Load each knot trajectory as a (n_frames, 384) float32 array.

    Parameters
    ----------
    center
        Subtract the per-class mean structure, as `original/model1_cnn.py` does.
        Note this removes exactly the between-class mean differences a linear model
        would rely on; it is off by default because the tuned MLP results the thesis
        reports were produced without it.
    """
    import mdtraj  # imported lazily so the module is importable without mdtraj

    root = data_root(root)
    out: dict[str, np.ndarray] = {}
    for knot in knots:
        xtc = root / "trajectories" / f"{knot}_128_traj.xtc"
        pdb = root / "topology" / f"{knot}_128.pdb"
        if not xtc.exists():
            raise FileNotFoundError(
                f"Missing trajectory {xtc}. Trajectories are not distributed with this "
                f"repository (~76 MB); see the Data section of the README."
            )
        xyz = mdtraj.load_xtc(str(xtc), top=str(pdb)).xyz  # (frames, beads, 3)
        if center:
            xyz = xyz - xyz.mean(axis=0)
        out[knot] = xyz.reshape(xyz.shape[0], -1).astype(np.float32)
    return out


def _stack(trajs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    X = np.vstack([trajs[k] for k in trajs])
    y = np.concatenate([[i] * len(trajs[k]) for i, k in enumerate(trajs)])
    return X, y


def random_split(
    trajs: dict[str, np.ndarray], test_frac: float = 0.1, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle every frame, then hold out a fraction — the split used in the thesis.

    This LEAKS. Frames from a molecular-dynamics run are strongly autocorrelated
    (0.88 at lag 1), so after shuffling almost every test frame has a near-duplicate
    of itself in the training set. Kept here so the effect can be measured rather
    than argued about.
    """
    X, y = _stack(trajs)
    idx = np.random.RandomState(seed).permutation(len(X))
    X, y = X[idx], y[idx]
    n_test = int(test_frac * len(X))
    return X[:-n_test], y[:-n_test], X[-n_test:], y[-n_test:]

def blocked_split(
    trajs: dict[str, np.ndarray],
    test_frac: float = 0.2,
    embargo: int = DECORRELATION_FRAMES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Contiguous train/test blocks per trajectory, separated by an embargo gap.

    Train is the first (1 - test_frac) of each trajectory; the next `embargo` frames
    are discarded entirely so the two sides cannot share a correlated neighbourhood;
    test is what remains. This is the same purged/embargoed logic used for financial
    time series, applied to a physical one.
    """
    Xtr, ytr, Xte, yte = [], [], [], []
    for i, knot in enumerate(trajs):
        traj = trajs[knot]
        cut = int((1.0 - test_frac) * len(traj))
        Xtr.append(traj[:cut])
        ytr += [i] * cut
        tail = traj[cut + embargo:]
        Xte.append(tail)
        yte += [i] * len(tail)
    return np.vstack(Xtr), np.array(ytr), np.vstack(Xte), np.array(yte)


def frame_autocorrelation(traj: np.ndarray, lags=(1, 2, 5, 10, 50, 100, 500, 1000),
                          n_samples: int = 2000, stride: int = 20) -> dict[int, float]:
    """Mean correlation between frames separated by each lag.

    This is the measurement that justifies `blocked_split`: it says how far apart two
    frames must be before they carry independent information.
    """
    centred = traj.astype(np.float64) - traj.mean(axis=0)
    out: dict[int, float] = {}
    for lag in lags:
        if lag >= len(centred):
            continue
        vals = [
            float(np.corrcoef(centred[i], centred[i + lag])[0, 1])
            for i in range(0, min(n_samples, len(centred) - lag), stride)
        ]
        out[lag] = float(np.mean(vals))
    return out
