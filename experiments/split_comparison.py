"""Quantify how much the thesis evaluation was inflated by frame leakage.

Trains one fixed model twice — same architecture, same data, same seed — changing only
how train and test are separated:

  A) every frame shuffled, then 90/10          <- what the thesis did
  B) contiguous blocks per trajectory, with an embargo gap between them

A scikit-learn MLP stands in for the Keras models: it trains in seconds instead of
hours, and it reproduces the reported accuracy closely enough (0.966 vs the tuner's
best 0.977) to make the comparison meaningful. The quantity of interest is the *gap*
between A and B, which is a property of the split, not of the architecture.

    python experiments/split_comparison.py --data-dir data --out results/split_comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from knots.data import (  # noqa: E402
    DECORRELATION_FRAMES, KNOTS, blocked_split, frame_autocorrelation,
    load_trajectories, random_split,
)

warnings.filterwarnings("ignore")


def evaluate(X_train, y_train, X_test, y_test, label: str) -> dict:
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_train)
    model = MLPClassifier(hidden_layer_sizes=(256, 256), alpha=1e-4, batch_size=256,
                          learning_rate_init=1e-3, max_iter=25, random_state=0)
    model.fit(scaler.transform(X_train), y_train)
    y_pred = model.predict(scaler.transform(X_test))

    acc = accuracy_score(y_test, y_pred)
    print(f"\n=== {label} ===  train={len(y_train)}  test={len(y_test)}  accuracy={acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=list(KNOTS), digits=3))
    return {
        "accuracy": round(float(acc), 4),
        "per_class": classification_report(y_test, y_pred, target_names=list(KNOTS),
                                           digits=3, output_dict=True),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--embargo", type=int, default=DECORRELATION_FRAMES)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    trajs = load_trajectories(args.data_dir)
    n_frames = sum(len(t) for t in trajs.values())
    print(f"{len(trajs)} classes, {n_frames} frames, {trajs[KNOTS[0]].shape[1]} features")

    # How far apart do two frames have to be before they stop being near-duplicates?
    acf = frame_autocorrelation(trajs[KNOTS[0]])
    print("\nframe-to-frame correlation by lag:")
    for lag, value in acf.items():
        print(f"  lag {lag:>4}: {value:+.4f}")

    random_result = evaluate(*random_split(trajs), "A) random frame split (as in thesis)")
    blocked_result = evaluate(*blocked_split(trajs, embargo=args.embargo),
                              f"B) contiguous blocks, embargo {args.embargo} frames")

    drop = 100 * (random_result["accuracy"] - blocked_result["accuracy"])
    print(f"\n>>> {random_result['accuracy']:.4f} -> {blocked_result['accuracy']:.4f}"
          f"   ({drop:.1f} percentage points attributable to leakage)")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "n_frames": n_frames, "n_features": int(trajs[KNOTS[0]].shape[1]),
            "classes": list(KNOTS), "embargo_frames": args.embargo,
            "autocorrelation_by_lag": {str(k): round(v, 4) for k, v in acf.items()},
            "model": "sklearn MLPClassifier(256, 256), 25 epochs, raw coordinates",
            "random_split": random_result, "blocked_split": blocked_result,
            "drop_percentage_points": round(drop, 1),
        }, indent=2))


if __name__ == "__main__":
    main()
