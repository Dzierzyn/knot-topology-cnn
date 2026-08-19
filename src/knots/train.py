"""Train one architecture under one splitting strategy, and report honest metrics.

    python -m knots.train --arch cnn --split blocked --epochs 50

Every number this prints is tagged with the split that produced it, because that tag
is the difference between 0.97 and 0.60.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from .data import KNOTS, blocked_split, load_trajectories, random_split
from .models import ARCHITECTURES


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=sorted(ARCHITECTURES), default="cnn")
    p.add_argument("--split", choices=("random", "blocked"), default="blocked",
                   help="'random' reproduces the thesis evaluation and leaks; "
                        "'blocked' is the corrected one")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--center", action="store_true",
                   help="subtract per-class mean structure (as in original/model1_cnn.py)")
    p.add_argument("--out", default=None, help="write metrics to this JSON file")
    args = p.parse_args()

    from tensorflow.keras.utils import to_categorical

    trajs = load_trajectories(args.data_dir, center=args.center)
    split = random_split if args.split == "random" else blocked_split
    X_train, y_train, X_test, y_test = split(trajs)

    scaler = StandardScaler().fit(X_train)       # fit on train only
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    if args.arch in ("cnn", "resnet"):           # conv layers want a channel axis
        X_train = X_train[..., None]
        X_test = X_test[..., None]

    model = ARCHITECTURES[args.arch](X_train.shape[1], len(KNOTS))
    model.fit(X_train, to_categorical(y_train), validation_split=0.1,
              epochs=args.epochs, batch_size=args.batch_size)

    y_pred = np.argmax(model.predict(X_test), axis=1)
    report = classification_report(y_test, y_pred, target_names=list(KNOTS), digits=3)
    print(f"\nsplit={args.split}  arch={args.arch}  centred={args.center}")
    print(report)
    print("confusion matrix:\n", confusion_matrix(y_test, y_pred))

    if args.out:
        Path(args.out).write_text(json.dumps({
            "arch": args.arch, "split": args.split, "centered": args.center,
            "epochs": args.epochs,
            "report": classification_report(y_test, y_pred, target_names=list(KNOTS),
                                            digits=3, output_dict=True),
        }, indent=2))


if __name__ == "__main__":
    main()
