"""Model architectures.

`build_cnn` is the architecture from `original/model2_cnn_closed_knots.py`, unchanged
in shape and hyper-parameters. `build_mlp` is the tuned dense network from
`original/FFNN_MLP/`. `build_resnet_cnn` wires up the residual block that the original
scripts defined but never actually called — it is offered here as an option and was
NOT used to produce any number reported in the thesis.
"""

from __future__ import annotations

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Activation, Add, BatchNormalization, Conv1D, Dense, Dropout, Flatten, Input,
    MaxPooling1D,
)
from tensorflow.keras.optimizers import Adam


def _compile(model: Model, learning_rate: float) -> Model:
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn(n_features: int, n_classes: int, learning_rate: float = 1e-4) -> Model:
    """1D CNN over the flattened (128 beads x 3 coords) frame."""
    inputs = Input(shape=(n_features, 1))
    x = Conv1D(128, kernel_size=5, activation="relu")(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)

    x = Conv1D(256, kernel_size=5, activation="relu")(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)

    x = Flatten()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(n_classes, activation="softmax")(x)
    return _compile(Model(inputs, outputs), learning_rate)


def residual_block(x, filters: int, kernel_size: int):
    """Pre-activation-free residual block, as defined in the original scripts.

    Note the identity shortcut requires the incoming tensor to already have `filters`
    channels; the original definition had the same constraint and was never exercised.
    """
    y = Conv1D(filters, kernel_size, padding="same", activation="relu")(x)
    y = Conv1D(filters, kernel_size, padding="same")(y)
    out = Add()([x, y])
    return Activation("relu")(out)


def build_resnet_cnn(n_features: int, n_classes: int, learning_rate: float = 1e-4) -> Model:
    """Residual variant. Not used for any reported result — provided for comparison."""
    inputs = Input(shape=(n_features, 1))
    x = Conv1D(128, kernel_size=5, padding="same", activation="relu")(inputs)
    x = BatchNormalization()(x)
    x = residual_block(x, 128, 5)
    x = MaxPooling1D(pool_size=2)(x)

    x = Conv1D(256, kernel_size=5, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)
    x = residual_block(x, 256, 5)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)

    x = Flatten()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(n_classes, activation="softmax")(x)
    return _compile(Model(inputs, outputs), learning_rate)


def build_mlp(n_features: int, n_classes: int, units: int = 256,
              dropout_1: float = 0.2, dropout_2: float = 0.1,
              learning_rate: float = 3.63e-4) -> Model:
    """Dense baseline. Defaults are the best trial from the 30-trial random search
    (trial_07, val_accuracy 0.9773) — see results/tuner_trials.csv.
    """
    inputs = Input(shape=(n_features,))
    x = Dense(units, activation="relu")(inputs)
    x = Dropout(dropout_1)(x)
    x = Dense(units, activation="relu")(x)
    x = Dropout(dropout_2)(x)
    outputs = Dense(n_classes, activation="softmax")(x)
    return _compile(Model(inputs, outputs), learning_rate)


ARCHITECTURES = {"cnn": build_cnn, "resnet": build_resnet_cnn, "mlp": build_mlp}
