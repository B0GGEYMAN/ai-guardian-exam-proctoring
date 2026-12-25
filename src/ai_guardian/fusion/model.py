"""Hybrid CNN-LSTM in Keras (needs the optional ``tensorflow`` extra).

Inputs, for a window of W steps::

    frames    (batch, W, 48, 64, 3)  BGR pixels 0-255
    features  (batch, W, 32)         columns of ``pipeline.FEATURES``

A small CNN runs on every frame (TimeDistributed), its embedding is joined with
that step's audio/screen/app/motion/detector features, and an LSTM reads the
sequence. Output: softmax over ``CLASSES``. The layer sizes are our own choice.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import CLASSES
from ..pipeline import FEATURES, THUMBNAIL
from ..sessions import SessionData
from .windows import WINDOW, window_index


def _keras():
    try:
        import tensorflow  # noqa: F401  (the backend Keras runs on)
        import keras
    except ImportError as exc:
        raise RuntimeError(
            "The CNN-LSTM needs TensorFlow: pip install 'ai-guardian[deep]'. "
            "The scikit-learn baseline works without it."
        ) from exc
    return keras


def build_model(train_features: np.ndarray, window: int = WINDOW, lstm_units: int = 48):
    """Build and compile the network.

    ``train_features`` is (T, F) from the *training* sessions only; it sets the
    mean and variance of the built-in feature normalisation.
    """
    keras = _keras()
    layers = keras.layers
    width, height = THUMBNAIL

    cnn = keras.Sequential(
        [
            keras.Input((height, width, 3)),
            layers.Rescaling(1 / 127.5, offset=-1.0),
            layers.Conv2D(12, 3, strides=2, padding="same", activation="relu"),
            layers.Conv2D(24, 3, strides=2, padding="same", activation="relu"),
            layers.Conv2D(32, 3, strides=2, padding="same", activation="relu"),
            layers.Flatten(),
            layers.Dense(32, activation="relu"),
        ],
        name="frame_cnn",
    )
    variance = train_features.var(axis=0)
    normalise = layers.Normalization(
        axis=-1,
        mean=train_features.mean(axis=0).tolist(),
        # A constant training column carries no information; do not blow it up.
        variance=np.where(variance < 1e-6, 1.0, variance).tolist(),
        name="normalise",
    )

    frames = keras.Input((window, height, width, 3), name="frames")
    features = keras.Input((window, len(FEATURES)), name="features")
    visual = layers.TimeDistributed(cnn, name="cnn_per_step")(frames)
    visual = layers.Dropout(0.3)(visual)
    joined = layers.Concatenate()([visual, normalise(features)])
    encoded = layers.LSTM(lstm_units, name="lstm")(joined)
    encoded = layers.Dropout(0.3)(encoded)
    output = layers.Dense(len(CLASSES), activation="softmax", name="classes")(encoded)

    model = keras.Model({"frames": frames, "features": features}, output, name="cnn_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def window_batches(sessions: list[SessionData], window: int, batch: int, shuffle: bool, seed: int = 0):
    """Lazy batches, so that overlapping image windows are never all in memory."""
    keras = _keras()
    labels = np.concatenate([s.labels for s in sessions])
    counts = np.bincount(labels, minlength=len(CLASSES))
    # Square-root balancing: rare classes count more without drowning "normal".
    weights = np.sqrt(len(labels) / np.maximum(counts, 1))
    weights = weights / weights[labels].mean()
    features = np.concatenate([s.features for s in sessions])
    frames = np.concatenate([s.frames for s in sessions])
    starts = np.cumsum([0, *(len(s) for s in sessions[:-1])])
    rows = np.concatenate([a + window_index(len(s), window) for a, s in zip(starts, sessions)])

    class Batches(keras.utils.PyDataset):
        def __init__(self):
            super().__init__(workers=1, use_multiprocessing=False)
            self.rng = np.random.default_rng(seed)
            self.order = np.arange(len(labels))
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(len(self.order) / batch))

        def __getitem__(self, index):
            pick = self.order[index * batch : (index + 1) * batch]
            x = {
                "frames": frames[rows[pick]].astype("float32"),
                "features": features[rows[pick]].astype("float32"),
            }
            return x, labels[pick], weights[labels[pick]].astype("float32")

        def on_epoch_end(self):
            if shuffle:
                self.rng.shuffle(self.order)

    return Batches()


class CnnLstmScorer:
    """The trained network behind the common scorer interface."""

    name = "cnn_lstm"

    def __init__(self, model):
        self.model = model

    @classmethod
    def fit(cls, train: list[SessionData], validation: list[SessionData], epochs: int = 15,
            batch: int = 32, window: int = WINDOW, seed: int = 0, verbose: int = 2):
        """Train with early stopping. Returns (scorer, history dict)."""
        keras = _keras()
        keras.utils.set_random_seed(seed)
        model = build_model(np.concatenate([s.features for s in train]), window)
        history = model.fit(
            window_batches(train, window, batch, shuffle=True, seed=seed),
            validation_data=window_batches(validation, window, batch, shuffle=False),
            epochs=epochs,
            verbose=verbose,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=4, restore_best_weights=True
                )
            ],
        )
        return cls(model), history.history

    def predict_proba(self, windows: np.ndarray, frames: np.ndarray | None = None) -> np.ndarray:
        """``frames`` must be the matching (N, W, 48, 64, 3) windows."""
        if frames is None:
            raise ValueError("the CNN-LSTM needs image windows as well as features")
        batches = []
        for start in range(0, len(windows), 64):
            chunk = {
                "frames": np.asarray(frames[start : start + 64], "float32"),
                "features": np.asarray(windows[start : start + 64], "float32"),
            }
            batches.append(np.asarray(self.model(chunk, training=False)))
        return np.concatenate(batches)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)

    @classmethod
    def load(cls, path: str | Path) -> "CnnLstmScorer":
        return cls(_keras().models.load_model(path))


def predict_session(scorer, session: SessionData, window: int = WINDOW) -> np.ndarray:
    """Per-step class probabilities (T, 6) for any scorer."""
    index = window_index(len(session), window)
    out = []
    for start in range(0, len(index), 256):
        rows = index[start : start + 256]
        images = session.frames[rows] if scorer.name == "cnn_lstm" else None
        out.append(scorer.predict_proba(session.features[rows], images))
    return np.concatenate(out)
