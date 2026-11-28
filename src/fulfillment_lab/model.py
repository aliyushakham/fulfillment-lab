"""Pre-dispatch features and held-out synthetic-shift duration regression."""

from itertools import islice

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import actual_duration, generate_orders, worker_speed
from .domain import Config, Layout
from .routing import route

FEATURES = ["distance_m", "units", "stops", "aisles", "fragile_units", "speed_m_s", "batch_orders"]


def features(batch, layout, speed):
    skus = [s for o in batch for s in o.skus]
    return [
        route(batch, layout)[0],
        len(skus),
        len(set(skus)),
        len({s // layout.bays for s in skus}),
        sum(s % 7 == 0 for s in skus),
        speed,
        len(batch),
    ]


class DurationEstimator:
    def __init__(self, kind="physics", model=None):
        if kind not in {"physics", "ridge", "learned"}:
            raise ValueError("Unknown estimator")
        self.kind, self.model = kind, model

    def predict(self, batches, layout, speed):
        x = np.asarray([features(b, layout, speed) for b in batches])
        if self.kind == "physics":
            return 28 + x[:, 0] / x[:, 5] + 8 * x[:, 1]
        if self.model is None:
            raise ValueError("Fit a learned estimator before dispatch")
        return np.maximum(1, self.model.predict(x))


def training_data(seeds, layout=Layout()):
    rows = []
    for seed in seeds:
        orders = generate_orders(Config(seed=seed, orders=180), layout)
        rng = np.random.default_rng(seed + 10000)
        # Historical randomly grouped batches with varying sizes, independent of test shifts.
        shuffled = list(rng.permutation(len(orders)))
        iterator = iter(shuffled)
        while True:
            indexes = list(islice(iterator, int(rng.integers(1, 4))))
            if not indexes:
                break
            batch = [orders[i] for i in indexes]
            speed = worker_speed(int(rng.integers(0, 4)))
            rows.append(
                [seed] + features(batch, layout, speed) + [actual_duration(batch, layout, speed)]
            )
    return pd.DataFrame(rows, columns=["shift_seed"] + FEATURES + ["duration_s"])


def train_estimators(layout=Layout()):
    train = training_data(range(1000, 1030), layout)
    validation = training_data(range(1030, 1040), layout)
    x, y = train[FEATURES].to_numpy(), train.duration_s.to_numpy()
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x, y)
    candidates = []
    for leaves in [7, 15]:
        model = HistGradientBoostingRegressor(
            max_iter=140, max_leaf_nodes=leaves, l2_regularization=1, random_state=0
        ).fit(x, y)
        mae = mean_absolute_error(
            validation.duration_s, model.predict(validation[FEATURES].to_numpy())
        )
        candidates.append((mae, leaves, model))
    _, leaves, model = min(candidates, key=lambda item: item[0])
    estimators = {
        "physics": DurationEstimator(),
        "ridge": DurationEstimator("ridge", ridge),
        "learned": DurationEstimator("learned", model),
    }
    # Test shifts never used for model or hyperparameter selection.
    test = training_data(range(1040, 1050), layout)
    matrix = test[FEATURES].to_numpy()
    scores = {}
    for name, estimator in estimators.items():
        pred = (
            28 + matrix[:, 0] / matrix[:, 5] + 8 * matrix[:, 1]
            if name == "physics"
            else estimator.model.predict(matrix)
        )
        scores[name] = {"test_mae_s": float(mean_absolute_error(test.duration_s, pred))}
    metadata = {
        "train_seeds": [1000, 1029],
        "validation_seeds": [1030, 1039],
        "test_seeds": [1040, 1049],
        "train_rows": len(train),
        "test_rows": len(test),
        "selected_max_leaf_nodes": leaves,
        "scores": scores,
    }
    return estimators, metadata, train
