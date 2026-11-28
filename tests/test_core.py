from dataclasses import replace
from functools import lru_cache
from itertools import combinations

import numpy as np
import pytest

from fulfillment_lab.data import generate_orders
from fulfillment_lab.domain import Config, Layout, Order
from fulfillment_lab.model import DurationEstimator, features, train_estimators
from fulfillment_lab.optimization import exact_partition
from fulfillment_lab.policies import choose_batch
from fulfillment_lab.routing import DEPOT, distance, expand_path, path_length, route
from fulfillment_lab.simulation import simulate


@pytest.mark.parametrize("policy", ["fifo", "edd", "batch_distance", "batch_physics"])
def test_conservation_capacity_and_nonoverlap(policy):
    config = Config(orders=65, workers=3, capacity=12, scenario="peak")
    result = simulate(config, policy)
    orders, batches = result["orders"], result["batches"]
    assert sorted(orders.order_id) == list(range(config.orders))
    assert (orders.start >= orders.arrival).all()
    assert (orders.finish > orders.start).all()
    assert (batches.units <= config.capacity).all()
    assert (batches.orders <= config.max_batch).all()
    for _, group in batches.groupby("worker"):
        group = group.sort_values("start")
        assert np.all(group.start.to_numpy()[1:] >= group.end.to_numpy()[:-1])
    assert 0 <= result["metrics"]["utilization"] <= 1


def test_cross_aisle_geometry():
    layout = Layout()
    a, b = (0, 12), (3, 12)
    assert distance(a, b, layout) == 27  # cannot cross directly through racks
    points = expand_path([DEPOT, a, b, DEPOT], layout)
    manhattan = sum(abs(x[0] - y[0]) + abs(x[1] - y[1]) for x, y in zip(points, points[1:]))
    assert manhattan == path_length([DEPOT, a, b, DEPOT], layout)
    for x, y in zip(points, points[1:]):
        assert x[0] == y[0] or (x[1] == y[1] and x[1] in (0, layout.depth))


def test_route_visits_every_unique_location_and_returns():
    layout = Layout()
    orders = [Order(0, 0, 1000, (0, 0, 25, 90))]
    metres, points = route(orders, layout)
    assert points[0] == points[-1] == DEPOT
    assert set(points[1:-1]) == {layout.location(s) for s in orders[0].skus}
    assert metres == path_length(points, layout)


def test_no_future_information_and_reproducibility():
    config = Config(orders=1)
    first = Order(1, 0, 1000, (3, 12))
    future = Order(2, 10000, 11000, (7,))
    a = simulate(config, "batch_physics", orders=[first])
    b = simulate(config, "batch_physics", orders=[first, future])
    assert a["orders"].iloc[0].to_dict() == b["orders"].iloc[0].to_dict()
    assert generate_orders(Config(seed=10)) == generate_orders(Config(seed=10))
    c = simulate(config, "batch_physics", orders=[first])
    assert a["orders"].equals(c["orders"])


def test_features_do_not_include_latent_noise_or_deadline():
    o = Order(1, 0, 100, (0, 2, 14), 1)
    changed = replace(o, handling_noise=100, due=20000)
    assert features([o], Layout(), 1) == features([changed], Layout(), 1)


def test_earliest_deadline_anchor_and_unit_capacity():
    orders = [Order(1, 0, 100, (1,) * 6), Order(2, 0, 200, (1,) * 6)]
    selected = choose_batch(orders, 0, 1, Config(capacity=6), Layout(), "batch_distance")
    assert [o.id for o in selected] == [1]


def test_exact_partition_matches_independent_enumeration():
    layout = Layout()
    orders = generate_orders(Config(seed=9, orders=7), layout)
    result = exact_partition(orders, layout, capacity=10, max_batch=3)

    @lru_cache(None)
    def oracle(remaining):
        if not remaining:
            return 0
        best = float("inf")
        for n in range(min(2, len(remaining) - 1) + 1):
            for tail in combinations(remaining[1:], n):
                subset = (remaining[0],) + tail
                batch = [orders[i] for i in subset]
                if sum(o.units for o in batch) <= 10:
                    rest = tuple(i for i in remaining if i not in subset)
                    best = min(best, route(batch, layout)[0] + oracle(rest))
        return best

    assert result["distance_m"] == pytest.approx(oracle(tuple(range(len(orders)))))
    assert sorted(i for b in result["batches"] for i in b) == list(range(7))
    assert result["mip_gap"] == 0


def test_training_splits_and_learned_policy():
    models, meta, train = train_estimators()
    assert train.shift_seed.max() < meta["validation_seeds"][0]
    assert meta["validation_seeds"][1] < meta["test_seeds"][0]
    for name in ["ridge", "learned"]:
        result = simulate(Config(orders=20), "batch_" + name, estimator=models[name])
        assert len(result["orders"]) == 20
        assert np.isfinite(result["batches"].predicted_s).all()
        assert (result["batches"].predicted_s > 0).all()


@pytest.mark.parametrize(
    "kwargs", [{"orders": 0}, {"workers": 0}, {"capacity": 1}, {"scenario": "unknown"}]
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_invalid_policy_and_unfitted_model():
    with pytest.raises(ValueError):
        simulate(Config(orders=1), "typo")
    with pytest.raises(ValueError):
        simulate(Config(orders=1), "batch_learned")
    with pytest.raises(ValueError):
        DurationEstimator("learned").predict([generate_orders(Config(orders=1))], Layout(), 1)
