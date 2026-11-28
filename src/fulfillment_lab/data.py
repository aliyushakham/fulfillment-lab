"""Seeded exogenous arrivals, demand and handling variation shared by policies."""

import numpy as np

from .domain import Config, Layout, Order
from .routing import route


def generate_orders(config=Config(), layout=Layout()):
    rng = np.random.default_rng(config.seed)
    n = config.orders
    if config.scenario == "peak":
        # Same order count, concentrated in the middle of the shift.
        arrivals = np.sort(rng.beta(4, 4, n) * config.horizon)
    else:
        arrivals = np.sort(rng.uniform(0, config.horizon, n))
    size = layout.aisles * layout.bays
    weights = 1 / np.arange(1, size + 1, dtype=float) ** 0.65
    weights /= weights.sum()
    result = []
    for i, arrival in enumerate(arrivals):
        p = (
            weights[::-1]
            if config.scenario == "shift" and arrival > config.horizon / 2
            else weights
        )
        units = int(rng.integers(1, 7))
        skus = tuple(int(s) for s in rng.choice(size, units, p=p))
        # Mixed express/regular orders. Deadline independent of policy and future work.
        slack = float(rng.uniform(350, 650) if rng.random() < 0.3 else rng.uniform(800, 1600))
        noise = float(rng.lognormal(-0.5 * 0.10**2, 0.10))
        result.append(Order(i, float(arrival), float(arrival + slack), skus, noise))
    return result


def worker_speed(worker):
    return 1.0 + 0.12 * (worker % 4)


def actual_duration(batch, layout, speed, scenario="normal"):
    """Hidden simulator response. Predictors cannot call this function at dispatch."""
    metres, _ = route(batch, layout)
    units = sum(o.units for o in batch)
    fragile = sum(s % 7 == 0 for o in batch for s in o.skus)
    handling = 7 * units + 0.9 * units**1.4 + 9 * fragile
    noise = sum(o.units * o.handling_noise for o in batch) / units
    slowdown = 1.25 if scenario == "slow" else 1.0
    return (28 + metres / speed + handling * noise) * slowdown
