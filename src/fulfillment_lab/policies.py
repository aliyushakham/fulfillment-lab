"""Online policies share arrivals, route construction, capacity and worker availability."""

from itertools import combinations

import numpy as np

from .model import DurationEstimator
from .routing import route

POLICIES = ("fifo", "edd", "batch_distance", "batch_physics", "batch_ridge", "batch_learned")


def choose_batch(queue, now, speed, config, layout, policy, estimator=None):
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    if policy == "fifo":
        return [min(queue, key=lambda o: (o.arrival, o.id))]
    ordered = sorted(queue, key=lambda o: (o.due, o.id))
    if policy == "edd":
        return ordered[:1]
    # Always include the earliest-deadline order: bounded lookahead cannot starve it.
    anchor, others = ordered[0], ordered[1 : config.candidate_pool]
    candidates = []
    for size in range(1, min(config.max_batch, len(ordered)) + 1):
        for tail in combinations(others, size - 1):
            batch = (anchor,) + tail
            if sum(o.units for o in batch) <= config.capacity:
                candidates.append(batch)
    if policy == "batch_distance":
        scores = [route(b, layout)[0] / len(b) for b in candidates]
    else:
        estimator = estimator or DurationEstimator()
        durations = estimator.predict(candidates, layout, speed)
        # Seconds per order plus predicted tardiness, with a predeclared weight.
        scores = [
            (duration + 4 * sum(max(0, now + duration - o.due) for o in batch)) / len(batch)
            for batch, duration in zip(candidates, durations)
        ]
    return list(candidates[int(np.argmin(scores))])
