"""Exact static set partitioning for small waves, NOT globally optimal online scheduling."""

from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .routing import route


def exact_partition(orders, layout, capacity=18, max_batch=3):
    """Minimize total fixed heuristic route cost; every order covered exactly once.

    The MILP is exact over all capacity-feasible subsets up to max_batch.
    Routes themselves use nearest-neighbour + 2-opt, not an exact TSP solver.
    """
    if not orders or len(orders) > 14:
        raise ValueError("Use 1..14 orders for the exact benchmark")
    if capacity < 1 or max_batch < 1 or len({o.id for o in orders}) != len(orders):
        raise ValueError("Invalid capacity, batch size, or duplicate IDs")
    if any(o.units > capacity for o in orders):
        raise ValueError("An order exceeds cart capacity")
    subsets, costs = [], []
    for size in range(1, min(max_batch, len(orders)) + 1):
        for subset in combinations(range(len(orders)), size):
            batch = [orders[i] for i in subset]
            if sum(o.units for o in batch) <= capacity:
                subsets.append(subset)
                costs.append(route(batch, layout)[0])
    matrix = np.zeros((len(orders), len(subsets)))
    for j, subset in enumerate(subsets):
        matrix[list(subset), j] = 1
    result = milp(
        np.array(costs),
        integrality=np.ones(len(costs)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, 1, 1),
        options={"time_limit": 20},
    )
    if not result.success:
        raise RuntimeError(f"Optimality not certified: {result.message}")
    selected = [subsets[j] for j, value in enumerate(result.x) if value > 0.5]
    return {
        "batches": [[orders[i].id for i in subset] for subset in selected],
        "distance_m": float(result.fun),
        "candidate_subsets": len(subsets),
        "mip_gap": float(result.mip_gap),
    }
