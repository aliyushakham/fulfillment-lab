"""Front/back cross-aisle metric; no walking through shelving."""

from functools import lru_cache

from .domain import Layout

DEPOT = (0.0, 0.0)


def distance(a, b, layout):
    if a[0] == b[0]:
        return abs(a[1] - b[1])
    return abs(a[0] - b[0]) + min(a[1] + b[1], 2 * layout.depth - a[1] - b[1])


def path_length(points, layout):
    return sum(distance(a, b, layout) for a, b in zip(points, points[1:]))


def expand_path(points, layout):
    """Turn metric edges into legal polylines for plotting."""
    result = [points[0]]
    for a, b in zip(points, points[1:]):
        if a[0] != b[0]:
            y = 0.0 if a[1] + b[1] <= layout.depth else layout.depth
            result.extend([(a[0], y), (b[0], y)])
        result.append(b)
    return result


@lru_cache(maxsize=30000)
def _route(skus, layout):
    remaining = {layout.location(sku) for sku in skus}
    points = [DEPOT]
    while remaining:
        nxt = min(remaining, key=lambda p: (distance(points[-1], p, layout), p))
        points.append(nxt)
        remaining.remove(nxt)
    points.append(DEPOT)
    # Deterministic first-improvement 2-opt; fixed bound keeps online dispatch bounded.
    for _ in range(4):
        improved = False
        for i in range(1, len(points) - 2):
            for j in range(i + 1, len(points) - 1):
                old = distance(points[i - 1], points[i], layout) + distance(
                    points[j], points[j + 1], layout
                )
                new = distance(points[i - 1], points[j], layout) + distance(
                    points[i], points[j + 1], layout
                )
                if new < old - 1e-9:
                    points[i : j + 1] = reversed(points[i : j + 1])
                    improved = True
        if not improved:
            break
    return path_length(points, layout), tuple(points)


def route(orders, layout=Layout()):
    return _route(tuple(sorted({sku for o in orders for sku in o.skus})), layout)
