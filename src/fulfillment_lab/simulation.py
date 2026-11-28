"""Event-driven simulation: release, dispatch, completion; drain after arrival horizon."""

from dataclasses import asdict
from time import perf_counter

import pandas as pd

from .data import actual_duration, generate_orders, worker_speed
from .domain import Config, Layout
from .model import DurationEstimator
from .policies import POLICIES, choose_batch
from .routing import route


def simulate(config=Config(), policy="fifo", layout=Layout(), estimator=None, orders=None):
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    if policy in {"batch_ridge", "batch_learned"} and estimator is None:
        raise ValueError("A fitted estimator is required")
    orders = list(generate_orders(config, layout) if orders is None else orders)
    if not orders:
        raise ValueError("At least one order is required")
    if len({o.id for o in orders}) != len(orders):
        raise ValueError("Order IDs must be unique")
    for o in orders:
        if not o.skus or o.units > config.capacity or o.arrival < 0 or o.due < o.arrival:
            raise ValueError("Invalid order or capacity exceeded")
        for sku in o.skus:
            layout.location(sku)
    orders.sort(key=lambda o: (o.arrival, o.id))
    estimator = estimator or DurationEstimator()
    available = [0.0] * config.workers
    queue, records, batches = [], [], []
    now, index = 0.0, 0
    dispatch_seconds = 0.0
    while index < len(orders) or queue:
        while index < len(orders) and orders[index].arrival <= now:
            queue.append(orders[index])
            index += 1
        for worker in range(config.workers):
            if available[worker] > now or not queue:
                continue
            speed = worker_speed(worker)
            start_cpu = perf_counter()
            batch = choose_batch(queue, now, speed, config, layout, policy, estimator)
            predicted = float(estimator.predict([batch], layout, speed)[0])
            dispatch_seconds += perf_counter() - start_cpu
            duration = actual_duration(batch, layout, speed, config.scenario)
            end = now + duration
            available[worker] = end
            metres, points = route(batch, layout)
            bid = len(batches)
            batches.append(
                {
                    "batch_id": bid,
                    "worker": worker,
                    "start": now,
                    "end": end,
                    "distance_m": metres,
                    "units": sum(o.units for o in batch),
                    "orders": len(batch),
                    "predicted_s": predicted,
                    "duration_s": duration,
                    "route": points,
                }
            )
            selected = {o.id for o in batch}
            queue = [o for o in queue if o.id not in selected]
            for o in batch:
                records.append(
                    {
                        "order_id": o.id,
                        "arrival": o.arrival,
                        "due": o.due,
                        "start": now,
                        "finish": end,
                        "worker": worker,
                        "batch_id": bid,
                        "units": o.units,
                        "on_time": end <= o.due,
                        "tardiness_s": max(0, end - o.due),
                        "wait_s": now - o.arrival,
                    }
                )
        future = [t for t in available if t > now]
        if index < len(orders):
            future.append(orders[index].arrival)
        if index < len(orders) or queue:
            now = min(future)
    frame, batch_frame = pd.DataFrame(records), pd.DataFrame(batches)
    finish = float(frame.finish.max())
    metrics = {
        "policy": policy,
        "seed": config.seed,
        "scenario": config.scenario,
        "on_time_rate": float(frame.on_time.mean()),
        "mean_tardiness_s": float(frame.tardiness_s.mean()),
        "p95_tardiness_s": float(frame.tardiness_s.quantile(0.95)),
        "distance_per_order_m": float(batch_frame.distance_m.sum() / len(frame)),
        "completed_per_hour": float(
            (frame.finish <= config.horizon).sum() / (config.horizon / 3600)
        ),
        "drain_time_s": max(0, finish - config.horizon),
        "mean_batch_size": float(batch_frame.orders.mean()),
        "utilization": float(batch_frame.duration_s.sum() / (config.workers * finish)),
        "dispatch_ms_per_batch": dispatch_seconds * 1000 / len(batches),
        "dispatch_mae_s": float((batch_frame.predicted_s - batch_frame.duration_s).abs().mean()),
    }
    return {"config": asdict(config), "metrics": metrics, "orders": frame, "batches": batch_frame}
