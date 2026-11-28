"""Paired simulation experiments, seed-level bootstrap, SQL logs and report exports."""

import json
import platform
import sqlite3
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import generate_orders
from .domain import Config, Layout
from .model import train_estimators
from .optimization import exact_partition
from .plots import comparison_figure, timeline_figure, warehouse_figure
from .policies import POLICIES, choose_batch
from .routing import route
from .simulation import simulate

METRICS = [
    "on_time_rate",
    "distance_per_order_m",
    "mean_tardiness_s",
    "completed_per_hour",
    "drain_time_s",
]


def bootstrap(values, seed=2026):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def summarize(frame):
    rows, differences = [], []
    for (scenario, policy), group in frame.groupby(["scenario", "policy"], sort=True):
        baseline = frame[(frame.scenario == scenario) & (frame.policy == "fifo")].set_index("seed")
        for metric in METRICS:
            mean, low, high = bootstrap(group[metric])
            rows.append(
                dict(
                    scenario=scenario,
                    policy=policy,
                    metric=metric,
                    mean=mean,
                    ci_low=low,
                    ci_high=high,
                    seeds=len(group),
                )
            )
            aligned = group.set_index("seed")[metric] - baseline[metric]
            delta, low, high = bootstrap(aligned)
            differences.append(
                dict(
                    scenario=scenario,
                    policy=policy,
                    metric=metric,
                    delta=delta,
                    ci_low=low,
                    ci_high=high,
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(differences)


def run_experiment(output, seeds=10, orders=240, progress=print):
    if seeds < 2:
        raise ValueError("At least two seeds are required for an experiment")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    layout = Layout()
    estimators, model_meta, train = train_estimators(layout)
    train.to_csv(output / "training_batches.csv", index=False)
    configs, metrics, all_orders, all_batches = [], [], [], []
    demo = None
    for scenario in ["normal", "peak", "shift", "slow"]:
        for seed in range(42, 42 + seeds):
            config = Config(seed=seed, orders=orders, scenario=scenario)
            configs.append(asdict(config))
            shared_orders = generate_orders(config, layout)
            for policy in POLICIES:
                kind = (
                    policy.removeprefix("batch_")
                    if policy in {"batch_ridge", "batch_learned"}
                    else "physics"
                )
                result = simulate(config, policy, layout, estimators[kind], shared_orders)
                metrics.append(result["metrics"])
                for table, dest in [("orders", all_orders), ("batches", all_batches)]:
                    frame = result[table].drop(columns=["route"], errors="ignore").copy()
                    frame["policy"], frame["scenario"], frame["seed"] = policy, scenario, seed
                    dest.append(frame)
                if scenario == "normal" and seed == 42 and policy == "batch_learned":
                    demo = result
            progress(f"Completed {scenario}, seed {seed}")
    frame = pd.DataFrame(metrics)
    summary, differences = summarize(frame)
    frame.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    differences.to_csv(output / "paired_vs_fifo.csv", index=False)
    with sqlite3.connect(output / "events.sqlite") as connection:
        pd.concat(all_orders, ignore_index=True).to_sql(
            "order_events", connection, if_exists="replace", index=False
        )
        pd.concat(all_batches, ignore_index=True).to_sql(
            "batch_events", connection, if_exists="replace", index=False
        )
    wave = generate_orders(Config(seed=500, orders=10), layout)
    exact = exact_partition(wave, layout)
    queue, greedy_cost = list(wave), 0
    while queue:
        batch = choose_batch(queue, 0, 1, Config(), layout, "batch_distance")
        greedy_cost += route(batch, layout)[0]
        ids = {o.id for o in batch}
        queue = [o for o in queue if o.id not in ids]
    exact.update(
        greedy_distance_m=greedy_cost, greedy_gap_pct=100 * (greedy_cost / exact["distance_m"] - 1)
    )
    manifest = {
        "schema_version": 1,
        "data": "synthetic",
        "layout": asdict(layout),
        "configs": configs,
        "model": model_meta,
        "static_wave": exact,
        "python": platform.python_version(),
        "versions": {
            p: version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]
        },
        "bootstrap": {"resamples": 2000, "seed": 2026, "unit": "simulation shift seed"},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    fig = comparison_figure(summary)
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    fig = warehouse_figure(layout, demo["batches"], time_s=3600)
    fig.savefig(output / "warehouse.png", dpi=150)
    plt.close(fig)
    fig = timeline_figure(demo["batches"], 4)
    fig.savefig(output / "timeline.png", dpi=150)
    plt.close(fig)
    write_report(output, summary, differences, manifest)
    return frame


def write_report(output, summary, differences, manifest):
    lines = [
        "# FulfillmentLab — measured experiment report",
        "",
        "All results are from a synthetic warehouse, not Ozon or a production deployment.",
        "",
        "## Protocol",
        "",
        f"{len(manifest['configs'])} shifts × {len(POLICIES)} policies. Identical arrivals, items, deadlines and latent handling noise per paired shift.",
        "95% percentile bootstrap intervals resample whole seeds (2,000 draws); orders within a shift are not treated as independent observations.",
        "Hyperparameters are selected on separate synthetic validation shifts. Test scenarios are never used for fitting.",
        "",
        "## Duration prediction on held-out batches",
        "",
        "| Estimator | MAE, seconds |",
        "|---|---:|",
    ]
    for name, score in manifest["model"]["scores"].items():
        lines.append(f"| {name} | {score['test_mae_s']:.2f} |")
    lines += [
        "",
        "## End-to-end results",
        "",
        "| Scenario | Policy | On-time % [95% CI] | Distance/order, m | Mean tardiness, s |",
        "|---|---|---:|---:|---:|",
    ]
    for (scenario, policy), group in summary.groupby(["scenario", "policy"]):
        g = group.set_index("metric")
        sla = g.loc["on_time_rate"]
        lines.append(
            f"| {scenario} | {policy} | {100 * sla['mean']:.1f} [{100 * sla.ci_low:.1f}, {100 * sla.ci_high:.1f}] | {g.loc['distance_per_order_m', 'mean']:.1f} | {g.loc['mean_tardiness_s', 'mean']:.1f} |"
        )
    lines += [
        "",
        "![Policy comparison](comparison.png)",
        "",
        "## Paired improvement over FIFO",
        "",
        "Positive on-time differences are better. Intervals apply to paired differences, not independent policy samples.",
        "",
        "| Scenario | Policy | On-time difference, percentage points [95% CI] |",
        "|---|---|---:|",
    ]
    for row in differences[
        (differences.metric == "on_time_rate") & (differences.policy != "fifo")
    ].itertuples():
        lines.append(
            f"| {row.scenario} | {row.policy} | {100 * row.delta:.1f} [{100 * row.ci_low:.1f}, {100 * row.ci_high:.1f}] |"
        )
    exact = manifest["static_wave"]
    lines += [
        "",
        "## Exact small-wave benchmark",
        "",
        f"Ten orders, distance-only static partition: MILP {exact['distance_m']:.1f} m; greedy {exact['greedy_distance_m']:.1f} m; greedy gap {exact['greedy_gap_pct']:.1f}%. Solver gap: {exact['mip_gap']:.1%}.",
        "Exactness covers batch partitioning over fixed heuristic route costs. This is not an exact routing or online scheduling result.",
        "",
        "## Interpretation and limitations",
        "",
        "Compare prediction MAE with operational metrics: better regression does not guarantee better dispatch. Policies use approximate local objectives and see different batches as their decisions diverge.",
        "The generator and models share a synthetic world. Held-out seeds test generalization inside that world, not transfer to real warehouses. The slow scenario is an unobserved 25% service-time increase.",
        "No congestion, inventory depletion, packing stations, breaks, replenishment or real pick scans. The model predicts batch duration, not arrival demand. All orders finish at return to depot; the simulation drains after arrivals stop.",
        "Runtime is hardware-dependent and is recorded separately in runs.csv. Intervals are descriptive, unadjusted for multiple comparisons. More seeds are needed for high-confidence conclusions.",
        "",
        "## Reproduce",
        "",
        "```bash",
        f"fulfillment-lab experiment --seeds {len(manifest['configs']) // 4} --orders {manifest['configs'][0]['orders']} --output artifacts/reproduction",
        "```",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
