"""Shared plots for the dashboard and reproducible report."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .routing import expand_path

COLORS = ["#0d9488", "#6366f1", "#f59e0b", "#e11d48", "#0284c7", "#a855f7"]


def warehouse_figure(layout, batches, time_s=None):
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    for aisle in range(layout.aisles):
        x = aisle * layout.aisle_spacing
        ax.plot([x, x], [0, layout.depth], color="#cbd5e1", lw=2, zorder=1)
        for bay in range(1, layout.bays + 1):
            ax.scatter(x + 0.55, bay * layout.bay_spacing, marker="s", s=16, color="#cbd5e1")
    ax.plot([0, (layout.aisles - 1) * layout.aisle_spacing], [0, 0], color="#94a3b8", lw=2)
    ax.plot(
        [0, (layout.aisles - 1) * layout.aisle_spacing],
        [layout.depth, layout.depth],
        color="#94a3b8",
        lw=2,
    )
    active = (
        batches if time_s is None else batches[(batches.start <= time_s) & (batches.end > time_s)]
    )
    for row in active.itertuples():
        points = np.array(expand_path(row.route, layout))
        ax.plot(
            points[:, 0],
            points[:, 1],
            color=COLORS[int(row.worker) % len(COLORS)],
            alpha=0.8,
            lw=2,
            label=f"Picker {row.worker + 1} · batch {row.batch_id}",
        )
    ax.scatter(0, 0, color="#0f172a", s=90, marker="D", zorder=5)
    ax.annotate("DEPOT", (0, 0), xytext=(5, -18), textcoords="offset points", fontsize=8)
    ax.set(
        xlabel="Width (m)",
        ylabel="Depth (m)",
        title="Active batch routes · front/back cross aisles",
    )
    ax.set_aspect("equal")
    if len(active):
        ax.legend(loc="upper left", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def timeline_figure(batches, workers):
    fig, ax = plt.subplots(figsize=(10, 3), layout="constrained")
    for row in batches.itertuples():
        ax.broken_barh(
            [(row.start / 60, row.duration_s / 60)],
            (row.worker - 0.32, 0.64),
            facecolors=COLORS[int(row.worker) % len(COLORS)],
            edgecolors="white",
            linewidth=0.5,
        )
    ax.set(
        xlabel="Minutes since shift start",
        ylabel="Picker",
        yticks=range(workers),
        yticklabels=[str(i + 1) for i in range(workers)],
        title="Dispatch and completion timeline",
    )
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def comparison_figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, metric, title, multiplier in [
        (axes[0], "on_time_rate", "Orders completed on time (%)", 100),
        (axes[1], "distance_per_order_m", "Walking distance per order (m)", 1),
    ]:
        frame = summary[summary.metric == metric]
        scenarios = list(frame.scenario.unique())
        policies = list(frame.policy.unique())
        width = 0.8 / len(policies)
        for j, policy in enumerate(policies):
            subset = frame[frame.policy == policy].set_index("scenario").loc[scenarios]
            pos = np.arange(len(scenarios)) - 0.4 + (j + 0.5) * width
            ax.bar(
                pos,
                subset["mean"] * multiplier,
                width,
                label=policy,
                color=COLORS[j],
                yerr=np.vstack(
                    [
                        (subset["mean"] - subset.ci_low) * multiplier,
                        (subset.ci_high - subset["mean"]) * multiplier,
                    ]
                ),
                capsize=2,
            )
        ax.set(xticks=range(len(scenarios)), xticklabels=scenarios, title=title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3)
    fig.suptitle("FulfillmentLab · synthetic shifts · 95% bootstrap intervals", fontsize=14)
    return fig
