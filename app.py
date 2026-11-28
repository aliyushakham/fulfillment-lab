"""Local interactive experiment explorer. Run: streamlit run app.py."""

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from fulfillment_lab.domain import Config, Layout
from fulfillment_lab.model import train_estimators
from fulfillment_lab.plots import timeline_figure, warehouse_figure
from fulfillment_lab.simulation import simulate

st.set_page_config(page_title="FulfillmentLab", page_icon="📦", layout="wide")
st.markdown(
    """<style>
.block-container {padding-top:4rem; max-width:1440px;}
[data-testid="stMetric"] {background:#f1f5f9;border-radius:12px;padding:18px;}
[data-testid="stMetricLabel"] {color:#475569;}
</style>""",
    unsafe_allow_html=True,
)
st.caption("OPERATIONS RESEARCH / MACHINE LEARNING / REPRODUCIBLE EXPERIMENTS")
st.title("FulfillmentLab")
st.markdown("### Better picking decisions. Measured, not assumed.")
st.write(
    "Compare dispatch strategies on the same synthetic shift. Explore the trade-off between walking distance, deadlines and prediction quality."
)
LABELS = {
    "fifo": "FIFO · one order",
    "edd": "Earliest deadline · one order",
    "batch_distance": "Batch · distance only",
    "batch_physics": "Batch · engineering estimate",
    "batch_ridge": "Batch · linear regression",
    "batch_learned": "Batch · gradient boosting",
}
SCENARIOS = {
    "normal": "Normal demand",
    "peak": "Mid-shift arrival peak",
    "shift": "Popularity shift",
    "slow": "Unobserved service slowdown +25%",
}


@st.cache_resource
def models():
    return train_estimators()


@st.cache_data(max_entries=24)
def run(config_dict, policy):
    estimator = None
    if policy in {"batch_ridge", "batch_learned"}:
        estimator = models()[0][policy.removeprefix("batch_")]
    return simulate(Config(**config_dict), policy, estimator=estimator)


with st.sidebar:
    st.header("Shift configuration")
    with st.form("settings"):
        scenario = st.selectbox("Scenario", list(SCENARIOS), format_func=SCENARIOS.get)
        orders = st.slider("Orders arriving in two hours", 60, 420, 240, 30)
        workers = st.slider("Pickers", 2, 8, 4)
        seed = st.number_input("Random seed", min_value=0, max_value=999, value=42)
        capacity = st.slider("Cart capacity · units", 6, 30, 18)
        left = st.selectbox("Baseline", list(LABELS), format_func=LABELS.get)
        right = st.selectbox("Challenger", list(LABELS), index=3, format_func=LABELS.get)
        st.form_submit_button("Run comparison", type="primary", use_container_width=True)
    st.divider()
    st.caption("Synthetic data · no external APIs · no customer data")
    st.caption(
        "A route visits SKU locations and returns to the depot. Orders complete when their batch returns."
    )

config = Config(
    seed=int(seed), orders=orders, workers=workers, capacity=capacity, scenario=scenario
)
with st.spinner("Simulating identical shifts…"):
    baseline = run(asdict(config), left)
    challenger = run(asdict(config), right)
a, b = baseline["metrics"], challenger["metrics"]
st.caption(
    f"{SCENARIOS[scenario]} / seed {seed} / {orders} orders / {workers} pickers / 120-minute arrival window"
)
cols = st.columns(4)
cols[0].metric(
    "Challenger · on-time orders",
    f"{b['on_time_rate']:.1%}",
    f"{100 * (b['on_time_rate'] - a['on_time_rate']):+.1f} pp vs baseline",
)
cols[1].metric(
    "Walking / order",
    f"{b['distance_per_order_m']:.1f} m",
    f"{b['distance_per_order_m'] - a['distance_per_order_m']:+.1f} m",
    delta_color="inverse",
)
cols[2].metric(
    "Mean tardiness",
    f"{b['mean_tardiness_s'] / 60:.1f} min",
    f"{(b['mean_tardiness_s'] - a['mean_tardiness_s']) / 60:+.1f} min",
    delta_color="inverse",
)
cols[3].metric("Mean batch size", f"{b['mean_batch_size']:.2f}")
replay, results, study, method = st.tabs(
    ["Shift replay", "Metrics & event log", "Multi-seed study", "How it works"]
)
with replay:
    end = int(max(baseline["orders"].finish.max(), challenger["orders"].finish.max())) + 1
    time_s = st.slider("Replay time · seconds", 0, end, min(3600, end), step=1)
    st.caption(
        "The map shows full routes of batches active at this instant, not interpolated picker positions."
    )
    for column, result, label in zip(st.columns(2), [baseline, challenger], [left, right]):
        with column:
            st.subheader(LABELS[label])
            events = result["orders"]
            arrived = int((events.arrival <= time_s).sum())
            completed = int((events.finish <= time_s).sum())
            queued = int(((events.arrival <= time_s) & (events.start > time_s)).sum())
            st.caption(f"Arrived {arrived} · completed {completed} · waiting {queued}")
            fig = warehouse_figure(Layout(), result["batches"], time_s)
            st.pyplot(fig)
            plt.close(fig)
    fig = timeline_figure(challenger["batches"], workers)
    st.pyplot(fig)
    plt.close(fig)
with results:
    st.dataframe(pd.DataFrame([a, b]).set_index("policy"), use_container_width=True)
    st.caption(
        "Throughput counts completions within the 120-minute arrival window; drain time measures work after it. On-time rate covers all orders, including drained orders."
    )
    st.subheader("Challenger · order events")
    st.dataframe(challenger["orders"].sort_values("arrival"), use_container_width=True)
    st.download_button(
        "Download order events · CSV",
        challenger["orders"].to_csv(index=False),
        "order_events.csv",
        "text/csv",
    )
    st.download_button(
        "Download configuration · JSON",
        json.dumps(asdict(config), indent=2),
        "config.json",
        "application/json",
    )
with study:
    path = Path(__file__).parent / "docs" / "benchmark"
    if (path / "comparison.png").exists():
        st.image(str(path / "comparison.png"))
        st.caption(
            "Saved benchmark. Sidebar changes affect the live comparison only. Intervals resample complete shift seeds."
        )
        st.dataframe(pd.read_csv(path / "summary.csv"), use_container_width=True)
    else:
        st.info("Generate the study with fulfillment-lab experiment --output docs/benchmark")
with method:
    st.markdown("""
**1. Arrivals.** Seeded orders carry item locations and express/regular deadlines. Every strategy receives the same orders and latent handling variation.

**2. Decisions.** When a picker is free, the dispatcher sees only released, unassigned orders. FIFO and EDD take one order. Batching searches feasible subsets containing the earliest-deadline order.

**3. Routes.** Nearest-neighbour plus bounded 2-opt, with travel only through the front/back cross aisles. Capacity limits count units, not distinct SKUs.

**4. Prediction.** Engineering estimate, Ridge, or gradient boosting predict batch duration from information available before dispatch. Prediction-aware policies minimize predicted seconds per order plus a fixed tardiness penalty.

**5. Evaluation.** Test shifts are disjoint from training and validation. A separate small-wave MILP certifies batch-partition optimality for fixed route costs; the online dispatcher is a heuristic.

**Scope.** This is a research simulator. There is no aisle congestion, replenishment, stock depletion, packing or production integration. The learned task is duration prediction, not arrival forecasting. The generator is deliberately documented, so a good fit is not evidence of real-world transfer.
""")
