# Methodology and model card

## Problem and units

A picker leaves a depot with a batch of orders, visits the required SKU locations, and returns to the depot. All orders in that batch complete on return. Time is measured in **seconds**, distance in **metres**, capacity in **units** (including repeated units of the same SKU).

The dispatcher can observe released orders, their deadlines and item locations, cart capacity and nominal picker speed. It cannot observe future arrivals or latent handling variation. It dispatches immediately when a picker is idle and a queue is nonempty; waiting deliberately to form a larger batch is outside this version.

## Warehouse geometry

Eight parallel aisles, 12 pick locations per aisle, 3 m between aisles and 2 m between locations. Aisles connect only at the front and back cross aisles. The depot is at `(0, 0)`.

For points in the same aisle, distance is the absolute depth difference. Otherwise:

```
d(a,b) = |xa-xb| + min(ya+yb, 2*depth-ya-yb)
```

Routes use deterministic nearest neighbour followed by at most four 2-opt passes. Every route visits all unique SKU locations and returns to the depot. This is a routing heuristic, not an optimal TSP solver.

## Synthetic data-generating process

A seed controls arrival times, item selections, deadlines and order-level latent handling variation. Normal arrivals are uniform over a two-hour shift; peak arrivals follow a scaled Beta(4,4) distribution with the **same total count**. Item popularity follows a power law with exponent 0.65. Each order contains 1–6 units. Thirty percent of orders receive 350–650 seconds of slack; others receive 800–1,600 seconds.

Scenarios:

- `normal`: baseline distribution.
- `peak`: arrivals concentrate mid-shift; total order count is unchanged.
- `shift`: the item-popularity vector reverses after the shift midpoint.
- `slow`: actual service durations increase 25%; predictors do not observe this multiplier.

Latent handling noise is drawn once per order from a mean-one lognormal distribution and reused across policies. No policy-dependent global random-number stream is used. Batch composition changes the aggregation of that same order-level variation.

The synthetic service response is:

```
T = (28 + distance/speed
     + (7*units + 0.9*units**1.4 + 9*fragile_units) * weighted_noise)
    * scenario_slowdown
```

Every seventh SKU is designated fragile. These coefficients are illustrative assumptions, not estimates from a real warehouse. They are intentionally visible so users can audit what the model is learning.

## Dispatch policies

| Policy | Batch construction | Objective |
|---|---|---|
| FIFO | One oldest order | Arrival priority |
| EDD | One earliest-deadline order | Deadline priority |
| Distance batching | Feasible subsets anchored on EDD | Route metres / orders |
| Physics batching | Same candidate set | Estimated seconds + tardiness penalty |
| Ridge batching | Same candidate set | Learned seconds + tardiness penalty |
| Boosting batching | Same candidate set | Learned seconds + tardiness penalty |

Batch candidates contain the earliest-deadline order plus combinations from the first 10 queued orders by deadline. Maximum batch size is three orders by default. Total units cannot exceed cart capacity. The objective for prediction-aware policies is:

```
score(B) = (predicted_duration(B)
            + 4 * sum(max(0, now + predicted_duration(B) - due_i))) / len(B)
```

The penalty 4 and candidate bounds are fixed design choices, not tuned on evaluation seeds. All policies share routing and worker speeds. Assigned batches are non-preemptive. Pickers can share aisles without interference; there is no congestion model. The simulator knows completion times to advance its event clock; the dispatcher receives no future order information.

## Prediction task

**Target:** batch duration from departure to return. This is not demand forecasting.

**Features:** route distance, units, unique stops, distinct aisles, fragile units, nominal speed, batch order count. Route features are computed before dispatch. Noise, actual completion time and future orders are excluded.

- Engineering baseline: `28 + distance/speed + 8*units`.
- Ridge: standardized features, fixed alpha 1.
- Histogram gradient boosting: 140 iterations, L2=1; maximum leaves chosen from {7, 15} by validation MAE.

Train seeds: 1000–1029; validation: 1030–1039; held-out prediction test: 1040–1049. Each represents a separate synthetic historical shift. Batches are randomly grouped historical orders, up to three per batch. Synthetic historical batches are used only for duration fitting, not as valid online dispatch traces. Operational evaluation uses seeds starting at 42, in separate shifts.

This is a **shift-disjoint split**, not a claim that randomly generated seeds are real chronological dates. In production, replace it with chronological training/validation/test windows based on departure time, fitting on labels available by each cutoff.

Historical random batches and policy-selected batches have different distributions. The experiment logs both fixed-test MAE and actual dispatched-batch MAE. Model comparison on a common held-out batch set isolates regression quality; end-to-end comparison measures the effect of the resulting policy.

## Exact benchmark

For a static wave of at most 14 orders, enumerate every capacity-feasible subset up to the configured maximum batch size. Let binary `x_B` indicate whether subset B is selected:

```
minimize sum(route_cost_B * x_B)
subject to sum(x_B for B containing order i) = 1, for each order i
           x_B in {0, 1}
```

SciPy/HiGHS solves the set-partitioning MILP. The function refuses to report an optimum unless the solver certifies success. Route costs are fixed heuristic costs; the proof applies to partitioning, not routing or scheduling with deadlines. Tests compare the MILP result against an independently enumerated dynamic program on small waves.

## Metrics and statistical protocol

- On-time rate: fraction of **all** orders completed no later than their deadline.
- Mean/p95 tardiness: `max(0, finish-due)`, including zeros.
- Distance per order: total batch route distance / total orders (never duplicated by order joins).
- Completions per hour: only completions within the arrival horizon / horizon hours.
- Drain time: time after the arrival horizon until all orders complete.
- Utilization: total busy picker time / (picker count × final completion time), including initial idle time.
- Dispatch latency: measured CPU wall time for selection and duration prediction, not the simulated service duration. Route-cache reuse can influence it; it is not a production latency benchmark.

Each strategy processes the exact same seeded order stream. Bootstrap resampling operates on whole shift seeds, not individual orders. Paired differences align by seed. The report includes 95% percentile intervals with 2,000 resamples. These are descriptive comparisons without multiple-testing correction; ten seeds support an exploratory study, not a deployment decision.

## Limitations and next research steps

No stock depletion, inventory allocation, picker breaks, fatigue, congestion, replenishment, packing, cancellations or actual scan data. Demand is generated, not forecast. The system is not a production warehouse controller. Better ML performance on this generator is not proof of transfer to another warehouse.

Useful extensions: fit durations on real scan events; test uncertainty-aware dispatch; add controlled waiting for batches; model congestion; measure sensitivity to capacity and penalty weight using a separate validation suite; add rolling arrival forecasts and staffing optimization. These are future work, not implemented claims.
