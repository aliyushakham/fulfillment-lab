# FulfillmentLab 📦

[![CI](https://github.com/aliyushakham/fulfillment-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/aliyushakham/fulfillment-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.9–3.12-3776AB)
![License](https://img.shields.io/badge/License-MIT-teal)

**Does a more accurate picking-time model actually improve warehouse fulfillment?**

FulfillmentLab is a reproducible research project that connects **discrete optimization, duration prediction and operational decisions**. It simulates incoming orders, groups them into capacity-constrained picking batches, routes pickers through legal aisles and compares six dispatch strategies on identical shifts.

**Key finding:** better prediction did **not** guarantee better dispatch. Under a concentrated arrival peak, gradient boosting reduced duration-prediction error but produced worse on-time performance than distance-only batching. The project includes this negative result, the event logs needed to investigate it and a documented explanation of the limitations.

**Synthetic data · CPU-only · no API keys · no external inference · no Ozon data or affiliation.**

[Русское описание](README.ru.md) · [Measured report](docs/benchmark/report.md) · [Methodology / model card](docs/methodology.md) · [Interview walkthrough](docs/interview-guide.ru.md)

![Benchmark comparison](docs/benchmark/comparison.png)

## What is implemented

- Event-driven simulator with staggered arrivals, express/regular deadlines, heterogeneous nominal picker speeds and latent handling variation.
- Capacity-aware batching: FIFO, EDD, distance-only, engineering-duration, Ridge-duration and gradient-boosting-duration policies.
- Front/back cross-aisle routing with nearest neighbour and bounded 2-opt; routes never cut through shelving.
- **Exact set-partitioning MILP** for small static waves, checked against independent exhaustive enumeration. Exactness applies to partitioning over fixed heuristic route costs.
- Pre-dispatch duration models trained, validated and tested on disjoint synthetic shifts.
- Four operational scenarios, paired multi-seed comparisons and seed-level bootstrap intervals.
- Streamlit explorer with synchronized shift replay, route maps, picker timelines, metrics and CSV downloads.
- SQLite event export, SQL analysis examples, CLI, automated tests and GitHub Actions.

## Quick start

Python **3.12 recommended**; the included benchmark was generated on Python 3.9.6. The constrained dependencies support Python 3.9–3.12.

```bash
git clone https://github.com/aliyushakham/fulfillment-lab.git
cd fulfillment-lab
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -c constraints.txt -e '.[dev]'

# One shift, no model training required
fulfillment-lab simulate --policy batch_physics --orders 240

# Interactive local explorer
streamlit run app.py
```

Open the local URL printed by Streamlit. Start with **FIFO vs engineering estimate**, then compare **distance only vs gradient boosting** under **Mid-shift arrival peak**. The first learned-model comparison trains a small model locally and caches it.

## Reproduce the study

```bash
# 40 shifts × 6 policies = 240 runs; CPU only
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 fulfillment-lab experiment \
  --seeds 10 --orders 240 --output artifacts/experiment

# Verification
pytest -q
ruff check .

# Query the event log
sqlite3 -header -column artifacts/experiment/events.sqlite < sql/metrics.sql
sqlite3 -header -column artifacts/experiment/events.sqlite < sql/hourly_load.sql
```

The experiment writes `runs.csv`, `summary.csv`, `paired_vs_fifo.csv`, `manifest.json`, `training_batches.csv`, `events.sqlite`, three figures and `report.md`. Large regenerable logs stay in ignored `artifacts/`; compact measured results are committed under `docs/benchmark/`. The manifest records all shift configurations, split seeds, model selection, package versions and bootstrap settings. Runtime measurements can vary by machine.

## Measured findings

Ten paired seeds per scenario, 240 orders per two-hour arrival window, four pickers, cart capacity 18 units. These are **simulation results**, not promised production improvements.

| Scenario / metric | FIFO | Distance batching | Physics batching | Learned batching |
|---|---:|---:|---:|---:|
| Normal · on-time orders | 81.6% | 99.7% | 99.8% | 99.8% |
| Peak · on-time orders | 33.1% | **75.1%** | 67.5% | 63.5% |
| Slow · on-time orders | 32.4% | **96.6%** | 95.8% | 95.1% |
| Peak · metres/order | 75.3 | **44.3** | 48.0 | 50.0 |

On a common held-out batch set, MAE was **20.70 s** for the engineering estimate, **5.80 s** for Ridge and **5.16 s** for boosting. During peak shifts, learned dispatch formed smaller batches on average (2.18 vs 2.39 orders for distance batching), with more travel per order. This is consistent with a local tardiness objective sacrificing batching efficiency; it is an explanation to investigate, not a causal proof.

The exact ten-order static benchmark found **388 m**, versus **472 m** for greedy batching: the greedy solution was **21.6% above the certified partition optimum** for the fixed route costs.

See the [full report with confidence intervals](docs/benchmark/report.md) and [discussion of the negative result](docs/findings.md). Do not infer significance from point estimates alone.

## Architecture

```text
Seeded shift generator ──> released-order queue ──> dispatch policy
                                                     │
                      capacity + deadlines + routes ─┤
                      duration estimator ────────────┘
                                                     │
                          picker service / completion events
                                                     │
                              SQL logs + paired experiments
                                                     │
                                 report / Streamlit explorer
```

| Module | Responsibility |
|---|---|
| `domain.py`, `data.py` | Configuration, immutable orders, synthetic shifts and service response |
| `routing.py` | Legal aisle distance, deterministic routes and map polylines |
| `policies.py` | Candidate generation and online decisions |
| `simulation.py` | Event clock, picker assignment, logs and metrics |
| `model.py` | Available-at-dispatch features, training and held-out evaluation |
| `optimization.py` | Exact static set partitioning with SciPy/HiGHS |
| `experiment.py` | Paired studies, seed-level intervals, SQLite and reports |
| `app.py` | Interactive exploration of the same simulation engine |

## Evaluation boundaries

- Policies see only arrived orders. They dispatch immediately; deliberate waiting is not implemented.
- All batch orders complete on return to the depot. The simulator drains after new arrivals stop.
- On-time rate covers all orders; throughput counts only completions within the arrival window.
- No congestion, stock depletion, replenishment, breaks or packing process is modeled.
- The ML task is **batch-duration prediction**, not demand forecasting. Models learn an explicitly documented synthetic service process.
- The exact solver certifies a small **static partition**. It does not certify globally optimal online scheduling or optimal routing.
- Uncertainty intervals resample whole shift seeds. Ten seeds are exploratory; real deployment requires external data and calibration.

## Tests

Tests check order conservation, capacity, non-overlapping picker assignments, legal routes, no use of future arrivals or latent noise in features, deterministic replay, independent verification of the exact solution, data-split separation, SQL metric consistency and interactive app rendering. CI runs on Python 3.10 and 3.12.

## Optional container

```bash
docker build -t fulfillment-lab .
docker run --rm -p 8501:8501 fulfillment-lab
```

Docker is an optional packaging path; local Python and CI are the primary verification paths.

## Troubleshooting

On some Apple Silicon systems, older NumPy/Accelerate combinations emit spurious `matmul` warnings. In the benchmark environment, outputs were finite and agreed with independent elementwise dot products to `2.9e-14`; warnings were not suppressed. NumPy documents this [Accelerate issue](https://numpy.org/doc/stable/release/2.3.0-notes.html). For a newer native environment, use Python 3.12 and install the project without `constraints.txt` to resolve newer compatible NumPy. Re-run the tests and record the new versions before comparing results.

## References

- [Ozon Tech: mathematics in warehouse optimization](https://habr.com/ru/companies/ozontech/articles/904044/) — problem-domain motivation.
- [SciPy MILP](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html) — exact small-wave partition solver.
- [Scikit-learn histogram gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).

MIT license. Contributions and experiments welcome.
