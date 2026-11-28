import sqlite3

import pandas as pd

from fulfillment_lab.experiment import run_experiment, summarize


def test_bootstrap_pairs_by_seed_not_row_position():
    rows = []
    for seed in [1, 2, 3]:
        for policy in ["fifo", "edd"]:
            rows.append(
                dict(
                    seed=seed,
                    policy=policy,
                    scenario="normal",
                    on_time_rate=seed + (policy == "edd"),
                    distance_per_order_m=1,
                    mean_tardiness_s=1,
                    completed_per_hour=1,
                    drain_time_s=1,
                )
            )
    _, paired = summarize(pd.DataFrame(rows).sample(frac=1, random_state=2))
    r = paired[(paired.policy == "edd") & (paired.metric == "on_time_rate")].iloc[0]
    assert r.delta == r.ci_low == r.ci_high == 1


def test_experiment_exports_and_sql_aggregation(tmp_path):
    runs = run_experiment(tmp_path, seeds=2, orders=12, progress=lambda _: None)
    assert len(runs) == 48
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "comparison.png").stat().st_size > 1000
    with sqlite3.connect(tmp_path / "events.sqlite") as db:
        n = db.execute("SELECT COUNT(*) FROM order_events").fetchone()[0]
        assert n == 48 * 12
        sql = "SELECT policy, scenario, seed, AVG(on_time) as sql_sla FROM order_events GROUP BY policy, scenario, seed"
        aggregate = pd.read_sql_query(sql, db)
    merged = runs.merge(aggregate, on=["policy", "scenario", "seed"])
    assert (merged.on_time_rate == merged.sql_sla).all()
