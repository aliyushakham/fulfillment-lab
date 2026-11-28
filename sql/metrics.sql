-- Order-level SLA and queueing metrics from the simulation's SQLite event log.
SELECT policy, scenario, seed,
       COUNT(*) AS order_count,
       AVG(on_time) AS on_time_rate,
       AVG(tardiness_s) AS mean_tardiness_s,
       AVG(wait_s) AS mean_wait_s
FROM order_events
GROUP BY policy, scenario, seed
ORDER BY scenario, seed, policy;
