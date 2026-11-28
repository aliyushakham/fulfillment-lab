-- Avoid joining order lines to batches before aggregating: that multiplies route distance.
SELECT policy, scenario, seed, CAST(start / 3600 AS INTEGER) AS dispatch_hour,
       COUNT(*) AS batches, SUM(orders) AS orders_dispatched,
       SUM(distance_m) AS distance_m, AVG(duration_s) AS mean_batch_duration_s
FROM batch_events
GROUP BY policy, scenario, seed, dispatch_hour;
