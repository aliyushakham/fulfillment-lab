# FulfillmentLab — measured experiment report

All results are from a synthetic warehouse, not Ozon or a production deployment.

## Protocol

40 shifts × 6 policies. Identical arrivals, items, deadlines and latent handling noise per paired shift.
95% percentile bootstrap intervals resample whole seeds (2,000 draws); orders within a shift are not treated as independent observations.
Hyperparameters are selected on separate synthetic validation shifts. Test scenarios are never used for fitting.

## Duration prediction on held-out batches

| Estimator | MAE, seconds |
|---|---:|
| physics | 20.70 |
| ridge | 5.80 |
| learned | 5.16 |

## End-to-end results

| Scenario | Policy | On-time % [95% CI] | Distance/order, m | Mean tardiness, s |
|---|---|---:|---:|---:|
| normal | batch_distance | 99.7 [99.5, 99.9] | 59.4 | 0.1 |
| normal | batch_learned | 99.8 [99.6, 100.0] | 59.6 | 0.0 |
| normal | batch_physics | 99.8 [99.6, 100.0] | 59.6 | 0.0 |
| normal | batch_ridge | 99.8 [99.6, 100.0] | 59.6 | 0.0 |
| normal | edd | 94.5 [83.8, 100.0] | 74.9 | 18.2 |
| normal | fifo | 81.6 [72.9, 87.8] | 74.9 | 48.1 |
| peak | batch_distance | 75.1 [68.9, 80.7] | 44.3 | 46.6 |
| peak | batch_learned | 63.5 [56.8, 70.5] | 50.0 | 117.9 |
| peak | batch_physics | 67.5 [60.4, 74.7] | 48.0 | 85.7 |
| peak | batch_ridge | 64.6 [57.8, 71.6] | 49.9 | 119.5 |
| peak | edd | 32.5 [30.6, 34.2] | 75.3 | 901.7 |
| peak | fifo | 33.1 [31.2, 35.0] | 75.3 | 941.7 |
| shift | batch_distance | 99.8 [99.5, 100.0] | 63.6 | 0.0 |
| shift | batch_learned | 99.9 [99.8, 100.0] | 63.9 | 0.0 |
| shift | batch_physics | 99.8 [99.6, 100.0] | 64.0 | 0.1 |
| shift | batch_ridge | 100.0 [100.0, 100.0] | 63.8 | 0.0 |
| shift | edd | 84.9 [74.9, 92.3] | 84.0 | 35.4 |
| shift | fifo | 75.9 [67.5, 81.9] | 84.0 | 85.2 |
| slow | batch_distance | 96.6 [95.6, 97.4] | 49.5 | 1.9 |
| slow | batch_learned | 95.1 [91.8, 97.3] | 50.5 | 2.7 |
| slow | batch_physics | 95.8 [93.8, 97.4] | 50.2 | 2.5 |
| slow | batch_ridge | 95.5 [93.2, 97.1] | 50.3 | 2.5 |
| slow | edd | 31.9 [26.4, 37.2] | 74.9 | 584.9 |
| slow | fifo | 32.4 [27.4, 37.3] | 74.9 | 622.9 |

![Policy comparison](comparison.png)

## Paired improvement over FIFO

Positive on-time differences are better. Intervals apply to paired differences, not independent policy samples.

| Scenario | Policy | On-time difference, percentage points [95% CI] |
|---|---|---:|
| normal | batch_distance | 18.1 [11.9, 26.8] |
| normal | batch_learned | 18.2 [11.9, 27.0] |
| normal | batch_physics | 18.2 [11.9, 27.0] |
| normal | batch_ridge | 18.2 [12.0, 27.0] |
| normal | edd | 12.8 [8.2, 17.3] |
| peak | batch_distance | 42.0 [36.4, 46.7] |
| peak | batch_learned | 30.4 [24.5, 36.5] |
| peak | batch_physics | 34.4 [28.3, 40.4] |
| peak | batch_ridge | 31.5 [25.3, 37.6] |
| peak | edd | -0.7 [-1.5, 0.1] |
| shift | batch_distance | 23.8 [17.8, 32.2] |
| shift | batch_learned | 24.0 [18.0, 32.4] |
| shift | batch_physics | 23.9 [17.9, 32.2] |
| shift | batch_ridge | 24.1 [18.1, 32.5] |
| shift | edd | 9.0 [5.4, 13.1] |
| slow | batch_distance | 64.2 [59.3, 68.8] |
| slow | batch_learned | 62.7 [58.2, 67.3] |
| slow | batch_physics | 63.4 [59.2, 67.3] |
| slow | batch_ridge | 63.1 [58.2, 67.6] |
| slow | edd | -0.5 [-2.5, 1.3] |

## Exact small-wave benchmark

Ten orders, distance-only static partition: MILP 388.0 m; greedy 472.0 m; greedy gap 21.6%. Solver gap: 0.0%.
Exactness covers batch partitioning over fixed heuristic route costs. This is not an exact routing or online scheduling result.

## Interpretation and limitations

Compare prediction MAE with operational metrics: better regression does not guarantee better dispatch. Policies use approximate local objectives and see different batches as their decisions diverge.
The generator and models share a synthetic world. Held-out seeds test generalization inside that world, not transfer to real warehouses. The slow scenario is an unobserved 25% service-time increase.
No congestion, inventory depletion, packing stations, breaks, replenishment or real pick scans. The model predicts batch duration, not arrival demand. All orders finish at return to depot; the simulation drains after arrivals stop.
Runtime is hardware-dependent and is recorded separately in runs.csv. Intervals are descriptive, unadjusted for multiple comparisons. More seeds are needed for high-confidence conclusions.

## Reproduce

```bash
fulfillment-lab experiment --seeds 10 --orders 240 --output artifacts/reproduction
```
