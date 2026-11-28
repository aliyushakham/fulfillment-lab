# Findings: prediction quality versus decision quality

## What the experiment establishes

On a common synthetic held-out batch set, boosting achieves MAE 5.16 s versus 20.70 s for the engineering estimate. This shows better regression on that distribution.

In the peak-arrival scenario, however, distance-only batching completes 75.1% of orders on time; engineering-duration batching reaches 67.5%; boosting-duration batching reaches 63.5%. All three see the same ten paired shifts.

The operational traces show:

| Peak scenario | Distance batching | Engineering batching | Boosting batching |
|---|---:|---:|---:|
| Average orders per batch | 2.394 | 2.311 | 2.179 |
| Walking metres per order | 44.322 | 47.994 | 50.031 |
| On-time orders | 75.1% | 67.5% | 63.5% |

## Interpretation

The local objective penalizes predicted lateness of the current candidate batch. It does not estimate the full downstream cost of leaving orders in the queue. More accurate, often longer duration estimates can cause it to favor smaller batches near deadlines. Smaller batches use more walking capacity per order, potentially worsening the later queue.

The traces are consistent with this mechanism, but do not prove causality. A dedicated follow-up would hold the candidate stream fixed, compare each estimator's decisions, and test a downstream queue-cost term on separate validation seeds before reevaluating on fresh test seeds.

The baseline comparison also matters. Beating single-order FIFO primarily demonstrates the benefit of batching; it does not establish the incremental benefit of ML. Distance batching and engineering-duration batching are essential ablations.

## How to read the intervals

The measured report includes confidence intervals for each policy and paired differences against FIFO. To compare two non-FIFO policies, compute their difference within each seed, then resample those paired differences. Overlapping marginal intervals are not a significance test.

These intervals reflect variation in this synthetic generator. They do not include uncertainty about warehouse geometry, service coefficients or missing processes. Ten seeds and a single hand-designed service process are an exploratory benchmark.

## What would change the conclusion

A new objective, calibrated duration intervals, congestion, a waiting policy or a different arrival regime could reverse the ranking. The included result supports the narrower statement: **under this documented simulator and fixed local objective, better prediction did not ensure better on-time fulfillment.**
