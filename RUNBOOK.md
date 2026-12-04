# The desk is a decision-support service

Before using a result, confirm `/health` and retain its release ID. The prototype
binds to loopback and has no authentication gateway, durable request audit store,
campaign sender or customer-management integration. Externally exposing it requires
those controls plus TLS, request-size limits and appropriate access control.

### Response to trouble

| Observation | Desk action | Operator follow-up |
|---|---|---|
| HTTP 422 | No score | Fix the snapshot contract; never replace unknown usage with zero |
| HTTP 503 | No risk decision | Defer contact selection and investigate the release or scoring process |
| Unknown tariff | MANUAL_REVIEW | Check the plan catalog and collect supported examples before retraining |
| Extreme measurements | MANUAL_REVIEW | Check units, aggregation window and ingestion quality |
| Elevated errors after a release | Stop relying on the candidate release | Select the last approved artifact directory and restart after a verified rollback |

Rollback storage and orchestration are proposed; this package contains one approved
educational release. Digest verification is an integrity check, not a signature.

### Shift monitoring

Implemented `src.monitor` compares at least 200 snapshots with the fitting reference.
Eight numeric fields use two-sample KS tests, Holm-corrected at familywise alpha 0.05.
An investigation also requires KS distance above 0.15. Unknown tariff share is reported
separately. The held-out smoke check exercises the code on real observations, not on
an invented production stream. Changes in customer mix can move these distributions
without a broken data feed or changed conditional churn behavior.

Proposed system telemetry: log case ID, release, disposition, warnings, request status
and latency while minimizing stored customer information. Track p50/p95/p99, 422 and
503 shares, queueing and memory. Investigate p95 above 200 ms or 503 share above 1%
for three consecutive five-minute windows; these are starting hypotheses, not SLAs.

Proposed data alerts: investigate unknown tariff share above zero, manual-review share
above 5%, or sustained KS flags. Validate feature units and nine-month window closure
before treating an alert as drift. Never retrain automatically on corrupted snapshots.

Proposed outcome checks: labels arrive at month 12. Track average precision, Brier
score, recall, precision and the assumed contact loss by cohort. Investigate average
precision below 0.80 or recall below 0.85 for two windows containing at least 200
customers and 30 positive outcomes each. Stratify by tariff and complaint state.
Sample both flagged and unflagged customers to avoid feedback-biased quality estimates.

The proposed four-unit missed-churn/one-unit unnecessary-contact loss is a scenario.
It omits campaign capacity, contact cost for true positives and actual treatment
effect. A live intervention needs a measured cost model, opt-in rules and a randomized
or otherwise credible causal evaluation. Churn risk alone does not establish who
will benefit from an offer. A future model needs dated, customer-disjoint cohorts
and an independent validation period before any operational promotion.
