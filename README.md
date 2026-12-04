# RetentionDesk

An API for deciding which telecom customer snapshots deserve a retention review.
It estimates future churn risk from nine earlier service-usage variables. It does
not decide service eligibility, send marketing messages, or demonstrate that a
contact will prevent churn.

The locked study uses 3,150 UCI Iranian Churn rows. Profile groups prevent identical
inputs from crossing partitions. A calibrated, weighted random forest attains test
average precision **0.8959**; the operating cutoff **0.17** captures **95 of 102**
churn cases while flagging **43** non-churn customers. Accuracy is not the selection
objective. The complete candidate and threshold records are in `artifacts/study.json`.

## Operator sequence

**1 — Open a clean station.** The tested runtime is CPython 3.14.8 on Apple M1/macOS.
Production and training dependencies are fully version-pinned.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m uvicorn serving.app:app --host 127.0.0.1 --port 8077 --workers 1
```

**2 — Inspect readiness, then request one risk estimate.** Use another terminal from
the project root while the server stays running.

```sh
curl -f http://127.0.0.1:8077/health
curl -f http://127.0.0.1:8077/predict -H 'Content-Type: application/json' --data-binary @data/request.json
```

The browser interface is the generated API explorer at http://127.0.0.1:8077/docs.
Both `/health` and `/predict` match the handout. Each request contains `case_id` and
a `snapshot` with these integer keys:

| Measurements | Contract |
|---|---|
| failed_calls, talk_seconds, call_count, sms_count, distinct_numbers | Nonnegative, with broad finite engineering bounds |
| tenure_months | 0-1,200 |
| complaint | Integer 0 or 1 |
| charge_band | Integer 0-10; the observed file includes 10 although the source description says 0-9 |
| tariff | Code 0-99; codes absent from fitting data require manual review |

`case_id` is echoed in the output; the included IDs are local row references, not
telecom account identifiers. A response contains `release`, `churn_probability`,
`threshold`, `disposition` and `warnings`. Unknown tariffs and measurements beyond
the reference envelope are scored but return `MANUAL_REVIEW`. Other valid snapshots
return `CONTACT_CANDIDATE` or `NO_CONTACT_FLAG`. A contact flag is not a claim of
causal treatment benefit.

**3 — Understand a refusal.** Null/missing fields, extra target keys, strings in
numeric positions and invalid ranges return 422. A missing/corrupt release or model
exception returns 503; defer the decision rather than guessing a risk. Readiness
reports release loading only, not whether a new customer cohort is in distribution.

## How the risk estimate was established

Nine-month feature snapshots precede month-12 churn according to UCI's description.
No timestamps or customer IDs allow independent timing checks or an actual future
cohort split. Five stratified group folds allocate approximately 60/20/20 to fitting,
validation and test. Repeated nine-variable profiles stay together, including 18
groups with mixed labels. Retaining them avoids pretending that collisions can be
resolved by a predictor using exactly those inputs.

`Status` is omitted as a potentially outcome-adjacent proxy. Age and age group are
unnecessary for this usage-based service; `Customer Value` has an undocumented
construction formula and is omitted as well. Group-aware calibration folds fit
their own imputer, scaler and tariff encoder. Forest class weights address imbalance;
there is no naive oversampling. The validation set chooses average precision, then
a cutoff minimizing the stated four-unit miss/one-unit false-contact loss. Neither
choice uses the held-out labels.

The saved artifact includes the fitted pipeline and decision metadata. Its digest
detects damage; it does not make untrusted joblib files safe. `RETENTION_ARTIFACTS`
selects an approved artifact folder without changing inference code.

## Laboratory route

Install the additional, pinned report/testing packages and rebuild from the bundled
source CSV. This does not need an external data account.

```sh
.venv/bin/python -m pip install -r requirements-checks.txt
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m src.train
.venv/bin/python -m pytest -q
.venv/bin/python report/plots.py
.venv/bin/python -m src.monitor --window data/monitor_window.csv
```

Restart the API after training. The benchmark sends 300 real HTTP requests at each
of concurrency 1 and 6, after 25 warmups; one server worker handles both runs.

```sh
.venv/bin/python -m serving.benchmark --base-url http://127.0.0.1:8077
```

`artifacts/http_profile.json` retains every timing. The other evidence includes
held-out scores, the PR curve, source fingerprint, partition index and behavioral
checks. `RUNBOOK.md` distinguishes implemented drift screening from a deployment
blueprint. The faculty's suggested source/serving/data/artifact/test boundaries are
retained, while the modules contain this project's own classification workflow.

## Finish the submission document on your own account

The package has no `.git` history, configured remote or upload credentials. Upload
the source tree to your personal public repository. Once its URL exists, run:

```sh
.venv/bin/python report/make_document.py --repo https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY
```

The exporter verifies anonymous access and writes
`submission/MLME_Assignment_2025em1200298_Neha_Sankhala.pdf`. The title page and Section 6
receive ordinary clickable hyperlinks. No text boxes or interactive form fields are
created. `report/REVIEW_ONLY.pdf` is deliberately a preview until the URL is supplied.
Send only the final consolidated PDF to LMS; use this ZIP for project transfer.

AI was used for code drafting, experiment support and document preparation. Neha must
check the work, understand its decisions and comply with the faculty's disclosure
and originality requirements. The package asserts no human-only authorship.
