# AML system development plan

This document is the implementation source of truth for the research AML system. The system
combines deterministic rules, a causal graph model, explicit fusion, an agentic investigation
layer, and human disposition. It is built for synthetic IBM AMLworld experiments and portfolio
demonstration. It is not a production compliance system and does not file reports, freeze
accounts, or determine guilt.

The runtime invariant is:

```text
canonical transactions
      │
      ├──> deterministic rules ───────────────┐
      │                                       │
      └──> causal graph snapshots -> GNN ──> model assurance
                                              │
rule hits + valid model scores ─────────────> fusion
                                              │
                                          alert store
                                              │
                                  agentic investigation
                                              │
                                     evidence package
                                              │
                                        human review
```

Rules and model scoring are parallel detection paths. Rules do not need model confirmation. The
agent starts from a persisted alert and never calls the GNN synchronously.

---

## 1. Model provenance and current status

### 1.1 July 9 research baseline

`ml_rnd/Jul9_AML_ERM/01_ERM_baseline.ipynb` and `ERM_results/` are frozen research
provenance. `best_erm_seed0.pt` is the selected July 9 checkpoint; `state_erm_seed0.pt`
is only a resumable epoch-76 snapshot.

The baseline reports overall test F1 `0.6166` on HI-Small. Its reported worst-pattern F1
`0.7667` is not an ordinary per-pattern F1: the calculation contains only known positive
members of each pattern, so it is a monotonic transform of recall and contains no false
positives. Seven patterns, not all eight declared patterns, appear in the saved result.

The July 9 checkpoint is not the intended system model because:

- message passing and node degrees use the complete dataset, including future validation/test
  topology and features;
- normalization statistics and payment-format mappings were not saved;
- payment format is encoded as an arbitrary ordinal number;
- checkpoint selection uses validation typology labels;
- weighted-loss softmax output is uncalibrated.

It remains a comparison baseline only.

### 1.2 System model training notebook

`ml_rnd/Jul9_AML_ERM/02_Causal_ERM_System.ipynb` trains the intended system model from
scratch on Kaggle. Its fixed initial contract is:

| Item | Initial value |
|---|---|
| Model | `CausalGINEdgeClassifier` |
| Graph | Directed transaction multigraph plus explicit reverse context edges |
| Context | 30 historical days at each cutoff |
| Target interval | Most recent 1 day at the cutoff |
| Splits | Chronological 60% train / 15% validation / 10% calibration / 15% test |
| Node features | `log1p(in_degree)`, `log1p(out_degree)` |
| Numeric edge features | standardized `log1p(amount_paid)`, bank-change, currency-change, cyclic hour, cyclic weekday, reverse-edge flag |
| Categorical edge feature | payment-format embedding with missing and unknown tokens |
| GNN | 2 GINE layers, hidden size 66, LayerNorm, residual averaging |
| Loss | weighted cross-entropy on target edges; clean weight 1, laundering weight 6.275 |
| Selection | validation average precision; typology labels are not used |
| Calibration | temperature scaling on the later calibration split |
| Test | evaluated only after model selection, calibration, and threshold selection |

For a cutoff `T`, context contains transactions in `[T-30d, T]`; loss and scores apply only
to original transactions in `(T-1d, T]`. Context-only and reverse edges affect embeddings but
do not enter the loss directly.

### 1.3 Required trained artifact

The system consumes the complete `causal_erm_v1_bundle.zip`, not a checkpoint alone. At
minimum the extracted bundle must contain:

```text
model_source.py
inference.py
preprocessor.json
feature_schema.json
manifest.json
checksums.sha256
seed_0/best_model.pt
seed_0/calibration.json
seed_0/thresholds.json
seed_0/metrics.json
```

The loader must verify checksums and exact agreement among `model_version`,
`preprocessor_version`, feature order, model configuration, calibration version, and threshold
version. A mismatch blocks model scoring; it must never be treated as a recoverable warning.
For the initial bundle, `calibration_version` is the SHA-256 of `calibration.json` and
`threshold_version` is the SHA-256 of `thresholds.json`; later bundles may add explicit semantic
version fields while retaining the content hashes.

---

## 2. Shared contracts

All layers exchange typed records. Implement these first in `aml/contracts.py` and use them in
application code, persistence adapters, API boundaries, tests, and agent tools.

### 2.1 `TransactionRecord`

```text
txn_id: str                         # stable and unique
event_time: UTC datetime
from_bank: str
from_account: str
from_account_id: str                # f"{from_bank}_{from_account}"
to_bank: str
to_account: str
to_account_id: str                  # f"{to_bank}_{to_account}"
amount_received: decimal
currency_received: str
amount_paid: decimal
currency_paid: str
payment_format: str | null
source: str
schema_version: str
ingested_at: UTC datetime
```

Labels such as `is_laundering` and synthetic pattern type belong in evaluation tables, never in
the runtime transaction contract.

### 2.2 `RuleHit`

```text
hit_id: str                         # deterministic hash for idempotency
rule_id: str
rule_version: str
config_version: str
severity: low | medium | high
entity_ids: list[str]
txn_ids: list[str]
window_start: UTC datetime
window_end: UTC datetime
evidence: structured JSON
created_at: UTC datetime
trace_id: str
```

`evidence` stores the observed values and the threshold values in force. It must be sufficient
to reproduce why the rule fired without rerunning an LLM.

### 2.3 `ModelScore`

```text
txn_id: str
raw_score: float                    # weighted-loss score; not a probability
calibrated_score: float
score_band: low | medium | high
model_version: str
preprocessor_version: str
calibration_version: str            # calibration.json content hash initially
threshold_version: str              # thresholds.json content hash initially
graph_window_id: str
context_start: UTC datetime
cutoff: UTC datetime
model_health: healthy | degraded | blocked
created_at: UTC datetime
trace_id: str
```

The unique persistence key is `(txn_id, model_version, graph_window_id)`. Rescoring the same
transaction in another graph window creates another record rather than overwriting history.

### 2.4 `ModelExplanation`

```text
txn_id: str
model_version: str
graph_window_id: str
feature_attributions: structured JSON
important_neighbor_txn_ids: list[str]
method: str
method_version: str
limitations: list[str]
created_at: UTC datetime
```

An attribution is supporting model information, not proof of suspicious behavior. The agent
must retrieve the underlying transactions before making factual claims about them.

### 2.5 `Alert`

```text
alert_id: str
alert_key: str                      # deterministic de-duplication key
priority: 1 | 2 | 3
reason: rule_and_model | rule_only | model_only
entity_ids: list[str]
txn_ids: list[str]
rule_hit_ids: list[str]
model_score_refs: list[ModelScore reference]
status: open | investigating | reviewed | closed
model_only_review: bool
created_at: UTC datetime
updated_at: UTC datetime
trace_id: str
```

Priority may be raised automatically when new evidence arrives. The agent cannot lower it.

### 2.6 `EvidencePackage`

```text
investigation_id: str
alert_id: str
candidate_typologies: list[str]
findings: list[{claim, tool_call_id, source_record_ids}]
contradicting_evidence: list[{claim, tool_call_id, source_record_ids}]
entities: list[str]
transactions: list[str]
model_context: structured JSON
confidence: low | medium | high
recommendation: human_review | recommend_close | escalate
limitations: list[str]
complete: bool
tool_call_count: int
started_at: UTC datetime
completed_at: UTC datetime
trace_id: str
```

Every factual claim requires a tool-call reference and source record IDs.

---

## 3. Layer 0 — ingestion and canonical storage

### Input

AMLworld CSV rows initially; a later adapter may accept generated or institutional records.

### Processing

1. Validate the expected schema and data types.
2. Parse timestamps into UTC.
3. Reject negative or non-finite amounts.
4. Create stable transaction and account IDs.
5. Preserve original currency and amount fields without lossy float conversions in storage.
6. De-duplicate by `txn_id` idempotently.
7. Separate runtime fields from evaluation-only labels.
8. Quarantine invalid rows with an explicit reason.

### Output and persistence

- `transactions` table containing `TransactionRecord`.
- `transaction_quarantine` table containing the original row, reason, and ingestion version.
- `ingestion_runs` table containing source fingerprint, row counts, time range, and failures.

### Failure policy

Invalid rows are quarantined; they are never silently coerced or treated as clean. A schema-wide
failure stops the ingestion run and prevents every downstream layer from using that version.

### Exit tests

- identical input can be ingested twice without duplicate transactions;
- timezone, amount, identifier, and missing-format fixtures behave deterministically;
- labels cannot appear in a runtime feature query;
- source row counts equal accepted plus quarantined counts.

---

## 4. Layer 1 — historical context service

The context service is the single point-in-time data boundary used by rules, graph construction,
agent tools, and replay evaluation.

### Input

`entity_id`, `start`, `end`, optional transaction direction, and a caller-supplied `as_of` time.

### Processing invariant

No query may return a record with `event_time > as_of`. This is enforced in the data-access
layer rather than left to each caller.

### Output

- account transaction history;
- inbound/outbound aggregates;
- distinct-counterparty counts;
- account inactivity intervals;
- k-hop transaction neighborhoods;
- previously persisted alerts and dispositions.

### Persistence

Start with indexed canonical tables and deterministic queries. Add cached rolling aggregates only
after correctness tests pass; cached values require `window_start`, `window_end`, and
`computed_at` fields.

### Exit tests

- point-in-time tests prove that future rows never appear;
- cached and uncached results match;
- directed neighborhoods preserve parallel transactions;
- every returned value includes its source transaction IDs.

---

## 5. Layer 2A — deterministic rules

Rules run on every eligible transaction as soon as the required historical context is available.
Each rule is a pure function:

```text
(TransactionRecord, PointInTimeContext, RuleConfig) -> RuleHit | None
```

Initial rule set:

| ID | Rule | Required context |
|---|---|---|
| R-01 | Structuring | source-account transfers in rolling 24 hours |
| R-02 | Velocity spike | 24-hour outflow and trailing 30-day daily baseline |
| R-03 | Rapid pass-through | inbound/outbound amount and timing matches |
| R-04 | Fan-out | distinct beneficiaries in configured window |
| R-05 | Fan-in | distinct originators in configured window |
| R-06 | Cycle | directed k-hop neighborhood |
| R-07 | Dormant reactivation | last activity and amount threshold |
| R-08 | Cross-bank currency swap | current transaction only |
| R-09 | Repeated round amount | account history in configured window |
| R-10 | Watchlist counterparty | versioned watchlist match result |

### Input

Canonical transaction, point-in-time context, and a versioned `rules.yaml`.

### Output

Zero or more persisted `RuleHit` records plus a rule-execution audit record. A no-hit result is
not an alert but its execution must be countable for coverage monitoring.

### Pairing rule

R-04, R-05, and R-06 overlap with graph structure learned by the model. R-08 overlaps with two
model features. These agreements increase prioritization but must not be described as independent
corroboration.

### Failure policy

- one rule failure does not stop unrelated rules;
- a missing watchlist result is `unknown`, never `not matched`;
- rule hits remain actionable when model scoring is unavailable;
- thresholds are never hard-coded in rule functions.

### Exit tests

Each rule requires positive, boundary, negative, missing-context, late-arrival, and idempotency
fixtures. Golden fixtures must show the exact serialized `RuleHit`.

---

## 6. Layer 2B — causal graph model scoring

Model scoring is a scheduled batch job. With the initial trained model it runs once per daily
cutoff. It is not a synchronous per-transaction endpoint.

### Input

- validated artifact bundle;
- canonical transactions in `[cutoff-30d, cutoff]`;
- target transaction IDs in `(cutoff-1d, cutoff]`;
- model run configuration and trace ID.

### Processing

1. Verify bundle checksums and version compatibility.
2. Load the fixed training preprocessor; never refit it on the scoring window.
3. Map unseen payment formats to `__UNKNOWN__` and record their rate.
4. Construct the directed multigraph and explicit reverse context edges.
5. Compute node degrees from original transaction direction only.
6. Run one full message-passing pass for the window.
7. Read out logits only for original target transactions.
8. Apply saved temperature calibration.
9. Apply saved low/high thresholds.
10. Persist one `ModelScore` per target transaction.

### Output

`ModelScore` records. The score table is the only model interface consumed by fusion and agent
tools. `raw_score` must never be labeled a probability.

### Idempotency

The job key is `(model_version, graph_window_id)`. Re-running the same job upserts identical score
records after checksum comparison. A different cutoff or model version creates a distinct run.

### Failure policy

- artifact mismatch, feature-order mismatch, or graph construction error marks the run `blocked`;
- blocked runs write no usable model scores;
- model failure never suppresses rules;
- partial target coverage marks the complete run failed rather than silently omitting edges.

### Exit tests

- fixture inference matches the Kaggle-exported implementation within numeric tolerance;
- no transaction after cutoff affects a score;
- unknown payment formats do not change existing category IDs;
- repeated execution produces the same outputs;
- CPU and GPU scores agree within configured tolerance;
- each target receives exactly one score for the run.

---

## 7. Layer 3 — model assurance

This layer controls whether fusion is allowed to trust model scores.

### 7.1 Calibration

Temperature and thresholds come from the model bundle. Recalibration creates a new calibration
version and requires replay evaluation before activation. Thresholds are selected against review
capacity and are never tuned on test data.

### 7.2 Drift

Input distributions are compared with the training reference saved in `preprocessor.json`:

- standardized amount distribution;
- bank-change and currency-change rates;
- time-feature distributions;
- payment-format and unknown-format rates;
- node/edge counts and degree distributions;
- raw and calibrated score distributions.

The drift service emits:

```text
ModelHealth(
  model_version,
  graph_window_id,
  status=healthy | degraded | blocked,
  checks,
  breached_thresholds,
  created_at
)
```

Health semantics:

- `healthy`: all configured fusion behavior is enabled;
- `degraded`: scores may enrich rule alerts, but cannot create model-only alerts;
- `blocked`: fusion ignores scores from that graph run.

Schema or version mismatch is always `blocked`. Statistical drift thresholds begin as monitored
research configuration and must be validated before being presented as operational limits.

### 7.3 Explanation

Explanation is generated on demand for alerted transactions, initially using feature ablation and
neighbor-edge ablation. It outputs `ModelExplanation`; it never changes the score or fusion result.

### Exit tests

- injected schema drift blocks model use;
- injected distribution shift produces the configured health state;
- a degraded model cannot generate a model-only alert;
- explanations reference only edges present in the scored graph window;
- deleting or perturbing cited features changes attribution in the expected direction on fixtures.

---

## 8. Layer 4 — rules/model fusion

Fusion is deterministic, versioned, and side-effect free before persistence:

```text
(RuleHit list, ModelScore | None, ModelHealth, FusionConfig) -> AlertDecision
```

Initial decision table:

| Rule hit | Model state | Model band | Decision |
|---|---|---|---|
| Yes | healthy | high | priority 1, `rule_and_model` |
| Yes | healthy | medium/low | priority 2, `rule_and_model` |
| Yes | degraded/blocked/missing | any | priority 2, `rule_only` |
| No | healthy | high | priority 3, `model_only` |
| No | healthy | medium/low | no alert |
| No | degraded/blocked/missing | any | no alert |

Rules are the record of authority for rule-created alerts; a low model score cannot cancel them.
Model-only alerts are routed to a distinct review queue because they are both the most novel and
the most likely to be false positives.

### Event timing

- A rule hit invokes fusion immediately and may create a rule-only alert before the daily model
  cutoff.
- When a model score later arrives, fusion re-evaluates and may raise priority from 2 to 1.
- Priority is never lowered automatically.
- An open alert is updated idempotently through `alert_key`; duplicate alerts are not created.
- If a priority increase happens during or after investigation, a material-update event is added
  to the case and the existing evidence package is marked stale until reviewed.

### Input and output

Input is persisted evidence by reference. Output is an `AlertDecision`; the alert repository then
creates or updates `Alert` and writes the complete decision trace.

### Exit tests

- exhaustive table-driven coverage of every decision row;
- model failures cannot remove rule alerts;
- degraded scores cannot create model-only alerts;
- priority can increase but not decrease;
- repeated inputs do not create duplicate alerts;
- decision replay with the same config produces byte-equivalent structured output.

---

## 9. Layer 5 — alert and case store

The case store is the boundary between deterministic detection and agentic investigation.

### Input

Persisted `AlertDecision`, referenced rule hits, model scores, model health, and configuration
versions.

### Output

An immutable alert-event stream plus a current `Alert` projection. Events include creation,
priority increase, investigation start, material evidence update, human disposition, and closure.

### Required behavior

- preserve all versions of evidence and configs;
- expose a work queue ordered by priority and creation time;
- lease alerts to one investigator with expiry rather than relying on an in-memory lock;
- never delete an alert because a later run scores it lower;
- make every alert reconstructible without the agent transcript.

### Exit tests

Concurrent workers cannot claim the same alert; event replay reconstructs the current projection;
and referenced evidence remains available after model/config upgrades.

---

## 10. Layer 6 — read-only agent tools

Tools are deterministic data-access adapters with structured responses and provenance. They do not
run arbitrary SQL and do not mutate compliance state.

Initial tools:

```text
get_alert(alert_id)
get_transaction(txn_id)
get_account(account_id)
get_account_history(account_id, start, end, as_of)
get_neighborhood(account_id, hops, start, end, as_of)
get_rule_hits(entity_id, start, end)
get_model_scores(txn_ids, graph_window_id)
get_model_explanation(txn_id, graph_window_id)
check_watchlists(entity_id, watchlist_version)
get_prior_alerts(entity_id, as_of)
```

Every response includes `tool_call_id`, query parameters, source record IDs, data version, and
retrieval time. Large responses are paginated and bounded.

### Authorization boundary

There is no agent tool for filing a report, freezing an account, closing an alert, changing a
priority, changing thresholds, retraining a model, or modifying source data.

### Exit tests

- point-in-time and authorization tests;
- parameter and pagination bounds;
- provenance completeness;
- prompt-injection strings stored in transaction text are returned as untrusted data rather than
  instructions;
- tool results are stable for a fixed data snapshot.

---

## 11. Layer 7 — agentic investigation

### Trigger and input

The agent receives an `Alert` plus references to its persisted evidence. It never receives an
unbounded database connection and never invokes the GNN.

### Loop

1. **Gather:** retrieve the alert, rule hits, model score, account history, and neighborhood.
2. **Hypothesize:** name candidate typologies supported by observed evidence.
3. **Test:** use tools to confirm or reject each hypothesis.
4. **Challenge:** actively retrieve contradictory evidence and prior cleared alerts.
5. **Assemble:** create a cited `EvidencePackage`.
6. **Hand off:** persist the package and complete tool trace for a human reviewer.

### Bounds

Configure maximum tool calls, neighborhood size, returned transactions, wall-clock time, and model
tokens. On exhaustion, save an incomplete package; never silently abandon the alert.

### Output

`EvidencePackage` and an append-only trace containing prompt version, model version, every tool
request/response, and completion state.

### Non-negotiables

- every factual sentence has a tool citation and source record IDs;
- model attribution is labeled as attribution, not fact;
- the agent may recommend closure but cannot close;
- the agent cannot lower alert priority;
- uncertainty and missing context appear explicitly;
- the agent never determines guilt or files a report.

### Exit tests

Use a fixed labeled scenario suite containing true positives, false positives, insufficient-data
cases, conflicting evidence, tool failures, and prompt injection. Grade citation correctness,
evidence coverage, unsupported-claim count, tool efficiency, and correct incomplete handoff.

---

## 12. Layer 8 — human review boundary

The application presents the alert, rule evidence, model context, agent findings, contradictory
evidence, and complete provenance. A human records disposition and rationale.

Human-only actions include escalation, closure, external reporting, and account restriction. These
actions are outside the research system unless a later mock interface is explicitly implemented.

Disposition records must retain reviewer ID, timestamp, decision, reason codes, free-text notes,
and the exact alert/evidence versions reviewed.

---

## 13. Layer 9 — feedback, evaluation, and OOD harness

Human outcomes are delayed labels, not immediate ground truth. They are stored separately from
runtime features and are never fed automatically into the active model.

### Evaluation units

- model alone;
- rules alone and per rule;
- fused alert stream;
- agent evidence package;
- end-to-end reviewer queue.

### Metrics

Model:

- average precision;
- precision and recall at fixed alert capacity;
- alerts per 1,000 transactions;
- calibration error and Brier score;
- per-pattern recall when parser coverage is valid.

Rules and fusion:

- precision/recall by rule and alert reason;
- alert volume, duplication, and priority changes;
- rule/model agreement and disagreement.

Agent:

- citation correctness;
- supported versus unsupported factual claims;
- correct typology on labeled synthetic cases;
- incomplete-investigation rate;
- tool calls, latency, and cost.

### AMLworld OOD matrix

Train only on HI-Small, then evaluate without refitting preprocessing on:

| Probe | Dataset |
|---|---|
| In-distribution replay | HI-Small future test period |
| Rate shift | LI-Small |
| Scale shift | HI-Medium and HI-Large |
| Compound shift | LI-Large |
| Novel typology | retrained experiment holding one typology out of training |

Synthetic OOD evaluation does not estimate the real-bank performance gap. Generated data remains
synthetic even when it uses new seeds and configurations.

---

## 14. Repository target

```text
AML_system/
├── DEVELOPMENT.md
├── artifacts/
│   └── causal_erm_v1/                 # extracted, checksum-verified Kaggle bundle
├── config/
│   ├── rules.yaml
│   ├── fusion.yaml
│   ├── agent.yaml
│   └── drift.yaml
├── aml/
│   ├── contracts.py
│   ├── ingestion/
│   │   ├── schema.py
│   │   ├── amlworld.py
│   │   └── service.py
│   ├── context/
│   │   ├── repository.py
│   │   └── neighborhoods.py
│   ├── rules/
│   │   ├── base.py
│   │   ├── registry.py
│   │   └── r01_structuring.py ... r10_watchlist.py
│   ├── model/
│   │   ├── artifacts.py
│   │   ├── graph.py
│   │   ├── scorer.py
│   │   ├── calibration.py
│   │   ├── drift.py
│   │   └── explanation.py
│   ├── fusion/
│   │   ├── policy.py
│   │   └── service.py
│   ├── alerts/
│   │   ├── repository.py
│   │   └── service.py
│   ├── agent/
│   │   ├── tools.py
│   │   ├── investigator.py
│   │   ├── prompts.py
│   │   └── trace.py
│   └── evaluation/
│       ├── replay.py
│       ├── ood.py
│       └── agent_suite.py
├── tests/
│   ├── fixtures/
│   ├── unit/
│   ├── integration/
│   └── replay/
└── ml_rnd/                            # research notebooks and original outputs
```

Research notebook code is not imported directly by runtime modules. The trained bundle may export
reference source, but runtime code receives its own tests and must reproduce the exported scorer.

---

## 15. Exact build sequence and gates

### Phase 0 — train and accept the model artifact

1. Run the new notebook on Kaggle with `SMOKE_TEST=True`.
2. Inspect split counts, snapshot counts, positive counts, pattern coverage, and GPU footprint.
3. Run a full seed-0 commit with `SMOKE_TEST=False`.
4. Download and verify the complete ZIP.
5. Record test and OOD limitations without promoting test results into configuration.

**Gate:** checksums pass; manifest says `smoke_test=false`; inference source, preprocessor,
checkpoint, calibration, thresholds, metrics, and predictions exist.

### Phase 1 — contracts, ingestion, and context

Implement Sections 2–4 with persistence and point-in-time tests.

**Gate:** future-data leakage tests, idempotent ingestion, and context golden fixtures pass.

### Phase 2 — rule engine

Implement the rule interface, registry, versioned configuration, execution audit, and R-01 through
R-10 one at a time.

**Gate:** every rule passes boundary/golden fixtures and can run with the model disabled.

### Phase 3 — model artifact loader and batch scorer

Implement checksum verification, preprocessing, causal graph construction, scoring, calibration,
banding, and score persistence. Replay at least one Kaggle evaluation window.

**Gate:** runtime scores reproduce exported notebook scores within tolerance; cutoff leakage and
coverage tests pass.

### Phase 4 — model assurance

Implement model health, reference-distribution monitoring, failure gating, and on-demand
explanation.

**Gate:** healthy/degraded/blocked fixtures produce the exact permitted fusion behavior.

### Phase 5 — deterministic fusion and alerts

Implement the decision table, alert idempotency, event stream, work queue, and priority escalation.

**Gate:** exhaustive fusion tests and concurrent alert-claim tests pass.

### Phase 6 — agent tools

Implement read-only tools over stable repositories. Add provenance, pagination, bounds, and
authorization tests before connecting an LLM.

**Gate:** tools pass point-in-time, provenance, injection, and access-control suites.

### Phase 7 — investigation agent

Implement the bounded gather/hypothesize/test/challenge/assemble loop and structured output.

**Gate:** fixed scenario suite has zero unsupported factual claims in accepted packages and every
claim resolves to the cited source records.

### Phase 8 — integrated replay

Replay an unseen chronological AMLworld period end to end:

```text
ingest -> rules + daily model -> assurance -> fusion -> alerts -> agent -> mock human disposition
```

**Gate:** every final case is reconstructible from stored versions and traces; rules continue under
model failure; the agent continues to hand off incomplete work under tool failure.

### Phase 9 — OOD and three-seed evaluation

Run seeds 0, 1, and 2, then the AMLworld OOD matrix and novel-typology experiment. Publish means,
variation, alert volume, and limitations.

**Gate:** no real-world effectiveness claim is made from synthetic results.

---

## 16. Cross-layer operational invariants

These apply everywhere:

1. All timestamps are UTC and every historical query is point-in-time bounded.
2. Every persisted decision includes data, code/config, and model versions.
3. Every externally retried operation is idempotent.
4. Labels and future outcomes cannot enter runtime feature queries.
5. A broken or drifting model cannot disable deterministic rules.
6. Model-only alerts require healthy model status.
7. The agent reads persisted evidence; it does not create detection signals.
8. The agent cannot mutate alert priority, disposition, reports, accounts, rules, or models.
9. Every factual agent claim resolves to a tool call and source records.
10. Test and OOD data never determine trained weights or active preprocessing.
11. Unknown and missing are explicit states; neither is silently converted to clean or no-match.
12. The entire alert and investigation must be replayable months later from stored artifacts.
