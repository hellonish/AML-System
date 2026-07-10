# DEVELOPMENT.md

AML detection system: a trained GIN edge-classifier wrapped in a rules layer, a scoring
layer, and an agentic investigation layer, with an OOD evaluation harness against IBM
AMLworld.

Model provenance: `ml_rnd/Jul9_AML_ERM/01_ERM_baseline.ipynb` (ERM baseline, GIN edge
classifier, HI-Small, seed 0).

---

## 1. The ERM model

### 1.1 What the files are

`ml_rnd/Jul9_AML_ERM/ERM_results/`

| File | What it is | Use it? |
|---|---|---|
| `best_erm_seed0.pt` | **The model.** Bare `state_dict` (`OrderedDict`), 40,992 params. Weights from the epoch with the best *validation worst-pattern F1* (epoch 63). | **Yes — this is the one you load.** |
| `state_erm_seed0.pt` | Resume snapshot: `{model, opt, epoch, best_worst, hist, extra}`. Model weights are from epoch 76, i.e. **not** the selected model. Optimizer state + val history. | No. Training resume / plotting only. |
| `result_erm_seed0.json` | Test metrics + 76-epoch val history. | Read-only reference. |
| `__results___files/` | Notebook-rendered per-pattern F1 bar chart. | Ignore. |

Do not load `state_erm_seed0.pt` for inference. Its `["model"]` weights are the *last*
epoch, not the *selected* epoch; the two differ. Model selection was by best validation
worst-pattern F1, and that checkpoint is `best_erm_seed0.pt`.

### 1.2 Measured performance (HI-Small test split)

| Metric | Value |
|---|---:|
| Overall minority-class F1 | 0.6166 |
| Worst-pattern F1 | 0.7667 (BIPARTITE) |

Per-pattern F1: FAN-OUT 0.906, FAN-IN 0.904, SCATTER-GATHER 0.914, CYCLE 0.802,
RANDOM 0.897, BIPARTITE 0.767, STACK 0.777.

Note the inversion: **overall F1 (0.617) is below every per-pattern F1.** That is not a
bug, it is the metric definition. Per-pattern F1 is computed only over edges *within* that
pattern group, where every true label is positive — so it collects no false positives from
the ~99.9% clean majority. Overall F1 is computed over the whole split and does absorb
them. Only overall F1 reflects what an alert queue will feel. Treat the per-pattern numbers
as *relative* recall across typologies, never as absolute precision.

### 1.3 Architecture and the exact input contract

`GINEdgeClassifier`, hidden=66, 2 × `GINEConv` layers. Nodes = accounts, edges =
transactions, task = binary classification **per edge**.

Reconstructed from the state dict shapes:

```
node_emb : Linear(2  -> 66)     # node features
edge_emb : Linear(6  -> 66)     # edge features
convs.0/1: GINEConv(MLP(66->66->66), edge_dim=66) + BatchNorm(66)
pre      : Linear(198 -> 66)    # 198 = 66*3 = [h_src ‖ h_dst ‖ e_edge]
readout  : Linear(66 -> 2)      # logits: [clean, laundering]
```

**Node features (2), in order.** `[log1p(in_degree), log1p(out_degree)]` — degrees counted
over the *whole* graph you pass in.

**Edge features (6), in order.**

| # | Feature |
|---|---|
| 0 | `log1p(amount_paid)` |
| 1 | `1.0` if `from_bank != to_bank` else `0.0` |
| 2 | `1.0` if `currency_received != currency_paid` else `0.0` |
| 3 | payment-format categorical code |
| 4 | `timestamp.hour` |
| 5 | `timestamp.dayofweek` |

Then all six are z-normalized: `(ef - mu) / sd`.

### 1.4 Two blockers before this model can be called from Python

Both are real and must be fixed before the model is trustworthy in a service. Neither is
hard; both are silent if ignored.

**Blocker 1 — the normalization statistics were never saved.** `mu` and `sd` are computed
in the notebook from the *training split only* (`ef[trm].mean(0)`, `.std(0)+1e-6`) and are
discarded when the kernel exits. They are not in either `.pt` file. Recomputing them from
whatever data you happen to be scoring gives a **different feature space than the one the
weights were trained in**, and the model will silently produce garbage — no exception, just
wrong logits. Feature 3 (the payment-format code) is worse: it comes from
`.astype("category").cat.codes`, whose integer mapping depends on the *sorted set of
formats present in the dataframe*. A different file, or even a filtered slice, silently
re-indexes it.

*Fix:* re-run notebook cells 8–10 once against `HI-Small_Trans.csv`, then persist
`mu`, `sd`, and the format→code mapping to `erm_preprocessor.json`. Load that at
inference. Everything downstream depends on this artifact existing.

**Blocker 2 — this is a transductive, full-graph model, not a per-row scorer.** The forward
pass is two-stage by construction:

```python
h, e = model.node_states(x, edge_index, edge_attr)   # message passing over the FULL graph
logits = model.logits_batch(h, e, edge_index, idx)   # readout on a subset of edges
```

A node's embedding depends on its neighbors' embeddings, so `node_states` needs the graph.
You **cannot** score one transaction in isolation and get the number the model was
evaluated at. There is no `forward(single_transaction)`.

*Consequence for the agentic system:* inference is **batch, over a graph snapshot**, not
per-request. The realistic pattern is a scheduled scoring job that materializes the
transaction graph for a window, runs one `node_states` pass, and writes edge scores to a
table the agent then reads. Do not design the agent around a synchronous "score this
transaction" call.

### 1.5 Calling it

Requires `torch`, `torch-geometric`, `pandas`, `numpy`. The model class is **not** packaged
— copy `GINEdgeClassifier` out of notebook cell 12 into `aml/model.py` verbatim (it must
match the state dict shapes exactly) and make `HIDDEN=66`, `N_LAYERS=2` module constants
rather than globals read from a config cell.

> Untested as written — `torch_geometric` is not installed in this repo yet, so the snippet
> below is derived from the checkpoint shapes and notebook cells 10/12/14, not from an
> executed run. Verify against a known-good slice of HI-Small before trusting it.

```python
import json, torch, numpy as np
from torch_geometric.data import Data
from aml.model import GINEdgeClassifier   # copied from notebook cell 12

CKPT = "ml_rnd/Jul9_AML_ERM/ERM_results/best_erm_seed0.pt"

model = GINEdgeClassifier(n_node_feat=2, n_edge_feat=6)
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
model.eval()   # REQUIRED: BatchNorm running stats, and Dropout(0.10) in `pre`

prep = json.load(open("erm_preprocessor.json"))   # see Blocker 1
mu, sd = np.array(prep["mu"]), np.array(prep["sd"])

# build_graph() must reproduce notebook cells 8-10 exactly:
#   - node ids as f"{bank}_{acct}", edges sorted by timestamp
#   - the 6 edge features in the documented order, using prep["fmt_codes"]
#   - node x = [log1p(deg_in), log1p(deg_out)]
data: Data = build_graph(df, mu, sd, prep["fmt_codes"])

with torch.no_grad():
    h, e = model.node_states(data.x, data.edge_index, data.edge_attr)
    idx = torch.arange(data.num_edges)
    logits = model.logits_batch(h, e, data.edge_index, idx)
    p_laundering = torch.softmax(logits, dim=1)[:, 1]   # score per transaction
```

`p_laundering[i]` is the risk score for transaction row `i`. The notebook thresholds at
`argmax` (equivalent to p > 0.5), but 0.5 is not a defensible operating point for a real
alert queue — pick the threshold from the precision/recall curve at your queue capacity
(§3.2). Chunk the readout loop if the edge count is large; `node_states` is the expensive
part and runs once.

---

## 2. Layer 1 — Rules (deterministic tools)

Rules run **first**, on every transaction, independently of the model. They are cheap,
auditable, and legally defensible in a way a GNN score is not. A regulator will ask why an
account was reported; "rule R-03 fired" is an answer, "0.87" is not.

Each rule is a pure function `(transaction, context) -> RuleHit | None`, exposed to the
agent as a callable tool. Deterministic, no model, no network.

| ID | Rule | Signal |
|---|---|---|
| R-01 | Structuring | ≥3 transfers just under a reporting threshold (e.g. $10k) from one account in 24h |
| R-02 | Velocity spike | Account's 24h outflow > *k*× its trailing 30d daily mean |
| R-03 | Rapid pass-through | Funds in and out within *T* minutes, ≥90% of the amount forwarded |
| R-04 | Fan-out | One account → ≥ *N* distinct beneficiaries in a window |
| R-05 | Fan-in | ≥ *N* distinct originators → one account in a window |
| R-06 | Cycle | Funds return to origin within *k* hops |
| R-07 | Dormant reactivation | Account inactive ≥90d, then a large transfer |
| R-08 | Cross-border + currency swap | `from_bank != to_bank` **and** `cur_recv != cur_paid` |
| R-09 | Round-amount | Repeated exact-round amounts above a floor |
| R-10 | Watchlist counterparty | Either side on a sanctions / PEP / internal list |

Notes.

- R-04/R-05/R-06 restate the same graph motifs the GNN was trained on. Keep them anyway:
  they are the fallback when the model is stale or unavailable, and their agreement or
  disagreement with the model is itself signal (§3.3).
- R-08 is *two of the model's six edge features*. It will correlate with the model score by
  construction. Do not present it to a reviewer as independent corroboration.
- Thresholds (`k`, `N`, `T`) belong in versioned config, not code. Every hit records the
  rule ID **and the threshold values in force**, or you cannot reproduce a past alert.

Output: `RuleHit(rule_id, severity, entities, evidence, window)`.

---

## 3. Layer 2 — Model scoring

### 3.1 Where it runs

A scheduled batch job, per §1.4 Blocker 2:

```
window of transactions -> build graph -> node_states() once
                       -> logits_batch() chunked over all edges
                       -> write (txn_id, p_laundering, model_version, graph_window_id)
```

The agent **reads that table**. It never invokes the model synchronously.

Persist `model_version` and `graph_window_id` on every row. A score is only interpretable
alongside the graph it was computed on — the same transaction rescored in a wider window
gets a different embedding, hence a different score.

### 3.2 Thresholding

Do not ship `p > 0.5`. Overall F1 is 0.617 (§1.2), so at the argmax operating point a
meaningful share of flagged transactions are false positives. Choose the threshold from the
validation precision/recall curve against the number of alerts human reviewers can actually
clear per day. Two bands are more useful than one:

- `p ≥ τ_high` → auto-escalate to the agent.
- `τ_low ≤ p < τ_high` → escalate **only** if a rule also fired.
- `p < τ_low` → log, do not alert.

`τ_high` and `τ_low` are config, re-derived whenever the model is retrained.

### 3.3 Fusion with the rules layer

Combine rules and model as a small decision table, not a weighted sum — a summed score
destroys the reason-for-alert, which is the one thing the compliance analyst needs.

| Rule fired | Model score | Action |
|---|---|---|
| Yes | High | Escalate, priority 1 |
| Yes | Low | Escalate, priority 2 — rules are the record of authority |
| No | High | Escalate, priority 3 — flag as *model-only*, novel-typology candidate |
| No | Low | No alert |

The *model-only* cell is the interesting one: it is where the GNN is claiming to see
structure no rule encodes, and it is also where a false positive is most likely. Route
those to a dedicated review queue and use the outcomes as the retraining label source.

---

## 4. Layer 3 — Agentic investigation

The agent does **not** decide guilt and does **not** file reports. It assembles the
evidence package a human files from. Everything below it — rules, model — is
deterministic and logged; the agent's own reasoning is not, so it is kept out of the
decision path.

### 4.1 Trigger

An alert from §3.3. Never a raw transaction.

### 4.2 Tools

Read-only, each returning structured data with provenance:

- `get_transaction(txn_id)`, `get_account(account_id)`
- `get_neighborhood(account_id, hops, window)` → subgraph
- `get_rule_hits(entity_id, window)` → the `RuleHit`s from Layer 1
- `get_model_scores(txn_ids)` → the persisted table from §3.1
- `get_account_history(account_id, lookback)`
- `check_watchlists(entity)`
- `get_prior_alerts(entity_id)` → has this account been cleared before, and why?

Nothing that mutates state. No "file SAR" tool, no "freeze account" tool. Those are human
actions.

### 4.3 Loop

1. **Gather** — pull the alert, its rule hits, its model score, the *k*-hop neighborhood.
2. **Hypothesize** — name the candidate typology (structuring / layering / fan-out / …),
   drawn from the rule hits and neighborhood shape, not from a free-form guess.
3. **Test** — call tools to confirm or kill each hypothesis. A hypothesis that no tool can
   discriminate is dropped, not carried forward on prose.
4. **Assemble** — narrative, entity list, transaction list, cited evidence, confidence.
5. **Hand off** — to a human reviewer, with the tool-call trace attached.

### 4.4 Non-negotiables

- **Every factual claim in the narrative carries a tool-call citation.** An unsourced
  sentence is a hallucination until proven otherwise, and an unsourced sentence in a
  compliance file is a liability.
- **The agent may not lower a priority.** It can escalate, gather, and recommend closure;
  the close decision is a human's.
- **Log the full trace** — prompt, every tool call, every result, the final package. This
  is an audited system; "the model said so" must be reconstructible months later.
- **Bound the loop.** Max tool calls and max wall-clock per investigation; on exhaustion,
  hand off whatever was gathered, marked incomplete. Never silently give up.
- **A false negative is not symmetric with a false positive.** Missed laundering is a
  regulatory event; a false positive costs reviewer minutes. Tune the agent to over-gather.

---

## 5. Layer 4 — Model-paired: drift and explanation

Pairs with §3. Wraps the model, does not modify it. This layer exists because §1.2 says
0.617 overall F1 on *in-distribution synthetic data* — the production number will be worse,
and you need to see it degrade rather than infer it later.

- **Explanation.** Per flagged edge, attribute the score: which edge features and which
  neighborhood edges moved it (GNNExplainer, or an ablation of the six features). Feeds the
  agent's evidence package, so the narrative can say *why* the model scored it high.
- **Calibration.** The 6.275× minority class weight used in training deliberately distorts
  the output distribution; `p_laundering` is **not** a probability. Fit a calibration map
  on a held-out split before any threshold in §3.2 is interpreted as a rate.
- **Drift.** Track the six edge-feature distributions and the score distribution against the
  training-window reference (that is a second reason to persist `mu`/`sd`). Alert on
  population shift *before* performance visibly degrades — in AML, ground-truth labels
  arrive months late, so the score distribution is the only fast signal you have.
- **Per-typology monitoring.** BIPARTITE (0.767) and STACK (0.777) are the weakest patterns.
  Track them separately; a drop there is invisible in the overall number.

---

## 6. Layer 5 — Agent-paired: the AMLworld OOD harness

Pairs with §4. The point is to answer one question honestly: **does the system hold up on a
distribution it was not trained on?** The model saw HI-Small only.

### 6.1 The axes

AMLworld ships `{HI, LI}` × `{Small, Medium, Large}`. Trained on HI-Small.

| Probe | Setup | Question |
|---|---|---|
| In-distribution | HI-Small test split | Reproduces 0.617 / 0.767? Sanity check. |
| Rate shift | **LI**-Small | Does a lower laundering base rate wreck precision? |
| Scale shift | HI-Medium / HI-Large | Do degree features and message passing survive a denser graph? |
| Compound | LI-Large | Both at once. The pessimistic bound. |
| Novel typology | Hold out one pattern (e.g. STACK) from training, test on it | Does the system catch a typology it has never seen? |

The novel-typology holdout is the one that matters. Real laundering is not drawn from the
eight templates AMLworld injects, so a model that only interpolates within them will fail
in exactly the way that is expensive.

### 6.2 What to measure

Not just the model — **the whole stack**, since that is what would deploy:

- Model alone: overall F1, per-pattern F1, worst-pattern F1, calibration error.
- Rules alone: precision/recall per rule. The OOD baseline the model must beat.
- Fused (§3.3): alert precision, recall, alert volume per 1k transactions.
- Agent: on a labeled subset, does the assembled package name the correct typology? Are
  its citations real (do the cited tool calls exist in the trace, and do they say what the
  narrative claims)?

### 6.3 The honest caveats, restated

These are inherited from `ml_rnd/README.md` and must not be dropped in a proposal:

1. AMLworld is **synthetic**, patterns injected as clean templates. A worst-pattern gain may
   reflect the generator, not laundering. (cf. the AMLgentex critique, arXiv:2506.13989.)
2. Model selection used pattern labels on validation. A deployment-ready version needs a
   **label-free** selection criterion — you will not have typology labels in production.
3. The pattern-file parser is heuristic and falls back to a coarse clean-vs-laundering
   grouping if it fails to tag. Check the tagged-edge count before trusting per-pattern
   numbers.
4. Sim-to-real is **not measured by any of this.** OOD across AMLworld splits is a lower
   bound on the real gap, not an estimate of it.

---

## 7. Base template proposal

### 7.1 Repository layout

```
AML_system/
├── DEVELOPMENT.md
├── aml/
│   ├── model.py           # GINEdgeClassifier, copied verbatim from notebook cell 12
│   ├── features.py        # graph build; the ONE definition of the 6 edge + 2 node features
│   ├── preprocessor.py    # loads/saves erm_preprocessor.json (mu, sd, fmt_codes)
│   ├── inference.py       # batch scoring job -> scores table
│   ├── rules/             # one module per rule, pure functions, config-driven thresholds
│   ├── fusion.py          # §3.3 decision table
│   ├── agent/
│   │   ├── tools.py       # read-only tools of §4.2
│   │   ├── loop.py        # gather -> hypothesize -> test -> assemble -> hand off
│   │   └── trace.py       # full audit log
│   └── eval/
│       ├── ood.py         # §6 harness across HI/LI × Small/Medium/Large
│       └── drift.py       # §5 monitors
├── artifacts/
│   ├── best_erm_seed0.pt
│   └── erm_preprocessor.json      # ← must be produced; see §1.4
├── config/
│   ├── rules.yaml         # thresholds, versioned
│   └── thresholds.yaml    # τ_low, τ_high
└── ml_rnd/                # research notebooks, frozen
```

`features.py` is the single most important file: the notebook's feature construction is the
model's contract, and any drift between training and serving code is a silent failure.
Training and serving must import the same function.

### 7.2 Data flow

```
transactions
   ├──> rules (per-txn, sync)            ──┐
   └──> graph build ──> ERM batch scoring ─┴──> fusion (§3.3) ──> alert
                                 │                                  │
                              drift/calib (§5)                   agent (§4)
                                                                    │
                                                              evidence package
                                                                    │
                                                              human reviewer
```

### 7.3 Build order

Each step is verifiable before the next begins.

1. **Recover the preprocessor.** Re-run notebook cells 8–10 on `HI-Small_Trans.csv`, dump
   `mu`, `sd`, `fmt_codes` to `artifacts/erm_preprocessor.json`. *Nothing works before this.*
2. **Extract `model.py` + `features.py`** from the notebook. Reproduce the reported test
   numbers (0.6166 overall / 0.7667 worst) from `best_erm_seed0.pt` **outside** the
   notebook. This is the gate: if you cannot reproduce them, the port is wrong, and every
   number after this point is fiction.
3. **Batch inference job** (§3.1) writing a scores table.
4. **Rules layer** (§2) + its own tests. It must stand alone with the model switched off.
5. **Fusion + thresholds** (§3.2–3.3), calibrated on validation, not guessed.
6. **Agent tools** (§4.2), read-only, each independently tested.
7. **Agent loop** (§4.3) with tracing and bounds from the start, not retrofitted.
8. **OOD harness** (§6) — run it *before* claiming the system works, not after.
9. **Drift + calibration** (§5).

### 7.4 Scope

This is a research and portfolio system on synthetic data, not a production compliance
system. It produces evidence packages for human review. It does not file reports, does not
freeze accounts, and does not make a determination about any person.
