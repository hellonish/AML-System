# Group Robustness for AML Detection: ERM vs. GroupDRO vs. JTT vs. PGDR

[![Open In Kaggle](https://img.shields.io/badge/run%20on-Kaggle-20BEFF)](https://www.kaggle.com/)
[![Dataset: AMLworld](https://img.shields.io/badge/dataset-IBM%20AMLworld-blue)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
[![Method: PGDR](https://img.shields.io/badge/method-PGDR-9b59b6)](https://github.com/hellonish/PGDR)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Applying group-robustness methods, including my own method **PGDR** (Persistent Gradient
Disagreement Reweighting), to the **per-typology detection gap** in anti-money-laundering
detection on IBM AMLworld, using a GIN edge-classifier backbone.

---

## The idea in one paragraph

On the AMLworld benchmark, each laundering scheme is injected as one of eight **pattern
types** (fan-out, fan-in, gather-scatter, scatter-gather, cycle, random, bipartite,
stack). Published GNNs detect the structured patterns far better than the unstructured
ones, roughly 75-80% recall on fan-out/fan-in versus 52-58% on random/stack. That
disparity is a **worst-group** problem where, unusually, the group labels come free with
the dataset. This project treats pattern type as the group and asks: **can group-robustness
methods lift the hardest typology without sacrificing overall detection?** It compares
four methods, one of which is my own.

## Methods compared

| Method | Uses group labels in training? | Mechanism |
|---|---|---|
| **ERM** | No | Average-loss baseline |
| **GroupDRO** | Yes (oracle) | Minimizes the worst-pattern loss via exponentiated group weights |
| **JTT** | No | Trains an ERM model, upweights the examples it misclassifies |
| **PGDR** (mine) | No | Selects a pseudo-group by **persistent gradient disagreement** with the easy same-class gradient direction, then reweights it |

**PGDR** is ported from my report ([hellonish/PGDR](https://github.com/hellonish/PGDR),
originally on Waterbirds with a ResNet-50) to the GIN **edge-readout** layer. The readout
gradient is `(softmax - onehot) x edge_embedding`; PGDR scores hard edges by cosine to the
easy same-class mean readout gradient and selects the persistently-disagreeing set W*.
The port is natural: PGDR only ever required a final linear layer and its input features,
which the GIN readout provides. On Waterbirds PGDR reached 81.5% worst-group accuracy
(vs. ERM 68.4, JTT 85.4, GroupDRO 83.8 oracle), with the gradient-disagreement signal
predicting hidden minority membership at AUC 0.80. This repo tests whether that mechanism
transfers to a second modality: financial transaction graphs.

## Why this is novel

No published work runs GroupDRO or JTT, let alone a new method, on AMLworld's pattern
groups. The general graph-OOD literature ([GOOD benchmark](https://arxiv.org/abs/2206.08452))
even finds that robustness methods often fail to beat plain ERM on graphs, so whether any
of these help here is a genuinely open question. Whatever the result, "applied and
compared group-robustness methods, including my own, to the per-typology gap in AML" is a
finding nobody else has published.

## Results

Reported on the AMLworld **HI-Small** test split as **worst-pattern F1** (the minimum F1
across the eight typologies) alongside overall minority-class F1. **Pending until the runs
complete; this repo reports only numbers actually produced.**

| Method | Overall F1 | Worst-pattern F1 | Notes |
|---|---:|---:|---|
| ERM (GIN baseline) | pending | pending | target overall ~28.7 |
| JTT | pending | pending | label-free |
| GroupDRO | pending | pending | oracle (uses pattern labels) |
| **PGDR** (mine) | pending | pending | label-free, gradient-based |

The headline chart is overall-vs-worst-pattern F1 side by side per method: does PGDR lift
the worst pattern toward GroupDRO's oracle level while holding overall F1?

## Running it for free (no Colab Pro)

Each GIN run is ~9-10 hours on a Kaggle P100, so four methods do not fit one session.
The notebook runs **one method per session**:

1. Open the notebook on [Kaggle](https://www.kaggle.com), add the AMLworld dataset via
   **+ Add Input**, and set `Runtime > GPU`.
2. Set `METHOD = "erm"` in the config cell (Section 0).
3. Launch with **Save & Run All (Commit)**, which executes server-side. **You can close
   your laptop.** The result JSON persists as notebook output.
4. Repeat for `"jtt"`, `"groupdro"`, `"pgdr"`. Section 6 reads whichever JSONs exist and
   builds the comparison, so a partial sweep still produces a chart.

Free Kaggle quota (~30 GPU-hrs/week) covers three methods per week: the full sweep is a
**two-week, zero-dollar** effort. Trained checkpoints are small (hidden size 66) and run
inference on a laptop afterward.

```
projects/aml-groupdro-pgdr/
├── README.md
└── AML_GroupRobustness_ERM_DRO_JTT_PGDR.ipynb   <- config, graph build, 4 methods, comparison
```

## Evaluation protocol

- **Temporal 60/20/20 split** on transactions by timestamp (never random: leakage).
- **Worst-pattern F1** as the robustness metric; overall minority-class F1 as the
  utility metric. Accuracy is never used (99.9% for a constant "clean" predictor).
- **Model selection** by best validation worst-pattern F1 (see caveat 2 below).

## Honest caveats

1. These methods equalize performance across *known training groups*. They do **not** fix
   the sim-to-real gap or truly novel typologies, and AMLworld injects patterns as clean
   templates, so a worst-pattern gain may partly reflect the generator's structure rather
   than real laundering (see the [AMLgentex critique](https://arxiv.org/abs/2506.13989) of
   synthetic AML benchmarks).
2. Model selection still uses pattern labels on the validation split, the same limitation
   the PGDR report notes for Waterbirds. A deployment-ready version needs a label-free
   selection criterion.
3. The pattern-file parser is heuristic; if it cannot tag transactions it falls back to a
   coarser clean-vs-laundering grouping, which is a weaker test of the per-typology idea.
   Verify the tagged-edge count printed in Section 1.

## Planned experiments

- [ ] ERM baseline (GIN, target overall F1 ~28.7)
- [ ] JTT
- [ ] GroupDRO (oracle reference)
- [ ] PGDR (my method), single seed
- [ ] Three seeds per method for error bars (matches the PGDR report)
- [ ] PGDR ablations ported from Waterbirds (WeakWarmup, NoPersistence) on graphs
- [ ] Novel-typology holdout as the separate sim-to-real probe

## References

1. N. Sharma, *Persistent Gradient Disagreement Reweighting: Detecting Shortcut Biases
   Without Training Group Labels.* [github.com/hellonish/PGDR](https://github.com/hellonish/PGDR)
2. S. Sagawa et al., *Distributionally Robust Neural Networks for Group Shifts* (GroupDRO),
   ICLR 2020.
3. E. Liu et al., *Just Train Twice: Improving Group Robustness without Training Group
   Information* (JTT), ICML 2021.
4. E. Altman et al., *Realistic Synthetic Financial Transactions for AML Models,*
   NeurIPS 2023. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)
5. B. Egressy et al., *Provably Powerful GNNs for Directed Multigraphs,* AAAI 2024.
   [arXiv:2306.11586](https://arxiv.org/abs/2306.11586)
6. S. Gui et al., *GOOD: A Graph Out-of-Distribution Benchmark,* NeurIPS 2022.
   [arXiv:2206.08452](https://arxiv.org/abs/2206.08452)

## Disclaimer

All data is synthetic (IBM AMLworld, Community Data License Agreement). This is a research
and portfolio project, not a production compliance system.

## Author

**Nishant Sharma** - M.S. Computer Engineering, NYU Tandon - New York, NY
[hellonish.dev](https://hellonish.dev) - [github.com/hellonish](https://github.com/hellonish)
