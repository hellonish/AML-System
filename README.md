# AML Detection on IBM AMLworld: Baseline vs. Multi-GNN Replication

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hellonish/aml-multignn-replication/blob/main/AML_Baseline_and_MultiGNN_Replication.ipynb)
[![Dataset: AMLworld](https://img.shields.io/badge/dataset-IBM%20AMLworld-blue)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
[![Paper](https://img.shields.io/badge/paper-arXiv%3A2306.11586-b31b1b)](https://arxiv.org/abs/2306.11586)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Training an honest anti-money-laundering (AML) detection baseline and replicating the
best published graph neural network result on the IBM AMLworld benchmark, as the
detection layer for [FinTrust Sentinel](../proposals/PROJECT_PROPOSAL_FinTrust_Sentinel.md),
an agentic risk-investigation platform.

> Update the Colab badge URL after publishing this folder as a standalone GitHub repo.

---

## Why this problem

Money laundering moves an estimated $0.8-2T per year through the financial system.
Legacy rule-based transaction monitoring produces **85-95% false positives**, and the
industry's response has been to layer ML on top of rules: HSBC's AI monitoring reported
a 2-4x increase in true detections with roughly 60% fewer false positives.

The core ML insight this repo demonstrates: **laundering is a network behavior, not a
transaction property.** Fan-in, fan-out, cycles, and scatter-gather patterns are
invisible to models that score transactions one at a time. The experiments below
measure exactly how much topology is worth.

## The dataset

[IBM AMLworld](https://arxiv.org/abs/2306.16424) (NeurIPS 2023 Datasets and Benchmarks):
synthetic banking transactions from a calibrated multi-agent world simulator, with
complete ground-truth laundering labels including the pattern type of each scheme.

| Statistic | HI-Small | LI-Small |
|---|---:|---:|
| Transactions | 5M | 7M |
| Accounts | 515K | 705K |
| Days simulated | 10 | 10 |
| Laundering rate | 1 per 981 (~0.10%) | 1 per 1,942 (~0.05%) |

HI (Higher Illicit) is the development benchmark; LI (Lower Illicit) is the harder,
more realistic generalization test.

## Models

**1. Tabular baseline (this repo, trained from scratch).** XGBoost over ~15
leakage-safe features: transaction attributes (amount, format, currency mismatch,
cross-bank), sender behavioral history (expanding counts, prior mean amounts,
inter-transaction gaps), and early counterparty structure (distinct receivers).
Class imbalance handled with `scale_pos_weight`; threshold tuned on validation only.

**2. Multi-PNA+EU (replication of [IBM/Multi-GNN](https://github.com/IBM/Multi-GNN)).**
The best configuration from Egressy et al. (AAAI 2024): a PNA edge-classification GNN
plus four adaptations, each supplying information message passing provably cannot
compute on its own:

| Adaptation | Flag | Contribution |
|---|---|---|
| Edge updates | `--emlps` | Transaction edges carry learned state (labels live on edges) |
| Reverse message passing | `--reverse_mp` | Context flows against edge direction (largest single gain) |
| Port numbering | `--ports` | Lets the model count distinct counterparties |
| Ego IDs | `--ego` | Marks the subgraph's center node |

## Results

Published numbers are minority-class F1 (%) from the papers (mean over seeds +- std).
Our runs are single-seed unless noted; a run inside the published band counts as a
successful replication. **Pending entries have not been run yet; this repo reports
only numbers actually produced.**

| Model | HI-Small (published) | HI-Small (this repo) |
|---|---:|---:|
| GIN | 28.70 +- 1.13 | pending |
| RGCN | 41.78 +- 0.48 | - |
| GIN+EU | 47.73 +- 7.86 | - |
| PNA | 56.77 +- 2.41 | pending |
| GFP + XGBoost | 63.23 +- 0.17 | - |
| XGBoost, no graph features (ours) | - | pending |
| **Multi-PNA+EU** | **68.16 +- 2.65** | **pending** |

## Evaluation protocol

Numbers in this domain are easy to fake by accident. This repo enforces:

- **Temporal 60/20/20 split** at timestamp percentiles (never random: velocity and
  aggregate features leak future information under a random split).
- **Minority-class F1 and PR-AUC**, never accuracy (a constant "clean" predictor
  scores 99.9% accuracy here).
- **Recall at fixed alert budget**: the operational metric. If a review team can
  investigate K alerts per window, what fraction of laundering is caught?
- **Thresholds tuned on validation only**; the test set is touched once.

## Quickstart

Everything lives in one notebook, built for Google Colab (Pro recommended for the GNN):

1. Open `AML_Baseline_and_MultiGNN_Replication.ipynb` in Colab.
2. Section 0 installs pinned dependencies (`torch 2.0.1` + `torch-geometric 2.3.1`,
   matching the IBM repo) and downloads the dataset via `kagglehub` (requires a
   Kaggle API token).
3. Sections 1-4 (EDA, temporal split, features, XGBoost) run in ~30 minutes on any
   runtime.
4. Section 5 (Multi-PNA+EU) is an overnight GPU run; checkpoints persist to Google
   Drive so a Colab disconnect does not lose the run. Run the plain-GIN sanity check
   first.

```
projects/aml-multignn-replication/
├── README.md                                   <- you are here
└── AML_Baseline_and_MultiGNN_Replication.ipynb <- setup, EDA, baseline, replication
```

## Planned experiments

- [ ] XGBoost baseline (features + training + recall-at-budget analysis)
- [ ] GIN sanity run (target: ~28.7 F1)
- [ ] Multi-PNA+EU single seed (target band: 65.5-70.8 F1)
- [ ] Ablation ladder: PNA -> +EU -> +reverse MP -> +ports/ego
- [ ] LI-Small generalization + the paper's HI->LI fine-tuning transfer result
- [ ] Novel-typology holdout (train without cycles, test on cycles)
- [ ] Export the trained model as the `get_model_score` tool of FinTrust Sentinel

## References

1. E. Altman et al., "Realistic Synthetic Financial Transactions for Anti-Money
   Laundering Models," NeurIPS 2023 Datasets and Benchmarks.
   [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)
2. B. Egressy et al., "Provably Powerful Graph Neural Networks for Directed
   Multigraphs," AAAI 2024. [arXiv:2306.11586](https://arxiv.org/abs/2306.11586)
3. IBM Multi-GNN reference implementation (Apache-2.0):
   [github.com/IBM/Multi-GNN](https://github.com/IBM/Multi-GNN)
4. E. Pirmorad, "Exploring the In-Context Learning Capabilities of LLMs for Money
   Laundering Detection in Financial Graphs," 2025.
   [arXiv:2507.14785](https://arxiv.org/abs/2507.14785)

## Disclaimer

All data is synthetic (IBM AMLworld, published under a Community Data License
Agreement). This is a research and portfolio project, not a production compliance
system, and no real financial data is used anywhere.

## Author

**Nishant Sharma** - M.S. Computer Engineering, NYU Tandon - New York, NY
[hellonish.dev](https://hellonish.dev) - [github.com/hellonish](https://github.com/hellonish)
