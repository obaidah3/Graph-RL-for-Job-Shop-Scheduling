<div align="center">

# Self-Adaptive Graph Reinforcement Learning for Job-Shop Scheduling

### An empirical study of graph structure, engineered features, zero-shot generalization, and machine-breakdown recovery

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-GIN%20%2B%20PPO-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OR-Tools](https://img.shields.io/badge/OR--Tools-CP--SAT-4285F4)](https://developers.google.com/optimization)
[![Status](https://img.shields.io/badge/status-research%20prototype-336699)](#scope-and-non-claims)

**Course:** New Trends in AI &nbsp;|&nbsp; **Project 2:** Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling &nbsp;|&nbsp; **Author:** Abdulrahman Essam &nbsp;|&nbsp; **Date:** December 2026

</div>

---

## Table of Contents

1. [Overview](#1-overview)
2. [Results at a Glance](#2-results-at-a-glance)
3. [Scope and Non-Claims](#scope-and-non-claims)
4. [Problem Definition and Research Questions](#3-problem-definition-and-research-questions)
5. [Environment and MDP](#4-environment-and-mdp)
6. [Graph Construction](#5-graph-construction)
7. [Model and Training](#6-model-and-training)
8. [Baselines](#7-baselines)
9. [Datasets and Evaluation Protocol](#8-datasets-and-evaluation-protocol)
10. [Results](#9-results)
11. [Machine-Breakdown Recovery](#10-machine-breakdown-recovery)
12. [Limitations](#11-limitations)
13. [Repository Structure](#12-repository-structure)
14. [Installation and Reproduction](#13-installation-and-reproduction)
15. [Testing and Reproducibility Notes](#14-testing-and-reproducibility-notes)
16. [References](#15-references)

---

## 1. Overview

The **job-shop scheduling problem (JSSP)** asks for a schedule in which every job's operations run in a fixed order, each operation needs a specific machine for a known duration, and a machine processes one operation at a time. The objective is to minimize the **makespan** (the completion time of the last operation).

This project implements a **graph-based reinforcement-learning dispatcher** that builds a feasible schedule one operation at a time:

- A construction-based **environment** exposes the current schedule as a dynamic operation graph.
- A **Graph Isomorphism Network (GIN)** encodes the graph into operation embeddings.
- A masked **actor–critic** trained with **Proximal Policy Optimization (PPO)** picks the next job; the environment schedules that job's next operation at its earliest feasible start time.

Around this core the project implements and compares a flat **MLP-PPO** baseline, a **GNN imitation-learning** baseline trained on CP-SAT dispatch orders, classical dispatching rules, and a **CP-SAT** solver. It then runs controlled ablations over **edge sets**, **engineered features**, **reward design**, and **disruption-aware training**, evaluates **zero-shot transfer** from 6×6 training to larger instances, and studies **reactive rescheduling after a machine breakdown**.

### Project workflow

```mermaid
flowchart LR
    A[Synthetic JSSP generator] --> B[Construction environment<br/>+ action mask]
    B --> C[Graph state<br/>8 node + 2 global features]
    C --> D[GIN encoder]
    D --> E[Masked actor-critic<br/>PPO]
    E --> F[Feasible schedule]
    F --> G[Zero-shot evaluation<br/>6x6 to 20x10]
    F --> H[Breakdown + rescheduling study]
```

---

## 2. Results at a Glance

| Area | Outcome |
|---|---|
| Training | 6×6 random instances, 30,000 episodes per seed (logs end at 30,016), 5 seeds (0–4) |
| Test sets | 200 (6×6), 100 (8×8), 100 (10×10), 50 (15×15), 50 (20×10) fixed synthetic instances |
| Default GNN-PPO mean gap to CP-SAT reference | 6.68% (6×6), 10.12% (8×8), 13.05% (10×10), 17.03% (15×15), 14.04% (20×10) |
| **No-Edges GIN-PPO** (ablation) | **6.05%, 9.31%, 11.97%, 15.77%, 11.78%**: better than default on all five sizes |
| Feature–structure interaction | Without engineered look-ahead features, the GNN gap on 10×10 is 25.93% vs 40.50% for No-Edges |
| Dense machine cliques | Much worse: 28.59% on 10×10, 62.39% (SD 27.21) on 15×15 |
| Breakdown rescheduling | Beats a right-shift control (10×10 GNN: 18.22% vs 20.59%) |
| Disruption-aware training | No consistent or significant gain in final schedule quality |
| Strongest quality reference | CP-SAT (10 s): 0.00–3.37% gap on the same test sets |
| GNN parameters | 10,149 (MLP baseline: 23,943) |

> The principal contribution is a **controlled empirical analysis**, not a new algorithm.

---

## Scope and Non-Claims

- GNN + PPO for job-shop scheduling is already studied (Zhang et al., *L2D*; Park et al.). This repository is an **empirical study and implementation exercise**.
- All core experiments use **synthetic instances**; there is no real factory telemetry and no claim of deployment readiness.
- The learned policies **do not outperform CP-SAT** on solution quality.
- Statistical tests are **exploratory** and are not corrected for multiple comparisons.
- Only **makespan** is optimized, and the breakdown study uses a simplified single-outage protocol.

---

## 3. Problem Definition and Research Questions

| # | Question |
|---|---|
| **RQ1** | How does a GIN-PPO policy compare with dispatching rules, flat MLP-PPO, and a GNN imitation policy when trained on 6×6 instances? |
| **RQ2** | How do alternative edge sets (none, precedence-only, scheduled machine order, machine cliques) affect schedule quality and zero-shot transfer? |
| **RQ3** | Does message passing become more useful when manually engineered look-ahead features are removed? |
| **RQ4** | Does training on machine-breakdown residual instances improve recovery compared with static-only training? |

---

## 4. Environment and MDP

At each decision the agent chooses a **job**; the environment schedules that job's next unscheduled operation at `max(job-ready time, machine-free time)` and appends it to that machine's sequence. This yields a feasible semi-active schedule and avoids invalid machine assignments.

| MDP element | Implementation |
|---|---|
| Observation | Operation graph, 8 node features per operation, directed `edge_index`, candidate operation per job, legal-action mask, 2 global features |
| Action | Select one job whose next operation is unscheduled |
| Action mask | Finished jobs are masked; at least one action is legal until termination |
| Transition | Schedule the chosen operation; update start/finish times, clocks, features, and machine-order edges |
| Reward | Reduction in the current makespan lower-bound estimate (normalized by the instance reference scale) |
| Discount | γ = 1.0, finite episodes |
| Termination | All operations scheduled (one decision per operation) |

### Lower-bound-difference reward

Let `H(s)` be the current makespan lower-bound estimate. The environment returns `r_t = H(s_t) − H(s_{t+1})`, so with γ = 1 the episode return telescopes:

```
Σ r_t = H(s_0) − H(s_T) = H(s_0) − C_max
```

The rollout divides rewards by the instance reference scale `R`, which changes magnitude but not the ordering of schedules for a fixed instance. A **sparse-reward ablation** pays the same total normalized return only at the final step.

### Feasibility by construction

The action is a job index, so precedence and machine non-overlap cannot be violated. Illegal actions raise a `ValueError`, and an **independent schedule verifier** checks precedence and machine non-overlap in evaluation and in the breakdown study.

---

## 5. Graph Construction

Each graph has one node per operation plus a **source** `S` and **sink** `T` node. It is directed, homogeneous, and dynamic.

### Node and global features

| # | Node feature | Definition |
|--:|---|---|
| 1 | Processing time | Duration ÷ reference scale |
| 2 | Scheduled flag | 1 if already scheduled |
| 3 | Earliest-start estimate | Current earliest feasible start ÷ scale |
| 4 | Earliest-finish estimate | Current earliest feasible completion ÷ scale |
| 5 | Remaining job work | Unscheduled processing time to the end of the job |
| 6 | Position in job | One-based position ÷ job length |
| 7 | Unscheduled machine load | Remaining load on the operation's machine |
| 8 | Machine availability | Current machine-free time ÷ scale |

Two global features are appended: the maximum job-ready time ÷ scale, and the fraction of unscheduled operations. The scale is `max(initial lower bound, max machine load, 1)`, computed per instance. There is deliberately **no machine-ID one-hot**, so the representation does not depend on the machine count.

### Edge variants

| Edge set | Construction | Purpose |
|---|---|---|
| No-Edges | No edges, no neighbor aggregation | Ablation control |
| Conjunctive | Source→first, within-job consecutive, last→sink | Job precedence only |
| **Default** | Conjunctive + directed earlier→later edges between operations already scheduled on the same machine | Main GIN-PPO model |
| Machine clique | Default + both directions between every pair of unscheduled same-machine operations | Dense conflict variant |
| Reverse messages | Default edges duplicated in the reverse direction | Directionality ablation |

---

## 6. Model and Training

### GIN actor–critic

```mermaid
flowchart LR
    A[Graph state<br/>8 + 2 features] --> B[Linear 8→32]
    B --> C[3 × GIN<br/>sum + MLP + LayerNorm + ReLU]
    C --> D[Node states]
    D --> E[Candidate gather<br/>next op per job]
    D --> F[Mean pooling → graph embedding g]
    E --> G[Actor MLP → job logits]
    F --> G
    F --> H[Critic MLP → V s]
    G --> I[Masked softmax → job]
```

- **Encoder:** linear projection to 32 dimensions, then three GIN layers with trainable ε, a two-layer MLP, LayerNorm, and ReLU. The GIN layer is plain PyTorch, and a test compares it with PyTorch Geometric's `GINConv` when that package is installed.
- **Actor:** concatenates a job's next-operation embedding, the pooled graph embedding, and the global features, then outputs a job logit. Finished jobs receive a large negative logit before the softmax.
- **Critic:** pooled graph embedding plus global features → state value.

### PPO

| Setting | GNN-PPO | MLP-PPO | GNN imitation |
|---|---|---|---|
| Learning rate | 1e-3 | 3e-4 | 1e-3 |
| GAE λ | 0.95 | 0.95 | n/a |
| PPO clip | 0.10 | 0.20 | n/a |
| Update epochs | 2 | 4 | 15 epochs |
| Hidden size | 32 | 128 | 32 |
| Batching | 32 episodes/update | 32 episodes/update | 32 instances/batch |
| Entropy coeff. | 0.02 | 0.01 | n/a |

Shared settings: γ = 1.0, minibatch 256, value-loss coefficient 0.5, gradient clipping 0.5, Adam, advantages normalized per update. Tuned configs live in `configs/tuned/` (`gnn.yaml`, `mlp.yaml`, `il.yaml`); the best of six candidates per family was selected on a fixed 200-instance validation set (final-three validation gap: GNN-PPO 8.29%, MLP-PPO 11.42%, imitation 8.90%).

---

## 7. Baselines

| Baseline | Description |
|---|---|
| **MLP-PPO (E5)** | Flat actor–critic on the 8 features of each of six jobs' next operations plus 2 global features. Tied to six jobs, so it is reported only on 6×6 |
| **GNN imitation (E6)** | GIN trained by cross-entropy to imitate CP-SAT dispatch orders. 3,000 proven-optimal 6×6 instances per seed, 15 epochs; expert-generation time is recorded |
| **Local dispatching rules** | FIFO, SPT, MWKR, Min-Est, and random, implemented in the construction environment |
| **JobShopLib rules** | Event-driven FCFS, SPT, MWKR. These differ from the local global-job-selection rules and are reported separately |
| **CP-SAT** | Custom OR-Tools model with precedence, no-overlap, release times, and blocked machine windows. Used for references, imitation targets, and a 10-second baseline |

---

## 8. Datasets and Evaluation Protocol

### Synthetic generator

For `J` jobs and `M` machines, each job visits every machine exactly once in a random order, with processing times drawn from the discrete uniform range `[1, 99]`. Instances are saved as compressed NumPy archives. Training, validation, and test streams are separated by seed ranges:

| Stream | Seeds |
|---|---|
| Training | NumPy seeds below 1,000,000 |
| Validation | 10,000,000 (6×6), 10,000,404 (4×4 debugging) |
| Test | `20,000,000 + 100·J + M` |

### Test sets and reference quality

| Size | Instances | Reference proven optimal |
|---|---:|---:|
| 6×6 | 200 | 100% |
| 8×8 | 100 | 100% |
| 10×10 | 100 | 100% |
| 15×15 | 50 | 4% (2 of 50) |
| 20×10 | 50 | 58% (29 of 50) |

For unproven cases the reference is the best feasible CP-SAT makespan, so the reported gap can **understate** the true optimality gap. Gaps to the recorded CP-SAT lower bound are reported alongside (Appendix A of the report).

### Protocol

- Five seeds (0–4) per learned method; uncertainty is the SD of seed-level mean gaps.
- Metric: mean percentage gap to the CP-SAT reference makespan.
- Checkpoints are selected on validation performance; test sets are held out from tuning.
- Training runs on CPU with one PyTorch thread (about 1,520 s per GNN-PPO seed).

### Phase 0 sanity check

Before training, CP-SAT was checked on five classic instances through JobShopLib. It reproduced the reference makespans for ft06 (55), ft10 (930), la01 (666), and la06 (926). On orb01 the 10 s run returned 1,065 against a reference of 1,059 (feasible, not proven optimal). This validates the solver pipeline only; learned policies were **not** evaluated on these instances.

---

## 9. Results

### 9.1 Zero-shot transfer (trained on 6×6)

Mean % gap to the CP-SAT reference, mean ± SD over five seeds.

| Size | GNN + PPO | No-Edges GIN + PPO | GNN imitation | CP-SAT (10 s) |
|---|---:|---:|---:|---:|
| 6×6 | 6.68 ± 0.31 | **6.05 ± 0.07** | 8.09 ± 0.27 | n/a |
| 8×8 | 10.12 ± 0.41 | **9.31 ± 0.06** | 10.65 ± 0.63 | 0.00 |
| 10×10 | 13.05 ± 0.77 | **11.97 ± 0.25** | 12.95 ± 0.72 | 0.01 |
| 15×15 | 17.03 ± 0.66 | **15.77 ± 0.69** | 15.91 ± 0.51 | 3.37 |
| 20×10 | 14.04 ± 1.00 | **11.78 ± 0.58** | 13.23 ± 1.54 | 2.60 |

### 9.2 Comparison with dispatching rules and MLP

| Size | GNN | No-Edges | Imitation | MLP | Lib. FCFS | Lib. MWKR | Lib. SPT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6×6 | 6.68 | 6.05 | 8.09 | 9.82 | 12.79 | 12.61 | 14.62 |
| 8×8 | 10.12 | 9.31 | 10.65 | n/a | 15.15 | 14.95 | 21.22 |
| 10×10 | 13.05 | 11.97 | 12.95 | n/a | 17.68 | 17.29 | 21.99 |
| 15×15 | 17.03 | 15.77 | 15.91 | n/a | 19.28 | 18.54 | 25.65 |
| 20×10 | 14.04 | 11.78 | 13.23 | n/a | 13.88 | 15.64 | 22.70 |

Both GNN-PPO variants and imitation generally beat the library rules, while CP-SAT remains clearly stronger.

### 9.3 No-Edges vs default GNN

| Size | No-Edges gap (%) | Default gap (%) | Paired Wilcoxon p | Exact seed permutation p |
|---|---:|---:|---:|---:|
| 6×6 | 6.05 | 6.68 | 0.00088 | 0.0079 |
| 8×8 | 9.31 | 10.12 | 0.00076 | 0.0079 |
| 10×10 | 11.97 | 13.05 | 3.7e-05 | 0.0397 |
| 15×15 | 15.77 | 17.03 | 0.0002 | 0.0238 |
| 20×10 | 11.78 | 14.04 | 4e-07 | 0.0079 |

With five seeds the smallest possible exact p-value is 2/252 ≈ 0.0079, so the seed-level test has limited resolution. P-values are **exploratory and uncorrected**.

### 9.4 Edge-set ablation (10×10)

| Edge configuration | Mean gap ± SD (%) |
|---|---:|
| No edges | **11.97 ± 0.25** |
| Conjunctive only | 13.21 ± 0.59 |
| Default (conjunctive + machine order) | 13.05 ± 0.77 |
| Default + reverse messages | 13.28 ± 0.86 |
| Default + machine cliques | 28.59 ± 4.93 |

More connectivity is not automatically better: the dense clique variant degrades sharply and becomes unstable on larger sets.

### 9.5 Feature ablation: when does message passing matter?

The raw-feature ablation zeroes node features 3, 4, 5, 7, and 8 (earliest start, earliest finish, remaining job work, machine load, machine availability).

| Size | Raw-feature GNN | Raw-feature No-Edges | Raw-feature + reverse edges |
|---|---:|---:|---:|
| 6×6 | 15.26 ± 0.18 | 28.68 ± 0.01 | 17.30 ± 0.71 |
| 8×8 | 20.39 ± 0.28 | 36.31 ± 0.14 | 23.41 ± 0.69 |
| 10×10 | 25.93 ± 0.62 | 40.50 ± 0.38 | 29.66 ± 1.18 |
| 15×15 | 34.35 ± 1.80 | 49.00 ± 0.41 | 38.01 ± 2.40 |
| 20×10 | 29.69 ± 0.41 | 45.53 ± 0.60 | 31.96 ± 2.15 |

**Interpretation:** with engineered look-ahead features, node attributes already encode much of the scheduling geometry, so message passing adds little. Without them, precedence and machine-order connectivity supply relational information the node-only model cannot recover. The value of graph structure **depends on the feature representation and the graph topology**. The ablation does not isolate every possible causal mechanism.

### 9.6 Reward and disruption-aware training

| Size | Dense GNN | Sparse reward | GNN disruption-trained | No-Edges | No-Edges disruption-trained |
|---|---:|---:|---:|---:|---:|
| 6×6 | 6.68 | 7.22 | 7.96 | 6.05 | 6.94 |
| 8×8 | 10.12 | 10.03 | 11.81 | 9.31 | 10.18 |
| 10×10 | 13.05 | 12.34 | 14.45 | 11.97 | 12.83 |
| 15×15 | 17.03 | 16.44 | 19.72 | 15.77 | 16.86 |
| 20×10 | 14.04 | 14.14 | 15.65 | 11.78 | 12.67 |

Sparse reward is close to the dense default and not uniformly worse. Disruption-trained policies have consistently worse **static** gaps than their static-trained counterparts.

### 9.7 Runtime

| Size | GNN single (s/inst.) | GNN batched (s/inst.) | GNN gap (%) | CP-SAT 10 s mean (s) | CP-SAT gap (%) |
|---|---:|---:|---:|---:|---:|
| 6×6 | 0.049 | 0.016 | 5.75 | 0.02 | 0.00 |
| 8×8 | 0.096 | 0.036 | 9.40 | 0.11 | 0.00 |
| 10×10 | 0.170 | 0.070 | 12.93 | 1.10 | 0.00 |
| 15×15 | 0.468 | 0.259 | 17.32 | 10.01 | 2.57 |
| 20×10 | 0.445 | 0.253 | 14.27 | 9.01 | 1.83 |

Timings are single-core, machine-dependent, and measured on the first ten reference-supported instances per set. In the separate time-budget experiment, CP-SAT generally reaches better gaps at comparable short time budgets, so the learned policy is **not a replacement for CP-SAT on quality**.

---

## 10. Machine-Breakdown Recovery

**Protocol.** An undisturbed schedule is produced by each method. A seeded scenario then samples a breakdown time at 20–60% of the CP-SAT reference makespan `R`, a machine uniformly at random, and a repair duration of 10–30% of `R`. Operations started before the breakdown are frozen and may finish during the outage; the broken machine is unavailable until repair. Remaining operations are rescheduled from a **residual instance**. The **hold control** keeps the original dispatch order and right-shifts the rest. Every combined schedule is independently verified.

| Size | Method | Final gap (%) | Increase vs own (%) | Reschedule (s) |
|---|---|---:|---:|---:|
| 6×6 | GNN + rescheduling | 12.08 ± 0.76 | 4.99 | 0.027 |
| 6×6 | GNN disruption-trained + resched. | 11.90 ± 0.65 | 3.39 | 0.027 |
| 6×6 | No-Edges + rescheduling | 9.65 ± 0.20 | 3.18 | 0.024 |
| 6×6 | No-Edges disruption-trained + resched. | 11.04 ± 0.73 | 3.73 | 0.025 |
| 6×6 | Imitation + rescheduling | 13.80 ± 1.06 | 5.22 | 0.026 |
| 6×6 | GNN + hold | 12.47 ± 0.39 | 5.29 | 0.000 |
| 6×6 | No-Edges + hold | 11.61 ± 0.34 | 5.00 | 0.000 |
| 10×10 | GNN + rescheduling | 18.22 ± 0.89 | 4.67 | 0.096 |
| 10×10 | GNN disruption-trained + resched. | 18.33 ± 0.52 | 3.50 | 0.099 |
| 10×10 | No-Edges + rescheduling | 15.36 ± 0.43 | 3.12 | 0.087 |
| 10×10 | No-Edges disruption-trained + resched. | 16.41 ± 0.45 | 3.26 | 0.092 |
| 10×10 | Imitation + rescheduling | 18.06 ± 0.91 | 4.65 | 0.095 |
| 10×10 | GNN + hold | 20.59 ± 0.59 | 6.72 | 0.000 |
| 10×10 | No-Edges + hold | 20.02 ± 0.40 | 7.26 | 0.000 |

**Takeaways**

- Reactive rescheduling generally improves on the hold control, in under 0.10 s per instance.
- Disruption-aware training lowers the *relative* increase (default GNN: 4.99% → 3.39% on 6×6, 4.67% → 3.50% on 10×10) but gives **no consistent gain in final gap**. Seed-level permutation tests against static-trained rescheduling are not significant (p = 0.6905 on 6×6, p = 0.8571 on 10×10).
- The No-Edges policy has the best learned breakdown results in the evaluated sample.
- Treat this as a **mixed result**.

---

## 11. Limitations

- **Synthetic-only** training and test data: every job visits every machine once, with uniform `[1, 99]` durations. No setup times, calendars, or due dates.
- **Construction-based** decisions in dispatch order, not at real machine-release events; this is not a validated real-time plant controller.
- **Breakdown simplification:** one outage per instance, no interrupted operations, no urgent arrivals, no multiple failures.
- **Objective scope:** makespan only.
- **Graph representation:** homogeneous operation nodes, no machine nodes or edge features; the default edge set omits unscheduled machine conflicts.
- **Reference quality:** references are not proven optimal for most 15×15 instances and for 21 of 50 20×10 instances.
- **Benchmark coverage:** learned policies were not evaluated on FT/LA/ORB benchmark families.
- **Statistical power:** five seeds; no multiple-comparison correction or bootstrap confidence intervals.
- **Compute provenance:** the exact CPU, memory, OS, and a pinned environment lock file were not recorded.
- **Budget comparability:** PPO methods use an episode budget, imitation uses 3,000 CP-SAT instances and 15 epochs, so training units are not identical.

### Future work

Explicit machine nodes or operation–machine edges; evaluation on documented classic benchmarks (FT, LA, ORB, SWV, Taillard/DMU) without using them for tuning; mixed-size training; noisy processing times and urgent arrivals; broader disruption studies with more seeds and bootstrap CIs; temporal, heterogeneous, or GAT encoders after the baselines are frozen.

---

## 12. Repository Structure


---

## 13. Installation and Reproduction

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Dependencies include PyTorch, Gymnasium, NetworkX, OR-Tools, NumPy, Pandas, SciPy, PyYAML, and JobShopLib. PyTorch Geometric is optional and only used by the GIN equivalence test.

### Reproduction outline

```bash
python -m pytest -q
python scripts/phase0_check.py
python data/generate_instances.py
python scripts/eval_baselines.py data/instances/test_6x6.npz
python scripts/run_methods.py --methods gnn mlp il --seeds 0 1 2 3 4 \
       --episodes 30000 --n-train 3000 --epochs 15 --parallel 1
python scripts/aggregate.py --runs runs/final \
       --sets test_6x6 test_8x8 test_10x10 test_15x15 test_20x10
python scripts/eval_dynamic.py --methods gnn gnn_noedges gnn_dist gnn_noedges_dist il
```

Re-run the reference-generation steps or keep the bundled instance and reference files. The commands were derived from the scripts and file layout and should be tested in a clean environment.

---

## 14. Testing and Reproducibility Notes

- The suite covers the environment (action masking, feasibility, reward), the GIN layer, and each experimental phase.
- Raw per-seed and per-instance CSVs, checkpoints, YAML configs, logs, and aggregation scripts are kept so that summary tables regenerate from raw data. No missing experiments are filled with estimates.
- **Pending refresh before final submission:** update the README test count (the source contains 52 test functions), add `scipy` to `requirements.txt` (used by `aggregate.py`), pin exact package versions or export a lock file, record CPU/RAM/OS metadata, and verify `export_project.py` / `run_methods.py` resume logic (`last.pt`).
- **AI-use disclosure:** code and tests were drafted with AI assistance and then verified. Adapt this statement to your course's required AI-use policy.

---

## 15. References

1. C. Zhang, W. Song, Z. Cao, J. Zhang, P. S. Tan, C. Xu, "Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning," *NeurIPS* 33, 2020.
2. J. Park, J. Chun, S. H. Kim, Y. Kim, J. Park, "Learning to schedule job-shop problems: representation and policy learning using graph neural network and reinforcement learning," *Int. J. Production Research* 59(11), 2021.
3. J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
4. K. Xu, W. Hu, J. Leskovec, S. Jegelka, "How Powerful are Graph Neural Networks?," *ICLR*, 2019.
5. P. Ariño Fernández, "Solving the Job Shop Scheduling Problem with Graph Neural Networks: A Customizable Reinforcement Learning Environment (JobShopLib)," arXiv:2506.13781, 2025.
6. JobShopLib documentation, v1.7.2. https://job-shop-lib.readthedocs.io/en/stable/
7. Google OR-Tools, "The CP-SAT Solver." https://developers.google.com/optimization/cp/cp_solver
