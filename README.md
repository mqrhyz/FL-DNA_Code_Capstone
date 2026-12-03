# FL-DNA: Protecting Federated Fraud Detection with DNA Mutation

This folder contains the code and stored results for the capstone thesis
**"FL-DNA"** (FPT University). Every table and every figure in the thesis can be checked or redrawn from this folder.

Team: Dương Viết Huy, Đào Mạnh Quang, Nguyễn Thành Nguyên, Lê Trần Gia Huy. Supervisor: Hồ Hải.

**Contents**

1. [The project in one picture](#1-the-project-in-one-picture)
2. [Words you will meet](#2-words-you-will-meet)
3. [Check the thesis numbers in 2 minutes](#3-check-the-thesis-numbers-in-2-minutes)
4. [What the checks found](#4-what-the-checks-found)
5. [Results: the four thesis tables](#5-results-the-four-thesis-tables)
6. [Results: the figures](#6-results-the-figures)
7. [Folder map](#7-folder-map)
8. [Which file produces which table or figure](#8-which-file-produces-which-table-or-figure)
9. [Running the experiments again](#9-running-the-experiments-again)
10. [Limits](#10-limits)

---

## 1. The project in one picture

![Overview: three banks train locally, protect their update with DNA mutation, and a server averages the updates](docs/images/overview.png)

Several banks want one shared fraud-detection model, but none of them may share its customers' transactions.
**Federated learning** solves part of this. Each bank trains on its own data and sends only a model *update*
(a list of numbers) to a server, which averages the updates. The problem: research has shown that a curious server
can sometimes **rebuild a customer's transaction from a single update**.

This project protects each update with **DNA mutation** before it is sent:

![Pipeline: clip, quantize, write as nucleotides, mutate each nucleotide with probability p, decode and average](docs/images/pipeline.png)

1. Each number in the update is clipped and rounded to one of 256 levels (for example 0.137 becomes level 186).
2. The level is written in base 4 as four "nucleotides" A, T, G, C (186 becomes `2322`, written `GCGG`).
3. Every nucleotide is changed to a random other one with probability **p** (here `GCGG` became `GTGG`).
4. The server decodes the strand and removes the average distortion, so that the average over many numbers stays
   correct (unbiased), while each single number is noisy.

A larger **p** means more noise: better privacy, but a less accurate model. The thesis asks three questions:

| | Question | Short answer from the thesis |
|---|---|---|
| **RQ1** | Does mutation stop a server from rebuilding a transaction? | Yes, from p = 0.35 (PaySim), 0.55 (BAF), 0.30 (IEEE-CIS), recovery stays within 5 points of blind guessing (on average over 39 records) |
| **RQ2** | At the same level of protection, does mutation keep a better model than the standard method (Gaussian differential privacy)? | Yes, on all three datasets: F1 higher by 0.126, 0.151 and 0.108 (p-values below 0.00001) |
| **RQ3** | Is joining the federation with mutation better than each bank training alone? | Only sometimes: with 10 banks on PaySim. With 3 banks, training alone is as good or better |

The three datasets are public fraud datasets: **PaySim** (mobile money transfers), **BAF** (bank account opening
fraud, NeurIPS 2022) and **IEEE-CIS** (online card payments).

## 2. Words you will meet

| Word | Plain meaning |
|---|---|
| Federated learning (FL) | Training one model across several organisations without moving their data |
| FedAvg | The server step: average the updates of all banks to get the new shared model |
| Update | What a bank sends after local training: how its model weights changed |
| Client / organisation / bank | One participant in the federation; the main setting uses 3 |
| DNA mutation, p | The protection studied here; p is the chance that each nucleotide is changed |
| r3 | The range used to quantize each layer: plus or minus 3 times its root mean square (RMS) |
| Gaussian DP, ε (epsilon) | The standard protection: clip the update and add Gaussian noise. Smaller ε means more noise |
| F1 | Fraud-detection score between 0 and 1 that balances missed frauds and false alarms. Higher is better |
| Seed | A number that fixes all randomness of one run. Each result is the mean of 11 seeds |
| Selection seeds / fresh seeds | Seeds 321000 to 321010 were used to choose p; seeds 321100 to 321110 were used only once, to confirm |
| Recovery (%) | How much of a transaction the server rebuilt: share of features recovered exactly (categories) or within a small tolerance (numbers). 100% means fully rebuilt |
| TabLeak | A published method (ETH Zurich, 2023) that rebuilds table rows from an update. Used here as the main recovery method |
| Ratio | A closed-form recovery method that divides two gradients of the first layer; "std" and "LS" are two versions |
| Aware | The server also knows the protection and its settings, and uses the best of three decoding tricks |
| Guess | Recovery score of a blind guess (the average training row), without looking at any update |
| Protected | Recovery is at most guess + 5 points for every recovery method |
| Local training | Each bank trains alone, without the federation (the baseline for RQ3) |

## 3. Check the thesis numbers in 2 minutes

No dataset download is needed for this.

```bash
cd Capstone_Code
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python tools/verify_thesis_tables.py         # the 4 tables: 211 numbers recomputed from raw files
python tools/verify_thesis_text.py           # the text and the figure values: 154 more checks
python experiments/make_thesis_figures.py    # redraws the 4 thesis figures into thesis_figures/
python tools/verify_dp_noise.py              # the DP noise level of every epsilon, from the zCDP formula
python -m unittest discover -s tests -v      # 19 tests: the method works as the thesis describes it
```

`verify_thesis_tables.py` rebuilds each table cell from the raw stored files (the F1 of every seed, the recovery of
every one of the 39 records, the ratio score of every record) and prints `OK` or `MISMATCH` per cell.
`verify_thesis_text.py` does the same for every other number in the thesis: the worked example of the method, the
dataset facts of the setup, the confidence intervals and percentages of the results, the robustness and digit-base
paragraphs, and the values typed directly into the figure code. It prints `OK`, `NOTE` (wording looser than the data)
or `MISMATCH`. Outputs of the last runs: [`tools/verify_tables_report.txt`](tools/verify_tables_report.txt),
[`tools/verify_text_report.txt`](tools/verify_text_report.txt) and
[`tools/reproduce_report.txt`](tools/reproduce_report.txt).

## 4. What the checks found

Checked on 3 December 2026, macOS, Python 3.9.6, PyTorch 2.2.2.

| Check | Result |
|---|---|
| 4 tables (every cell) | **210 of 211 match** (finding 1 below) |
| Numbers in the text and values typed in the figure code | **147 of 154 OK, 7 notes, 0 mismatches** (findings 2 to 4) |
| 4 thesis figures | redrawn **pixel-identical** to the figures in the thesis |
| Prepared data of the 3 datasets | rebuilt from the original Kaggle files, **33 of 33 files identical** (SHA-256) |
| New training run, DNA mutation p = 0.35, PaySim, seed 321000 | F1 0.753044, **identical** to the stored result |
| New training run, Gaussian DP ε = 5000, PaySim, seed 321000 | F1 0.593088, **identical** to the stored result |
| New TabLeak recovery, plain / James-Stein / posterior decoder, record 9 | 55.56% / 88.89% / 44.44%, **all identical** |
| New ratio recovery, every setting of every dataset (84 settings × 39 records) | **identical** to the stored files |
| Re-running the `summary` step of 6 scripts | output files identical to the stored ones (finding 5) |
| Re-running the summary steps of steps 01 to 03 (`summary.json`, `tableak_summary.json`, `csweep_summary.json`, BAF and IEEE-CIS `summary.json`, `range/verdict.json`) | **all 6 identical** to the stored files (finding 6) |
| Every stored result folder compared with the original project folder | 12,095 files, **all identical**; every setting has all its seeds (11) and all its records (39) (finding 7) |
| DP noise level of all 14 ε values, recomputed with the zCDP accountant (`core/privacy/zcdp_accountant.py`) | **14 of 14 match** the values used in the runs |
| Method tests (`tests/test_methods.py`): worked example, unbiased decoding, mutation to one of the other 3 bases, r3 and u3 ranges, joint clipping, DP noise, model, focal loss, FedAvg, threshold | **19 of 19 pass** |
| Import of every Python module | no errors, no dependency outside this folder |
| Formulas | mutation decoding E[o] = d(1 − 4p/3) + 2p, digit randomized response, and the DP noise level from the zCDP accountant match every ε used in the thesis |

### Findings

None of these changes a conclusion of the thesis. They are listed so that the team can decide whether to correct the
text.

1. **Table RQ2, F1 of DP on PaySim.** The thesis prints 0.618; the 11 fresh seeds give 0.61745, which rounds to
   **0.617**. The difference (+0.126) and the p-value are correct; 0.618 came from 0.744 − 0.126.
2. **RQ3 figure, "FL alone" values for 10 and 20 clients.** For K = 3 the figure uses FedAvg clipped at C, but for
   K = 10 and 20 it uses FedAvg *without* clipping, while the code comment says "clip at C_med". With clipping the
   values are PaySim +0.040 / +0.033 (figure +0.036 / +0.031) and IEEE-CIS K = 20 +0.023 (figure +0.016). The RQ3 text
   ("0.031 to 0.036 on PaySim") follows the figure. The mutation results in the same figure are correct.
3. **Rounding slips in the digit-base paragraph.** "Recovery within 2.6 points of base 4": the exact gap is 2.66
   (2.6 comes from the rounded table values). "Holm p = 0.009": the exact value is 0.0085, which rounds to 0.008.
4. **Loose wording.** "Knowing the mechanism helps by 1 to 8 points for mutation": the smallest gain is 0.2 (BAF,
   p = 0.30). "Standard error about 3 to 4": true for PaySim and IEEE-CIS, BAF is 1.2. The bootstrap intervals of the
   per-record paragraph depend on the random resampling; recomputing them gives the same intervals within ±0.3.
5. **`results/thesis_runs/range/final/final_summary.json`.** Re-running its summary fills 6 "aware" values that
   were still empty when the file was first written (those runs were done later, in steps 06 and 07). No existing
   value changes and no thesis number uses them. The folder keeps the original file.
6. **`results/thesis_runs/summary.json`, rows `dp_eps1`, `dp_eps3`, `dp_eps10`.** These three rows of the first
   PaySim sweep were computed from the earlier *server-side* DP runs (`results/earlier_runs/server_dp/`), while
   `step01_paysim_core.py` now reads the *client-side* DP runs (`results/earlier_runs/client_dp/`). Pointing the
   script at the server-side runs reproduces `summary.json`, `tableak_summary.json` and `tradeoff_paysim.png`
   exactly. No thesis table, figure or sentence uses these rows (the thesis DP rows come from `C_cmed_dp_eps10` and
   the `dp_eps*` folders of steps 03 to 08).
7. **Harmless leftovers in the result folders.** `baf/range/k10/` and `k20/`, setting `dnamut_r3_p0.50`, contain 11
   `*.failure.json` files each: a worker process crashed, the runs were repeated three minutes later, and every seed
   has its normal result file. `tableak/v1_dna_m0.08/` holds a single test record; the 39-record results of that
   setting are in `results/recovery_targets/<dataset>/tableak_batch1/n39/*/dna_v1_conservative/`.
8. **Model description.** The network also has dropout after each hidden layer (0.3, 0.2, 0.1), which the setup
   section does not mention. Everything else in the setup (layer sizes, local batch norm, focal loss α = 0.95 and
   γ = 2, 50 rounds, one local epoch of Adam at 10⁻³, batch 1024, 55% non-IID split, threshold tuned on validation F1)
   matches the code.

## 5. Results: the four thesis tables

All recovery numbers are the mean over the same 39 records (one record per update, model at its seeded starting
point). Lower recovery is more private. F1 is the mean over 11 seeds.

### Table RQ1: recovery and F1 along the mutation grid

Bold rows: the smallest protected p. Protection threshold (guess + 5): ratio 71.7 / 45.5 / 83.6 and TabLeak
71.7 / 45.5 / 71.7 for PaySim / BAF / IEEE-CIS.

| Data | Setting | Ratio std / LS (%) | TabLeak (%) | Aware (%) | F1 |
|---|---|---|---|---|---|
| PaySim | no protection | 100 / 100 | 100 | n/a | 0.778 |
| | A/T/G/C, no mutation (p = 0) | 90.3 / 92.6 | 98.0 | n/a | n/a |
| | p = 0.30 | 66.4 / 73.8 | 68.7 | 70.4 | 0.759 |
| | **p = 0.35** | **65.2 / 70.9** | **63.0** | **65.0** | **0.749** |
| | p = 0.50 | 61.5 / 67.8 | 46.7 | 54.4 | 0.722 |
| BAF | no protection | 100 / 100 | 100 | n/a | 0.226 |
| | p = 0 | 85.7 / 94.0 | 87.3 | n/a | n/a |
| | p = 0.30 | 42.1 / 50.0 | 58.6 | 58.8 | 0.211 |
| | p = 0.50 | 36.0 / 44.4 | 43.9 | 45.8 | 0.199 |
| | **p = 0.55** | **38.0 / 43.5** | **38.9** | **41.0** | **0.207** |
| IEEE-CIS | no protection | 100 / 100 | 100 | n/a | 0.344 |
| | p = 0 | 76.8 / 86.1 | 97.9 | n/a | n/a |
| | p = 0.25 | 54.3 / 54.3 | 71.2 | 73.5 | 0.287 |
| | **p = 0.30** | **52.3 / 54.5** | **64.4** | **68.4** | **0.270** |
| | p = 0.50 | 46.8 / 53.0 | 55.2 | 58.5 | 0.231 |

How to read it: writing the update as nucleotides alone (p = 0) protects nothing (87 to 98% recovered). Mutation
brings recovery down to the level of a blind guess.

### Table RQ2: mutation against Gaussian DP, on fresh seeds

For each dataset the DP setting is the most accurate one whose aware recovery is not higher than mutation's.

| Data | Mutation p / aware recovery | Mutation F1 | DP ε / aware recovery | DP F1 | Difference (p-value) | Local training F1 |
|---|---|---|---|---|---|---|
| PaySim | 0.35 / 65.0 | 0.744 | 5000 / 61.0 | 0.618 (recomputed 0.617) | +0.126 (2 × 10⁻¹¹) | 0.774 |
| BAF | 0.55 / 41.0 | 0.207 | 300 / 40.3 | 0.056 | +0.151 (4 × 10⁻¹⁰) | 0.216 |
| IEEE-CIS | 0.30 / 68.4 | 0.276 | 7000 / 65.2 | 0.168 | +0.108 (2 × 10⁻⁶) | 0.335 |

Paired two-sided t-test over 11 fresh seeds.

### Table Robustness: other recovery settings (plain TabLeak, %)

"init." is the model at its seeded start, "trained" is after 100 training steps; "b1" is one record per update,
"b8" a batch of eight. Bold: above the protection threshold.

| Data | Setting | No protection | r3 p = 0.5 | public range u3 p = 0.5 | DP ε = 10³ | DP ε = 10⁴ |
|---|---|---|---|---|---|---|
| PaySim | init., b1 | 100 | 46.7 | 65.8 | 36.2 | 67.5 |
| | init., b8 | 80.4 | 42.6 | 40.7 | 39.0 | 46.9 |
| | trained | TabLeak fails on all 354 runs (gradient close to 0) | | | | |
| BAF | init., b1 | 100 | 43.9 | 58.8 | 38.0 | 50.3 |
| | init., b8 | 69.0 | 40.5 | 40.8 | 40.0 | 43.8 |
| | trained, b1 | 64.2 | **48.6** | 39.3 | 36.1 | 33.9 |
| | trained, b8 | 80.3 | 44.8 | 41.6 | 39.8 | 40.0 |
| IEEE-CIS | init., b1 | 100 | 55.2 | 43.3 | 36.7 | 41.2 |
| | init., b8 | 81.3 | 44.9 | 41.7 | 33.8 | 37.9 |
| | trained, b1 | 100 | 50.4 | 39.6 | 39.6 | 38.6 |
| | trained, b8 | 60.3 | 43.0 | 40.8 | 36.1 | 38.2 |

Public range u3 at p = 0.5 (F1, aware recovery, F1 difference to DP): PaySim 0.715, 69.8, +0.103; IEEE-CIS 0.230,
70.9, +0.058; BAF 0.207, 59.4, not protected.

### Table Digit base: is base 4 (DNA) needed? (F1 / aware recovery %)

Every base gets the same privacy budget per number. Bold: significantly better than every base with no higher
recovery.

| Data, level | Base 2 | Base 4 (DNA) | Base 16 | Base 256 |
|---|---|---|---|---|
| PaySim, p = 0.5 | 0.682 / 49.3 | 0.722 / 50.4 | 0.715 / 49.9 | 0.672 / 43.9 |
| PaySim, p = 0.6 | 0.656 / 47.0 | 0.664 / 43.3 | 0.643 / 41.3 | 0.608 / 45.6 |
| BAF, p = 0.5 | 0.198 / 41.0 | 0.199 / 45.1 | 0.204 / 44.7 | 0.210 / 42.7 |
| BAF, p = 0.6 | 0.210 / 39.4 | 0.208 / 40.6 | 0.199 / 37.2 | 0.138 / 40.5 |
| IEEE-CIS, p = 0.5 | 0.237 / 51.1 | 0.231 / 57.1 | 0.235 / 61.1 | 0.222 / 60.0 |
| IEEE-CIS, p = 0.6 | 0.196 / 50.0 | **0.213** / 52.5 | 0.195 / 51.4 | 0.165 / 49.9 |

Splitting a number into mutated digits beats randomizing the whole value at once (base 256) at strong mutation.
Four nucleotides are a reasonable choice, not proven to be the best one.

## 6. Results: the figures

**RQ1.** Recovery by TabLeak. The dashed line is the protection threshold (guess + 5).

![RQ1: TabLeak recovery for no protection, p = 0, 0.3 and 0.5 on the three datasets](docs/images/rq1.png)

**RQ2.** Share of the unprotected F1 that each protection keeps, at no higher recovery for DP. Under each bar: its
setting and its aware recovery.

![RQ2: mutation keeps 96, 92 and 80 percent of the F1, DP keeps 79, 25 and 49 percent](docs/images/rq2_bars.png)

**RQ3.** F1 of the federation with mutation minus the better local-training baseline, for 3, 10 and 20 banks
(K). Green: federation better, red: worse, grey: no significant difference. In brackets: what the federation gains
without any protection.

![RQ3: grid of F1 differences for K = 3, 10, 20](docs/images/rq3_grid.png)

## 7. Folder map

```
Capstone_Code/
├── README.md                  this file
├── requirements.txt           exact Python packages used for the checks
│
├── experiments/               THE THESIS EXPERIMENTS (start here when reading code)
│   ├── step01_paysim_core.py              FedAvg training, DNA mutation, Gaussian DP, one TabLeak run
│   ├── step02_baf_ieee_replication.py     same set-up on BAF and IEEE-CIS
│   ├── step03_range_vs_dp.py              mutation with a per-layer range (r2, r3, r5) against DP
│   ├── step04_range_followup.py           finer DP grid, ratio recovery, fresh seeds, more banks
│   ├── step05_aware_recovery.py           p = 0 control and the "aware" server
│   ├── step06_choose_p.py                 finer p grid, smallest protected p, fresh-seed confirmation
│   ├── step07_robustness.py               trained model, batches of 8, public range, digit bases
│   ├── step08_fine_dp_grid.py             finer DP grid around the comparator (Table RQ2)
│   ├── step09_rq3_more_clients.py         RQ3 at the protected p with 3, 10, 20 banks
│   ├── step10_trained_model_and_multistep.py   selected p on a trained model, multi-step update, guess
│   ├── make_thesis_figures.py             draws the 4 thesis figures
│   ├── extra_*.py                         figures for slides and a worked example (not in the thesis)
│   └── extra_test2_*.py                   second held-out test set ("test 2") used by the demo (not in the thesis)
│
├── core/                      SHARED LIBRARY used by the experiments (written in earlier project phases)
│   ├── data_prep_and_fedavg.py            dataset preparation, client split, FedAvg
│   ├── fl_common.py                       focal loss, threshold chosen on validation, metrics
│   ├── local_bn_training.py               model with local batch-norm layers
│   ├── recovery_setup.py                  the 39 target records and the ratio estimator
│   ├── ratio_solvers.py, tabular_recovery.py   recovery solvers and the TabLeak wrapper
│   ├── tableak_bridge/, defense_adapters/, harness/   glue code to the TabLeak library
│   ├── models/                            the fraud-detection neural network (MLP)
│   ├── dna_encoder/                       DNA encoding of numbers
│   ├── privacy/                           seeds, DP helpers, zcdp_accountant.py (σ from ε)
│   └── data/                              PaySim feature construction
│
├── results/                   ALL STORED RESULTS (see results/README.md)
│   ├── thesis_runs/                       every training and recovery run of the thesis
│   ├── recovery_targets/                  the 39 records attacked per dataset, unprotected results
│   ├── earlier_runs/                      plain FedAvg baseline, DNA v1 and client/server DP runs of earlier phases
│   ├── prepared_data/                     fingerprints (SHA-256) of the prepared datasets
│   ├── tableak_adapters/                  feature encoding used by TabLeak on BAF and IEEE-CIS
│   ├── test2/                             "test 2" fingerprints, demo model scores, 11-seed re-run summary (demo only)
│   └── clip_norms/                        clipping norm C of each dataset
│
├── tests/                     test_methods.py: 19 tests of the method (no data needed)
│
├── tools/                     CHECKING TOOLS
│   ├── verify_thesis_tables.py            recompute all thesis tables
│   ├── verify_thesis_text.py              check every other number in the thesis text and figures
│   ├── verify_dp_noise.py                 DP noise level of every ε from the zCDP accountant
│   ├── prepare_data.py                    rebuild the prepared datasets and compare fingerprints
│   ├── reproduce_check.py                 re-run trainings and recoveries and compare with stored results
│   └── *_report.txt                       outputs of the last runs of the checks
│
├── demo/                      LIVE DEFENCE DEMO: Grafana dashboard, Flower federation, recovery lab (see demo/README.md)
├── thesis_figures/            the figures as used in the thesis (PDF)
├── docs/images/               pictures used in this README
├── third_party/               external libraries: TabLeak (MIT licence), Inverting Gradients, PRECODE
└── datasets/                  download links for the raw Kaggle files (datasets/README.md)
```

The live demo used at the defence is in `demo/` (instructions in Vietnamese in [`demo/README.md`](demo/README.md)). It
produces no thesis number; it reads the thesis results from `results/` and runs the thesis code live. Start it with
`sh demo/run_demo.sh` after the one-time set-up listed there (Grafana and Prometheus from Homebrew, Flower and Tornado
with pip, `tools/prepare_data.py paysim`, `experiments/extra_test2_build.py`). Large or generated parts of the original
demo folder are not copied: Grafana's own data, the Python packages, the old Streamlit interface and the 11-seed risk
score files (about 370 MB, needed only for the "replay 11 seeds" button).

```
demo/
├── run_demo.sh                 starts Prometheus, Grafana and the backend
├── server.py                   backend (Tornado): pages, API, /metrics for Prometheus
├── federation_control.py       starts and stops the Flower server and the 3 bank processes
├── flnet/                      the Flower server, the bank client and their shared training code
├── demo_core.py                model, data and the protection routine shared by the demo
├── recovery_lab.py             live ratio, TabLeak and aware recovery of one record
├── dataset_scoring.py          scores the demo models on a chosen split, or replays the 11 seeds
├── quiz.py, tradeoff.py        random-transaction quiz and the p against F1 trade-off page
├── prometheus_metrics.py       every number shown on the dashboard
├── reference_numbers.py        thesis numbers read from results/, with their source file
├── train_models.py, live_train.py, prepare_*.py   build the stored demo files in models/ and data/
├── *.html, i18n.js             pages embedded in Grafana (Vietnamese and English)
├── monitoring/                 Grafana and Prometheus configuration, dashboard builder
└── models/, data/              stored demo models and precomputed files
```

### Old file names

The thesis ("Code and Data Availability") refers to the scripts by their names in the full project repository. They
were renamed here so that the order and purpose are clear; the code is unchanged apart from import paths.

| Name in the thesis / full repository | Name in this folder |
|---|---|
| `experiments/capstone_mix_sweep.py` | `experiments/step01_paysim_core.py` |
| `experiments/capstone_multidataset.py` | `experiments/step02_baf_ieee_replication.py` |
| `experiments/capstone_range.py` | `experiments/step03_range_vs_dp.py` |
| `experiments/capstone_range_followup.py` | `experiments/step04_range_followup.py` |
| `experiments/capstone_final.py` | `experiments/step05_aware_recovery.py` |
| `experiments/capstone_ptune.py` | `experiments/step06_choose_p.py` |
| `experiments/capstone_robust.py` | `experiments/step07_robustness.py` |
| `experiments/capstone_dpfine.py` | `experiments/step08_fine_dp_grid.py` |
| `experiments/capstone_rq3_protected.py` | `experiments/step09_rq3_more_clients.py` |
| `experiments/capstone_review3_checks.py` | `experiments/step10_trained_model_and_multistep.py` |
| `experiments/capstone_paper_figures.py` | `experiments/make_thesis_figures.py` |
| `experiments/capstone_figures.py`, `capstone_noise_figure.py`, `capstone_review3_example.py` | `experiments/extra_defence_slides_figures_vi.py`, `extra_update_noise_figure.py`, `extra_worked_example.py` |
| `experiments/priority32_multidataset.py` | `core/data_prep_and_fedavg.py` |
| `experiments/priority33b_core.py` | `core/tabular_recovery.py` |
| `experiments/priority34a_local_bn.py`, `priority34a_analysis.py` | `core/local_bn_training.py`, `core/local_bn_analysis.py` |
| `experiments/priority34c_core.py`, `priority34c_solvers.py` | `core/recovery_setup.py`, `core/ratio_solvers.py` |
| `experiments/fraud_fl_common.py` | `core/fl_common.py` |
| `experiments/run_fraud_fl_dna_transform.py`, `_v2.py` | `core/dna_transform_v1_training.py`, `core/dna_transform_v2_training.py` |
| `experiments/priority29/`, `priority30_native_defenses/`, `harness/` | `core/tableak_bridge/`, `core/defense_adapters/`, `core/harness/` |
| `models/`, `privacy/`, `dna_encoder/`, `data/` | `core/models/`, `core/privacy/`, `core/dna_encoder/`, `core/data/` |
| `artifacts/capstone_mix_sweep/` | `results/thesis_runs/` |
| `artifacts/priority34c/`, `artifacts/priority33b/attempt2/` | `results/recovery_targets/`, `results/tableak_adapters/` |
| `artifacts/priority32_multidataset/`, `artifacts/priority35b/b2b/baseline_telemetry/` | `results/prepared_data/`, `results/clip_norms/` |
| `artifacts/priority34a/jobs/`, `artifacts/priority34b_local_dp/jobs/`, `artifacts/priority34b/jobs/` | `results/earlier_runs/local_bn_fedavg/jobs/`, `results/earlier_runs/client_dp/jobs/`, `results/earlier_runs/server_dp/jobs/` (result files only) |
| `external_defenses/` | `third_party/` |
| `experiments/test2_*.py`, `artifacts/test2/` | `experiments/extra_test2_*.py`, `results/test2/` |
| `demo/core.py`, `flctl.py`, `metrics.py`, `references.py`, `data_run.py` | `demo/demo_core.py`, `federation_control.py`, `prometheus_metrics.py`, `reference_numbers.py`, `dataset_scoring.py` |

Text inside old log and criteria files still uses the old names. Seeds are derived from fixed text keys, not from file
names, so the renaming does not change any result (confirmed by the re-runs above).

## 8. Which file produces which table or figure

```mermaid
flowchart LR
  D[(datasets/<br>raw Kaggle CSV)] --> P[core/data_prep_and_fedavg.py<br>prepare data]
  P --> S1[step01 to step04<br>training and recovery runs]
  S1 --> S5[step05 aware server]
  S5 --> S6[step06 choose p]
  S6 --> S7[step07 robustness]
  S7 --> S8[step08 fine DP grid]
  S8 --> S9[step09 RQ3]
  S9 --> S10[step10 trained model checks]
  S6 --> R[(results/thesis_runs)]
  S7 --> R
  S8 --> R
  S9 --> R
  S10 --> R
  R --> F[make_thesis_figures.py<br>4 figures]
  R --> V[tools/verify_thesis_tables.py<br>4 tables]
```

| In the thesis | Produced by | Stored in `results/thesis_runs/range/` |
|---|---|---|
| Figure 1 (pipeline), RQ1, RQ2, RQ3 figures | `experiments/make_thesis_figures.py` | reads the files below, writes `thesis_figures/` |
| Table RQ1, column Ratio std / LS | `step04_range_followup.py --steps ratio` | `ratio_followup_<dataset>.json` (score of every record) |
| Table RQ1, columns TabLeak and Aware | `step05_aware_recovery.py`, `step06_choose_p.py` | `../tableak/<setting>/target_NNN.json` (one file per record) |
| Table RQ1, column F1 | `step06_choose_p.py --steps utility` | `utility/<setting>/<seed>.json` (one file per seed) |
| Table RQ1, row "no protection" | `step03_range_vs_dp.py`, `step02_baf_ieee_replication.py` | `verdict.json`, `../baf/summary.json`, `../ieee_cis/summary.json` |
| Table RQ1, TabLeak without protection | earlier project phase | `results/recovery_targets/<dataset>/tableak_batch1/` |
| Table RQ2 | `step06_choose_p.py --steps confirm`, `step08_fine_dp_grid.py` | `fresh/<setting>/<seed>.json`, `dpfine/dpfine_summary.json` |
| Table Robustness | `step07_robustness.py --steps public trained` | `robust/robust_summary.json` |
| Table Digit base | `step07_robustness.py --steps bases` | `robust/robust_summary.json` |
| RQ3 figure and text | `step09_rq3_more_clients.py` | `rq3prot_summary.json`, `k10/`, `k20/` |
| Per-record intervals, share recovered ≥ 80%, guess | `step07_robustness.py --steps analysis`, `step10_...py` | `robust/analysis.json`, `review3/` |

Every result folder has a `criteria_*.json` file holding the decision rule, written **before** the runs (fields
`written_before_runs` and `written_at`). Setting names follow one pattern: `dnamut_r3_p0.35` is DNA mutation, range
r3, p = 0.35; `dp_eps5000` is Gaussian DP with ε = 5000; `digitrr_b16_dna0.50` is base 16 at the budget of p = 0.5.

### Where each part of the method is in the code

| Thesis (section) | Code |
|---|---|
| Joint clipping of the whole update at C (Method) | `protect_joint` in `experiments/step01_paysim_core.py` |
| Range r3 = 3 RMS per tensor, public range u3 = 3C/√N (Method) | `protect_joint`, modes `mutr3`, `mutu3` |
| Stochastic rounding to 256 levels, 4 base-4 digits, A/T/G/C (Method) | `dna_mutation_roundtrip` |
| Point mutation with probability p to one of the other 3 bases (Method) | `dna_mutation_roundtrip` |
| ε₀ = ln(3(1−p)/p) (Method) | `tests/test_methods.py`, `experiments/step07_robustness.py` (`bases`) |
| Debiased decoding (o − 2p)/(1 − 4p/3) and FedAvg (Method) | `dna_mutation_roundtrip`, `core/fl_common.py` (`fed_avg`) |
| Cost 1.3 ms per update (Method) | `--bench` in step01, result `results/thesis_runs/cost_benchmark.json` |
| Data preparation, split sizes, features (Setup) | `core/data_prep_and_fedavg.py`, `core/data/` |
| MLP 128→64→32→1, local batch norm, focal loss (Setup) | `core/models/fraud_mlp.py`, `core/local_bn_training.py`, `core/fl_common.py` |
| 50 rounds, Adam 10⁻³, batch 1024, 55% non-IID split (Setup) | `train_job` in step01, `core/data/load_creditcard.py` |
| Threshold tuned on validation F1 (Setup) | `core/fl_common.py` (`tune_threshold`) |
| Local-training baseline, Adam restarted or kept (Setup, RQ3) | modes `local` and `local_adam` in `train_job` |
| Gaussian DP, SD 2Cσ, σ from zCDP (Setup) | `protect_joint` mode `dp`, `DP_SD`, `core/privacy/zcdp_accountant.py` |
| Ratio estimator, standard and least squares (Setup) | `core/recovery_setup.py`, `core/ratio_solvers.py`, `ratio` step of step04 and step07 |
| TabLeak on its 100→100→2 network, 54 IEEE-CIS features (Setup) | `tableak_job` in step01, `core/tabular_recovery.py`, `third_party/tableak/` |
| Aware server: James–Stein shrinkage and posterior-mean decoder (Setup) | `experiments/step05_aware_recovery.py` (`shrink`, `bayes_job`) |
| Feature accuracy with tolerance 0.319 SD (Setup) | TabLeak's `create_tolerance_map`, used in `core/tabular_recovery.py` |
| Data-free guess, protection rule guess + 5 (Setup) | step03 and step04 (`GUESS`, `criteria*.json`) |
| Comparison rule, paired t-test, Holm (Setup) | step04 (`best_dp`), Holm in step03, step04, step05 and step07 |
| Digit bases 2, 16, 256 (Results) | `digit_rr_roundtrip`, `bases` step of step07 |
| Trained model, batches of 8, multi-step update, bootstrap (Results) | step07 (`trained`), step10 |
| 10 and 20 clients (RQ3) | step04 (`k10`, `k20`), step09 |

## 9. Running the experiments again

Download the three datasets from Kaggle and place them like this (a symbolic link is fine). Step-by-step
download commands are in [`datasets/README.md`](datasets/README.md).

| Dataset | Kaggle page | File in this folder | SHA-256 fingerprint |
|---|---|---|---|
| PaySim | [ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1) (file renamed) | `datasets/creditcard.csv` | `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b` |
| BAF | [sgpjesus/bank-account-fraud-dataset-neurips-2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) | `datasets/baf/Base.csv` | `7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809` |
| IEEE-CIS | competition [ieee-fraud-detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) | `datasets/ieee-fraud-detection/train_transaction.csv` | `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` |
| | | `datasets/ieee-fraud-detection/train_identity.csv` | `b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c` |

```bash
python tools/prepare_data.py       # builds the prepared arrays (about 1 GB) and checks every fingerprint
python tools/reproduce_check.py    # about 7 minutes: 2 trainings, 3 TabLeak variants, all ratio recoveries
```

Each experiment script takes `--steps` (for example `utility tableak aware summary`) and `--workers`. A run whose
result file already exists is skipped, so `python experiments/step06_choose_p.py --steps summary` only recomputes the
summary from the stored files. To redo a step, delete its result files first. Re-running everything means thousands
of training and recovery runs and takes days on a laptop CPU.

Two generators from earlier project phases are included for reading but are not meant to be re-run from this folder:
`core/local_bn_training.py` (the plain FedAvg baseline in `results/earlier_runs/`) and `core/tabular_recovery.py`
(the TabLeak adapters in `results/tableak_adapters/`). Before running they check the fingerprints of protocol and
report files that exist only in the full project repository. Their outputs are stored here and are used as inputs by
the steps above.

How the data is split (PaySim example): train 325,000 transactions (419 frauds), validation 75,000 (97), test
100,000 (129). Training data is split across 3 banks with a mild non-IID split. The fraud threshold of each model is
chosen on the validation set (the value with the highest F1), then F1 is measured on the test set.

## 10. Limits

- Protection here is **measured, not proven**: it holds for the recovery methods, the 39 records and the settings
  tested. There is no formal guarantee. The DP budgets that match it are also weak in formal terms.
- The criterion is an average. On IEEE-CIS 44% of the records are still recovered to 80% or more at the selected p.
- Recovery is mainly tested on one update at the model's starting point; on a trained BAF model p = 0.5 is not enough
  (p = 0.55 is).
- p was chosen after seeing results; the fresh seeds confirm the model accuracy, but the 39 records were reused.
- Gaussian DP is the only comparison; secure aggregation and encryption were not compared.

See the "Discussion and Limitations" section of the thesis for the full list.
