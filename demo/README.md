# FL-DNA demo on Grafana

The only user interface is **Grafana** (`http://localhost:3000`). Behind it runs a real federation built on **Flower 1.23**: one Flower server and 3 organizations, 4 separate processes that talk over gRPC at 127.0.0.1:8080. Each organization loads only its own share of the data (`runtime/organizations/organization{n}.npz`), trains 1 epoch per round, protects its update (DNA mutation, Gaussian DP or none) and sends it. The server only sees the updates and averages them with FedAvg, weighted by the number of transactions.

## Running

From `Capstone_Code/`:

```bash
sh demo/run_demo.sh
```

Open `http://localhost:3000`. Viewing needs no login; the admin account is `admin` / `fldna-demo`. Ctrl + C stops everything.

| Service | Address | Role |
|---|---|---|
| Grafana 13.3 | `http://localhost:3000` | user interface |
| Prometheus 3.16 | `http://localhost:9090` | scrapes metrics every 2 seconds, stores them in `runtime/prometheus` |
| Backend (`server.py`) | `127.0.0.1:8501` | runs Flower, receives events from the nodes, serves `/metrics`; `/` redirects to Grafana |

## One-time preparation in Capstone_Code

This folder holds only the demo code and small data files (28 MB). Large or generated parts are not copied and must be rebuilt:

| Missing | Built with (from `Capstone_Code/`) |
|---|---|
| Prepared PaySim arrays (`results/prepared_data/prepared/paysim/*.npy`) | `python tools/prepare_data.py paysim` |
| Test 2 (`results/test2/<dataset>/test2_*.npy`), for the Datasets and Try a transaction pages | `python experiments/extra_test2_build.py` |
| Risk scores of the 11 seeds (`results/test2/rerun/<dataset>/<arm>/*_scores.npz`), only for the 11-seed replay mode | `python experiments/extra_test2_rerun.py` (a few hours), or copy from `FL-DNA/artifacts/test2/rerun/` |
| `demo/_flower`, `demo/_vendor` (Flower 1.23, Tornado) | the pip commands under Installation |
| `demo/runtime/` (Grafana and Prometheus data, per-organization files) | created on first run; the Grafana Prometheus plugin is installed as described under Installation |

The `PYTHON` variable selects the interpreter (default `python3`), for example `PYTHON=.venv/bin/python sh demo/run_demo.sh`.
The old Streamlit interface (`app.py`) and the old pages in `_old_ui/` were not copied over.

## Dashboard

- **Federation control** (top): choose the mechanism (DNA mutation, Gaussian DP, no protection), set p from 0 to 0.70 with the slider or the number box (step 0.05, default 0.35), choose 10, 20 or 50 rounds, then Start or Stop. The status bar shows the run, configuration, round, F1, measured mutation rate, elapsed time and a light for each node. This panel is the page `control.html` (styled after the Grafana theme), served by the backend and embedded in Grafana; the buttons call `POST /api/start` and `POST /api/stop`, and the status is read from `/api/status` every 0.7 seconds, so the page never reloads. Pressing Start during a run stops the old run and starts a new one. Invalid input (p outside 0 to 0.7, rounds outside 1 to 200) is rejected with a message. The dashboard refreshes every 2 seconds.
Below it are standard Grafana rows with short titles; each panel's (i) icon holds its explanation:

| Row | Panels |
|---|---|
| Training federation | Node status (server, organization-1..3), Run, Round, Time, Packet (the server checks every update: exactly 12,161 float32 values with the right tensor shapes, 48,644 bytes, plus the organization id and loss), Updates, Mechanism |
| Detection performance | Recall, False alarms (FP), F1 score (mean of the 3 organizations on 100,000 test transactions, 129 frauds), F1 score over time (one series per run, the dashed line is the thesis reference) |
| Privacy evaluation | Attribute recovery rate (plain and aware TabLeak) against the constant-record guess, and a table comparing F1 / TabLeak / Aware (numbers read from the result files) |
| Data recovery lab | The page `recovery.html` embedded in Grafana: pick one of the 39 test transactions and a protection mechanism, then run Ratio (the column is the standard estimator, like the thesis "ratio" metric; the least-squares estimate is shown in the header, and the better one is not picked per transaction), TabLeak and Aware (James–Stein, DNA posterior decoding) live with the thesis code (`recovery_lab.py`). Each run takes about 70 seconds. The table compares every attribute with the original transaction and its tolerance, and has a Guess column (the training mean scored by the same rule, as in `step10_trained_model_and_multistep.guess`; 68.9% on average over the 39 transactions). A correct cell that the guess also gets right is only lightly outlined; each column header counts the attributes that "beat the guess". Plain TabLeak matches the precomputed numbers in `data/recovery_paysim.json` exactly (checked for no protection, DNA p = 0.35 and DP) |
| Transaction monitoring | Replay progress, Caught (TP), Missed (FN), Wrongly blocked (FP), Decisions per minute. Replays all 100,000 test transactions in file order at the true fraud rate, about 50 transactions per second |
| Data provenance (collapsed) | SHA-256 check of 11 data files against audit.json, and a table of every reference number with its file, field and the value printed in the thesis |
| Technical details (collapsed) | F1 per organization, share of mutated nucleotides, training loss, uplink bandwidth, round time, risk scores |

Each new run places a marker (annotation "Run start") on the charts.

The dashboard is generated by `monitoring/build_dashboard.py`. Edit that file and run it again (`python demo/monitoring/build_dashboard.py`) to write `monitoring/grafana/dashboards/fldna.json`; Grafana reloads it after about 10 seconds. The Prometheus metrics are defined in `prometheus_metrics.py`.

## Installation (once)

```bash
brew install grafana prometheus
```

```bash
grafana cli --homepath /opt/homebrew/opt/grafana/share/grafana --pluginsDir "$PWD/demo/runtime/grafana/plugins" plugins install prometheus
```

- The Homebrew build of Grafana does not ship the Prometheus data source, so the plugin is installed as above. Do not use `brew services`; the script starts both with the configuration in `demo/monitoring/`.
- `grafana.ini` enables `disable_sanitize_html` so a panel can embed the control page, and sets `min_refresh_interval = 1s`; use it only on a demo machine bound to 127.0.0.1.
- Flower is installed separately in `demo/_flower`: `python -m pip install --target demo/_flower flwr==1.23.0 numpy==1.26.4`, then delete the duplicate `numpy` and `typing_extensions` in `demo/_flower`.
- Tornado comes from `demo/_vendor`: `python -m pip install --target demo/_vendor tornado==6.5.10`.
- `_flower/`, `_vendor/`, `runtime/` and `_old_ui/` are not committed.

Running each node by hand (from `Capstone_Code/`):

```bash
PYTHONPATH=demo/_flower python demo/flnet/server.py --port 8080 --rounds 50
```

```bash
PYTHONPATH=demo/_flower python demo/flnet/organization.py --organization 1 --server 127.0.0.1:8080 --mode dna
```

## Notes on the results

- Each organization is its own process, so the random dropout draws differ from the single-process thesis runs. The order in which the server receives updates also changes from run to run, so F1 varies slightly between runs. Two 50-round DNA runs gave F1 0.754 / 0.743 / 0.758 and 0.755 / 0.752 / 0.768 (3 organizations); the thesis reports 0.744 (mean of 11 seeds).
- `live_train.py` (one process, seed 321100, one torch thread) gives a final organization-1 F1 equal to `models/*.json`: 0.7554 / 0.7311 / 0.6055 / 0.7857 (no protection / DNA / DP / local only). `flnet/organization.py` uses the protection functions of this file.
- Every reference number is read and recomputed from `results/` by `reference_numbers.py` at start-up (run `python reference_numbers.py` to print the source table). F1 is the mean over 3 organizations and 11 fresh seeds: 0.781 / 0.744 / 0.617 / 0.771 (no protection / DNA / DP / local only); the thesis prints 0.744 and 0.618, while 0.778 and 0.774 are on the selection seeds.
- Recovery at p = 0.35, unchanged when another p is chosen (mean over 39 transactions): no protection 100; DNA TabLeak 63.0, aware 65.0; DP TabLeak 52.1, aware 61.0; constant record 66.7. The thesis makes its formal comparison with aware TabLeak (65.0 and 61.0). The protection is measured empirically; it is not a formal guarantee like DP.
- Data: PaySim has 6,362,620 transactions with 0.129% fraud, split stratified 65/15/20 and subsampled to 500,000 (325,000 / 75,000 / 100,000), with no overlap between the sets; the scaler is fitted on train. The threshold is chosen on validation and F1 is measured on test.
- Local training alone has a higher F1 than DNA on PaySim with 3 organizations (RQ3 of the thesis).

## Precomputed data

| File | Built with |
|---|---|
| `models/{unprotected,dna,dp,local}.pt/.json` | `train_models.py` (about 2.5 minutes) |
| `data/recovery_paysim.json` | `prepare_recovery.py worker k 9` (k = 0..8, in parallel), then `prepare_recovery.py merge` (about 45 minutes) |
| `data/test_pool_paysim.json` | `prepare_test.py` |
| `data/organizations_paysim.json` | `prepare_organizations.py` |

## Testing

58 checks were run through the API (the same path the buttons use) and all 58 passed, including the packet check, the test-set replay, the reference numbers and SHA-256: DNA with p = 0.35 / 0 / 0.6, Gaussian DP and no protection (10 rounds each: all rounds completed, 30 updates, measured mutation rate within 0.01 of p, Prometheus received the right round and F1), stopping mid-run, restarting during a run, and the transaction monitor switching to the freshly trained Flower model. By hand in Grafana: changing the mechanism, dragging p, changing the number of rounds, starting and stopping all work and the page does not reload.

## Datasets (the "Datasets" row on the dashboard)

The page `/data` (embedded in Grafana) shows the thesis train / validation / test split and the new test 2 for PaySim, BAF
and IEEE-CIS, with sample raw transactions and the 11-seed re-run results on both test sets. The numbers are read from
`data/datasets_view.json`, built once with:

    python prepare_datasets_view.py

The **Run** button on this page (`dataset_scoring.py`, API `/api/datarun/start|stop|status`) has two modes:

- *Live scoring* (PaySim only): the 4 demo models score the thesis test set or test 2 block by block, and the confusion
  matrix and cumulative F1 build up; the final result is checked against `results/test2/demo_models/paysim.json` (exact match).
  It can also score organization 1's training data (the data the model learned from, `runtime/organizations/organization1.npz`),
  the training data of all 3 organizations, and validation, to compare with test (an overfitting check). These last modes have no stored numbers to check against.
- *11-seed replay* (all 3 datasets): recomputes F1 from the risk scores stored in step 3 (`results/test2/rerun`); each seed
  is one dot, with the mean and a 95% confidence interval; the largest difference from the result file is about 0.001 because the scores are stored as float16.
  Nothing is retrained.

Short pauses between steps make it easier to follow; the real compute time is reported separately.

## Vietnamese / English

`monitoring/build_dashboard.py` writes two dashboards: `fldna-main` (Vietnamese) and `fldna-main-en` (English,
http://localhost:3000/d/fldna-main-en). The English one translates every string through `monitoring/i18n_en.json` (whole-sentence
match; if a translation is missing the build stops and names the missing string). Prometheus labels that contain Vietnamese text have
an `_en` twin (`label_en`, `metric_en`, ...). The embedded pages (`/control`, `/data`, `/quiz`, `/recovery`) accept `?lang=vi|en` and share
`i18n.js`. To switch language, use the English/Tiếng Việt button at the top of the dashboard, or the button in the control and Datasets panels
(which switches the whole dashboard).

(Needs `results/test2/` from `experiments/extra_test2_build.py` and, for the results table, `experiments/extra_test2_report.py`.)

## Try a random transaction (the "Try a random transaction" row)

The page `/quiz` draws N transactions uniformly at random from PaySim test 2 (without forcing a fraud rate), or scores one transaction
by its row position in the original file, with the 4 demo models and their validation-chosen thresholds. The true label is shown only when
"Show answer" is on. Each draw has a seed so the same set can be drawn again. The raw test 2 data are read from `data/quiz_raw.npz`, built once
with `python prepare_quiz_pool.py`.
The box "Ensure at least 1 fraud" (on by default): the number of frauds k is drawn from the hypergeometric distribution of test 2, truncated at k ≥ 1,
then k frauds and n − k normal transactions are drawn uniformly and shuffled. The result is identical to redrawing at random until a draw
contains a fraud (checked with 3,000 repeated draws, n = 100). Turn the box off for a purely random draw.
