# results/

Stored outputs of every run used by the thesis. Nothing here needs to be edited by hand; the scripts in
`experiments/` write these files and `tools/verify_thesis_tables.py` reads them.

| Folder | What is inside |
|---|---|
| `thesis_runs/` | All thesis runs. PaySim files are at the top level, BAF and IEEE-CIS in `baf/` and `ieee_cis/` |
| `thesis_runs/utility/`, `thesis_runs/range/utility/` | Model accuracy: one JSON per setting and seed (`<setting>/<seed>.json`, key `test.f1`) |
| `thesis_runs/range/fresh/` | Same, for the fresh confirmation seeds 321100 to 321110 (Table RQ2) |
| `thesis_runs/range/k10/`, `k20/` | Runs with 10 and 20 organizations (RQ3) |
| `thesis_runs/tableak/` | TabLeak recovery: one JSON per setting and record (`<setting>/target_NNN.json`, key `accuracy`) |
| `thesis_runs/tableak/aware/`, `aware_bayes/` | Recovery by the server that knows the protection (James-Stein and posterior-mean decoding) |
| `thesis_runs/range/ratio_followup_<dataset>.json` | Ratio recovery (standard and least squares), score of every record |
| `thesis_runs/range/ptune/` | Choice of the smallest protected p (`ptune_summary.json`, `optimum.json`) |
| `thesis_runs/range/dpfine/` | Finer DP grid, the final mutation against DP comparison, and the stricter rule (`ratio_dpfine.json`, `strict_summary.json`) |
| `thesis_runs/range/final/` | p = 0 control and aware server summary |
| `thesis_runs/range/robust/` | Robustness checks, digit bases, trained model (`robust_summary.json`, `analysis.json`) |
| `thesis_runs/range/review3/` | Trained model at the selected p, multi-step update, blind-guess scores |
| `thesis_runs/range/criteria*.json` | Decision rules, each written before its runs |
| `thesis_runs/range/*.log` | Run logs |
| `recovery_targets/<dataset>/` | `targets.json`: the 39 records used as recovery targets; `tableak_batch1/.../unprotected/`: recovery without protection |
| `prepared_data/prepared/<dataset>/` | `audit.json` with the SHA-256 of every raw and prepared file; the arrays themselves are rebuilt by `tools/prepare_data.py` |
| `tableak_adapters/<dataset>/adapter.json` | How the features of BAF and IEEE-CIS are encoded for TabLeak |
| `earlier_runs/local_bn_fedavg/jobs/<dataset>/baseline/` | Plain FedAvg with local batch norm, no protection (seeds 321000 to 321020). Used by the summaries of steps 01 to 03 |
| `earlier_runs/client_dp/jobs/<dataset>/` | Client-side DP at ε = 1, 3, 10 (first sweep only) |
| `earlier_runs/server_dp/jobs/paysim/` | Server-side DP at ε = 1, 3, 10; the source of rows `dp_eps1/3/10` in `thesis_runs/summary.json` |
| `test2/` | Demo only, not in the thesis. "Test 2": the test rows not drawn into the 500,000-row sample. `audit.json` per dataset, `demo_models/paysim.json`, and `rerun/` (11 fresh seeds scored on both test sets, `summary.json`). The arrays and score files are rebuilt by `experiments/extra_test2_build.py` and `extra_test2_rerun.py` |
| `clip_norms/baseline_clip_values.json` | Clipping norm C of each dataset (`C_med`, measured on unprotected training) |

Setting names: `dnamut_r3_p0.35` = DNA mutation, range r3, p = 0.35. `dp_eps5000` = Gaussian DP, ε = 5000.
`digitrr_b16_dna0.50` = base-16 digits at the privacy budget of p = 0.5. `unprotected` / `clip_only` = no protection.
Folders starting with `C_` come from the first sweep (steps 01 and 02); of these the thesis uses only
`C_cmed_clip_only` (row "no protection" of Table RQ1) and `C_cmed_dp_eps10` (DP at ε = 10). Folders starting with
`dnamut_p` without a range are early variants not used in the thesis.

`*.failure.json` files (only in `baf/range/k10|k20/dnamut_r3_p0.50/`) record a worker crash; the runs were repeated
and each seed has its normal result file next to it.
