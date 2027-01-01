<div align="center">

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/smalakar-is-here/smalakar-is-here/main/assets/repo-carbon-aware-decision-focused-scheduling-dark.svg"><img alt="Carbon-aware scheduling: When decision-focused learning pays off" src="https://raw.githubusercontent.com/smalakar-is-here/smalakar-is-here/main/assets/repo-carbon-aware-decision-focused-scheduling-light.svg" width="100%"></picture>

[Research profile](https://github.com/smalakar-is-here) &emsp; [Website](https://smalakar-is-here.github.io/)

</div>

# Code and data for "When Does Decision-Focused Learning Pay Off in Carbon-Aware Workflow Scheduling? Binding-Budget Regimes, Feasibility Collapse, and Hardware-Induced Tie-Flipping"

Swagotam Malakar, Goutom Malakar, Toma Dey, Toukir Ahamed, Md. Mushfiqul Haque Omi.
Manuscript prepared for IEEE Transactions on Sustainable Computing, December 2026. It has not been peer reviewed yet.

This archive holds the code, configurations and result files behind the article: the frozen-protocol study (`v4.1-FRZ`), its diagnostics, the follow-up runs R1 to R6, and the locked replication R7.

| At a glance | |
|:--|:--|
| **Question** | When does decision-focused learning pay off in carbon-aware workflow scheduling? |
| **Evidence** | A frozen-protocol study with 750 models, follow-up runs, and a locked replication |
| **Check it** | `python reproduce_key_results.py` recomputes 38 values of the article |
| **Companion** | [Price or Cap?](https://github.com/smalakar-is-here/price-or-cap-carbon-workflow-scheduling) |

## Quick start (about one minute, no GPU)

```
pip install -r requirements.txt
python reproduce_key_results.py
```

The script recomputes 38 values of the article from the stored result rows (paired differences, win and loss counts, exact Wilcoxon tests, Holm correction) and prints each one next to the published value. It exits with code 0 if all agree. Expected last line: `All values agree with the article.` The stored output is in `reproduce_key_results_output.txt`.

It reads CSV files only. It recomputes statistics from stored schedules' results; it does not train models or run the schedulers.

## Contents

| Folder | Content |
|---|---|
| `01_frozen_protocol/code_9400430` | Training, evaluation, oracle and statistics code of `v4.1-FRZ`, commit `9400430` |
| `01_frozen_protocol/m4c`, `m4d` | Perfect-information (450 pairs) and multi-regime (4,050 planned pairs) experiments: harness, paired results, completion records, inference reports |
| `01_frozen_protocol/test_results`, `test_oracle` | H1/H5 on `TEST`: one row per model and region for 750 models, statistics, 55,380 oracle records |
| `02_diagnostics` | Phase 1 A (cap regimes), B (search budget), C (cross-platform differences) |
| `03_followup/R2` to `R6` | Code, results and summary tables of the follow-up runs. The R1 modules are in each `code/r1_modules` |
| `03_followup/posthoc_checks` | Cap reduction and trace-length checks, an independent recount, the energy share after the trace, and the level of the R7 cap cuts |
| `04_replication_R7` | Two pilots, the locked plan, code and models, and the final run with its rows |
| `05_data/co2map_splits` | CO2Map hourly carbon intensity for the TRAIN, validation and calibration periods |
| `06_figures` | Plotting scripts |

## Where each table and figure comes from

| Article | Source |
|---|---|
| Table 4 | `01_frozen_protocol/m4c/results`, `m4d/results`, `test_results/stats_*.json` |
| Table 5 | `02_diagnostics/phase1a_cap_regimes` |
| Table 6 | `02_diagnostics/phase1c_cross_platform/out` |
| Table 7 | `02_diagnostics/phase1b_search_budget/tables_train.md`, `tables_val.md` |
| Table 9 | `03_followup/R5/R5_TABLES.md`, `03_followup/R6/R6_TABLES.md` |
| Table 10 | `03_followup/R6/results/r6d`, `03_followup/R6/R6_D_LOCKED_TEST_CONFIRMATION.md` |
| Table 11 | `04_replication_R7/final/report_all.txt` |
| Section 3.5, energy after the 24 trace slots | `03_followup/posthoc_checks/energy_after_trace_output.txt` |
| Section 6.4, cap reduction and trace length | `03_followup/posthoc_checks/review_check_output.txt`, `cap_reduction_extended_output.txt`, `independent_recount_output.txt` |
| Section 6.6, level of the cap cuts | `03_followup/posthoc_checks/cap_cut_level_output.txt` |
| Figs. 1 to 5 | `06_figures/make_corrected_figs.py` |
| Fig. 6 | `06_figures/make_fig_f7.py` |
| Fig. 7 | `06_figures/make_fig_f8.py` |

Tables 1, 2, 3 and 8 describe the literature, settings and designs and hold no computed results.

Figures and the checks can be regenerated from the archive root (create the folder `out` first):

```
python 06_figures/make_corrected_figs.py 01_frozen_protocol/m4c/results/M4C_RQ3_CONFIRMATORY_PAIRED_450.csv out
python 06_figures/make_fig_f7.py 03_followup/R5 out/fig6.pdf
python 06_figures/make_fig_f8.py 03_followup/R6 out/fig7.pdf
python 03_followup/posthoc_checks/independent_recount.py 03_followup/posthoc_checks/review_check_rows.csv.gz
python 03_followup/posthoc_checks/energy_after_trace.py
python 03_followup/posthoc_checks/cap_cut_level.py
```

`make_corrected_figs.py` reads the M4C pairs from the file above; the values of its other panels are written in the script and come from the result files listed for Tables 4 to 7.

## Conventions

- Regret is strict for R1 to R6: a schedule that misses its cap is scored as if it had used the whole cap and taken an upper bound on the finish time, however small or large the miss is. The primary measure of R7 is fixed-penalty regret, where a missed cap counts as 1. Lower is better.
- Signs differ between files. In `M4C_RQ3_CONFIRMATORY_PAIRED_450.csv`, `deltaE` is greedy minus CarbonLGMH. In `M4D_PRIMARY_PAIRED.csv`, `DeltaE` is CarbonLGMH minus greedy. The article uses CarbonLGMH minus greedy throughout.
- Columns of `04_replication_R7/final/rows_csv/*.csv.gz`: `wf` workflow, `w` window, `D` longest allowed start delay in hours (0, 6 or 24), `gamma` cap slack, `fc` forecaster, `kind` treatment (raw, margin, cut), `par` its parameter (margin: error level alpha; cut: share of the cap that is kept, 0.2 for Ridge, 0.1 for the LSTM, 0.4 for persistence; raw: 1), `seed`, `r` strict regret, `feas` cap met under actual carbon, `mk` makespan, `co2` realised emissions, `start` start hour, `B` cap, `week`. All files in `rows_csv` are from the final period (`_F`). The same rows as pickles, and those of the selection period (`_S`), are in `final/rows` and `locked/rows`.

## Full rebuild

A full rebuild retrains the models and reruns the schedulers. It is much more expensive than the quick start: the frozen protocol and the follow-up runs used an NVIDIA H200 GPU or Tesla T4 GPUs, and R7 used an 8-core CPU server. The scripts are included as they were run. They expect the folder layout of the original servers, so paths must be adapted, and we have not tested a full rebuild from this archive.

- Frozen protocol: `01_frozen_protocol/code_9400430/03_SHARED/campaign/runners`, then `statistics`.
- Follow-up runs: `03_followup/R*/code`. Numerical precision (TF32) changes some results; see Section 6.7 of the article.
- R7, in `04_replication_R7`: `pilot1/code/r7_download.py`, `pilot1/code/r7_workflows.py`, `locked/r7_download_final.py`, `locked/r7_final.py`, `locked/r7_final_report.py`. Package versions are in `pilot2/code/requirements_freeze.txt`.

## Integrity

- `SHA256SUMS.txt` in this folder covers every file of the archive. Check with `sha256sum -c SHA256SUMS.txt`. In a clone from GitHub, one line fails because the file is too large for GitHub: `03_followup/R5/results/r5_train/predictions.npz` (116 MB). It is in the archive attached to the release `v1.0.0`. No command in this README needs it.
- `04_replication_R7/locked/LOCK.sha256` was written on 23 December 2026 (22:38 UTC), before the final R7 period was downloaded for scoring. The plan, code and model files listed there are unchanged in this archive. Entries that start with `../` refer to the server layout; those files are in `pilot1` and `pilot2`.
- User-specific folder paths were replaced by `/home/user` in 50 text files, listed in `REDACTED_PATHS.txt`. No result value was changed. Checksum lists inside subfolders were written before this step and also name files that are not included, so they do not match in full. Use the top-level list.

## Not included

- Raw per-model evaluation output of the 750 `TEST` models (6.5 GB) and their checkpoints. The per-model rows used by the statistics are included. The other files can be requested from the corresponding author.
- The CO2Map extract for the `TEST` period as a separate CSV file. It can be rebuilt from the public source (doi:10.5281/zenodo.13987372). SHA-256 of our file: `a0842abbab475d641192219615c543048e150f45ce1555c8805d18d6021206dc`.
- Raw WfInstances files. The converted workflows are in `04_replication_R7/pilot*/workflows.pkl`, and `pilot1/wf_commit.txt` gives the source commit.
- Smoke runs, server logs and launch scripts.

## Safety note

`.pkl`, `.pkl.gz` and `.pt` files use Python pickle, which can run code when loaded. Check the checksums first. The quick start does not open any of them.

## Licences and citation

Code: MIT (`LICENSE`). Our result files and documentation: CC BY 4.0 (`LICENSE-DATA.md`). Third-party data keep their own licences (`THIRD_PARTY.md`). To cite the archive, see `CITATION.cff`.

## Use of AI

Claude (Anthropic) wrote or co-wrote substantial parts of the code in this archive and helped prepare this documentation. The article's acknowledgments give the full statement.

## Contact

Swagotam Malakar, swagotam.cs@gmail.com
