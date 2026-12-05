# Stage A hyperparameter tuning

A1, A2 and A3 are tuned **independently**: each has its own targets, search space,
noise estimate and winner. Nothing tuned for one method is used for another.

| Method | Targets (minimised, validation, unweighted) | Hyperparameters |
|---|---|---|
| A1 | task CE, KL to the base model | learning rate, `lambda_kl`, `lambda_wd` |
| A2 | task CE, hidden-prediction error (`pred_rel_mean`), contrastive future loss (`cpc_ref`) | learning rate, `lambda_kl`, `lambda_wd`, `hid.weight`, `cpc.weight`, `stab.weight`, `ff_dim`, `predictor_lr_mult`, `predict_delta` |
| A3 | task CE, unscaled PC term `sum_l ‖z*_l − z0_l‖²` | `infer_steps` K in {2, 4, 8}, `eta_z`, `sigma2`, learning rate, `lambda_kl`, `predictor_init_std`, `projection_init_std` |

Every run is trained at ranks 4, 8 and 16. One set of hyperparameters is shared by the
three ranks; a trial's target is the mean over ranks. Forgetting is not used.

## Install and run

```bash
pip install -e ".[tuning]"          # adds optuna
python -m tuning all --method a1 --protocol sequential
python -m tuning all --method a2 --protocol sequential
python -m tuning all --method a3 --protocol sequential
```

Phases (`all` runs them in order; each is resumable and skips finished work):

| Phase | What it does |
|---|---|
| `calibrate` | default config × seeds × ranks (1 epoch): seed noise `sigma` per target and rank |
| `lr-sweep` | learning-rate-only sweep; the "simple tuning" baseline (A2 also sweeps arm `a1_mode`, all auxiliary terms off) |
| `search` | Optuna multi-objective TPE, 1-epoch proxy runs, trial 0 = default, about 10 trials per dimension |
| `shortlist` | Pareto front of the search; a spread of it plus the lr-only and default configs |
| `confirm` | full-length runs (`--epochs`, default 10) of the shortlist over ranks and fresh seeds. No tuning |
| `decide` | winner rule; writes `configs/tuned/<method>/<protocol>.yaml` and `.meta.json` |

Useful options: `--ranks`, `--proxy-epochs`, `--epochs`, `--n-trials`,
`--calib-seeds`, `--confirm-seeds`, `--runtime-source` (default `stories`),
`--work-dir` (default `runs/tuning`), `--tuned-dir` (default `configs/tuned`).

## Winner rule

1. **Gate, at every rank.** Task CE must beat the zero-shot base model by more than
   `2σ`, and must not be worse than the lr-only baseline by more than `2σ`.
2. Inside the gate, choose on the secondary targets (A1 KL; A2 rank-sum of hidden
   error and contrastive loss; A3 PC term).
3. Candidates within `2σ` of the pick on every secondary target tie; among them, only
   a task-CE difference beyond `2σ` counts, then (A3) the smaller K, then the config
   closest to the default.
4. Status: `tuned` (beats lr-only by more than `2σ` on some target), `lr_only` (nothing
   beats it, so the lr-only config is saved), or `defaults_kept` (nothing passed the
   gate, or the default won).

`σ` is re-estimated from the full-length default replicates in `confirm`, and falls
back to the proxy calibration for any target or rank without enough replicates.

## Using the tuned configs in the benchmark

```bash
python -m benchmark.benchmark run --tuned-dir configs/tuned --k <tuned K> ...
```

`--tuned-dir` uses `<dir>/<method>/<protocol>.yaml` where it exists and the default
stage config otherwise. For A3 pass the tuned K (also in `meta.json`,
`benchmark_hint`) because the benchmark sweeps `--k` itself. The benchmark's A2
`full` arm keeps tuned auxiliary weights and only falls back to 0.05 / 0.1 / 0.1 when
a weight is unset. The benchmark bakes config paths into its manifest at plan time, so
use a fresh `--output-dir` when switching between default and tuned configs.

## Notes

* Settings that change what a loss term means (`hidden_target`, CPC `positive`,
  offsets, `tau`, `cpc.dim`, detach flags) are fixed, not searched. Run them as
  separate labelled experiments.
* A2 auxiliary weights are strictly positive in the search: weight 0 switches the term
  and its network off, so its target would not exist.
* Held-out targets added to the stage runners: A2 `a2_diagnostics.final[<domain>].cpc_ref`
  (unweighted contrastive loss on validation batches, needs ≥ 2 sequences per batch)
  and A3 `a3_heldout.final[<domain>].pc_unscaled` (`2 · sigma2 · spring`).
* The proxy search is one epoch. A configuration that is best at one epoch may not be
  at ten; the shortlist is re-run at full length before anything is saved.
* Tests: `pytest tests/tuning` (uses a synthetic executor; no GPU).
