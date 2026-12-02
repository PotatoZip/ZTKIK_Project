# Architecture – Project 12 (Autoencoder fraud detection)

## 1. Why the design looks like this

The abstract asks for four phases (preprocess → train on legit → threshold → evaluate) and a hard
criterion (recall ≥ 85 % at FPR < 1 %). Three facts shape everything below:

1. **Extreme imbalance** (492 frauds in 284 807 rows): only ROC-AUC, PR-AUC and recall-at-FPR are
   meaningful; every recall figure needs a confidence interval.
2. **The threshold must come from legitimate validation data only**, otherwise the 85 % / 1 % claim
   is leaked from the test set.
3. **The criterion is borderline for a plain MSE autoencoder** (literature: recall 0.80–0.90 at
   1 % FPR). The design therefore keeps scoring and architecture configurable so the gap can be
   closed by disclosed, reproducible ablations rather than by hand-tuning.

Quantified criterion (after Phase 1, seed 42): with 56 650 legitimate test rows, FPR < 1 %
allows ≤ 566 false alarms; with 237 test frauds, recall ≥ 85 % means ≥ 202 detected. Precision
at this operating point is ~26–40 %, which is normal for an alerting system and should be stated
in the report.

## 2. Data flow

```
dataset.zip ─unzip→ data/raw/creditcard.csv ─sha256→ DataFrame
  → drop exact duplicates (1 081 rows, 19 of them frauds; dedupe BEFORE splitting)
  → features:  Amount → log1p(Amount)
               Time   → hour-of-day → sin, cos      (config data.time_feature = "sincos" | "drop")
               V1..V28 unchanged
  → seeded split:  legit 60 / 20 / 20 % → train / val / test
                   fraud  0 / 50 / 50 %             (config data.fraud_val_fraction)
     or temporal:  legit ordered by Time, cut 60 / 20 / 20 %; frauds by their own Time,
                   train-window frauds dropped      (config data.split = "temporal", ablation)
  → StandardScaler fit on TRAIN only
  → data/processed/{splits.npz, scaler.joblib, feature_names.json, data_report.json}
    + report/figures/eda_{class_ratio,amount_distribution,fraud_rate_by_hour}.png
  → train.py  → runs/<name>/{config.toml, model.pt, history.csv}
  → scoring.py + threshold.py → scores_{val,test}.npz, threshold.json
  → evaluate.py + plots.py    → metrics.json (meets_target), figures/*_test.png
  → baselines.py              → runs/baselines/baseline_{pca_k5,pca_k10,pca_k15,iforest}[_temporal]/…
  → baselines.write_comparison (fraud-ae compare) → results/v1/comparison.md,
                                 report/figures/{comparison_recall,seed_variance}.png
  → report.py (fraud-ae report) → report/report.md rendered from report/report_template.md
  → scripts/ablations/run_ablations.sh  → all AE variants + baselines + comparison + report in one go

  Roadmap v2 (Phase 7, measurement protocol):
  configs/v2/v2_pooled.toml (fraud_val_fraction = 0) → data/processed/pooled/ (val = legit only,
                                                     test = 56 650 legit + all 473 frauds)
  --data-seed N on prepare/train/baselines      → data/processed/pooled_dseedN/, runs/*_dseedN
  configs/v2/v2_literature.toml (no dedupe)        → data/processed/literature/, runs/ae/ae_literature
  → diagnose.py (fraud-ae diagnose) → runs/<run>/{diagnostics.json, figures/missed_frauds.png}
  → scripts/v2/run_v2_protocol.sh → results/v2/v2_protocol.md, report/figures/v2_protocol_*.png

  Roadmap v2 (Phase 8, unsupervised ceiling – same pipeline, new configs):
  configs/v2/v2_unsup_train80.toml   legit 80/10/10            → data/processed/pooled80_dseedN
  configs/v2/v2_unsup_vae.toml       model.kind = "vae", score.method = "recon_prob"
  configs/v2/v2_unsup_latent_*.toml  score.method = "latent_gmm" | "latent_nll" (GMM on codes)
  configs/v2/v2_unsup_by_hour.toml   threshold.strategy = "quantile_by_hour"
  → scripts/v2/run_v2_unsupervised.sh (selection on data seed 0, confirmation on 1–4)
                                  → results/v2/v2_unsupervised.md, report/figures/v2_unsup_*.png

  Roadmap v2 (Phase 9, labels inside the model – configs/v2/v2_supervised.toml):
  pooled split + runs/ae/ae_pooled → supervised.py / semi.py (fraud-ae supervised | semi)
    5 fixed fraud folds (folds.json) → one model per fold on train-legit + other-fold frauds
    → per-fold val-legit quantile → out-of-fold, threshold-normalised scores (threshold 1.0)
    → runs/supervised/sup_<method>/{config.toml, folds.json, scores_*.npz, threshold.json, metrics.json,
                         train_summary.json, few_label.json, figures/}
  → fraud-ae few-label → results/v2/v2_few_label.md, report/figures/v2_few_label.png
  → scripts/v2/run_v2_supervised.sh → results/v2/v2_supervised.md, report/figures/v2_sup_*.png

  Roadmap v2 (Phase 10, robustness – robustness.py, fraud-ae robustness):
  data/processed/temporal + runs/ae/ae_temporal (+ raw CSV for the train-window frauds)
    → rolling-origin windows over the last 40 % of traffic, fixed vs rolling thresholds
  runs/supervised/sup_{hgb,neg_ae}[_seed<n>|_dseed<n>] → model-seed / data-seed variance tables
  runs/ae/ae_pooled → evasion probe (PGD on the inputs of the detected frauds)
  → results/v2/v2_robustness.{md,json}, report/figures/v2_{rolling_fpr,evasion}.png
```

Invariants enforced by `tests/test_data.py`: no fraud in train; index sets pairwise disjoint and
covering; split reproducible from the seed; scaler statistics equal train statistics; no identical
feature rows across splits; sha256 mismatch and schema errors rejected; `splits.npz` round-trips.

`data_report.json` holds everything the report needs from this phase: sha256, row counts,
duplicates, class balance, per-split sizes, amount summary per class, per-hour traffic and fraud
rate, scaler mean/scale, figure paths and the `[data]` config snapshot. `idx_*` are positions in
the de-duplicated frame, so any split row can be traced back to the CSV.

## 3. Components (`src/fraud_ae/`)

| Module | Responsibility | Key API |
|---|---|---|
| `config.py` | frozen dataclasses from TOML (stdlib `tomllib`), cross-field validation | `load_config(path) -> Config` |
| `dataset/data.py` | Phase 1 pipeline and artifact I/O | `prepare(cfg, root, figures_dir) -> (Splits, report)`, `load_splits(dir)`, `split_table_markdown(report)` |
| `dataset/synthetic.py` | 2 k-row creditcard-like frame for tests and `prepare --synthetic` (ADR 9) | `make_synthetic_frame(n_legit, n_fraud, n_duplicates, seed)` |
| `models/model.py` | symmetric MLP autoencoder; variational AE with Gaussian heads (Phase 8) | `Autoencoder`, `VariationalAutoencoder` (`encode_dist`, `decode`, `loss`, `reconstruction_nll`), `build_model(input_dim, cfg)` dispatching on `cfg.kind` |
| `models/train.py` | seeding, manual seeded mini-batching, `model.loss` (MSE or −ELBO), early stopping on val-legit MSE, best checkpoint, `ReduceLROnPlateau` | `train(cfg, X_train, X_val_legit, run_dir) -> Autoencoder`, `load_model(run_dir)`, `mse_per_sample(model, X)` |
| `scoring/scoring.py` | residual-based scores, VAE reconstruction probability, latent-density scores + score/calibration I/O | `residuals`, `codes`, `calibrate(model, X_val_legit, score_cfg, seed)`, `score(model, X, cfg, calib, seed)` with `mse` / `standardized` / `mahalanobis` / `recon_prob` / `latent_gmm` / `latent_nll`, `fit_latent_gmm`, `gmm_nll`, `save_scores` / `load_scores` |
| `scoring/threshold.py` | threshold strategies, alarm rule `score > threshold`, hour-segmented quantiles | `quantile_threshold`, `youden_threshold`, `max_f1_threshold`, `choose_threshold(scores_val, y_val, cfg, score_method) -> ThresholdResult`, `hour_segmented_threshold(...) -> (ThresholdResult, scores_val_n, scores_test_n)`, `save_threshold` / `load_threshold` |
| `evaluation/evaluate.py` | metrics + CIs + criterion check | `evaluate(scores, y, threshold, cfg, seed) -> dict`, `recall_at_fpr`, `threshold_for_fpr`, `wilson_interval`, `bootstrap_ci`, `per_feature_summary`, `save_metrics` / `load_metrics` |
| `models/baselines.py` | PCA reconstruction, Isolation Forest on the same splits; comparison table across all runs (families `_seed<n>` / `_dseed<n>`) | `pca_scores`, `iforest_scores`, `run_baselines(cfg, splits, runs_root, suffix)`, `comparison_rows`, `seed_families`, `write_comparison(run_dirs, out_md, figures_dir, figure_prefix)` |
| `models/supervised.py` | Phase 9: fixed fraud folds, out-of-fold protocol with per-fold legit-quantile thresholds, supervised classifiers (`logreg`, `hgb`, `hgb_under`, `mlp`), hybrid features on the legit-only AE, run-directory writer, few-label table | `make_folds`, `hybrid_features`, `fit_mlp`, `fit_score(method, cfg, Xl, Xf, X_eval, seed, ae)`, `run_oof`, `write_run`, `run_supervised(cfg, splits, runs_root, methods, budgets, ae, suffix)`, `few_label_markdown` |
| `models/semi.py` | Phase 9: legit-only AE fine-tuned with labelled frauds – margin loss (`neg_ae`) or Deep-SAD latent term (`sad_ae`) | `finetune(ae, cfg, Xl, Xf, seed, mode)`, `semi_scores(model, X, info)` |
| `evaluation/robustness.py` | Phase 10: temporal frame with the train-window frauds, rolling-origin windows and rolling thresholds, variance groups of run families, PGD evasion probe, `results/v2/v2_robustness.md` | `temporal_frame`, `window_ids`, `rolling_evaluation`, `variance_groups`, `variance_summary`, `evasion_probe`, `run_robustness`, `write_robustness` |
| `evaluation/diagnose.py` | Phase 7: profile of the frauds a run misses (score percentile, amount, hour, separating raw features), overlap with other runs' missed sets, ensemble upper bounds | `missed_masks`, `legit_percentile`, `group_profile`, `top_features`, `overlap_matrix`, `fusion_bounds`, `diagnose(run, against, processed_dir, root, fpr) -> (summary, arrays)`, `save_diagnostics` |
| `reporting/plots.py` | all figures, headless matplotlib, shared two-class palette | one function per figure; `eda_figures(df, out_dir)` |
| `reporting/report.py` | render `report/report.md` from `report/report_template.md`; placeholders resolve to JSON artifact values with arithmetic and `mean/std/min/max` | `render(template, root)`, `render_report(root, template, out)`, `references(template)` |
| `cli.py` | `fraud-ae prepare|train [--epochs] [--seed]|threshold|evaluate|baselines [--suffix]|all` (all with `--synthetic`; `prepare`/`train`/`baselines`/`all` with `--data-seed`), `compare [--runs] [--out] [--figures-dir] [--figure-prefix]`, `report [--template] [--out]`, `diagnose --run [--against …] [--fpr]`, `supervised` / `semi --config [--methods] [--budgets] [--ae-run] [--suffix] [--data-seed] [--synthetic]`, `few-label --runs … [--out] [--figure] [--reference]`, `robustness [--temporal-config] [--temporal-ae-run] [--ae-run] [--variance-runs …] [--windows] [--evasion-steps]`; `supervised` / `semi` also take `--seed` | `main(argv)`; paths resolve against the cwd |
| `scripts/{ablations,v2}/` | `run_ablations.sh`: every v1 AE variant, both baseline sets, the comparison and the report through the CLI; `run_v2_protocol.sh`: the Phase 7 runs, diagnosis and protocol table; `run_v2_unsupervised.sh`: the Phase 8 candidates with the pre-registered selection; `run_v2_supervised.sh`: the Phase 9 methods, few-label curve and side-by-side table; `run_v2_robustness.sh`: the Phase 10 variance runs and the robustness report; `check.sh`: format check + lint + tests | – |

### Model
`input_dim (31 or 29) → 20 → 10 → 5 → 10 → 20 → input_dim`, ELU, linear output, 1 836 parameters.
Adam (lr 1e-3, wd 1e-5), MSE loss, batch 512, ≤ 100 epochs, early stopping patience 10,
`ReduceLROnPlateau(factor 0.5, patience 5)`. One epoch on the 170 k training rows takes well under
a second on CPU, so sweeps are cheap.

### Variational autoencoder (Phase 8, `model.kind = "vae"`)
Same trunk widths as the AE (`input_dim → 20 → 10`), two linear heads for μ_z and log σ_z²
(`latent_dim` each), decoder trunk `latent_dim → 10 → 20` with two heads for μ_x and log σ_x²
over the 31 inputs (log-variances clamped to [−6, 3] against variance collapse). Training
objective = negative ELBO per row (Gaussian NLL of x under the decoder + KL to N(0, I)), one
reparameterised sample per row drawn from the same seeded generator as the batch permutation,
so training stays bit-reproducible. `forward` returns the deterministic reconstruction
μ_x(μ_z(x)), which keeps early stopping ("val-legit MSE"), the residual scores and the
per-feature analysis identical in meaning across AE and VAE runs; `history.csv` records the
objective in the `train_mse` column and `train_summary.json` names it (`objective`).

### Training loop (Phase 2)
* Only `X_train` (legit) is fitted; model selection uses the MSE on the **legitimate** part of
  the validation split (`X_val[y_val == 0]`). No fraud label is read during training.
* Determinism: `seed_everything` seeds `random`/`numpy`/`torch` and turns on
  `torch.use_deterministic_algorithms(True)`; batches come from `torch.randperm` driven by a
  dedicated seeded `Generator` instead of a `DataLoader`, so two runs with the same seed produce
  identical losses and bit-identical weights (tested; only the wall-clock column of
  `history.csv` differs).
* The best state dict (lowest val-legit MSE) is kept in memory and written once at the end,
  together with `history.csv` and `train_summary.json` (epochs run, best epoch, parameter
  count, wall time). The training-curve figure is drawn from `history.csv`.

### Scoring
* `mse` – per-sample mean squared residual (abstract's method, primary).
* `recon_prob` (Phase 8, VAE only) – reconstruction probability of An & Cho (2015):
  −log p(x | z) under the Gaussian decoder, averaged over `score.n_samples` = 10 draws
  z ~ q(z | x) from a generator seeded with the train seed (reproducible scores). Unlike MSE it
  weights each feature by the decoder's own variance for that row.
* `latent_nll` (Phase 8) – negative log-likelihood of the encoder code under a full-covariance
  Gaussian mixture (`score.gmm_components` ∈ {4, 8}) fitted on val-legit codes; a density
  estimate in the 5-D code space, independent of the residual.
* `latent_gmm` (Phase 8, DAGMM-lite) – z(log MSE) + z(latent NLL), both standardised with
  val-legit mean/std stored in `score_calibration.npz` together with the mixture parameters.
  A sum of standardised terms instead of a rank average, because ranks saturate at 1 for every
  row beyond the val-legit maximum and would tie the frauds.
* `standardized` – residuals centred and scaled by the per-feature residual mean/std of
  val-legit, squared, summed (≈ χ² with `d` degrees of freedom on legit rows).
* `mahalanobis` – squared Mahalanobis distance of the residual vector w.r.t. the mean and
  (population, ridge 1e-6) covariance of val-legit residuals; equals `standardized` when the
  residual covariance is diagonal (tested).
* Calibration statistics are computed on `X_val[y_val == 0]` only and stored in
  `score_calibration.npz`; `scores_{val,test}.npz` hold `scores` + `y` for Phase 4.

### Threshold
* `quantile` (primary) – `(1 − target_fpr)` quantile of **val-legit** scores, `target_fpr = 0.009`
  to leave margin so the test FPR lands below 1 %. Observed on `runs/ae/ae_base`: val FPR 0.900 %.
* `quantile_by_hour` (Phase 8) – the same quantile taken separately for night
  (`threshold.night_hours`, default 00–06 h) and day validation legit rows; every val and test
  score is divided by its segment's quantile, the stored scores are therefore
  segment-normalised and the single threshold is 1.0. Each segment sits at the target FPR, so
  the global FPR is unchanged while recall is reallocated between the night-time fraud cluster
  and daytime traffic. The hour is recovered from the scaled `hour_sin` / `hour_cos` inputs
  through the scaler (`data.hours_from_features`), so the strategy needs
  `data.time_feature = "sincos"`. The raw per-segment thresholds are kept in
  `threshold.json["segments"]`; everything downstream (evaluate, compare, report) sees an
  ordinary run with threshold 1.0.
* `youden`, `max_f1` – semi-supervised (use val frauds); reported for comparison only. sklearn's
  curve thresholds mean `score >= t`; they are mapped to the project-wide rule `score > t` by
  stepping to the largest score strictly below `t`.
* `threshold.json` records strategy, target, value, val FPR / recall, score method and the val
  class counts. The `threshold` command reads the run's `config.toml` snapshot (not the global
  config) and lets `--method / --strategy / --target-fpr` override single fields.

### Evaluation (Phase 4)
* Test labels are read here for the first time (`scores_test.npz` written in Phase 3).
* Threshold-free, i.e. ranking quality of the score: ROC-AUC, average precision (PR-AUC) and
  recall at FPR ∈ `eval.fpr_grid` = {0.1, 0.5, 1, 2} %. For the grid the threshold is set on the
  **test** legit scores so that exactly `floor(fpr · n_legit)` legit rows alarm
  (`threshold_for_fpr`); this is an oracle operating point and is reported as such.
* At the Phase 3 threshold (chosen on val-legit, never adjusted here): confusion matrix,
  precision, recall, FPR, F1; Wilson 95 % intervals for recall, FPR and precision; a stratified
  bootstrap (`eval.bootstrap_samples` = 1 000 resamples of legit and fraud rows separately,
  seeded) giving percentile CIs for recall and FPR at the threshold and for recall@`target_fpr`.
* `meets_target` = recall ≥ `eval.target_recall` **and** FPR < `eval.target_fpr` on the point
  estimates, exactly as the abstract states the criterion; `criterion` also records
  `fp_allowed` and `tp_required` so the verdict is checkable by hand. The CIs qualify the verdict
  but do not change it.
* Explainability: `per_feature` = mean squared residual per input feature for legit vs fraud
  rows and the five features with the largest fraud/legit ratio.
* Figures (`figures/*_test.png`): ROC (log FPR axis) + PR, recall-vs-FPR with the criterion
  region and the val-chosen operating point, threshold sweep (recall / FPR / precision),
  test-score histogram, per-feature residuals.
* Decision gate: when `meets_target` is false, `scripts/ablations/run_ablations.sh` produces one run
  directory per variant (score method, latent size, no time feature, 200 epochs, five seeds)
  through the same three CLI commands, and `scripts/summarize_runs.py` tabulates them. Score
  variants are retrained from their own config rather than re-scoring `runs/ae/ae_base`: training
  is deterministic, so the checkpoint is byte-identical and each run stays self-contained.

### Baselines and comparison (Phase 5)
* PCA(k), k ∈ {5, 10, 15}: `sklearn.decomposition.PCA(svd_solver="full")` fitted on train
  legit; score = mean squared reconstruction error per row, i.e. the same units as the AE's
  `mse`. A linear autoencoder with the same information bottleneck as the AE's latent 5.
* Isolation Forest: 200 trees, `max_samples="auto"` (256), seeded, fitted on train legit;
  score = `−score_samples` (higher = more anomalous).
* Both use the same `choose_threshold` (0.9 % val-legit quantile) and the same `evaluate`, and
  write the AE run-directory contract minus `model.pt` / `history.csv`, so `write_comparison`
  needs no special cases. `fraud-ae baselines --config configs/ablations/ablation_temporal.toml` gives the
  temporal-split baselines (`runs/baselines/baseline_*` from that config's `processed_dir`).
* `fraud-ae compare` reads every `runs/*/metrics.json` (synthetic runs excluded, `--runs` to
  pick), sorts by test recall, prints the Wilson intervals and the oracle recall@1 % FPR, groups
  `<family>_seed<n>` directories into a seed-variance table (mean ± sample std), and draws the
  bar chart (`comparison_recall.png`) and the seed box plot (`seed_variance.png`).
* Temporal split (`data.split = "temporal"`): legit rows sorted by `Time`, cut at 60 / 80 %;
  frauds assigned to val/test by their own `Time`; frauds in the train window are dropped and
  counted in `data_report.json` (`rows.frauds_dropped_train_window`, `time_windows`). It is the
  production-like protocol (train on the past, test on the future) and is run for the AE and
  the baselines; it has fewer frauds per split, so wider intervals.

### Report rendering (Phase 6)
`report/report_template.md` is the source of truth; `report/report.md` is generated and
committed so that readers need no artifacts. A placeholder `{{ expr | fmt }}` contains refs
`${path:key.path}` (`path` = a run directory → its `metrics.json`, or an explicit JSON file);
`expr` may combine refs with `+ - * /` and `mean/std/min/max/abs` (evaluated through an
`ast` whitelist, no `eval`); `fmt` ∈ `pct0..3`, `pp1`, `f0..4`, `int`, `verdict`, `str`.
Rendering fails as a whole and lists every unresolved placeholder. The committed report is
compared against a fresh render in the test suite whenever the real runs are present. Refs may
point at `runs/`, `data/processed/*` and, since Phase 11, tracked `results/*.json`
(`results/v2/v2_robustness.json` feeds report Section 6.11); report v2 adds Sections 6.8–6.11 and
Figures 11–15 on top of the unchanged v1 sections.

### Unsupervised ceiling (Phase 8)
Four legit-only candidates, one config each under the pooled protocol: more training data
(`legit_fractions = [0.8, 0.1, 0.1]`, own `processed_dir`), the VAE with `recon_prob`, the
latent-density scores (`latent_gmm` k = 4 / 8, `latent_nll`) and the hour-segmented threshold.
`scripts/v2/run_v2_unsupervised.sh` runs every candidate and the base AE on data seed 0, applies
the pre-registered rule mechanically (highest pooled recall among candidates with FPR < 1 %),
re-runs only the selected candidate on data seeds 1–4 next to the base AE, and writes
`results/v2/v2_unsupervised.md` with the selection stated at the bottom. The seed-0 numbers of
the other candidates are reported but never re-picked. Ensembles and fusion are not re-run:
their ceiling was measured in Phase 7 (`diagnostics.json`, ADR 27).

### Supervised protocol (Phase 9)
* **Folds.** The frauds of the pooled test split (all 473) are cut into `supervised.n_folds` = 5
  balanced folds by a seeded permutation drawn *first* from a fresh generator, so the assignment
  depends only on the (sorted, raw) fraud row ids and is identical for every data seed; the
  legit validation and test rows get fold ids from the same generator afterwards. `folds.json`
  in every run directory records the fraud rows, their folds and the sizes. A unit test asserts
  that no fraud is both in the training set of a fold model and in that model's evaluation fold.
* **One model per fold.** The fold-*k* model is fitted on **all** training legit rows (169 952,
  never a fraud among them) plus the frauds of the other folds, optionally sub-sampled with a
  seed derived from `(train.seed, budget, k)` to the label budget. It scores the legit
  validation rows, and its threshold is the `1 − target_fpr` quantile of those scores –
  exactly the v1 rule, no fraud label involved. It then scores only the fold-*k* validation
  and test rows; every row is therefore scored by exactly one model that never saw it, and
  the frauds are scored out-of-fold.
* **Normalisation.** Each fold's scores are divided by its own threshold (classifier scores
  are probabilities, AE scores are MSE or a squared distance, all positive), so the stored
  `scores_{val,test}.npz` are out-of-fold scores with the common threshold 1.0
  (`threshold.json`: strategy `quantile_oof`, raw per-fold thresholds under `segments`). The
  ordinary `evaluate` then gives the pooled out-of-fold confusion matrix, the Wilson interval
  over all 473 frauds and `meets_target`; `compare` and the report need no special case. Within
  a fold the ranking is untouched; across folds the thresholds are aligned, which is what a
  deployment of five models on five traffic shares would do.
* **Methods** (`SupervisedConfig.methods`, hyper-parameters fixed in the config, never chosen
  on a held-out fold): `logreg` (balanced class weight, C = 1), `hgb`
  (`HistGradientBoostingClassifier`, 200 iterations, balanced class weight, seeded),
  `hgb_under` (legit under-sampled to 20 × the labelled frauds, no weighting), `mlp` (PyTorch
  31→20→10→1 with the AE encoder widths, balanced mini-batches of 480 legit + 32 frauds drawn
  with replacement, 10 epochs, seeded), `hybrid_logreg` / `hybrid_hgb` (the same classifiers on
  `[x, x − AE(x), mse(x)]` from the legit-only AE in `supervised.ae_run`, which must come from
  the same processed split – checked), and the fine-tuned autoencoders of `semi.py`: `neg_ae`
  (loss = MSE on the legit batch + λ · mean relu(m − MSE) on a fraud batch, margin *m* = the
  0.999 quantile of train-legit MSE under the warm-start model, score = MSE) and `sad_ae`
  (loss = MSE + η · (mean ‖z_l − c‖² + mean 1/(‖z_f − c‖² + ε)), centre *c* = mean legit code of
  the warm-start model, score = ‖z − c‖²). Both start from the `ae_run` checkpoint, run 20
  epochs at lr 1e-3 with a 32-row fraud batch next to every 512-row legit batch, and are
  seeded like everything else.
* **Few-label curve.** Every method is also run at `supervised.budgets` = 25 / 50 / 100
  labelled frauds per training fold (budgets at or above the available ≈ 378 are skipped);
  only the all-label run gets the full run-directory contract, the per-budget pooled recall,
  Wilson interval, FPR and verdict go to `few_label.json`. `fraud-ae few-label` tabulates and
  plots them (`results/v2/v2_few_label.md`, `report/figures/v2_few_label.png`) with the
  legit-only AE as the horizontal reference.
* **Known bias, measured as negligible.** The hybrid features of the training legit rows are
  in-sample for the AE (it was fitted on them), while val/test residuals are out-of-sample.
  The AE's train MSE (0.418) and val-legit MSE (0.420) differ by 0.5 %, so the shift the
  classifier could exploit is far below the fraud/legit residual gap; the hybrid rows are read
  with this in mind and the plain classifiers on `x` are the clean comparison.
* **What is compared.** `results/v2/v2_supervised.md` puts the legit-only AE, the supervised
  classifiers, the hybrids and the fine-tuned AEs side by side at the same FPR rule; the hybrid
  vs plain-classifier pair at equal label budgets is the test of whether the AE adds anything
  once labels exist.

### Robustness (Phase 10)
* **Rolling-origin validation.** The Phase 5 temporal split (train = earliest 60 % of legit
  traffic, val + test = the last 40 %) is reused. `temporal_frame` rebuilds the scaled feature
  matrix from the raw CSV through the split's `data_report.json`, scaler and feature list, so it
  can also recover the frauds of the training window that the split dropped (342 rows); the
  supervised (`hgb`) and fine-tuned (`neg_ae`) models are fitted on the training legit rows plus
  those frauds, the legit-only AE is `runs/ae/ae_temporal` unchanged. The last 40 % is cut in time
  order into `--windows` = 8 windows of equal legit count (frauds join the surrounding window);
  window 0 only calibrates, windows 1–7 are evaluated with three thresholds: *fixed* (0.9 %
  legit quantile of window 0, the v1 behaviour that drifted to 0.53 % FPR), *rolling-legit*
  (re-estimated on the legit rows of the previous window, i.e. assuming the previous window's
  labels are known), and *rolling-all* (re-estimated on all rows of the previous window, label-
  free; it undershoots the legit target by roughly the fraud share because the frauds occupy the
  top of the window). The target is FPR within [0.8 %, 1.0 %] on every evaluated window; pooled
  recall over the evaluated windows comes with a Wilson interval. (On the real data a window
  holds ≈ 14 k legit rows, so the binomial standard error of a 0.9 % FPR is 0.08 pp and even a
  perfect threshold lands inside the ±0.1 pp band only ≈ 80 % of the time; the outcome in
  `ROADMAP.md` therefore judges the *mean* FPR and whether the per-window spread is consistent
  with that noise.)
* **Variance.** `variance_groups` collects `runs/<family>`, `<family>_seed<n>` (model seed) and
  `<family>_dseed<n>` (data seed) run directories produced by `fraud-ae supervised --seed` /
  `--data-seed --ae-run runs/ae/ae_pooled_dseed<n>` and reports mean ± sample std, min–max and
  whether every run clears 85 %; the base run belongs to both groups. Data-seed runs use the
  legit-only AE of their own split, so `neg_ae` never sees rows it later scores.
* **Evasion probe.** For the frauds the legit-only pooled AE detects, projected gradient descent
  (Adam, `--evasion-steps` = 200 per start, step `max(0.05, ε / 50)` so that the boundary of
  every ball is reachable within the step budget) minimises the MSE score of `x + δ` inside the
  L2 ball ‖δ‖₂ ≤ ε from two starts – δ = 0 and the projected straight line towards the legit
  mean x = 0 – keeping the best iterate per fraud; budgets are the fixed grid 0.1 … 24 in
  standardised feature units. (With a fixed step the probe evaded fewer frauds at ε = 24 than
  the plain shrink towards the mean; 600 steps now change nothing, so the numbers are converged.)
  Reported: the share of detected frauds pushed below the threshold per budget, the median
  minimal budget across frauds (budget-grid resolution), the IQR when defined, the frauds never
  evaded at the largest budget, and the features that move at the smallest budget evading half
  of the frauds. It is a white-box upper bound on attacker power: V1–V28 are PCA components of
  undisclosed raw features that an attacker cannot set directly, and the probe ignores feasibility
  (amount must stay positive, the hour must stay on the unit circle). The supervised models are
  not probed (gradient boosting is not differentiable; the MLP would be, but is not a winner).

### Measurement protocol v2 (Phase 7)
* **Pooled frauds.** `data.fraud_val_fraction = 0` puts every fraud into the test split;
  validation holds legitimate rows only. Nothing else changes: the quantile threshold, the
  calibration and the early stopping never read a fraud label, so the pooled protocol is
  leakage-free by the same argument as v1 and measures recall on 473 instead of 237 frauds
  (`ThresholdResult.val_recall = None`, shown as `n/a`). With the same `data.seed` the legit
  split is identical to v1, so `runs/ae/ae_pooled` re-trains to a byte-identical `runs/ae/ae_base`
  checkpoint – only the measurement differs. `youden` / `max_f1` are unavailable by design.
* **Repeated legit splits.** `--data-seed N` overrides `data.seed` and appends `_dseed<N>` to
  `data.processed_dir` (`prepare` writes there, `train` / `baselines` read there). The override
  changes the config, so the run snapshot is the *effective* config (ADR 17), and `threshold` /
  `evaluate` need no flag because they read the snapshot (ADR 13). The train seed is left
  unchanged so that `_dseed` families isolate split variance from initialisation variance;
  `compare` groups `_seed<n>` and `_dseed<n>` families alike.
* **Literature row.** `configs/v2/v2_literature.toml` keeps the 1 081 duplicates and puts all 492
  frauds into test – the protocol most published numbers use. It is a comparability row only
  (duplicates can sit in train and test), never a candidate.
* **Diagnosis** (`fraud-ae diagnose --run R --against B…`). Missed = test frauds with
  `score ≤ threshold`. Raw rows are recovered through `data_report.json["config"]`
  (`raw_csv`, `drop_duplicates`) and `idx_test`, so amount and hour are exact for every split
  variant. Per group (legit / detected / missed): score median, percentile among legit scores,
  amount, night share, hour histogram; the five raw features with the largest
  |mean(detected) − mean(legit)| / std(legit) with the three group means. For each `--against`
  run on the same test split (checked through `y`): how many of R's missed frauds it alarms on
  at its own threshold and at the oracle FPR; Jaccard matrix of the missed sets; ensemble upper
  bounds – union at own thresholds (FPR adds up), union at per-run oracle thresholds, and
  rank-average fusion at the oracle FPR. The bounds are oracle numbers (thresholds set on test
  legit scores) and are read as ceilings, not as results.
* **Protocol table.** `scripts/v2/run_v2_protocol.sh` → `results/v2/v2_protocol.md` through
  `fraud-ae compare --figure-prefix v2_protocol_`; the table shows the number of test frauds
  per run so that v1 (237), pooled (473) and literature (492) rows cannot be confused.

### Run-directory contract
```
runs/<name>/ config.toml  model.pt  history.csv  train_summary.json
             score_calibration.npz  scores_val.npz  scores_test.npz  threshold.json
             metrics.json  [diagnostics.json after fraud-ae diagnose]
             figures/{training_curves, score_histogram_val, roc_pr_test, recall_vs_fpr_test,
                      threshold_sweep_test, score_histogram_test, per_feature_residuals_test
                      [, missed_frauds]}.png
```
`config.toml` is a verbatim copy of the config the run was started from; when a CLI override
(`--epochs`, `--seed`, `--data-seed`) changed it, the file is instead the *effective* config with a header
naming the source file, so a run directory never claims settings it did not use.
Baselines write the same files (minus `model.pt`/`history.csv`) so one comparison routine works
for everything.

## 4. Architecture decision records

| ADR | Decision | Rationale |
|---|---|---|
| 1 | Python package + CLI; notebooks optional and logic-free | reproducible, testable, maps 1:1 onto the course phases |
| 2 | Threshold = val-legit quantile at 0.9 % | satisfies "FPR < 1 %" by construction, no label leakage, margin for sampling noise |
| 3 | Frauds split 50/50 val/test (`fraud_val_fraction`) | honest model comparison on val, untouched test; set to 0 to put all frauds in test |
| 4 | Dedupe before split | identical rows would otherwise sit in both train and test |
| 5 | `Time` → hour-of-day sin/cos, ablated | raw seconds over a 2-day window are a clock, not a feature |
| 6 | No BatchNorm by default | inference-time batch statistics distort per-sample anomaly scores |
| 7 | CPU-only torch via pinned uv index | no GPU on the machine; model is tiny |
| 8 | TOML configs via stdlib `tomllib`, frozen dataclasses | zero extra dependency on Python 3.11; immutable run config |
| 9 | Tests and `prepare --synthetic` share one generated 2 k-row frame (`synthetic.py`) | suite needs no 150 MB download and runs in seconds; the CLI path can be exercised end-to-end on any machine; synthetic outputs go to `data/processed/synthetic/` so real artifacts are never overwritten |
| 10 | Dataset sha256 pinned in every config, checked by `prepare` | a different CSV (re-download, partial extract) fails loudly instead of silently changing the numbers |
| 11 | Manual seeded mini-batching (`torch.randperm` + `Generator`) instead of `DataLoader` | tensors fit in memory; no worker processes, no shuffling non-determinism, one fewer moving part for the "same seed → same losses" exit criterion |
| 12 | `--synthetic` flag on `prepare`, `train` and `threshold` | every phase can be smoke-tested end-to-end in seconds on the 2 k-row generated set before touching the real data |
| 13 | `threshold` reads the run's `config.toml` snapshot, not `configs/*.toml` | scoring and threshold always refer to the model that was actually trained; variants are explicit CLI overrides recorded in `threshold.json` |
| 14 | Test scores are written in Phase 3 but test labels are first read in Phase 4 | one scoring pass per run; the "test set touched once" leakage control still holds because no metric is computed here |
| 15 | The criterion verdict uses the val-chosen threshold; the recall@FPR grid uses oracle thresholds on test legit | the verdict must reflect what a deployment would do (threshold fixed before seeing test data); the grid separates ranking quality from threshold-transfer error |
| 16 | Wilson intervals for every proportion plus a stratified bootstrap | 237 test frauds make a ±5 pp interval unavoidable; Wilson is closed-form and exact enough, the bootstrap also covers the re-derived threshold in recall@FPR |
| 17 | `config.toml` snapshot = effective config when CLI overrides are used | `--seed` / `--epochs` runs would otherwise carry a snapshot that contradicts `train_summary.json` |
| 18 | One run directory per experiment; ablations are configs + `scripts/ablations/run_ablations.sh`, not flags that mutate `runs/ae/ae_base` | every table row maps to one `metrics.json` produced by the same three commands; nothing in the base run is overwritten by a variant |
| 19 | Baselines reuse the AE's threshold rule, evaluator and run-directory contract | a like-for-like comparison: same splits, same 0.9 % val-legit quantile, same CIs; the comparison code has one code path |
| 20 | PCA score = mean squared reconstruction error (same units as AE `mse`) | PCA is the linear special case of the AE; identical scoring isolates the effect of non-linearity |
| 21 | Temporal split drops train-window frauds instead of moving them to val/test | moving them would evaluate on frauds older than the training data; dropping keeps "train on the past, test on the future" honest at the cost of fewer test frauds |
| 22 | `fraud-ae compare` replaces the Phase 4 `summarize_runs.py` script | one Markdown writer for ablations, baselines and the Phase 6 report tables; figures and seed statistics come from the same rows |
| 23 | The report is rendered from a template whose numbers are artifact references, and the rendered file is committed and tested against the artifacts | "every number traceable to a `metrics.json`" becomes a mechanical property instead of a reviewing effort; derived figures (differences, seed means) are computed at render time, never typed |
| 24 | v2 measurement: all frauds in test (`fraud_val_fraction = 0`), repeated legit splits via `--data-seed` recorded in the run snapshot | the threshold never reads a fraud label, so holding frauds back in val only halves the sample; a data seed is an override like `--seed`, so `threshold` / `evaluate` follow the snapshot and no second code path exists |
| 25 | Baseline run names take an explicit `--suffix` (default: the v1 rule) | the second protocol would otherwise overwrite `runs/baselines/baseline_*` silently – the same bug the temporal split hit in Phase 5 |
| 26 | `diagnose` recovers raw rows through `data_report.json` + `idx_test`, not by inverting the scaler | exact amount and hour for every split variant (incl. `time_feature = "drop"` and the synthetic CSV); ≈ 5 s on the real CSV is cheaper than a second artifact |
| 27 | Ensemble numbers in `diagnostics.json` are oracle upper bounds, not candidate results | union / rank fusion with thresholds set on test legit scores say what a combination *could* reach; a real ensemble would need its own val-legit threshold and a run directory |
| 28 | The VAE is a `model.kind` on the same trunk, trained by the same loop through `model.loss`, with a deterministic `forward` | one training loop, one checkpoint format, one early-stopping criterion (val-legit MSE of the reconstruction) for both models; the VAE-specific score is a `score.method`, so AE scores can be computed on a VAE run for comparison |
| 29 | `quantile_by_hour` normalises the stored scores instead of carrying several thresholds | the run-directory contract, `evaluate`, `compare` and the report assume one threshold; dividing by the segment quantile makes the segmented rule a plain `score > 1.0` while the raw thresholds stay in `threshold.json` |
| 30 | Phase 8 selection is executed by the script, not by a reader of the table | the pre-registered rule (pick on data seed 0, confirm on 1–4) is only credible if nothing is re-picked after seeing the confirmation seeds; encoding it in `run_v2_unsupervised.sh` removes the temptation |
| 31 | Out-of-fold scores are normalised by the per-fold val-legit threshold and stored with threshold 1.0 | one model per fold means five thresholds; dividing by them keeps the run-directory contract, the evaluator, `compare` and the report untouched and mirrors a deployment of five models on five traffic shares; the raw thresholds stay in `threshold.json` |
| 32 | Fold models are fitted on all training legit rows plus other-fold frauds; the legit val/test rows are folded too | legit rows never carry a label the method could leak, so sharing them across folds is safe; folding val/test legit rows gives every row exactly one out-of-fold score instead of an implicit five-model ensemble on legit traffic |
| 33 | Fine-tuned AEs (`neg_ae`, `sad_ae`) warm-start from the legit-only checkpoint instead of training from scratch | keeps the AE the central model (the legit-only detector plus a few labels, not a new architecture), is 20× cheaper, and makes the few-label curve a measurement of what the labels add to the existing detector |
| 34 | Hyper-parameters of every Phase 9 method are fixed in `configs/v2/v2_supervised.toml` | with the frauds both trained on and evaluated out-of-fold, any tuning on the pooled number would be test-set tuning; fixed settings plus the few-label curve are the honest version |
| 35 | The rolling threshold is re-estimated on the *previous* window, not on the window being scored | calibrating on the scored window would be an oracle threshold (the Phase 4 grid); the previous window is what a deployment has, and the one-window lag after a step change is part of the honest answer |
| 36 | Rolling-origin validation reuses the Phase 5 temporal split and recovers the train-window frauds from the raw CSV instead of adding a new split strategy | one chronological split for v1 and v2 keeps the drift numbers comparable (0.53 % FPR in Phase 5 vs the rolling fix here); the supervised models need the 342 training-window frauds the legit-only split rightly dropped |
| 37 | The evasion probe is white-box PGD on the legit-only AE only, with budgets in standardised units | it measures the worst case the report's threat model discusses; the feasibility caveats (PCA-obfuscated features, positive amounts) are stated rather than modelled, and the non-differentiable winner is left out instead of probed with a weaker black-box attack |

## 5. Threat model and limitations (to be expanded in the report)
* Adversary: executes unauthorized transactions that break the card-holder's usual pattern.
  The AE models "usual" as low reconstruction error on the legitimate manifold.
* The features V1–V28 are PCA-obfuscated and there is no account identifier, so per-account
  velocity/limit features cannot be built; the detector is a **point-anomaly** detector.
* Adversarial evasion (crafting transactions with low reconstruction error) is discussed, not
  implemented.
* A random split is the literature-comparable protocol; a temporal split (train on earlier
  transactions) is run as an ablation because it better reflects concept drift in production.
* v2: the pooled protocol evaluates each fraud once per method; the v1 val/test halves were two
  draws of the same detector and their 7 pp gap is sampling variance, not a property of the
  model. Pooled numbers are therefore reported next to the v1 numbers, never mixed with them.
* v2: adversarial evasion is now measured (Phase 10) as a white-box L2 budget on the legit-only
  AE; the supervised winner's robustness is covered by rolling-origin validation and variance,
  not by an evasion probe.
