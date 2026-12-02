# Changelog – Project 12 (Autoencoder fraud detection)

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow the project phases in
`docs/en/ROADMAP.md`. Dates are the dates of the work sessions.

## [Unreleased]

### Changed
- Repository layout regrouped (no behaviour change; every rendered number is identical):
  docs → `docs/{en,pl}` (+ `docs/assignment.md`, formerly `tmp.md`); `configs/{ablations,v2}/`,
  `scripts/{ablations,v2}/`, `results/{v1,v2}/`; `data/processed/<variant>/` (base = former
  `data/processed`); `runs/{ae,baselines,supervised}/<run>`; `src/fraud_ae` split into
  `dataset/`, `models/`, `scoring/`, `evaluation/`, `reporting/`. `scripts/migrate_layout.py`
  moves existing gitignored artifacts and rewrites the paths stored in them. Entries below keep
  the paths of their time.

Nothing else planned – Roadmap v1 and v2 are complete (milestone M6).

## [2.0.0] – 2026-11-10 – Roadmap v2 Phase 11: report v2 (milestone M6)

### Added
- `report/report_template.md` → `report/report.md`: Sections 6.8 (pooled-fraud protocol,
  repeated legit splits, literature row, missed-fraud diagnosis), 6.9 (legit-only ceiling:
  pre-registered candidates and confirmation), 6.10 (labels inside the model: eight methods
  out-of-fold, few-label curve, what the AE adds) and 6.11 (rolling threshold, variance of the
  winners, evasion probe); Figures 11–15; references 9–10 (Deep SAD, PGD).
- Project summary table as the Phase 11 outcome in `ROADMAP.md`; README Phase 11 section.

### Changed
- Report abstract, discussion ("what labels buy, and what the AE buys", literature row),
  limitations (drift and evasion are now measured numbers), conclusions (seven points ending in
  a deployment recommendation) and reproducibility (v2 scripts, artifact map) rewritten; the v1
  Sections 1–6.7 are unchanged.
- Report placeholders may reference tracked `results/*.json` in addition to `runs/` and
  `data/processed*` (`tests/test_report.py`); version 2.0.0.

### Results (as rendered in the report)
- Legit-only AE: 77.2 % (v1 split) / 80.8 % [77.0 %, 84.1 %] (all 473 frauds) at FPR < 1 %,
  ceiling ≈ 80–82 %. With labels, out-of-fold: gradient boosting 89.2 % [86.1 %, 91.7 %], the
  AE with a margin loss 87.3 % – criterion met. Rolling threshold required (fixed: 2.20 % FPR
  for the classifier; rolling: 1.05 %); 85.4 % recall on the 123 later frauds; all 22 seed /
  split runs ≥ 85 %; evasion median L2 budget 12.

## [1.4.0] – 2026-11-09 – Roadmap v2 Phase 10: robustness and deployment realism

### Added
- `fraud_ae.robustness`: `temporal_frame` (rebuilds the scaled temporal-split frame including
  the train-window frauds from the data report), `window_ids` / `rolling_evaluation`
  (rolling-origin windows of equal legit count; fixed, rolling-legit and label-free rolling-all
  thresholds; per-window and pooled FPR / recall with Wilson intervals), `variance_groups` /
  `variance_summary` (model-seed and data-seed families of run directories), `evasion_probe`
  (white-box PGD on the legit-only AE inside an L2 ball: budget-scaled Adam step, two starts,
  best iterate; minimal budgets with quartiles, never-evaded count, moving features),
  `run_robustness`, `robustness_markdown`, `write_robustness`.
- `plots.rolling_fpr` (FPR per window and model with the target band) and `plots.evasion`
  (evaded share vs budget, moving features).
- CLI `fraud-ae robustness --config [--temporal-config] [--temporal-ae-run] [--ae-run]
  [--variance-runs …] [--windows] [--evasion-steps] [--out] [--figures-dir] [--synthetic]`;
  `fraud-ae supervised` / `semi` take `--seed` (overrides `train.seed`, recorded in the
  snapshot).
- `scripts/run_v2_robustness.sh` (model seeds 0–3 and data seeds 0–4 of `hgb` / `neg_ae`, then
  the report); tracked `results/v2_robustness.md`, `results/v2_robustness.json`,
  `report/figures/{v2_rolling_fpr,v2_evasion}.png`.
- Tests `tests/test_robustness.py` (6: window ids incl. the `n_windows < 2` guard, deterministic
  rolling-threshold recovery after a drift step, variance groups / summary with suffix and
  target, evasion probe monotone in the budget with finite quartiles and restored
  `requires_grad`, temporal frame, CLI end-to-end); suite 147 → 153.

### Changed
- Version 1.4.0; ARCHITECTURE: Phase 10 data flow, `robustness.py` row, "Robustness" section,
  ADRs 35–37, threat-model bullet; ROADMAP: Phase 10 ✅ with outcome and the restated G10
  target; README: Phase 10 commands, layout, status, section.

### Fixed (independent code review of the diff, before the final run)
- Evasion quartiles are `n/a` when the quantile falls among never-evaded frauds (were computed
  over infinities); `share_of_l2` uses the mean squared δ; the probe restores the model's
  `requires_grad` flags.
- `window_ids` rejects `n_windows < 2`; the FPR band and the recall target come from the config;
  variance groups with fewer than two runs are reported without a std; the JSON writer creates
  its directory; the markdown handles an undefined median and an empty model dict.
- Evasion probe (found on the first real results): the Adam step scales with the budget
  (`max(lr, ε / 50)`) and every budget is also started from the straight-line shrink towards the
  legit mean – with a fixed step the probe evaded fewer frauds at budget 24 than the plain
  shrink; the results are now unchanged by 600 steps.

### Results (real data)
- Rolling threshold (temporal split, 8 windows, 123 future frauds): fixed threshold → mean FPR
  0.71 % (AE) / **2.20 %** (`hgb`) / 1.00 % (`neg_ae`); re-estimated on the previous window's
  legit rows → 0.85 % / 1.05 % / 0.88 %, 4 / 7 windows inside [0.8 %, 1.0 %] for each model
  (binomial noise on 14 k rows allows ≈ 80 %); recall on the future frauds 77.2 % / 85.4 % /
  85.4 %.
- Variance: `hgb` 89.2 % ± 0.0 % over 5 model seeds (deterministic estimator) and 88.8 % ± 0.3 %
  over 6 legit splits; `neg_ae` 87.4 % ± 0.4 % and 87.2 % ± 0.6 %; all 22 runs ≥ 85 % at
  FPR < 1 %.
- Evasion of the legit-only AE: median minimal L2 budget 12 (median fraud norm 20.3); 1.6 % of
  the detected frauds evade within 1 unit, 26 % not within 24; V17, V14 and V12 move most.

## [1.3.0] – 2026-10-31 – Roadmap v2 Phase 9: labels inside the model (milestone M5)

### Added
- `fraud_ae.supervised`: fixed fraud folds (`make_folds`, `folds.json`), out-of-fold protocol
  with per-fold val-legit quantile thresholds and threshold-normalised scores (`run_oof`,
  strategy `quantile_oof`), methods `logreg`, `hgb`, `hgb_under`, `mlp` (PyTorch, balanced
  mini-batches), `hybrid_logreg` / `hybrid_hgb` on `[x, residual, AE score]`
  (`hybrid_features`), run-directory writer with `few_label.json`, `few_label_markdown`,
  `needs_ae`.
- `fraud_ae.semi`: `finetune` of the legit-only AE with a margin loss (`neg_ae`) or a Deep-SAD
  latent term (`sad_ae`, ε = 0.01, divergence guard), `semi_scores`.
- `[supervised]` config section (`SupervisedConfig`, validated) and
  `configs/v2_supervised.toml`; CLI `fraud-ae supervised` / `fraud-ae semi [--methods]
  [--budgets] [--ae-run] [--suffix] [--data-seed] [--synthetic]` and `fraud-ae few-label
  --runs … [--out] [--figure] [--reference]`; `plots.few_label_curve` with a fixed eight-colour
  series palette.
- `scripts/run_v2_supervised.sh`; tracked `results/v2_supervised.md` (9 runs),
  `results/v2_few_label.md`, `report/figures/{v2_few_label,v2_sup_comparison_recall}.png`.
- Tests `tests/test_supervised.py` (9: fold coverage / balance / determinism, no fraud trained
  on and evaluated in the same fold, identical fraud folds across data seeds, hybrid features
  and every classifier, fine-tuned AEs, out-of-fold assembly with per-fold thresholds and
  seeded sub-sampling, run-directory contract + few-label skip rule, config validation, CLI
  end-to-end incl. the same-split AE check and the `semi` method restriction); suite 138 → 147.

### Changed
- `compare` labels out-of-fold runs (`<method> (oof)`).
- Version 1.3.0; ARCHITECTURE: data flow, `supervised.py` / `semi.py` rows, "Supervised
  protocol" section, ADRs 31–34; ROADMAP: Phase 9 ✅ with outcome, M5 reached; README: v2
  outcome line, Phase 9 section.

### Fixed (independent code review of the diff, before the final run)
- Few-label budgets are skipped against the smallest fold's label count (was fold 0's).
- `fraud-ae semi --methods` only accepts the fine-tuned AE methods.
- Deep-SAD push-away term bounded (ε = 0.01); a non-finite loss stops fine-tuning and is
  recorded; non-finite scores raise a clear error instead of an assertion.
- MLP and fine-tuning loops drop the last partial legit batch; MLP probabilities in float64;
  validation rows scored once per fold; a warning when a fold's val FPR is far from the target.

### Results (real data, pooled split, 473 frauds out-of-fold, all labels)
- `hybrid_hgb` 89.6 % [86.6 %, 92.1 %] at FPR 0.886 %, `hgb` 89.2 % [86.1 %, 91.7 %] at
  0.909 %, `logreg` 88.8 %, `hgb_under` 88.4 %, `hybrid_logreg` 88.2 %, `neg_ae` 87.3 %
  [84.0 %, 90.0 %] at 0.941 %, `mlp` 86.9 %, `sad_ae` 86.7 %; legit-only AE 80.8 %. Criterion
  met by every method – milestone M5. Few-label: 25 labels per fold → best 83.9 %
  (`hgb_under`), 50 → 86.0 %, 100 → 87.1 %; the AE as a feature adds +0.4 pp to HGB and costs
  logistic regression 0.6–4 pp.

## [1.2.0] – 2026-10-31 – Roadmap v2 Phase 8: unsupervised ceiling

### Added
- `model.kind = "vae"`: `VariationalAutoencoder` (Gaussian encoder/decoder heads on the AE
  trunk, log-variances clamped, negative-ELBO objective, deterministic `forward`,
  `reconstruction_nll`); `Autoencoder.loss`; the training loop calls `model.loss(xb, gen)` and
  records `model_kind` / `objective` in `train_summary.json`.
- Score methods `recon_prob` (reconstruction probability, `score.n_samples`, seeded draws),
  `latent_nll` (GMM on val-legit encoder codes, `score.gmm_components`) and `latent_gmm`
  (z(log MSE) + z(latent NLL)); `scoring.codes`, `fit_latent_gmm`, `gmm_nll`,
  `reconstruction_probability`; `ScoreCalibration` gains the mixture parameters and the
  standardisation statistics (saved only when present).
- Threshold strategy `quantile_by_hour` (`threshold.night_hours`): per-segment legit quantiles,
  segment-normalised scores, common threshold 1.0, raw thresholds in `threshold.json["segments"]`;
  `threshold.hour_segmented_threshold`, `is_night`, `normalize_by_segment`;
  `data.hours_from_features` (hour of day from the scaled sin/cos inputs).
- Configs `v2_unsup_{train80,vae,latent_gmm4,latent_gmm8,latent_nll,by_hour}.toml`;
  `scripts/run_v2_unsupervised.sh` (candidates on data seed 0, mechanical pre-registered
  selection, confirmation on data seeds 1–4, table); `results/v2_unsupervised.md` (16 runs);
  `report/figures/v2_unsup_{comparison_recall,seed_variance}.png`.
- Config validation: `recon_prob` needs `kind = "vae"`, `quantile_by_hour` needs the hour
  features, positive `n_samples` / `gmm_components`, `night_hours` within [0, 24].
- Tests: VAE shapes / seeded NLL / loss interface, `gmm_nll` ≡ sklearn, latent calibration and
  round trip, `recon_prob` seeding, trained VAE separates synthetic frauds, hour-segmented
  threshold per-segment FPR and JSON round trip, `hours_from_features`, invalid config combos,
  two CLI end-to-end tests (by-hour, VAE + latent); suite 122 → 138.

### Changed
- `fraud-ae threshold --method / --strategy` accept the new values; `compare` labels VAE runs
  and `+hour` thresholds; `history.csv` `train_mse` holds the training objective (MSE or
  −ELBO), `val_legit_mse` stays the MSE of the deterministic reconstruction.
- Version 1.2.0; ARCHITECTURE: VAE, scoring and threshold sections, "Unsupervised ceiling"
  section, ADRs 28–30; ROADMAP: Phase 8 ✅ with outcome; README: Phase 8 section.

### Results (real data, pooled protocol, 473 test frauds)
- Data seed 0: `train80` 81.0 % at FPR 0.76 %, `by_hour` 79.9 %, `vae` 79.3 %, `latent_gmm8` /
  `latent_gmm4` 55.0 % / 51.6 %, `latent_nll` 9.9 %; base AE 79.7 %. Selected `train80`;
  confirmation on seeds 1–4: 82.5 / 80.3 / 80.3 / 81.2 % vs base 79.7 / 80.5 / 82.0 / 81.8 % →
  81.1 % ± 0.9 % vs 80.8 % ± 1.1 % (paired +0.3 pp). No run meets the criterion; gate G8 →
  Phase 9 with the plain-MSE AE.

## [1.1.0] – 2026-10-29 – Roadmap v2 Phase 7: measurement protocol and diagnosis (milestone M4)

### Added
- `configs/v2_pooled.toml` (pooled-fraud protocol: `fraud_val_fraction = 0`, all 473 frauds in
  test, validation legit-only) and `configs/v2_literature.toml` (no dedupe, 492 frauds in test;
  comparability row).
- `--data-seed N` on `prepare` / `train` / `baselines` / `all`: overrides `data.seed`, uses
  `<processed_dir>_dseed<N>`, is recorded in the run's effective `config.toml` so `threshold` /
  `evaluate` follow it without a flag; EDA figures of a re-drawn split stay in the processed
  directory.
- `fraud-ae baselines --suffix` (explicit run-name suffix; default unchanged) and
  `fraud-ae compare --figure-prefix`; comparison table gains "Data seed" and "Test frauds"
  columns, `n/a` for runs without validation frauds, and `_dseed<n>` families in the
  seed-variance table and figure.
- `fraud_ae.diagnose` + `fraud-ae diagnose --run R [--against B…] [--fpr]`: missed/detected
  masks, percentile among legit scores, per-group profile (score, amount, hour, night share),
  most separating raw features with group means, Jaccard overlap of missed sets, "caught by
  other detector" counts, ensemble upper bounds (union at own thresholds, union at oracle
  thresholds, rank-average fusion); writes `diagnostics.json` and `figures/missed_frauds.png`
  (new figure `plots.missed_frauds`, third colour for missed frauds).
- `scripts/run_v2_protocol.sh` (6 splits, 6 AE runs, pooled baselines, diagnosis, table);
  `results/v2_protocol.md` (11 runs); `report/figures/{v2_protocol_comparison_recall,
  v2_protocol_seed_variance, missed_frauds_ae_pooled}.png`.
- Tests: `tests/test_diagnose.py` (8), Phase 7 CLI tests (data seed recorded and followed,
  pooled protocol end-to-end, baseline suffix + compare prefix, two data seeds → same frauds),
  data-seed family / `None` val recall in the comparison; suite 109 → 122.

### Changed
- `scripts/run_ablations.sh` passes the explicit v1 run list to `compare`, so
  `results/comparison.md` keeps its 21 v1 rows next to the v2 runs.
- `.gitignore`: one rule `data/processed_*/` for every non-default processed directory.
- Version 1.1.0; ARCHITECTURE: data flow, `diagnose.py` row, "Measurement protocol v2"
  section, ADRs 24–27; ROADMAP: Phase 7 ✅ with outcome, M4 reached; README: Phase 7 section.

### Results (real data, `runs/ae_pooled` = byte-identical checkpoint to `runs/ae_base`)
- Pooled recall 80.8 % [77.0 %, 84.1 %] at FPR 0.955 % (382 of 473, needs 403): criterion
  not met; five legit splits 80.5 % ± 1.0 % (79.7–82.0 %, FPR 0.87–1.01 %); literature protocol
  82.3 % [78.7 %, 85.4 %] at 0.865 %; pooled baselines PCA k = 15 / 10 / 5 73.2 / 61.5 /
  60.5 %, Isolation Forest 57.5 %.
- Diagnosis: 91 missed frauds at the 84th legit-score percentile, small amounts, spread over
  the day, ≈ 0 on V17 / V14 / V12 / V10 / V16 where detected frauds sit at −5 to −8; other
  detectors catch 1–7 of them; union of four detectors 82.5 % at 1.77 % FPR, rank fusion
  79.1 % at 1.00 %. Gate G7 → Phase 8.

## [1.0.0] – 2026-10-27 – Phase 6: hardening and report (milestone M3)

### Added
- `fraud_ae.report`: placeholder engine (`${path:key.path}` refs into `metrics.json`,
  `threshold.json`, `train_summary.json`, `data_report.json`; `+ - * /`, `mean/std/min/max`
  via an `ast` whitelist; formats `pct0..3`, `pp1`, `f0..4`, `int`, `verdict`, `str`),
  `render`, `render_report`, `references`; CLI `fraud-ae report [--template] [--out]`.
- `report/report_template.md` (source of truth, ≈ 310 artifact references) and the rendered
  `report/report.md`: abstract, threat model and criterion consequences, data and leakage
  controls, model and training, scoring and threshold, evaluation protocol, results (primary
  verdict, ranking analysis, ablations, seed variance, baselines, temporal split, per-feature
  residuals), discussion, limitations, conclusions, reproducibility, references; 10 figures.
- `scripts/check.sh` (format check, lint, tests, version); `scripts/run_ablations.sh` now
  copies the base-run figures and renders the report at the end.
- Tests: `tests/test_report.py` (7: formats, expressions, error collection, file output, CLI
  failure path, static template check, committed report ≡ fresh render when runs exist); suite
  109 tests.

### Changed
- README: outcome summary and report link at the top, reproduction recipe, Phase 6 section,
  status "all six phases done". ROADMAP Phase 6 outcome; ARCHITECTURE report section and ADR 23.
- Version 0.5.0 → 1.0.0.

## [0.5.0] – 2026-10-27 – Phase 5: baselines and ablations

### Added
- `fraud_ae.baselines`: `fit_pca` / `pca_reconstruction_error` / `pca_scores` (k ∈ {5, 10, 15},
  same MSE units as the AE), `fit_iforest` / `iforest_scores` (200 trees, seeded),
  `run_baselines` writing the AE run-directory contract (minus `model.pt` / `history.csv`)
  with the same val-legit quantile threshold and evaluator; `comparison_rows`,
  `seed_families`, `comparison_markdown`, `write_comparison` → `results/comparison.md`.
- `plots.baseline_comparison` (bars with Wilson whiskers, oracle recall@1 % FPR markers) and
  `plots.seed_variance` (box + points per seed family).
- CLI: `fraud-ae baselines --config <toml> [--synthetic]` (run names carry `_temporal` /
  `_synthetic`), `fraud-ae compare [--runs …] [--out] [--figures-dir]`.
- Temporal split: `data.split = "temporal"` (`data.temporal_split_indices`; frauds in the
  training window are dropped and counted in `data_report.json` together with the time
  windows); configs `ablation_temporal.toml` (own `data/processed_temporal`) and
  `ablation_batchnorm.toml`.
- `scripts/run_ablations.sh` now also runs BatchNorm, temporal, both baseline sets and the
  comparison.
- Tests: `tests/test_baselines.py` (8), three temporal-split tests in `tests/test_data.py`, a
  baselines + compare CLI test; suite 102 tests.
- Real results (`results/comparison.md`, 21 runs): random split PCA k = 5 / 10 / 15 → 58.6 % /
  59.9 % / 70.0 %, Isolation Forest 56.1 %, AE 77.2 %; BatchNorm 75.9 % at FPR 1.001 %;
  temporal split AE 73.0 % (oracle 79.7 %) vs PCA k = 15 60.8 %; seed variance 76.5 % ± 0.6 %.
  Figures `report/figures/{comparison_recall,seed_variance}.png`. ADRs 19–22.

### Changed
- `train.snapshot_config` is public (used by the baselines).
- `scripts/summarize_runs.py` removed; `fraud-ae compare` writes the tables instead
  (`results/ablations_phase4.md` is kept as the Phase 4 record).
- `.gitignore`: `data/processed_temporal/`.
- Version 0.4.0 → 0.5.0.

## [0.4.0] – 2026-10-27 – Phase 4: evaluation and decision gate (milestone M2)

### Added
- `fraud_ae.evaluate`: `wilson_interval`, `threshold_for_fpr` / `recall_at_fpr` (oracle
  operating points on test legit), `confusion_at_threshold`, `rates_from_confusion`,
  `bootstrap_ci` (stratified, seeded), `evaluate` → `metrics.json` with ROC-AUC, PR-AUC,
  recall@FPR grid, confusion matrix and rates at the val-chosen threshold, Wilson and bootstrap
  CIs, `criterion` (`fp_allowed`, `tp_required`) and `meets_target`; `per_feature_summary`;
  `save_metrics` / `load_metrics`.
- `plots`: `roc_pr_curves` (log FPR axis), `recall_vs_fpr` (criterion region + operating point),
  `threshold_sweep`, `per_feature_residuals`.
- CLI: `fraud-ae evaluate --run <dir> [--synthetic]` (first and only reader of test labels),
  `train --seed`, `all --synthetic`; `fraud-ae all` now runs phases 1–4.
- `train` rejects processed splits whose feature count disagrees with the config.
- Configs `ablation_score_standardized.toml`, `ablation_score_mahalanobis.toml`;
  `ablation_no_time.toml` now uses its own `data/processed_no_time`.
- `scripts/run_ablations.sh` (decision-gate runs through the CLI) and
  `scripts/summarize_runs.py` → `results/ablations_phase4.md` (tracked).
- Tests: `tests/test_evaluate.py` (17, the two Phase 4 xfails flipped to pass), four CLI tests
  (evaluate end-to-end, missing threshold → exit 1, `all --synthetic`, feature-count guard).
- Real results: `runs/ae_base` test recall 77.2 % [71.5 %, 82.1 %] at FPR 0.955 %, criterion
  not met; 11 gate runs at 75.9–78.5 %. Figures `report/figures/*_test_ae_base.png`.
  ADRs 15–18 in `ARCHITECTURE.md`.

### Changed
- `config.toml` run snapshot is the *effective* config (with a header) when `--epochs` /
  `--seed` overrides were used, instead of a verbatim copy that contradicts the run.
- `.gitignore`: `data/processed_no_time/`.
- Version 0.3.0 → 0.4.0.

## [0.3.0] – 2026-10-27 – Phase 3: scoring and threshold

### Added
- `fraud_ae.scoring`: `residuals`, `calibrate` (val-legit residual mean / std / population
  covariance with ridge), `score` with `mse` / `standardized` / `mahalanobis`,
  `score_calibration.npz` and `scores_{val,test}.npz` I/O.
- `fraud_ae.threshold`: `quantile_threshold` (primary, val-legit only), `youden_threshold`,
  `max_f1_threshold` (semi-supervised, comparison only), `choose_threshold` → `ThresholdResult`
  (now also records score method and val class counts), `threshold.json` I/O.
- `plots.score_histogram`: log-score densities per class with the threshold, legit FPR and recall.
- CLI: `fraud-ae threshold --run <dir> [--method] [--strategy] [--target-fpr] [--synthetic]`;
  reads the run's `config.toml` snapshot; `fraud-ae all` now runs phases 1–3.
- Tests: `tests/test_scoring.py` (11) and `tests/test_threshold.py` (10, the Phase 3 xfail
  flipped to pass), two CLI end-to-end tests; `synthetic_splits` fixture moved to `conftest.py`.
- Real run `runs/ae_base`: `mse` + quantile → threshold 1.862, val FPR 0.900 %, val recall
  84.3 %; `standardized` 84.7 %, `mahalanobis` 85.2 % at the same val FPR. Figure copied to
  `report/figures/score_histogram_val_ae_base.png`. ADRs 13–14 in `ARCHITECTURE.md`.

### Changed
- CLI exits with code 1 (not a traceback) on missing run artifacts or invalid overrides.
- Version 0.2.0 → 0.3.0.

## [0.2.0] – 2026-10-26 – Phase 2: training

### Added
- `fraud_ae.train`: `seed_everything` (random/numpy/torch + deterministic algorithms), manual
  seeded mini-batching, Adam + `ReduceLROnPlateau`, `EarlyStopping` on val-legit MSE, best
  checkpoint `model.pt`, `history.csv`, `train_summary.json`, verbatim `config.toml` snapshot,
  `load_model` / `load_history` / `load_summary`, `mse_per_sample`.
- `plots.training_curves`: train vs val-legit MSE (log scale) with the best epoch marked and the
  learning-rate schedule in a lower panel.
- CLI: `fraud-ae train --run <dir> [--synthetic] [--epochs N]` with a one-line summary.
- `tests/test_train.py` (11 tests): early-stopping logic, run-directory artifacts, checkpoint
  round-trip, convergence, fraud-vs-legit reconstruction gap on the synthetic split, identical
  losses and weights for the same seed, early-stop trigger, shape validation; two CLI
  end-to-end tests.
- First real run `runs/ae_base` (milestone M1): val-legit MSE 0.770 → 0.420 in 100 epochs / 31 s;
  figure copied to `report/figures/training_curves_ae_base.png`.
- `report/CHANGELOG.md` (this file); ADRs 11–12 in `ARCHITECTURE.md`.

### Changed
- `.gitignore`: editor/OS block added; comment on the `*_log.md` rule (it does not affect the
  already-tracked `report/prompt_log.md`).
- Version 0.1.0 → 0.2.0 (`pyproject.toml`, `fraud_ae.__version__`, `uv.lock`).

## [0.1.0] – 2026-10-26 – Phase 1: data

### Added
- `fraud_ae.data`: zip extraction, sha256 pin check, schema check, duplicate removal before the
  split, `log1p(Amount)`, hour-of-day sin/cos, seeded legit-only split (60/20/20, frauds 50/50
  val/test), train-only `StandardScaler`, artifacts `splits.npz` / `scaler.joblib` /
  `feature_names.json` / `data_report.json`, `split_table_markdown`.
- `fraud_ae.synthetic`: 2 050-row creditcard-like frame shared by the tests and
  `fraud-ae prepare --synthetic` (writes to `data/processed_synthetic/`).
- EDA figures (`plots.eda_*`): class ratio, amount distribution per class, traffic and fraud
  rate by hour → `report/figures/eda_*.png`.
- `tests/test_data.py` (19 tests): split invariants, leakage controls, determinism, artifact
  round-trip, checksum and schema errors.
- Real dataset processed: 1 081 duplicates dropped, 473 frauds, split 169 952 / 56 887 / 56 887;
  CSV sha256 pinned in all configs.

### Changed
- `cli.py` resolves paths against the current working directory at call time; config and data
  errors exit with code 1.
- README, ROADMAP and ARCHITECTURE updated with the observed numbers (criterion now ≤ 566 false
  alarms and ≥ 202 of 237 test frauds).

## [0.0.1] – 2026-10-25 – Phase 0: scaffold

### Added
- Package layout `src/fraud_ae/` with module stubs, `uv` project with CPU-only torch index,
  TOML configs (`base` + ablations) parsed into frozen dataclasses with validation, `fraud-ae`
  CLI skeleton, pytest suite on a synthetic frame, `ROADMAP.md`, `ARCHITECTURE.md`,
  `report/prompt_log.md`.
