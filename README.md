# Project 12 – Fraud Detection in Bank Transactions with a Deep Autoencoder

ZTKIK course project. A PyTorch autoencoder is trained **only on legitimate** credit-card
transactions; a transaction is flagged as fraud when its reconstruction error (MSE) exceeds a
threshold chosen on legitimate validation data. Success criterion from the abstract:
**recall ≥ 85 % at false-positive rate < 1 %** on a held-out test set.

* **Report: `report/report.md`** (rendered from `report/report_template.md` by `fraud-ae report`;
  every number comes from a JSON artifact) · Abstract: `docs/assignment.md` · Roadmap: `docs/en/ROADMAP.md` ·
  Design and decisions: `docs/en/ARCHITECTURE.md` · Changelog: `report/CHANGELOG.md` · Prompt log:
  `report/prompt_log.md`
* **Outcome in one line (v1, legit-only AE):** test recall **77.2 %** [71.5 %, 82.1 %] at FPR
  0.955 % – the FPR half of the criterion holds, the 85 % recall half does not, for the base
  model and all eleven variants; the AE still beats PCA (70.0 % at best) and Isolation Forest
  (56.1 %) at the same FPR. Measured on all 473 frauds (Roadmap v2): **80.8 %** [77.0 %, 84.1 %].
* **Outcome in one line (v2, labels inside the model):** with the labelled frauds used
  out-of-fold (5 folds), every method clears the criterion – gradient boosting **89.2 %**
  [86.1 %, 91.7 %] at FPR 0.91 %, the autoencoder itself with a margin loss **87.3 %**
  [84.0 %, 90.0 %] at 0.94 %; the AE as an extra feature adds nothing measurable; 25 labels per
  fold buy 1–3 pp, about 50 are needed to reach 85 % (milestone M5, Phase 9).
* Dataset: Kaggle *Credit Card Fraud Detection* (ULB MLG), 284 807 transactions, 492 frauds
  (283 726 / 473 after dropping 1 081 exact duplicates). Place the Kaggle zip at `dataset.zip`
  (git-ignored); `fraud-ae prepare` extracts it and verifies the CSV's sha256 pinned in the configs.

## Setup (CPU only, Python 3.11, [uv](https://docs.astral.sh/uv/))

```bash
uv sync --group dev          # creates .venv with the CPU torch wheel
uv run fraud-ae --help
uv run pytest                # unit tests use a synthetic dataset, no download needed
uv run ruff check src tests
scripts/check.sh             # format check + lint + tests + version (the hardening gate)
```

## Running the four project phases

```bash
uv run fraud-ae prepare   --config configs/base.toml                      # 1. preprocessing
uv run fraud-ae prepare   --config configs/base.toml --synthetic          #    same pipeline on a 2 k-row generated set
uv run fraud-ae train     --config configs/base.toml --run runs/ae/ae_base   # 2. train AE on legit rows (~30 s CPU)
uv run fraud-ae train     --config configs/base.toml --run runs/ae/ae_synthetic --synthetic --epochs 5   # smoke run
uv run fraud-ae threshold --run runs/ae/ae_base                              # 3. score val/test, threshold = val-legit quantile
uv run fraud-ae threshold --run runs/ae/ae_base --method mahalanobis --strategy youden   # variants (val only)
uv run fraud-ae evaluate  --run runs/ae/ae_base                              # 4. test-set metrics + CIs, meets_target, figures
uv run fraud-ae baselines --config configs/base.toml                      # 5. PCA k=5/10/15 + Isolation Forest → runs/baselines/baseline_*
uv run fraud-ae compare   --out results/v1/comparison.md --figures-dir report/figures   #    table + figures from runs/*/metrics.json
uv run fraud-ae report                                                    # 6./11. render report/report.md (v1 + v2 sections) from the artifacts
uv run fraud-ae all       --config configs/base.toml --run runs/ae/ae_base   # phases 1-4 (--synthetic for the toy set)
scripts/ablations/run_ablations.sh                                                  # every AE variant + baselines + comparison + report (≈ 10 min)

# Roadmap v2, Phase 7 – pooled-fraud protocol (all 473 frauds in test), repeated splits, diagnosis
uv run fraud-ae all       --config configs/v2/v2_pooled.toml --run runs/ae/ae_pooled                 # same model, measured on 473 frauds
uv run fraud-ae prepare   --config configs/v2/v2_pooled.toml --data-seed 0                        # re-drawn legit split → data/processed/pooled_dseed0
uv run fraud-ae train     --config configs/v2/v2_pooled.toml --run runs/ae/ae_pooled_dseed0 --data-seed 0   # threshold/evaluate follow the snapshot
uv run fraud-ae baselines --config configs/v2/v2_pooled.toml --suffix _pooled                     # → runs/baselines/baseline_*_pooled (v1 baselines untouched)
uv run fraud-ae diagnose  --run runs/ae/ae_pooled --against runs/baselines/baseline_pca_k15_pooled runs/baselines/baseline_iforest_pooled   # 7. missed-fraud profile + bounds
uv run fraud-ae compare   --runs runs/ae/ae_pooled runs/ae/ae_pooled_dseed0 --out results/v2/v2_protocol.md --figure-prefix v2_protocol_
scripts/v2/run_v2_protocol.sh                                                # all of the above: 6 splits, 6 AE runs, baselines, diagnosis, table (≈ 5 min)

# Roadmap v2, Phase 8 – unsupervised ceiling (legit-only candidates, pooled protocol)
uv run fraud-ae all --config configs/v2/v2_unsup_vae.toml        --run runs/ae/ae_vae_dseed0        --data-seed 0   # VAE, score = reconstruction probability
uv run fraud-ae all --config configs/v2/v2_unsup_latent_gmm4.toml --run runs/ae/ae_latent_gmm4_dseed0 --data-seed 0   # z(log MSE) + z(latent GMM NLL)
uv run fraud-ae all --config configs/v2/v2_unsup_by_hour.toml    --run runs/ae/ae_by_hour_dseed0    --data-seed 0   # night/day legit quantiles
uv run fraud-ae all --config configs/v2/v2_unsup_train80.toml    --run runs/ae/ae_train80_dseed0    --data-seed 0   # legit 80/10/10
uv run fraud-ae threshold --run runs/ae/ae_pooled --strategy quantile_by_hour                    # strategies/methods are also overrides
scripts/v2/run_v2_unsupervised.sh                                            # all candidates on data seed 0, pre-registered pick, confirmation on seeds 1–4 (≈ 8 min)

# Roadmap v2, Phase 9 – labelled frauds inside the model, 5-fold out-of-fold (needs runs/ae/ae_pooled)
uv run fraud-ae supervised --config configs/v2/v2_supervised.toml                                # 8 methods × {25, 50, 100, all} labels → runs/supervised/sup_<method>
uv run fraud-ae supervised --config configs/v2/v2_supervised.toml --methods hgb logreg --budgets 50   # a subset
uv run fraud-ae semi       --config configs/v2/v2_supervised.toml --ae-run runs/ae/ae_pooled         # only the fine-tuned AEs (neg_ae, sad_ae)
uv run fraud-ae few-label  --runs runs/supervised/sup_hgb runs/supervised/sup_neg_ae --reference runs/ae/ae_pooled      # few-label table + figure
uv run fraud-ae compare    --runs runs/ae/ae_pooled runs/supervised/sup_* --out results/v2/v2_supervised.md --figure-prefix v2_sup_
scripts/v2/run_v2_supervised.sh                                              # all of the above (≈ 25 min)

# Roadmap v2, Phase 10 – robustness of the winners (needs runs/ae/ae_pooled, runs/ae/ae_temporal, runs/supervised/sup_hgb, runs/supervised/sup_neg_ae)
uv run fraud-ae supervised --config configs/v2/v2_supervised.toml --methods hgb neg_ae --budgets --seed 0 --suffix _seed0   # model-seed run (all labels)
uv run fraud-ae supervised --config configs/v2/v2_supervised.toml --methods hgb neg_ae --budgets --data-seed 0 --ae-run runs/ae/ae_pooled_dseed0   # data-seed run
uv run fraud-ae robustness --config configs/v2/v2_supervised.toml --out results/v2/v2_robustness.md --figures-dir report/figures   # 9. rolling threshold, variance, evasion probe
scripts/v2/run_v2_robustness.sh                                              # 4 model seeds + 5 data seeds × {hgb, neg_ae}, then the report (≈ 12 min)
```

**Reproduce the whole study from a clean checkout** (CPU, ≈ 10 min): `uv sync --group dev`,
place `dataset.zip`, then `uv run fraud-ae all --config configs/base.toml --run runs/ae/ae_base`
followed by `scripts/ablations/run_ablations.sh`. The last step rewrites `results/v1/comparison.md`,
`report/figures/*` and `report/report.md`; `uv run pytest` then verifies that the committed
report equals what the artifacts render to.

`prepare` writes `data/processed/{splits.npz, scaler.joblib, feature_names.json, data_report.json}`
and the EDA figures to `report/figures/eda_*.png`; `--synthetic` writes to
`data/processed/synthetic/` instead so the real artifacts are never overwritten.

Each run directory contains `config.toml` (snapshot; the *effective* config if `--epochs` /
`--seed` / `--data-seed` overrides were used), `model.pt` (best checkpoint), `history.csv`,
`train_summary.json`, `score_calibration.npz`, `scores_{val,test}.npz`, `threshold.json`,
`metrics.json` (includes `meets_target`), `figures/` and, after `fraud-ae diagnose`,
`diagnostics.json` + `figures/missed_frauds.png`. `--synthetic` on `train` / `threshold` /
`evaluate` / `diagnose` reads the splits written by `prepare --synthetic`. `threshold` and
`evaluate` read the run's own `config.toml` snapshot, so scoring always matches the trained
model and a `--data-seed` run needs the flag only on `prepare` / `train`. Test labels are read
for the first time by `evaluate`.

## Layout

```
README.md  LICENSE  pyproject.toml  uv.lock          entry point, licence, packaging (installs the `fraud-ae` CLI)
docs/
  assignment.md                 the course assignment (project 12 brief)
  en/                           ARCHITECTURE.md (design + ADRs), ROADMAP.md (v1 / v2 plan and outcomes)
  pl/                           Polish translation of README, ARCHITECTURE, ROADMAP, report, results
configs/
  base.toml                     default experiment (random split, MSE score, latent 5)
  ablations/                    ablation_*.toml: latent size, no time feature, score method, BatchNorm, temporal split
  v2/                           v2_pooled / v2_literature: v2 measurement protocol; v2_unsup_*: Phase 8 candidates;
                                v2_supervised: Phase 9 methods and fixed hyper-parameters
scripts/
  check.sh                      hardening gate: ruff, pytest, CLI smoke
  ablations/run_ablations.sh    every v1 run, baselines, comparison
  v2/run_v2_*.sh                protocol (7), unsupervised (8), supervised (9), robustness (10)
  migrate_layout.py             one-off migration of runs/ and data/ to this layout (kept for reference)
src/fraud_ae/
  cli.py  config.py             `fraud-ae` entry point; frozen dataclass configs + run-family helper
  dataset/                      data (Phase 1 pipeline, splits), synthetic (toy frame for tests)
  models/                       model (AE / VAE), train, baselines (PCA, iForest), supervised, semi (fine-tuned AEs)
  scoring/                      scoring (residual / latent scores), threshold (quantile, hour-segmented, ...)
  evaluation/                   evaluate (metrics, CIs), diagnose (missed frauds), robustness (rolling, variance, evasion)
  reporting/                    plots (all figures), report (template renderer)
tests/                          pytest suite on the synthetic creditcard-like frame (fraud_ae.dataset.synthetic)
data/
  raw/                          extracted CSV (git-ignored)
  processed/<variant>/          splits, scaler, data_report.json per variant: base, pooled, pooled_dseed<N>, pooled80_dseed<N>,
                                literature, no_time, temporal, *_synthetic (git-ignored)
runs/{ae,baselines,supervised}/<run>   one directory per experiment, grouped by run-name prefix – git-ignored
results/
  v1/                           comparison.md, ablations_phase4.md
  v2/                           v2_protocol / v2_unsupervised / v2_supervised / v2_few_label / v2_robustness (.md, .json)
report/                         report.md (rendered), report_template.md (source of truth), CHANGELOG.md, prompt_log.md,
                                figures/ (PNG), latex/ (report.tex + PDF)
```

## Status

v1 (Phases 0–6, milestone M3, submission package) is done; the report in `report/report.md`
is that deliverable. **Roadmap v2** (Phases 7–11: pooled-fraud protocol, unsupervised ceiling,
fully supervised classifiers alongside a weakly-supervised AE and hybrid, robustness, report
v2) – the plan for reaching the 85 % / 1 % criterion – is in `docs/en/ROADMAP.md`. **Phase 7** (milestone
M4): the same autoencoder measured on all 473 frauds reaches **80.8 %** [77.0 %, 84.1 %] at FPR
0.955 % (80.5 % ± 1.0 % over five legit splits), and the diagnosis confirms that the 91 missed
frauds are indistinguishable from legitimate rows by reconstruction error. **Phase 8** (version
1.2.0): the legit-only ceiling is proven – more training data, a VAE with reconstruction
probability, latent-density scores and hour-segmented thresholds all stay at ≈ 81–82 % at 1 % FPR
(best five-split mean 81.1 % ± 0.9 %, best single split 82.5 %). **Phase 9** (version 1.3.0,
milestone M5): with the labelled frauds inside the model, evaluated out-of-fold over all 473
frauds, every method clears the criterion – gradient boosting 89.2 % [86.1 %, 91.7 %], the
autoencoder fine-tuned with a margin loss 87.3 % [84.0 %, 90.0 %], all at FPR < 1 %; the AE as
a feature adds nothing measurable once labels exist. **Phase 10** (version 1.4.0): both winners
survive the robustness checks – 85.4 % recall on the 123 frauds of the future windows of the
temporal split, 88.8 % ± 0.3 % (`hgb`) and 87.2 % ± 0.6 % (`neg_ae`) over six legit splits,
every run ≥ 85 % at FPR < 1 % – provided the legit quantile is re-estimated on a rolling window
(the fixed v1 threshold would run `hgb` at 2.2 % FPR); evading the legit-only AE costs a median
L2 budget of 12 standardised units, more than half of a fraud's distance to the legit mean.
**Phase 11** (version 2.0.0, milestone M6): `report/report.md` is the final deliverable – the v1
study plus Sections 6.8–6.11 (pooled protocol and diagnosis, legit-only ceiling, labels inside
the model, robustness), abstract and conclusions rewritten around what labels buy, every number
rendered from the artifacts. **The project is complete**; the one-table summary is the Phase 11
outcome in `docs/en/ROADMAP.md`. The sections below are the per-phase working notes; every change is in
`report/CHANGELOG.md`.

### Phase 1 – data (`fraud-ae prepare`, seed 42)

| Split | Legit | Fraud | Total | Fraud share |
|---|---:|---:|---:|---:|
| train | 169,952 | 0 | 169,952 | 0.000% |
| val | 56,651 | 236 | 56,887 | 0.415% |
| test | 56,650 | 237 | 56,887 | 0.417% |
| **all** | 283,253 | 473 | 283,726 | 0.167% |

* Pipeline: unzip → sha256 → drop 1 081 exact duplicates (19 of them frauds) → `log1p(Amount)`,
  hour-of-day `sin`/`cos`, `V1..V28` unchanged (31 inputs) → seeded split (legit 60/20/20 %,
  frauds 50/50 val/test, none in train) → `StandardScaler` fitted on train only.
* EDA (`report/figures/eda_*.png`): fraud share 0.167 %; median amount 22.00 (legit) vs 9.82
  (fraud), 1 808 zero-amount rows; the fraud *rate* peaks at night (hour 2: 1.45 %, hour 4:
  1.04 % vs 0.167 % overall) while traffic is lowest, which motivates the hour-of-day feature.
* Invariants under test (`tests/test_data.py`): no fraud in train, splits disjoint and covering,
  seeded split reproducible, scaler statistics equal train statistics, no duplicate rows across
  splits, sha256 mismatch rejected, artifact round-trip.

### Phase 2 – training (`fraud-ae train --run runs/ae/ae_base`, seed 42)

| | |
|---|---|
| Model | 31 → 20 → 10 → 5 → 10 → 20 → 31, ELU, linear output, 1 836 parameters |
| Optimiser | Adam lr 1e-3, weight decay 1e-5, batch 512, `ReduceLROnPlateau` |
| Selection | lowest MSE on the 56 651 legitimate validation rows (no fraud label used) |
| Result | val-legit MSE 0.770 (epoch 1) → **0.420** (best, epoch 99); train MSE 0.418; 100/100 epochs, 31 s on CPU |

The 100-epoch cap binds before early stopping (patience 10) does: the curve is flat but still
creeping down, so a longer schedule is a candidate for the Phase 4 ablations. Figure:
`report/figures/training_curves_ae_base.png`. Determinism: two runs with the same seed give
identical losses in `history.csv` (only the wall-clock `seconds` column differs) and a
byte-identical `model.pt` (unit-tested on the synthetic split and checked on the real data).

### Phase 3 – scoring and threshold (`fraud-ae threshold --run runs/ae/ae_base`)

Scores are computed from the reconstruction residual `x − AE(x)`; the calibration statistics for
the non-plain methods come from legitimate validation rows only. The primary threshold is the
`1 − 0.009` quantile of the legitimate validation scores, so the FPR criterion holds by
construction without reading any fraud label. **Validation numbers only** – the test set is
scored and stored here but first evaluated in Phase 4.

| Score method | Threshold (quantile 0.9 %) | Val FPR | Val recall (236 frauds) |
|---|---:|---:|---:|
| `mse` (primary) | 1.862 | 0.900 % | 84.3 % |
| `standardized` | 155.7 | 0.900 % | 84.7 % |
| `mahalanobis` | 259.0 | 0.900 % | 85.2 % |

The semi-supervised strategies (`youden`, `max_f1`) use val fraud labels and are reported for
comparison only: Youden lands at 2.1–2.5 % FPR (87 % recall), max-F1 at ≈ 0.2 % FPR (74–77 %
recall). Figure: `report/figures/score_histogram_val_ae_base.png`.

### Phase 4 – evaluation on the test set (`fraud-ae evaluate --run runs/ae/ae_base`, milestone M2)

The threshold is the one chosen on validation data in Phase 3 (1.862, `mse`); test labels are
read here for the first time. Intervals are Wilson 95 %; the 1 000-sample stratified bootstrap
agrees within 0.3 pp.

| Metric (56 650 legit / 237 fraud test rows) | Value |
|---|---:|
| ROC-AUC / PR-AUC (average precision) | 0.938 / 0.538 |
| Recall at oracle FPR 0.1 % / 0.5 % / 1 % / 2 % | 47.3 % / 74.7 % / 77.2 % / 78.9 % |
| At the val-chosen threshold: TP / FP / TN / FN | 183 / 541 / 56 109 / 54 |
| Recall | **77.2 %** [71.5 %, 82.1 %] |
| FPR | 0.955 % [0.878 %, 1.038 %] |
| Precision / F1 | 25.3 % / 0.381 |
| Criterion recall ≥ 85 % and FPR < 1 % (TP ≥ 202, FP ≤ 566) | **not met** (FPR part met) |

The recall-vs-FPR curve plateaus at 77–79 % between 0.3 % and 2 % FPR and only crosses 85 %
near 7 % FPR: roughly a fifth of the test frauds reconstruct as well as legitimate rows, and
no threshold fixes that. The largest fraud/legit residual ratios are on V17, V14, V12, V10 and
V16. Figures: `report/figures/{roc_pr,recall_vs_fpr,threshold_sweep,score_histogram,per_feature_residuals}_test_ae_base.png`.

**Decision gate** (`scripts/ablations/run_ablations.sh`, full table in `results/v1/ablations_phase4.md`,
one run directory per row, threshold always the 0.9 % val-legit quantile):

| Variant | Val recall | Test FPR | Test recall [95 %] |
|---|---:|---:|---|
| base (`mse`, latent 5, seed 42) | 84.3 % | 0.955 % | 77.2 % [71.5, 82.1] |
| score `standardized` / `mahalanobis` | 84.7 % / 85.2 % | 0.990 % / 0.934 % | 76.4 % / 77.6 % |
| latent 3 / 8 | 83.9 % / 84.7 % | 0.923 % / 0.987 % | 78.5 % / 77.6 % |
| no hour-of-day feature (29 inputs) | 85.6 % | 0.932 % | 78.5 % [72.8, 83.2] |
| 200 epochs | 84.3 % | 0.999 % | 77.2 % |
| seeds 0–3 (+ 42) | 83.1–84.3 % | 0.88–0.94 % | 75.9–77.2 % (mean 76.5 %) |

No variant meets the criterion: the test recall of this model family is 76–79 % with upper
confidence bounds ≤ 83 %, while the validation half of the frauds is consistently 6–8 pp easier.
Seed-to-seed spread is ±0.7 pp, i.e. the gap is not noise. Selecting on validation (the honest
protocol) would pick `mahalanobis`, which gives 77.6 % on test. Phases 5–6 therefore compare
against the PCA and Isolation Forest baselines and report the shortfall with its causes rather
than tuning further on the test set.

### Phase 5 – baselines and ablations (`fraud-ae baselines`, `fraud-ae compare`)

PCA(k) reconstruction error and a 200-tree Isolation Forest are fitted on the same 169 952
legitimate training rows, thresholded with the same 0.9 % val-legit quantile and scored by the
same evaluator, so every row below is one `runs/<name>/metrics.json`. Full table with ROC/PR-AUC,
oracle recall at 1 % FPR and precision: `results/v1/comparison.md`; figures
`report/figures/comparison_recall.png` and `report/figures/seed_variance.png`.

| Model (random split, 237 test frauds) | ROC-AUC | Test FPR | Test recall [Wilson 95 %] |
|---|---:|---:|---|
| **AE 31-20-10-5, `mse`** (`ae_base`) | 0.938 | 0.955 % | **77.2 %** [71.5, 82.1] |
| AE, latent 3 / no hour feature (best variants) | 0.931 / 0.929 | 0.92 % / 0.93 % | 78.5 % [72.8, 83.2] |
| AE + BatchNorm (`ae_batchnorm`) | 0.938 | 1.001 % | 75.9 % [70.1, 80.9] |
| PCA k = 15 (`baseline_pca_k15`, 55.8 % variance) | 0.940 | 0.953 % | 70.0 % [63.9, 75.5] |
| PCA k = 10 | 0.934 | 0.950 % | 59.9 % [53.6, 65.9] |
| PCA k = 5 (same bottleneck as the AE) | 0.934 | 0.909 % | 58.6 % [52.3, 64.7] |
| Isolation Forest (`baseline_iforest`) | 0.940 | 0.967 % | 56.1 % [49.8, 62.3] |

* The non-linear AE beats the linear autoencoder with the same bottleneck by 19 pp and the
  Isolation Forest by 21 pp at the same FPR, although all ROC-AUCs are ≈ 0.93–0.94: the
  difference is concentrated in the low-FPR region that matters. No model meets the criterion.
* BatchNorm (ADR 6) costs 1.3 pp and pushes the FPR to 1.001 %, i.e. it also fails the FPR half.
* Seed variance (`ae_base`, seeds 0–3 and 42): val recall 83.7 % ± 0.6 %, test recall
  76.5 % ± 0.6 % (75.9–77.2 %). The val–test gap of 7 pp is therefore systematic, not seed noise.

**Temporal split** (`configs/ablations/ablation_temporal.toml`: train on the earliest 60 % of legitimate
traffic, validate on the next 20 %, test on the last 20 %; frauds keep their own time, 342 of
473 fall into the training window and are dropped → 57 val / 74 test frauds):

| Model (temporal split, 74 test frauds) | ROC-AUC | Test FPR | Test recall [95 %] | Recall @ oracle 1 % FPR |
|---|---:|---:|---|---:|
| AE 31-20-10-5 (`ae_temporal`) | 0.951 | 0.528 % | 73.0 % [61.9, 81.8] | 79.7 % |
| PCA k = 15 (`baseline_pca_k15_temporal`) | 0.963 | 0.558 % | 60.8 % [49.4, 71.1] | 78.4 % |
| PCA k = 5 / Isolation Forest | 0.954 / 0.951 | 0.55 % / 0.64 % | 43.2 % / 39.2 % | 55.4 % / 55.4 % |

The val-legit threshold transfers to a *lower* FPR on later traffic (0.53 % instead of 0.9 %),
so the AE loses 7 pp of recall to threshold drift (73.0 % at the threshold vs 79.7 % at the
oracle 1 % FPR); the ranking itself is as good as on the random split. Intervals are wide with
74 frauds. The AE stays ahead of every baseline under both protocols.

### Phase 6 – hardening and report (`fraud-ae report`, `scripts/check.sh`)

* `report/report.md` is **rendered** from `report/report_template.md`: every number is a
  placeholder such as `{{ ${runs/ae/ae_base:at_threshold.recall} | pct1 }}` resolved from
  `metrics.json`, `threshold.json`, `train_summary.json` or `data_report.json`
  (`src/fraud_ae/reporting/report.py`; simple arithmetic and `mean/std/min/max` across runs are allowed,
  e.g. the seed-variance table). Edit the template, not the report.
* `tests/test_report.py` checks the placeholder engine, that the template only references
  artifact locations, and – when the real runs are present – that the committed `report.md`
  is byte-identical to what the artifacts render to. `scripts/check.sh` runs format check,
  lint and the full suite (109 tests).
* The report follows the outline in `docs/en/ROADMAP.md`: problem and threat model with the precision
  consequence of the criterion, data and leakage controls, model, threshold, evaluation
  protocol, results (primary verdict, ranking analysis, ablations, seed variance, baselines,
  temporal split, per-feature residuals), discussion, limitations, conclusions,
  reproducibility and references.

### Phase 7 – pooled protocol, repeated splits and diagnosis (`fraud-ae diagnose`, milestone M4)

* **Why a new protocol.** The v1 threshold is a quantile of *legitimate* validation scores, so
  holding half of the frauds back in validation bought nothing and cost half the sample.
  `configs/v2/v2_pooled.toml` sets `fraud_val_fraction = 0`: validation is legit-only, every fraud
  is a test fraud. With the same data seed the legit split and therefore the trained model are
  identical to `runs/ae/ae_base` (the checkpoints are byte-identical) – only the measurement
  changes.
* **Result on 473 frauds** (`runs/ae/ae_pooled`): recall **80.8 %** [77.0 %, 84.1 %] at FPR
  0.955 % (TP 382, FP 541; the criterion needs 403). The v1 val half (84.3 %) and test half
  (77.2 %) were two draws of this one number. Five legit splits (`--data-seed 0–3` plus the
  config seed) give 79.7–82.0 %, mean 80.5 % ± 1.0 %; one split lands at FPR 1.008 %, so the
  0.9 % margin only just covers split variance. The literature protocol (no dedupe, 492 frauds
  in test, `configs/v2/v2_literature.toml`) gives 82.3 % [78.7 %, 85.4 %] at 0.865 % FPR. Pooled
  baselines: PCA k = 15 73.2 %, k = 10 61.5 %, k = 5 60.5 %, Isolation Forest 57.5 %. Table:
  `results/v2/v2_protocol.md`, figures `report/figures/v2_protocol_*.png`.
* **Diagnosis** (`runs/ae/ae_pooled/diagnostics.json`, `report/figures/missed_frauds_ae_pooled.png`):
  the 91 missed frauds score at the 84th percentile of legit scores (threshold: 99.1st), have
  small amounts (median 4.49 vs 12.31 detected / 22.51 legit), are spread over the day, and sit
  near zero on the features that make the other frauds obvious (V17, V14, V12, V10, V16:
  missed means +1.6 / −1.9 / −0.6 / −0.5 / +0.6 vs −8.4 / −8.0 / −7.4 / −6.6 / −5.1 for detected
  frauds). PCA k = 15 catches 2 of them, PCA k = 5 one, Isolation Forest 7; the union of all
  four detectors reaches 82.5 % only at 1.77 % FPR and rank-average fusion 79.1 % at 1.00 %.
* **Tooling.** `--data-seed N` on `prepare` / `train` / `baselines` / `all` (override recorded in
  the run's effective config, so `threshold` / `evaluate` follow it), `baselines --suffix`,
  `compare --figure-prefix` with "Data seed" and "Test frauds" columns and `_dseed<n>` families,
  `fraud-ae diagnose --run R --against B…` (`src/fraud_ae/evaluation/diagnose.py`), `scripts/v2/run_v2_protocol.sh`.
  The run directories (`runs/ae/ae_pooled*`, `runs/ae/ae_literature`, `runs/baselines/baseline_*_pooled`) and the
  split directories (`data/processed/pooled*`, `data/processed/literature`) are git-ignored and
  regenerated by the script in ≈ 5 min. 122 tests.
* **Gate G7:** pooled `meets_target` is false and no unsupervised combination exceeds ≈ 82 % →
  Phase 8 (unsupervised ceiling) is next, measured under the pooled protocol.

### Phase 8 – unsupervised ceiling (`configs/v2/v2_unsup_*.toml`, `scripts/v2/run_v2_unsupervised.sh`)

Four legit-only ideas, each one config under the pooled protocol, selected by a pre-registered
rule that the script applies mechanically: every candidate runs on data seed 0, the best one
(highest pooled recall with FPR < 1 %) is re-run on data seeds 1–4 next to the base AE, nothing
is re-picked afterwards. Table: `results/v2/v2_unsupervised.md`; figures
`report/figures/v2_unsup_{comparison_recall,seed_variance}.png`.

| Candidate (data seed 0; base AE 79.7 %) | What changes | Test recall [95 %] at FPR |
|---|---|---|
| `train80` | legit split 80/10/10 → 226 k training rows | **81.0 %** [77.2, 84.3] at 0.76 % |
| `by_hour` | `threshold.strategy = "quantile_by_hour"`: separate 0.9 % legit quantiles for 00–06 h and day, scores stored segment-normalised, threshold 1.0 | 79.9 % at 0.94 % |
| `vae` | `model.kind = "vae"` (Gaussian encoder/decoder heads, −ELBO objective), `score.method = "recon_prob"` (−log p(x\|z) over 10 draws, An & Cho 2015) | 79.3 % at 0.93 % |
| `latent_gmm8` / `latent_gmm4` | `score.method = "latent_gmm"`: z(log MSE) + z(NLL of the code under a GMM fitted on val-legit codes) | 55.0 % / 51.6 % |
| `latent_nll` | code density alone | 9.9 % |

* **Confirmation.** `train80` on seeds 1–4: 82.5 / 80.3 / 80.3 / 81.2 % vs base 79.7 / 80.5 /
  82.0 / 81.8 % → five-split means **81.1 % ± 0.9 %** vs **80.8 % ± 1.1 %**, paired difference
  +0.3 pp with sign changes across seeds. Best single run 82.5 % (390 of 473, 403 needed).
  Precision of the 80/10/10 rows (≈ 60 %) is not comparable with 60/20/20 rows (≈ 42 %): the
  test legit set is half the size; recall at fixed FPR is the like-for-like number.
* **What the negative results say.** The code of the 5-D bottleneck carries no usable density
  signal for this fraud population (latent NLL ranks frauds barely above chance at low FPR and
  costs 25–28 pp when added to the residual); the VAE's per-feature variance down-weights
  exactly the features that expose the obvious frauds (equal at 1 % FPR, 12 pp worse at 0.1 %);
  the night segment has a 32 % higher legit quantile, so hour-segmented thresholds trade 1 TP
  for 13 FP. The information the autoencoder has about frauds is in the residual, and the
  Phase 7 diagnosis already showed that the residual of the missed frauds looks legitimate.
* **Gate G8:** no legit-only candidate reaches 85 % on any split; the unsupervised ceiling for
  this feature set is ≈ 81–82 % at 1 % FPR. Phase 9 (labels inside the model) is next, with the
  plain-MSE AE as the AE component. Implementation: `VariationalAutoencoder` in `model.py`
  (shared training loop via `model.loss`), `codes` / `fit_latent_gmm` / `gmm_nll` /
  `reconstruction_probability` in `scoring.py`, `hour_segmented_threshold` in `threshold.py`,
  `data.hours_from_features`; `fraud-ae threshold --method / --strategy` accept the new values.
  138 tests.

### Phase 9 – labels inside the model (`fraud-ae supervised` / `semi` / `few-label`, milestone M5)

**Protocol.** The 473 frauds of the pooled split are cut into five fixed folds (`folds.json` in
every run directory). The fold-*k* model is fitted on all 169 952 training legit rows plus the
378–379 frauds of the other folds, takes its threshold as the 0.9 % quantile of its scores on
the legit validation rows (never a fraud label), and scores only the fold-*k* validation and
test rows; scores are divided by the fold threshold, so every run holds out-of-fold scores with
the common threshold 1.0 and the ordinary evaluator gives the pooled recall with its Wilson
interval. Hyper-parameters are fixed in `configs/v2/v2_supervised.toml`; nothing is tuned on a
held-out fold. Every method is also run with 25 / 50 / 100 labelled frauds per training fold.

| Method (out-of-fold, all labels, 473 frauds) | Recall [Wilson 95 %] | FPR | 25 / 50 / 100 labels |
|---|---|---:|---|
| `hybrid_hgb` – HGB on `[x, residual, AE score]` | **89.6 %** [86.6, 92.1] | 0.886 % | 82.0 / 83.9 / 83.9 % |
| `hgb` – HistGradientBoosting, class-weighted | **89.2 %** [86.1, 91.7] | 0.909 % | 82.0 / 84.6 / 85.2 % |
| `logreg` – logistic regression, class-weighted | **88.8 %** [85.6, 91.3] | 0.918 % | 74.8 / 82.7 / 85.6 % |
| `hgb_under` – HGB, legit under-sampled 20:1 | **88.4 %** [85.2, 91.0] | 0.920 % | 83.9 / 86.0 / 87.1 % |
| `hybrid_logreg` – LogReg on `[x, residual, AE score]` | 88.2 % [84.9, 90.8] | 0.879 % | 71.5 / 78.6 / 83.3 % |
| `neg_ae` – **the AE** fine-tuned with a margin loss on frauds | 87.3 % [84.0, 90.0] | 0.941 % | 81.4 / 83.7 / 84.4 % |
| `mlp` – 31-20-10-1, balanced mini-batches | 86.9 % [83.6, 89.6] | 0.803 % | 73.6 / 81.0 / 82.9 % |
| `sad_ae` – the AE with a Deep-SAD latent term | 86.7 % [83.3, 89.4] | 0.902 % | 83.1 / 84.6 / 84.4 % |
| legit-only AE (`ae_pooled`, Phase 7) | 80.8 % [77.0, 84.1] | 0.955 % | – |

* **Criterion met** (milestone M5): all eight methods exceed 85 % recall at FPR < 1 % with
  all labels; four keep the whole interval above 85 %. The AE itself, warm-started from
  `runs/ae/ae_pooled` and fine-tuned for 20 epochs with a margin loss on the labelled frauds,
  crosses the line at 87.3 %.
* **What labels buy / what the AE buys.** Labels: +8.8 pp for the best classifier and
  +6.5 pp for the AE; 25 labels per fold already give +1 to +3 pp for tree models and the
  fine-tuned AEs, about 50 are needed to reach 85 % (`hgb_under`), while the linear and MLP
  classifiers need ≥ 100 labels to beat the legit-only AE at all. The AE as an extra feature
  changes gradient boosting by +0.4 pp at all labels and nothing or less at smaller budgets,
  and costs the linear model 0.6–4 pp: once labels exist the residual adds nothing measurable.
* **Files.** `src/fraud_ae/models/supervised.py` (folds, protocol, classifiers, hybrid features, run
  writer, few-label table), `src/fraud_ae/models/semi.py` (fine-tuning with margin / Deep-SAD loss),
  `configs/v2/v2_supervised.toml`, `scripts/v2/run_v2_supervised.sh` (≈ 25 min), tracked outputs
  `results/v2/v2_supervised.md`, `results/v2/v2_few_label.md`,
  `report/figures/{v2_few_label,v2_sup_comparison_recall}.png`. Run directories
  `runs/supervised/sup_<method>` are git-ignored. 147 tests.
* **Review.** The diff was reviewed independently before the numbers were final; the fixes
  (few-label budget skip, `semi` method restriction, bounded Deep-SAD term with divergence
  guard, dropped partial batches, float64 MLP probabilities, per-fold FPR warning) are in, the
  affected methods were re-run, and the remaining caveat – AE residuals of the training legit
  rows are in-sample, train MSE 0.418 vs val 0.420 – is documented in `docs/en/ARCHITECTURE.md`.

### Phase 10 – robustness and deployment realism (`fraud-ae robustness`)

**Protocol.** Three checks on the Phase 9 winners (`hgb`, `neg_ae`) and the legit-only AE,
written to `results/v2/v2_robustness.md` / `.json`: (1) rolling-origin validation on the Phase 5
temporal split – the models see the first 60 % of traffic (the supervised ones also its 342
frauds), the last 40 % is cut into 8 windows of equal legit count (≈ 14 k rows), window 0
calibrates the fixed threshold and windows 1–7 (123 frauds) are scored with that threshold, with
the legit quantile re-estimated on the previous window's legit rows, and with it re-estimated
label-free on all previous-window rows; (2) variance over model seeds 0–3 + 42 and legit splits
0–4 + 42 (each split with its own legit-only AE for `neg_ae`); (3) a white-box evasion probe –
projected gradient descent on the input of every fraud the pooled AE detects, minimising its
score inside an L2 ball, over a budget grid of 0.1–24 standardised units.

| Check | Legit-only AE | `hgb` | `neg_ae` |
|---|---|---|---|
| FPR with the fixed threshold from window 0 (mean; windows in [0.8 %, 1.0 %]) | 0.71 %; 4 / 7 | **2.20 %**; 0 / 7 | 1.00 %; 0 / 7 |
| FPR with the threshold re-estimated on the previous window's legit rows | 0.85 %; 4 / 7 | 1.05 %; 4 / 7 | 0.88 %; 4 / 7 |
| Recall on the 123 future frauds, rolling threshold [Wilson 95 %] | 77.2 % [69.1, 83.8] | 85.4 % [78.1, 90.5] | 85.4 % [78.1, 90.5] |
| Recall over 5 model seeds (pooled split, out-of-fold, 473 frauds) | – | 89.2 % ± 0.0 % | 87.4 % ± 0.4 % |
| Recall over 6 legit splits (pooled protocol, out-of-fold) | – | 88.8 % ± 0.3 % | 87.2 % ± 0.6 % |
| Median L2 budget to evade (median fraud norm 20.3) | 12 – 1.6 % evade within 1 unit, 26 % not within 24 | not differentiable | not probed |

* **Threshold drift is real and the fixed threshold is the wrong procedure** – worst for the
  supervised model, whose legit scores drift upward after calibration (2.2 % FPR with the v1
  procedure), mildest for the AE, which drifts downward (the Phase 5 observation).
  Re-estimating the quantile on the previous window removes the systematic part for all three
  models; the remaining per-window spread (± 0.3 pp) is what binomial noise on 14 k legit rows
  allows, so the roadmap's "every window inside a 0.2-pp band" was not reachable and is
  restated as "mean inside the band" (`docs/en/ROADMAP.md`, Phase 10 outcome).
* **No campaign overfitting on the point estimate.** Trained on the frauds of the first 60 %
  of traffic, both winners catch 85.4 % of the later frauds, 8 pp above the legit-only AE on the
  same rows – with a wide interval (123 frauds).
* **Variance is small.** All 22 runs clear 85 % at FPR < 1 %; gradient boosting without early
  stopping or subsampling is deterministic (zero model-seed spread by construction); the
  split-to-split spread of 0.3–0.6 pp is well inside the Wilson half-width of ≈ 3 pp.
* **Evasion costs about half the distance to normal.** An attacker with the gradients needs a
  median budget of 12 standardised units and moves V17, V14, V12, V16, V10 and V11 – the
  components that separate frauds in the first place; one unit frees 1.6 % of the detected
  frauds. White-box and without feasibility constraints: an upper bound on attacker power
  (`docs/en/ARCHITECTURE.md`, ADR 37).
* **Files.** `src/fraud_ae/evaluation/robustness.py`, `plots.rolling_fpr` / `plots.evasion`,
  `fraud-ae robustness` (`supervised` / `semi` gained `--seed`), `scripts/v2/run_v2_robustness.sh`
  (≈ 12 min), tracked `results/v2/v2_robustness.{md,json}` and
  `report/figures/v2_{rolling_fpr,evasion}.png`; the 18 variance run directories are
  git-ignored. 153 tests.
* **Review.** Independent code review of the diff (nine findings, fixed before the final run):
  percentiles over infinite minimal budgets, `requires_grad` flags not restored, no guard on
  `n_windows < 2`, band and recall target hard-coded, single-run variance rows, missing
  directory for the JSON, crashes of the markdown on an undefined median / empty model dict,
  wrong `share_of_l2` normalisation. Found on the first real results: a fixed Adam step could
  not reach the boundary of the large budgets (fewer evasions at budget 24 than a straight-line
  shrink towards the legit mean); the step now scales with the budget and the probe also starts
  from that shrink, after which 600 steps change nothing.

### Phase 11 – report v2 (`fraud-ae report`, milestone M6)

* `report/report_template.md` gained Sections 6.8 (pooled protocol, repeated splits,
  diagnosis), 6.9 (legit-only ceiling), 6.10 (labels inside the model, few-label curve) and
  6.11 (rolling threshold, variance, evasion), Figures 11–15, a "what labels buy" discussion,
  measured drift and evasion in the limitations, seven conclusions and the v2 reproduction
  commands; the abstract now states the v1, pooled, labelled and robustness numbers.
* Placeholders may read tracked `results/*.json` as well as `runs/` and `data/processed/*`
  (`results/v2/v2_robustness.json` feeds Section 6.11); the test that the committed report equals
  a fresh render is unchanged and green. 153 tests, version 2.0.0.
