#!/usr/bin/env bash
# Phase 4 decision-gate + Phase 5 ablation runs (docs/en/ROADMAP.md): one run directory per experiment,
# each produced by the plain CLI (train → threshold → evaluate), then the baselines and the
# comparison table. Usage: scripts/ablations/run_ablations.sh   (≈ 40 s per AE run on CPU, ≈ 10 min total)
set -euo pipefail
cd "$(dirname "$0")/../.."

run() {  # run <run-name> <config> [extra train args...]
  local name=$1 cfg=$2; shift 2
  echo "=== $name  ($cfg $*)"
  uv run fraud-ae train     --config "$cfg" --run "runs/ae/$name" "$@"
  uv run fraud-ae threshold --run "runs/ae/$name"
  uv run fraud-ae evaluate  --run "runs/ae/$name"
}

NAMES=()
run_all() {  # run_all <run-name> <config> [extra train args...]
  NAMES+=("runs/ae/$1"); run "$@"
}

uv run fraud-ae prepare --config configs/ablations/ablation_no_time.toml    # 29-feature splits → data/processed/no_time
uv run fraud-ae prepare --config configs/ablations/ablation_temporal.toml   # chronological split → data/processed/temporal
run_all ae_base                configs/base.toml
run_all ae_score_standardized  configs/ablations/ablation_score_standardized.toml
run_all ae_score_mahalanobis   configs/ablations/ablation_score_mahalanobis.toml
run_all ae_latent_3            configs/ablations/ablation_latent_3.toml
run_all ae_latent_8            configs/ablations/ablation_latent_8.toml      # latent 5 == base
run_all ae_no_time             configs/ablations/ablation_no_time.toml
run_all ae_batchnorm           configs/ablations/ablation_batchnorm.toml
run_all ae_temporal            configs/ablations/ablation_temporal.toml
run_all ae_epochs_200          configs/base.toml --epochs 200
for s in 0 1 2 3; do                                               # + seed 42 == base → 5 seeds
  run_all "ae_base_seed$s"     configs/base.toml --seed "$s"
done

# Phase 5: baselines on the random split and on the temporal split, then the comparison
uv run fraud-ae baselines --config configs/base.toml
uv run fraud-ae baselines --config configs/ablations/ablation_temporal.toml
for b in pca_k5 pca_k10 pca_k15 iforest; do NAMES+=("runs/baselines/baseline_$b" "runs/baselines/baseline_${b}_temporal"); done
# explicit run list: the default glob would also pick up the Roadmap v2 runs (scripts/v2/run_v2_protocol.sh)
uv run fraud-ae compare --runs "${NAMES[@]}" --out results/v1/comparison.md --figures-dir report/figures

# Phase 6: copy the base-run figures the report embeds, then render the report from the artifacts
for f in training_curves score_histogram_val roc_pr_test recall_vs_fpr_test threshold_sweep_test score_histogram_test per_feature_residuals_test; do
  cp "runs/ae/ae_base/figures/$f.png" "report/figures/${f}_ae_base.png"
done
uv run fraud-ae report
