"""Experiment configuration: frozen dataclasses loaded from TOML (stdlib ``tomllib``).

A config file is the single source of truth for a run. Each run directory receives a
verbatim snapshot of the file it was started from (see ``train.py``).
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

TimeFeature = Literal["sincos", "drop"]
Activation = Literal["elu", "relu", "tanh"]
ScoreMethod = Literal[
    "mse", "standardized", "mahalanobis", "recon_prob", "latent_gmm", "latent_nll"
]
ThresholdStrategy = Literal["quantile", "youden", "max_f1", "quantile_by_hour"]
SplitStrategy = Literal["random", "temporal"]
ModelKind = Literal["ae", "vae"]
SCORE_METHODS = ("mse", "standardized", "mahalanobis", "recon_prob", "latent_gmm", "latent_nll")
THRESHOLD_STRATEGIES = ("quantile", "youden", "max_f1", "quantile_by_hour")


# runs/ is grouped by family; the name keeps its prefix (runs/ae/ae_base, runs/supervised/sup_hgb)
RUN_FAMILIES = {"ae_": "ae", "baseline_": "baselines", "sup_": "supervised"}


def run_subdir(name: str) -> str:
    """Family folder under ``runs/`` for a run name, by its prefix (``ae_*`` → ``ae``)."""
    for prefix, folder in RUN_FAMILIES.items():
        if name.startswith(prefix):
            return folder
    raise ValueError(f"run name {name!r} has none of the prefixes {tuple(RUN_FAMILIES)}")


class ConfigError(ValueError):
    """Raised when a configuration value is missing or invalid."""


@dataclass(frozen=True)
class DataConfig:
    zip_path: str = "dataset.zip"
    raw_csv: str = "data/raw/creditcard.csv"
    processed_dir: str = "data/processed/base"
    expected_sha256: str = ""
    drop_duplicates: bool = True
    log_amount: bool = True
    time_feature: TimeFeature = "sincos"
    legit_fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    fraud_val_fraction: float = 0.5
    seed: int = 42
    split: SplitStrategy = "random"  # "temporal": train on the earliest transactions

    @property
    def n_features(self) -> int:
        """Model input width: 28 V-features + Amount (+ sin/cos hour)."""
        return 28 + 1 + (2 if self.time_feature == "sincos" else 0)


@dataclass(frozen=True)
class ModelConfig:
    hidden_dims: tuple[int, ...] = (20, 10)
    latent_dim: int = 5
    activation: Activation = "elu"
    batch_norm: bool = False
    dropout: float = 0.0
    kind: ModelKind = "ae"  # "vae": variational AE with a Gaussian decoder (Roadmap v2, Phase 8)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 10
    seed: int = 42
    num_threads: int = 8


@dataclass(frozen=True)
class ScoreConfig:
    method: ScoreMethod = "mse"
    n_samples: int = 10  # recon_prob: Monte-Carlo samples of z per row (An & Cho 2015)
    gmm_components: int = 4  # latent_gmm / latent_nll: mixture components on val-legit codes


@dataclass(frozen=True)
class ThresholdConfig:
    strategy: ThresholdStrategy = "quantile"
    target_fpr: float = 0.009
    night_hours: tuple[float, float] = (0.0, 6.0)  # quantile_by_hour: [start, end) of "night"


@dataclass(frozen=True)
class EvalConfig:
    fpr_grid: tuple[float, ...] = (0.001, 0.005, 0.01, 0.02)
    target_recall: float = 0.85
    target_fpr: float = 0.01
    bootstrap_samples: int = 1000


SUPERVISED_METHODS = (
    "logreg",
    "hgb",
    "hgb_under",
    "mlp",
    "hybrid_logreg",
    "hybrid_hgb",
    "neg_ae",
    "sad_ae",
)
SEMI_METHODS = ("neg_ae", "sad_ae")


@dataclass(frozen=True)
class SupervisedConfig:
    """Roadmap v2 Phase 9 – labelled frauds inside the model, evaluated out-of-fold.
    Hyper-parameters are fixed here in advance (never chosen on a held-out fold)."""

    n_folds: int = 5
    fold_seed: int = 42
    budgets: tuple[int, ...] = (25, 50, 100)  # labelled frauds per training fold; "all" is implicit
    methods: tuple[str, ...] = SUPERVISED_METHODS
    ae_run: str = (
        "runs/ae/ae_pooled"  # legit-only AE for the hybrid features and the fine-tuned AEs
    )
    undersample_ratio: int = 20  # hgb_under: legit rows kept per labelled fraud
    hgb_max_iter: int = 200
    hgb_learning_rate: float = 0.1
    hgb_max_leaf_nodes: int = 31
    logreg_c: float = 1.0
    mlp_epochs: int = 10
    mlp_fraud_per_batch: int = 32  # balanced mini-batches: 480 legit + 32 fraud rows
    finetune_epochs: int = 20  # neg_ae / sad_ae: epochs of fine-tuning from the legit-only AE
    finetune_lr: float = 1e-3
    fraud_per_batch: int = 32
    margin_quantile: float = 0.999  # neg_ae: margin = this quantile of train-legit MSE (warm start)
    margin_weight: float = 1.0
    sad_weight: float = 1.0


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    supervised: SupervisedConfig = field(default_factory=SupervisedConfig)
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("source_path")
        return d


_SECTIONS = {
    "data": DataConfig,
    "model": ModelConfig,
    "train": TrainConfig,
    "score": ScoreConfig,
    "threshold": ThresholdConfig,
    "eval": EvalConfig,
    "supervised": SupervisedConfig,
}


def _build(section_cls: type, raw: dict[str, Any], name: str) -> Any:
    known = {f.name for f in fields(section_cls)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"[{name}] has unknown keys: {sorted(unknown)}")
    # TOML arrays arrive as lists; dataclasses are frozen so store tuples.
    coerced = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    return section_cls(**coerced)


def validate(cfg: Config) -> None:
    """Cross-field checks that TOML typing alone cannot express."""
    d, m, t, th, ev = cfg.data, cfg.model, cfg.train, cfg.threshold, cfg.eval
    if len(d.legit_fractions) != 3 or abs(sum(d.legit_fractions) - 1.0) > 1e-9:
        raise ConfigError("data.legit_fractions must be three numbers summing to 1")
    if any(f <= 0 for f in d.legit_fractions):
        raise ConfigError("data.legit_fractions must all be positive")
    if not 0.0 <= d.fraud_val_fraction <= 1.0:
        raise ConfigError("data.fraud_val_fraction must be in [0, 1]")
    if d.time_feature not in ("sincos", "drop"):
        raise ConfigError(f"data.time_feature invalid: {d.time_feature!r}")
    if d.split not in ("random", "temporal"):
        raise ConfigError(f"data.split invalid: {d.split!r}")
    if not m.hidden_dims or any(h <= 0 for h in m.hidden_dims):
        raise ConfigError("model.hidden_dims must be a non-empty list of positive ints")
    if not 0 < m.latent_dim < m.hidden_dims[-1]:
        raise ConfigError("model.latent_dim must be positive and smaller than the last hidden dim")
    if m.hidden_dims[0] > d.n_features:
        raise ConfigError("model.hidden_dims[0] must not exceed the number of input features")
    if m.activation not in ("elu", "relu", "tanh"):
        raise ConfigError(f"model.activation invalid: {m.activation!r}")
    if m.kind not in ("ae", "vae"):
        raise ConfigError(f"model.kind invalid: {m.kind!r}")
    if not 0.0 <= m.dropout < 1.0:
        raise ConfigError("model.dropout must be in [0, 1)")
    if t.epochs <= 0 or t.batch_size <= 0 or t.patience <= 0 or t.lr <= 0:
        raise ConfigError("train.epochs, batch_size, patience and lr must be positive")
    if cfg.score.method not in SCORE_METHODS:
        raise ConfigError(f"score.method invalid: {cfg.score.method!r}")
    if cfg.score.method == "recon_prob" and m.kind != "vae":
        raise ConfigError("score.method = 'recon_prob' needs model.kind = 'vae'")
    if cfg.score.n_samples <= 0 or cfg.score.gmm_components <= 0:
        raise ConfigError("score.n_samples and score.gmm_components must be positive")
    if th.strategy not in THRESHOLD_STRATEGIES:
        raise ConfigError(f"threshold.strategy invalid: {th.strategy!r}")
    if th.strategy == "quantile_by_hour" and d.time_feature != "sincos":
        raise ConfigError(
            "threshold.strategy = 'quantile_by_hour' needs data.time_feature = 'sincos'"
        )
    if len(th.night_hours) != 2 or not 0.0 <= th.night_hours[0] < th.night_hours[1] <= 24.0:
        raise ConfigError("threshold.night_hours must be [start, end) within [0, 24]")
    if not 0.0 < th.target_fpr < 1.0:
        raise ConfigError("threshold.target_fpr must be in (0, 1)")
    if not 0.0 < ev.target_fpr < 1.0 or not 0.0 < ev.target_recall <= 1.0:
        raise ConfigError("eval.target_fpr / target_recall out of range")
    if any(not 0.0 < f < 1.0 for f in ev.fpr_grid):
        raise ConfigError("eval.fpr_grid values must be in (0, 1)")
    sv = cfg.supervised
    if sv.n_folds < 2:
        raise ConfigError("supervised.n_folds must be at least 2")
    if any(b <= 0 for b in sv.budgets):
        raise ConfigError("supervised.budgets must be positive label counts")
    unknown = set(sv.methods) - set(SUPERVISED_METHODS)
    if unknown:
        raise ConfigError(f"supervised.methods unknown: {sorted(unknown)}")
    if not 0.0 < sv.margin_quantile < 1.0:
        raise ConfigError("supervised.margin_quantile must be in (0, 1)")
    if sv.finetune_epochs <= 0 or sv.mlp_epochs <= 0 or sv.undersample_ratio <= 0:
        raise ConfigError("supervised epochs and undersample_ratio must be positive")


def load_config(path: str | Path) -> Config:
    """Parse a TOML file into a validated :class:`Config`."""
    path = Path(path)
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ConfigError(f"unknown top-level sections: {sorted(unknown)}")
    sections = {name: _build(cls, raw.get(name, {}), name) for name, cls in _SECTIONS.items()}
    cfg = Config(**sections, source_path=str(path))
    validate(cfg)
    return cfg
