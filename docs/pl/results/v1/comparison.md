> *Tłumaczenie dokumentu comparison.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*
# Porównanie – autoenkoder a linie bazowe i ablacje

Wygenerowano poleceniem `fraud-ae compare` na podstawie `runs/*/metrics.json`. Progi to kwantyl 0.9 % wyników transakcji prawidłowych (val-legit) z każdego przebiegu; liczby testowe pochodzą z nietkniętego podziału testowego; przedziały to przedziały Wilsona 95 %. *Czułość @ 1 % FPR* korzysta z progu wzorcowego (oracle) wyznaczonego na wynikach prawidłowych transakcji testowych (jakość uszeregowania). Kryterium: czułość ≥ 85 % i FPR < 1 %.

| Przebieg | Model | Podział | Wynik (score) | Ziarno (seed) | ROC-AUC | PR-AUC | Czułość na walidacji | FPR na teście | Czułość na teście [95 %] | Czułość @ 1 % FPR [95 %] | Precyzja | Spełnia |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|:---:|
| `ae_latent_3` | AE 31-20-10-3 | random | mse | 42 | 0.9306 | 0.556 | 83.9% | 0.923% | **78.5%** [72.8%, 83.2%] | 78.9% [73.3%, 83.6%] | 26.2% | ❌ |
| `ae_no_time` | AE 29-20-10-5 | random | mse | 42 | 0.9294 | 0.656 | 85.6% | 0.932% | **78.5%** [72.8%, 83.2%] | 78.5% [72.8%, 83.2%] | 26.1% | ❌ |
| `ae_latent_8` | AE 31-20-10-8 | random | mse | 42 | 0.9213 | 0.537 | 84.7% | 0.987% | **77.6%** [71.9%, 82.5%] | 78.1% [72.4%, 82.9%] | 24.8% | ❌ |
| `ae_score_mahalanobis` | AE 31-20-10-5 | random | mahalanobis | 42 | 0.9436 | 0.643 | 85.2% | 0.934% | **77.6%** [71.9%, 82.5%] | 77.6% [71.9%, 82.5%] | 25.8% | ❌ |
| `ae_base` | AE 31-20-10-5 | random | mse | 42 | 0.9381 | 0.538 | 84.3% | 0.955% | **77.2%** [71.5%, 82.1%] | 77.2% [71.5%, 82.1%] | 25.3% | ❌ |
| `ae_epochs_200` | AE 31-20-10-5 | random | mse | 42 | 0.9384 | 0.540 | 84.3% | 0.999% | **77.2%** [71.5%, 82.1%] | 77.2% [71.5%, 82.1%] | 24.4% | ❌ |
| `ae_base_seed0` | AE 31-20-10-5 | random | mse | 0 | 0.9324 | 0.611 | 83.1% | 0.881% | **76.8%** [71.0%, 81.7%] | 76.8% [71.0%, 81.7%] | 26.7% | ❌ |
| `ae_base_seed1` | AE 31-20-10-5 | random | mse | 1 | 0.9328 | 0.619 | 83.9% | 0.916% | **76.8%** [71.0%, 81.7%] | 77.6% [71.9%, 82.5%] | 26.0% | ❌ |
| `ae_score_standardized` | AE 31-20-10-5 | random | standardized | 42 | 0.9364 | 0.591 | 84.7% | 0.990% | **76.4%** [70.6%, 81.3%] | 76.4% [70.6%, 81.3%] | 24.4% | ❌ |
| `ae_base_seed2` | AE 31-20-10-5 | random | mse | 2 | 0.9351 | 0.611 | 84.3% | 0.936% | **75.9%** [70.1%, 80.9%] | 75.9% [70.1%, 80.9%] | 25.4% | ❌ |
| `ae_base_seed3` | AE 31-20-10-5 | random | mse | 3 | 0.9300 | 0.541 | 83.1% | 0.913% | **75.9%** [70.1%, 80.9%] | 76.4% [70.6%, 81.3%] | 25.8% | ❌ |
| `ae_batchnorm` | AE 31-20-10-5 +BN | random | mse | 42 | 0.9375 | 0.513 | 84.3% | 1.001% | **75.9%** [70.1%, 80.9%] | 75.9% [70.1%, 80.9%] | 24.1% | ❌ |
| `ae_temporal` | AE 31-20-10-5 | temporal | mse | 42 | 0.9506 | 0.227 | 75.4% | 0.528% | **73.0%** [61.9%, 81.8%] | 79.7% [69.2%, 87.3%] | 15.3% | ❌ |
| `baseline_pca_k15` | PCA k=15 | random | pca_k15 | 42 | 0.9399 | 0.368 | 76.3% | 0.953% | **70.0%** [63.9%, 75.5%] | 70.0% [63.9%, 75.5%] | 23.5% | ❌ |
| `baseline_pca_k15_temporal` | PCA k=15 | temporal | pca_k15 | 42 | 0.9632 | 0.122 | 64.9% | 0.558% | **60.8%** [49.4%, 71.1%] | 78.4% [67.7%, 86.2%] | 12.5% | ❌ |
| `baseline_pca_k10` | PCA k=10 | random | pca_k10 | 42 | 0.9341 | 0.331 | 63.1% | 0.950% | **59.9%** [53.6%, 65.9%] | 60.3% [54.0%, 66.4%] | 20.9% | ❌ |
| `baseline_pca_k5` | PCA k=5 | random | pca_k5 | 42 | 0.9335 | 0.310 | 62.3% | 0.909% | **58.6%** [52.3%, 64.7%] | 59.5% [53.1%, 65.5%] | 21.3% | ❌ |
| `baseline_iforest` | IsolationForest (200 trees) | random | iforest | 42 | 0.9398 | 0.248 | 58.9% | 0.967% | **56.1%** [49.8%, 62.3%] | 57.0% [50.6%, 63.1%] | 19.5% | ❌ |
| `baseline_pca_k10_temporal` | PCA k=10 | temporal | pca_k10 | 42 | 0.9590 | 0.082 | 50.9% | 0.542% | **54.1%** [42.8%, 64.9%] | 68.9% [57.7%, 78.3%] | 11.5% | ❌ |
| `baseline_pca_k5_temporal` | PCA k=5 | temporal | pca_k5 | 42 | 0.9542 | 0.062 | 40.4% | 0.553% | **43.2%** [32.6%, 54.6%] | 55.4% [44.1%, 66.2%] | 9.3% | ❌ |
| `baseline_iforest_temporal` | IsolationForest (200 trees) | temporal | iforest | 42 | 0.9507 | 0.046 | 28.1% | 0.643% | **39.2%** [28.9%, 50.6%] | 55.4% [44.1%, 66.2%] | 7.4% | ❌ |

## Wariancja ziaren (seed)

| Rodzina | Ziarna (seed) | Czułość na walidacji: średnia ± odch. std. | Czułość na teście: średnia ± odch. std. | Test min – max |
|---|---:|---:|---:|---|
| `ae_base` | 5 | 83.7% ± 0.6% | 76.5% ± 0.6% | 75.9% – 77.2% |

## Rysunki

* porównanie czułości: `report/figures/comparison_recall.png`
* wariancja ziaren (seed): `report/figures/seed_variance.png`
