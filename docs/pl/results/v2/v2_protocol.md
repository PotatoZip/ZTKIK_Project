> *Tłumaczenie dokumentu v2_protocol.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*
# Porównanie – autoenkoder a linie bazowe i ablacje

Wygenerowano poleceniem `fraud-ae compare` na podstawie `runs/*/metrics.json`. Progi to kwantyl 0.9 % wyników val-legit z każdego przebiegu, wyznaczony na podziale, na którym przebieg był uczony; liczby testowe pochodzą z nietkniętej części testowej tego podziału; przedziały to przedziały Wilsona 95 %. *Oszustwa testowe* to liczba oszustw w zbiorze testowym (237 = losowy podział v1, 473 = protokół zbiorczy (pooled), 74 = podział czasowy); *czułość na walidacji* wynosi n/a, gdy walidacja zawiera wyłącznie transakcje prawidłowe. *Czułość @ 1 % FPR* korzysta z progu wzorcowego (oracle) wyznaczonego na wynikach prawidłowych transakcji testowych (jakość uszeregowania). Kryterium: czułość ≥ 85 % i FPR < 1 %.

| Przebieg | Model | Podział | Wynik (score) | Ziarno (seed) | Ziarno danych | Oszustwa testowe | ROC-AUC | PR-AUC | Czułość na walidacji | FPR na teście | Czułość na teście [95 %] | Czułość @ 1 % FPR [95 %] | Precyzja | Spełnia |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|:---:|
| `ae_literature` | AE 31-20-10-5 | random | mse | 42 | 42 | 492 | 0.9476 | 0.766 | n/a | 0.865% | **82.3%** [78.7%, 85.4%] | 82.5% [78.9%, 85.6%] | 45.2% | ❌ |
| `ae_pooled_dseed3` | AE 31-20-10-5 | random | mse | 42 | 3 | 473 | 0.9467 | 0.768 | n/a | 0.872% | **82.0%** [78.3%, 85.2%] | 82.2% [78.5%, 85.4%] | 44.0% | ❌ |
| `ae_pooled` | AE 31-20-10-5 | random | mse | 42 | 42 | 473 | 0.9506 | 0.660 | n/a | 0.955% | **80.8%** [77.0%, 84.1%] | 80.8% [77.0%, 84.1%] | 41.4% | ❌ |
| `ae_pooled_dseed2` | AE 31-20-10-5 | random | mse | 42 | 2 | 473 | 0.9469 | 0.731 | n/a | 1.008% | **80.5%** [76.7%, 83.9%] | 80.5% [76.7%, 83.9%] | 40.0% | ❌ |
| `ae_pooled_dseed0` | AE 31-20-10-5 | random | mse | 42 | 0 | 473 | 0.9406 | 0.705 | n/a | 0.964% | **79.7%** [75.8%, 83.1%] | 80.3% [76.5%, 83.7%] | 40.8% | ❌ |
| `ae_pooled_dseed1` | AE 31-20-10-5 | random | mse | 42 | 1 | 473 | 0.9468 | 0.667 | n/a | 0.884% | **79.7%** [75.8%, 83.1%] | 79.7% [75.8%, 83.1%] | 42.9% | ❌ |
| `ae_base` | AE 31-20-10-5 | random | mse | 42 | 42 | 237 | 0.9381 | 0.538 | 84.3% | 0.955% | **77.2%** [71.5%, 82.1%] | 77.2% [71.5%, 82.1%] | 25.3% | ❌ |
| `baseline_pca_k15_pooled` | PCA k=15 | random | pca_k15 | 42 | 42 | 473 | 0.9527 | 0.498 | n/a | 0.953% | **73.2%** [69.0%, 76.9%] | 73.4% [69.2%, 77.1%] | 39.1% | ❌ |
| `baseline_pca_k10_pooled` | PCA k=10 | random | pca_k10 | 42 | 42 | 473 | 0.9476 | 0.456 | n/a | 0.950% | **61.5%** [57.1%, 65.8%] | 62.6% [58.1%, 66.8%] | 35.1% | ❌ |
| `baseline_pca_k5_pooled` | PCA k=5 | random | pca_k5 | 42 | 42 | 473 | 0.9470 | 0.432 | n/a | 0.909% | **60.5%** [56.0%, 64.8%] | 61.1% [56.6%, 65.4%] | 35.7% | ❌ |
| `baseline_iforest_pooled` | IsolationForest (200 trees) | random | iforest | 42 | 42 | 473 | 0.9514 | 0.373 | n/a | 0.967% | **57.5%** [53.0%, 61.9%] | 58.4% [53.9%, 62.7%] | 33.2% | ❌ |

## Wariancja ziaren (seed)

Rodziny grupują katalogi `<run>_seed<n>` (ziarno modelu) lub `<run>_dseed<n>` (ziarno danych, czyli ponownie wylosowany podział transakcji prawidłowych) wraz z ich przebiegiem bazowym.

| Rodzina | Przebiegi | Czułość na walidacji: średnia ± odch. std. | Czułość na teście: średnia ± odch. std. | Test min – max |
|---|---:|---:|---:|---|
| `ae_pooled` | 5 | n/a | 80.5% ± 1.0% | 79.7% – 82.0% |

## Rysunki

* porównanie czułości: `report/figures/v2_protocol_comparison_recall.png`
* wariancja ziaren (seed): `report/figures/v2_protocol_seed_variance.png`
