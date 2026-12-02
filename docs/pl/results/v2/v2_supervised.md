> *Tłumaczenie dokumentu v2_supervised.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*
# Porównanie – autoenkoder a linie bazowe i ablacje

Wygenerowano poleceniem `fraud-ae compare` na podstawie `runs/*/metrics.json`. Progi to kwantyl 0.9 % wyników val-legit z każdego przebiegu, wyznaczony na podziale, na którym przebieg był uczony; liczby testowe pochodzą z nietkniętej części testowej tego podziału; przedziały to przedziały Wilsona 95 %. *Oszustwa testowe* to liczba oszustw w zbiorze testowym (237 = losowy podział v1, 473 = protokół zbiorczy (pooled), 74 = podział czasowy); *czułość na walidacji* wynosi n/a, gdy walidacja zawiera wyłącznie transakcje prawidłowe. *Czułość @ 1 % FPR* korzysta z progu wzorcowego (oracle) wyznaczonego na wynikach prawidłowych transakcji testowych (jakość uszeregowania). Kryterium: czułość ≥ 85 % i FPR < 1 %.

| Przebieg | Model | Podział | Wynik (score) | Ziarno (seed) | Ziarno danych | Oszustwa testowe | ROC-AUC | PR-AUC | Czułość na walidacji | FPR na teście | Czułość na teście [95 %] | Czułość @ 1 % FPR [95 %] | Precyzja | Spełnia |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|:---:|
| `sup_hybrid_hgb` | HGB on [x, residual, AE score] | random | hybrid_hgb (oof) | 42 | 42 | 473 | 0.9802 | 0.879 | n/a | 0.886% | **89.6%** [86.6%, 92.1%] | 90.1% [87.0%, 92.4%] | 45.8% | ✅ |
| `sup_hgb` | HGB (balanced) | random | hgb (oof) | 42 | 42 | 473 | 0.9743 | 0.880 | n/a | 0.909% | **89.2%** [86.1%, 91.7%] | 89.2% [86.1%, 91.7%] | 45.0% | ✅ |
| `sup_logreg` | LogReg (balanced) | random | logreg (oof) | 42 | 42 | 473 | 0.9753 | 0.804 | n/a | 0.918% | **88.8%** [85.6%, 91.3%] | 89.0% [85.9%, 91.5%] | 44.7% | ✅ |
| `sup_hgb_under` | HGB (under-sampled legit) | random | hgb_under (oof) | 42 | 42 | 473 | 0.9784 | 0.834 | n/a | 0.920% | **88.4%** [85.2%, 91.0%] | 88.4% [85.2%, 91.0%] | 44.5% | ✅ |
| `sup_hybrid_logreg` | LogReg on [x, residual, AE score] | random | hybrid_logreg (oof) | 42 | 42 | 473 | 0.9763 | 0.773 | n/a | 0.879% | **88.2%** [84.9%, 90.8%] | 88.4% [85.2%, 91.0%] | 45.6% | ✅ |
| `sup_neg_ae` | AE + margin loss on frauds | random | neg_ae (oof) | 42 | 42 | 473 | 0.9662 | 0.767 | n/a | 0.941% | **87.3%** [84.0%, 90.0%] | 87.7% [84.5%, 90.4%] | 43.7% | ✅ |
| `sup_mlp` | MLP 31-20-10-1 (balanced batches) | random | mlp (oof) | 42 | 42 | 473 | 0.9679 | 0.831 | n/a | 0.803% | **86.9%** [83.6%, 89.6%] | 86.9% [83.6%, 89.6%] | 47.5% | ✅ |
| `sup_sad_ae` | AE + Deep-SAD latent term | random | sad_ae (oof) | 42 | 42 | 473 | 0.9718 | 0.846 | n/a | 0.902% | **86.7%** [83.3%, 89.4%] | 86.9% [83.6%, 89.6%] | 44.5% | ✅ |
| `ae_pooled` | AE 31-20-10-5 | random | mse | 42 | 42 | 473 | 0.9506 | 0.660 | n/a | 0.955% | **80.8%** [77.0%, 84.1%] | 80.8% [77.0%, 84.1%] | 41.4% | ❌ |

## Rysunki

* porównanie czułości: `report/figures/v2_sup_comparison_recall.png`
