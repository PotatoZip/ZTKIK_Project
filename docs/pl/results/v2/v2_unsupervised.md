> *Tłumaczenie dokumentu v2_unsupervised.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*
# Porównanie – autoenkoder a linie bazowe i ablacje

Wygenerowano poleceniem `fraud-ae compare` na podstawie `runs/*/metrics.json`. Progi to kwantyl 0.9 % wyników val-legit z każdego przebiegu, wyznaczony na podziale, na którym przebieg był uczony; liczby testowe pochodzą z nietkniętej części testowej tego podziału; przedziały to przedziały Wilsona 95 %. *Oszustwa testowe* to liczba oszustw w zbiorze testowym (237 = losowy podział v1, 473 = protokół zbiorczy (pooled), 74 = podział czasowy); *czułość na walidacji* wynosi n/a, gdy walidacja zawiera wyłącznie transakcje prawidłowe. *Czułość @ 1 % FPR* korzysta z progu wzorcowego (oracle) wyznaczonego na wynikach prawidłowych transakcji testowych (jakość uszeregowania). Kryterium: czułość ≥ 85 % i FPR < 1 %.

| Przebieg | Model | Podział | Wynik (score) | Ziarno (seed) | Ziarno danych | Oszustwa testowe | ROC-AUC | PR-AUC | Czułość na walidacji | FPR na teście | Czułość na teście [95 %] | Czułość @ 1 % FPR [95 %] | Precyzja | Spełnia |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|:---:|
| `ae_train80_dseed1` | AE 31-20-10-5 | random | mse | 42 | 1 | 473 | 0.9490 | 0.806 | n/a | 0.988% | **82.5%** [78.8%, 85.6%] | 82.5% [78.8%, 85.6%] | 58.2% | ❌ |
| `ae_pooled_dseed3` | AE 31-20-10-5 | random | mse | 42 | 3 | 473 | 0.9467 | 0.768 | n/a | 0.872% | **82.0%** [78.3%, 85.2%] | 82.2% [78.5%, 85.4%] | 44.0% | ❌ |
| `ae_pooled_dseed4` | AE 31-20-10-5 | random | mse | 42 | 4 | 473 | 0.9413 | 0.712 | n/a | 0.953% | **81.8%** [78.1%, 85.0%] | 82.0% [78.3%, 85.2%] | 41.7% | ❌ |
| `ae_train80_dseed4` | AE 31-20-10-5 | random | mse | 42 | 4 | 473 | 0.9496 | 0.785 | n/a | 0.893% | **81.2%** [77.4%, 84.4%] | 81.2% [77.4%, 84.4%] | 60.3% | ❌ |
| `ae_train80_dseed0` | AE 31-20-10-5 | random | mse | 42 | 0 | 473 | 0.9484 | 0.796 | n/a | 0.763% | **81.0%** [77.2%, 84.3%] | 81.6% [77.9%, 84.8%] | 63.9% | ❌ |
| `ae_pooled_dseed2` | AE 31-20-10-5 | random | mse | 42 | 2 | 473 | 0.9469 | 0.731 | n/a | 1.008% | **80.5%** [76.7%, 83.9%] | 80.5% [76.7%, 83.9%] | 40.0% | ❌ |
| `ae_train80_dseed2` | AE 31-20-10-5 | random | mse | 42 | 2 | 473 | 0.9503 | 0.786 | n/a | 0.886% | **80.3%** [76.5%, 83.7%] | 81.2% [77.4%, 84.4%] | 60.2% | ❌ |
| `ae_train80_dseed3` | AE 31-20-10-5 | random | mse | 42 | 3 | 473 | 0.9450 | 0.792 | n/a | 0.798% | **80.3%** [76.5%, 83.7%] | 81.2% [77.4%, 84.4%] | 62.7% | ❌ |
| `ae_by_hour_dseed0` | AE 31-20-10-5 | random | mse+hour | 42 | 0 | 473 | 0.9401 | 0.701 | n/a | 0.941% | **79.9%** [76.1%, 83.3%] | 80.3% [76.5%, 83.7%] | 41.5% | ❌ |
| `ae_pooled_dseed0` | AE 31-20-10-5 | random | mse | 42 | 0 | 473 | 0.9406 | 0.705 | n/a | 0.964% | **79.7%** [75.8%, 83.1%] | 80.3% [76.5%, 83.7%] | 40.8% | ❌ |
| `ae_pooled_dseed1` | AE 31-20-10-5 | random | mse | 42 | 1 | 473 | 0.9468 | 0.667 | n/a | 0.884% | **79.7%** [75.8%, 83.1%] | 79.7% [75.8%, 83.1%] | 42.9% | ❌ |
| `ae_vae_dseed0` | VAE 31-20-10-5 | random | recon_prob | 42 | 0 | 473 | 0.9501 | 0.620 | n/a | 0.932% | **79.3%** [75.4%, 82.7%] | 79.7% [75.8%, 83.1%] | 41.5% | ❌ |
| `ae_latent_gmm8_dseed0` | AE 31-20-10-5 | random | latent_gmm | 42 | 0 | 473 | 0.9439 | 0.362 | n/a | 0.897% | **55.0%** [50.5%, 59.4%] | 56.9% [52.4%, 61.3%] | 33.9% | ❌ |
| `ae_latent_gmm4_dseed0` | AE 31-20-10-5 | random | latent_gmm | 42 | 0 | 473 | 0.9402 | 0.339 | n/a | 0.913% | **51.6%** [47.1%, 56.1%] | 53.7% [49.2%, 58.1%] | 32.1% | ❌ |
| `ae_latent_nll_dseed0` | AE 31-20-10-5 | random | latent_nll | 42 | 0 | 473 | 0.8338 | 0.056 | n/a | 0.884% | **9.9%** [7.6%, 13.0%] | 12.9% [10.2%, 16.2%] | 8.6% | ❌ |

## Wariancja ziaren (seed)

Rodziny grupują katalogi `<run>_seed<n>` (ziarno modelu) lub `<run>_dseed<n>` (ziarno danych, czyli ponownie wylosowany podział transakcji prawidłowych) wraz z ich przebiegiem bazowym.

| Rodzina | Przebiegi | Czułość na walidacji: średnia ± odch. std. | Czułość na teście: średnia ± odch. std. | Test min – max |
|---|---:|---:|---:|---|
| `ae_train80` | 5 | n/a | 81.1% ± 0.9% | 80.3% – 82.5% |
| `ae_pooled` | 5 | n/a | 80.8% ± 1.1% | 79.7% – 82.0% |

## Rysunki

* porównanie czułości: `report/figures/v2_unsup_comparison_recall.png`
* wariancja ziaren (seed): `report/figures/v2_unsup_seed_variance.png`

## Z góry zarejestrowany wybór (faza 8)

Kandydaci na ziarnie danych 0: `train80`, `vae`, `latent_gmm4`, `latent_gmm8`, `latent_nll`, `by_hour` (konfiguracje `configs/v2/v2_unsup_*.toml`), odniesienie `ae_pooled_dseed0`.
Wybrano: **`train80`** – najwyższa zbiorcza czułość wśród kandydatów z FPR < 1 % na ziarnie danych 0 – i potwierdzono na ziarnach danych 1, 2, 3, 4 (rodzina `ae_train80` w tabeli wariancji ziaren) obok bazowego AE (rodzina `ae_pooled`).
