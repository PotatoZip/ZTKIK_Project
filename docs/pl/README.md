> *Tłumaczenie dokumentu README.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*
# Projekt 12: Wykrywanie oszustw w transakcjach bankowych za pomocą głębokiego autoenkodera

Projekt zaliczeniowy z przedmiotu ZTKIK. Autoenkoder w PyTorch jest uczony wyłącznie na prawidłowych transakcjach
kartami płatniczymi. Transakcja jest oznaczana jako oszustwo, gdy jej błąd rekonstrukcji (MSE) przekracza
próg wybrany na prawidłowych danych walidacyjnych. Kryterium sukcesu z abstraktu to
**czułość (*recall*) ≥ 85 % przy odsetku fałszywych alarmów (FPR) < 1 %** na wydzielonym zbiorze testowym.

* Raport znajduje się w `report/report.md`. Jest generowany z `report/report_template.md` poleceniem `fraud-ae report`,
  a każda liczba pochodzi z artefaktu JSON. Abstrakt: `assignment.md`. Plan działań (Roadmap): `ROADMAP.md`.
  Projekt i decyzje: `ARCHITECTURE.md`. Dziennik zmian: `report/CHANGELOG.md`. Dziennik promptów:
  `report/prompt_log.md`.
* Wynik w jednym zdaniu (v1, AE uczony tylko na transakcjach prawidłowych): czułość na zbiorze testowym wynosi **77,2 %**
  [71,5 %, 82,1 %] przy FPR 0,955 %. Połowa kryterium dotycząca FPR jest spełniona, natomiast połowa dotycząca
  czułości 85 % nie jest, zarówno dla modelu bazowego, jak i dla wszystkich jedenastu wariantów. AE nadal przewyższa
  PCA (70,0 % w najlepszym przypadku) i Isolation Forest (56,1 %) przy tym samym FPR. Na wszystkich 473 oszustwach
  (Roadmap v2) czułość wynosi 80,8 % [77,0 %, 84,1 %].
* Wynik w jednym zdaniu (v2, etykiety wewnątrz modelu): przy użyciu etykietowanych oszustw w trybie *out-of-fold*
  (5 foldów, każde oszustwo jest oceniane przez model, który go nie widział) każda metoda spełnia kryterium.
  Gradient boosting osiąga **89,2 %** [86,1 %, 91,7 %] przy FPR 0,91 %, a sam autoenkoder z funkcją straty
  typu *margin loss* 87,3 % [84,0 %, 90,0 %] przy 0,94 %. AE jako dodatkowa cecha nie wnosi nic mierzalnego.
  25 etykiet na fold daje 1–3 pp, a do osiągnięcia 85 % potrzeba około 50 (kamień milowy M5, Faza 9).
* Zbiór danych to Kaggle *Credit Card Fraud Detection* (ULB MLG): 284 807 transakcji, w tym 492 oszustwa
  (283 726 i 473 po usunięciu 1 081 dokładnych duplikatów). Archiwum zip z Kaggle należy umieścić jako `dataset.zip`
  (ignorowane przez git). Polecenie `fraud-ae prepare` rozpakowuje je i weryfikuje sha256 pliku CSV przypięte w konfiguracjach.

## Konfiguracja środowiska (tylko CPU, Python 3.11, [uv](https://docs.astral.sh/uv/))

```bash
uv sync --group dev          # creates .venv with the CPU torch wheel
uv run fraud-ae --help
uv run pytest                # unit tests use a synthetic dataset, no download needed
uv run ruff check src tests
scripts/check.sh             # format check + lint + tests + version (the hardening gate)
```

## Uruchamianie czterech faz projektu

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
uv run fraud-ae report                                                    # 6. render report/report.md from the artifacts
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
```

Odtworzenie całego badania z czystego checkoutu (CPU, ≈ 10 min) wymaga następujących kroków: `uv sync --group dev`,
umieszczenia `dataset.zip`, następnie `uv run fraud-ae all --config configs/base.toml --run runs/ae/ae_base`,
a po nim `scripts/ablations/run_ablations.sh`. Ostatni krok nadpisuje `results/v1/comparison.md`,
`report/figures/*` i `report/report.md`. Następnie `uv run pytest` sprawdza, że zatwierdzony
raport jest równy temu, co powstaje z artefaktów.

Polecenie `prepare` zapisuje `data/processed/{splits.npz, scaler.joblib, feature_names.json, data_report.json}`
oraz rysunki EDA w `report/figures/eda_*.png`. Z opcją `--synthetic` zapisuje zamiast tego do
`data/processed/synthetic/`, dzięki czemu rzeczywiste artefakty nigdy nie są nadpisywane.

Każdy katalog uruchomienia (*run*) zawiera `config.toml` (migawkę; jest to *efektywna* konfiguracja, jeśli użyto nadpisań `--epochs` /
`--seed` / `--data-seed`), `model.pt` (najlepszy punkt kontrolny), `history.csv`,
`train_summary.json`, `score_calibration.npz`, `scores_{val,test}.npz`, `threshold.json`,
`metrics.json` (zawiera `meets_target`), `figures/` oraz, po `fraud-ae diagnose`,
`diagnostics.json` i `figures/missed_frauds.png`. Opcja `--synthetic` w poleceniach `train` / `threshold` /
`evaluate` / `diagnose` odczytuje podziały zapisane przez `prepare --synthetic`. Polecenia `threshold` i
`evaluate` czytają migawkę `config.toml` danego uruchomienia, więc ocena wyników zawsze odpowiada wytrenowanemu
modelowi. Z tego powodu uruchomienie z `--data-seed` wymaga tej flagi tylko w `prepare` / `train`. Etykiety zbioru testowego są czytane
po raz pierwszy dopiero przez `evaluate`.

## Struktura repozytorium

```
README.md  LICENSE  pyproject.toml  uv.lock          punkt wejścia, licencja, pakietowanie (instaluje CLI `fraud-ae`)
docs/
  assignment.md                 treść zadania kursowego (opis projektu 12)
  en/                           ARCHITECTURE.md (projekt i ADR), ROADMAP.md (plan v1 / v2 i wyniki)
  pl/                           polskie tłumaczenie README, ARCHITECTURE, ROADMAP, raportu i wyników
configs/
  base.toml                     domyślny eksperyment (podział losowy, wynik MSE, latent 5)
  ablations/                    ablation_*.toml: rozmiar latent, brak cechy czasu, metoda wyniku, BatchNorm, podział czasowy
  v2/                           v2_pooled / v2_literature: protokół pomiarowy v2; v2_unsup_*: kandydaci Fazy 8;
                                v2_supervised: metody Fazy 9 i ustalone hiperparametry
scripts/
  check.sh                      bramka utwardzania: ruff, pytest, test CLI
  ablations/run_ablations.sh    wszystkie uruchomienia v1, linie bazowe, porównanie
  v2/run_v2_*.sh                protokół (7), nienadzorowane (8), nadzorowane (9), odporność (10)
  migrate_layout.py             jednorazowa migracja runs/ i data/ do tego układu (zachowana dla porządku)
src/fraud_ae/
  cli.py  config.py             punkt wejścia `fraud-ae`; zamrożone dataclasses konfiguracji + pomocnik rodzin uruchomień
  dataset/                      data (potok Fazy 1, podziały), synthetic (mała ramka dla testów)
  models/                       model (AE / VAE), train, baselines (PCA, iForest), supervised, semi (dostrajane AE)
  scoring/                      scoring (wyniki z residuów i z przestrzeni latentnej), threshold (kwantyl, segmentowany godzinowo, ...)
  evaluation/                   evaluate (metryki, CI), diagnose (pominięte oszustwa), robustness (rolling, wariancja, ewazja)
  reporting/                    plots (wszystkie rysunki), report (renderer szablonu)
tests/                          zestaw pytest na syntetycznej ramce podobnej do creditcard (fraud_ae.dataset.synthetic)
data/
  raw/                          rozpakowany CSV (ignorowany przez git)
  processed/<variant>/          splits, scaler, data_report.json dla każdego wariantu: base, pooled, pooled_dseed<N>, pooled80_dseed<N>,
                                literature, no_time, temporal, *_synthetic (ignorowane przez git)
runs/{ae,baselines,supervised}/<run>   jeden katalog na eksperyment, grupowany prefiksem nazwy uruchomienia, ignorowany przez git
results/
  v1/                           comparison.md, ablations_phase4.md
  v2/                           v2_protocol / v2_unsupervised / v2_supervised / v2_few_label / v2_robustness (.md, .json)
report/                         report.md (wyrenderowany), report_template.md (źródło prawdy), CHANGELOG.md, prompt_log.md,
                                figures/ (PNG), latex/ (report.tex + PDF)
```

## Status

Wersja v1 (Fazy 0–6, kamień milowy M3, pakiet do oddania) jest ukończona, a raport w `report/report.md`
jest jej produktem końcowym. **Roadmap v2** obejmuje Fazy 7–11: protokół zbiorczy oszustw, pułap metod nienadzorowanych,
w pełni nadzorowane klasyfikatory obok słabo nadzorowanego AE i modelu hybrydowego, odporność oraz raport v2.
Jest to plan osiągnięcia kryterium 85 % / 1 % i znajduje się w `ROADMAP.md`. W **Fazie 7** (kamień milowy
M4) ten sam autoenkoder zmierzony na wszystkich 473 oszustwach osiąga 80,8 % [77,0 %, 84,1 %] przy FPR
0,955 % (80,5 % ± 1,0 % dla pięciu podziałów danych prawidłowych). Diagnoza potwierdza, że 91 pominiętych
oszustw nie daje się odróżnić od wierszy prawidłowych na podstawie błędu rekonstrukcji. W **Fazie 8** (wersja
1.2.0) wykazano pułap metod uczonych tylko na danych prawidłowych. Więcej danych uczących, VAE z prawdopodobieństwem
rekonstrukcji, wyniki oparte na gęstości w przestrzeni latentnej i progi segmentowane godzinowo utrzymują się na poziomie ≈ 81–82 % przy 1 % FPR
(najlepsza średnia z pięciu podziałów 81,1 % ± 0,9 %, najlepszy pojedynczy podział 82,5 %). W **Fazie 9** (wersja 1.3.0,
kamień milowy M5) etykietowane oszustwa wewnątrz modelu zostały ocenione w trybie *out-of-fold* na wszystkich 473
oszustwach. Każda metoda spełnia kryterium: gradient boosting osiąga 89,2 % [86,1 %, 91,7 %], a autoenkoder
dostrojony z funkcją straty typu *margin loss* 87,3 % [84,0 %, 90,0 %], wszystkie przy FPR < 1 %. AE jako
cecha nie wnosi nic mierzalnego, gdy etykiety są dostępne. Dalej planowane są Faza 10 (odporność zwycięskich metod)
i Faza 11 (raport v2). Poniższe sekcje to robocze notatki z poszczególnych faz. Wyniki są w
`ROADMAP.md`, a każda zmiana w `report/CHANGELOG.md`. Raport v1 pozostaje niezmieniony do Fazy 11.

### Faza 1: dane (`fraud-ae prepare`, seed 42)

| Podział | Prawidłowe | Oszustwa | Razem | Udział oszustw |
|---|---:|---:|---:|---:|
| train | 169,952 | 0 | 169,952 | 0.000% |
| val | 56,651 | 236 | 56,887 | 0.415% |
| test | 56,650 | 237 | 56,887 | 0.417% |
| **all** | 283,253 | 473 | 283,726 | 0.167% |

* Potok składa się z następujących kroków: rozpakowanie → sha256 → usunięcie 1 081 dokładnych duplikatów (19 z nich to oszustwa) → `log1p(Amount)`,
  `sin`/`cos` godziny doby, `V1..V28` bez zmian (31 wejść) → podział z ziarnem (dane prawidłowe 60/20/20 %,
  oszustwa 50/50 val/test, żadne w zbiorze uczącym) → `StandardScaler` dopasowany tylko na zbiorze uczącym.
* EDA (`report/figures/eda_*.png`): udział oszustw wynosi 0,167 %. Mediana kwoty wynosi 22,00 dla transakcji prawidłowych wobec 9,82
  dla oszustw, a 1 808 wierszy ma zerową kwotę. *Częstość* oszustw osiąga szczyt w nocy (godzina 2: 1,45 %, godzina 4:
  1,04 % wobec 0,167 % ogółem), podczas gdy ruch jest najmniejszy. Uzasadnia to cechę godziny doby.
* Niezmienniki objęte testami (`tests/test_data.py`): brak oszustw w zbiorze uczącym, podziały rozłączne i pokrywające całość,
  podział z ziarnem odtwarzalny, statystyki skalera równe statystykom zbioru uczącego, brak duplikatów wierszy między
  podziałami, niezgodność sha256 odrzucana oraz cykl zapisu i odczytu artefaktów.

### Faza 2: uczenie (`fraud-ae train --run runs/ae/ae_base`, seed 42)

| | |
|---|---|
| Model | 31 → 20 → 10 → 5 → 10 → 20 → 31, ELU, wyjście liniowe, 1 836 parametrów |
| Optymalizator | Adam lr 1e-3, weight decay 1e-5, batch 512, `ReduceLROnPlateau` |
| Wybór | najniższy MSE na 56 651 prawidłowych wierszach walidacyjnych (bez użycia etykiet oszustw) |
| Wynik | val-legit MSE 0,770 (epoka 1) → **0,420** (najlepsza, epoka 99); train MSE 0,418; 100/100 epok, 31 s na CPU |

Limit 100 epok zadziałał wcześniej niż wczesne zatrzymanie (patience 10). Krzywa jest płaska, ale nadal
powoli opada, więc dłuższy harmonogram jest kandydatem do ablacji w Fazie 4. Rysunek:
`report/figures/training_curves_ae_base.png`. Dwa uruchomienia z tym samym ziarnem dają
identyczne straty w `history.csv` (różni się tylko kolumna `seconds` z czasem zegarowym) oraz
identyczny bajt w bajt `model.pt`. Determinizm sprawdzono testem jednostkowym na syntetycznym podziale i na rzeczywistych danych.

### Faza 3: wyniki i próg (`fraud-ae threshold --run runs/ae/ae_base`)

Wyniki (*score*) są obliczane z reszty rekonstrukcji `x − AE(x)`. Statystyki kalibracyjne dla
metod innych niż prosta pochodzą wyłącznie z prawidłowych wierszy walidacyjnych. Główny próg to
kwantyl `1 − 0.009` wyników prawidłowych wierszy walidacyjnych, więc kryterium FPR jest spełnione
z konstrukcji, bez czytania jakiejkolwiek etykiety oszustwa. W tej fazie podano tylko liczby walidacyjne. Zbiór testowy jest
oceniany i zapisywany, ale po raz pierwszy ewaluowany dopiero w Fazie 4.

| Metoda wyniku | Próg (kwantyl 0,9 %) | Val FPR | Val recall (236 oszustw) |
|---|---:|---:|---:|
| `mse` (główna) | 1.862 | 0.900 % | 84.3 % |
| `standardized` | 155.7 | 0.900 % | 84.7 % |
| `mahalanobis` | 259.0 | 0.900 % | 85.2 % |

Strategie półnadzorowane (`youden`, `max_f1`) używają etykiet oszustw ze zbioru walidacyjnego i są podawane
wyłącznie dla porównania. Youden daje FPR 2,1–2,5 % (czułość 87 %), a max-F1 ≈ 0,2 % FPR (74–77 %
czułości). Rysunek: `report/figures/score_histogram_val_ae_base.png`.

### Faza 4: ewaluacja na zbiorze testowym (`fraud-ae evaluate --run runs/ae/ae_base`, kamień milowy M2)

Próg jest tym, który wybrano na danych walidacyjnych w Fazie 3 (1,862, `mse`). Etykiety testowe są
tu czytane po raz pierwszy. Przedziały to przedziały Wilsona 95 %. Stratyfikowany bootstrap
z 1 000 prób zgadza się z nimi w granicach 0,3 pp.

| Metryka (56 650 prawidłowych / 237 oszustw w zbiorze testowym) | Wartość |
|---|---:|
| ROC-AUC / PR-AUC (average precision) | 0.938 / 0.538 |
| Czułość przy FPR wzorcowym (*oracle*) 0,1 % / 0,5 % / 1 % / 2 % | 47.3 % / 74.7 % / 77.2 % / 78.9 % |
| Przy progu wybranym na val: TP / FP / TN / FN | 183 / 541 / 56 109 / 54 |
| Czułość (recall) | **77.2 %** [71.5 %, 82.1 %] |
| FPR | 0.955 % [0.878 %, 1.038 %] |
| Precyzja / F1 | 25.3 % / 0.381 |
| Kryterium recall ≥ 85 % i FPR < 1 % (TP ≥ 202, FP ≤ 566) | niespełnione (część dotycząca FPR spełniona) |

Krzywa czułości względem FPR ma plateau na poziomie 77–79 % między 0,3 % a 2 % FPR i przekracza 85 %
dopiero w pobliżu 7 % FPR. Mniej więcej jedna piąta oszustw testowych jest rekonstruowana równie dobrze jak wiersze prawidłowe, a
żaden próg tego nie naprawi. Największe stosunki reszt oszustw do prawidłowych dotyczą V17, V14, V12, V10 i
V16. Rysunki: `report/figures/{roc_pr,recall_vs_fpr,threshold_sweep,score_histogram,per_feature_residuals}_test_ae_base.png`.

Bramka decyzyjna (`scripts/ablations/run_ablations.sh`, pełna tabela w `results/v1/ablations_phase4.md`)
korzysta z jednego katalogu uruchomienia na wiersz, a próg jest zawsze równy 0,9 % kwantylowi val-legit:

| Wariant | Val recall | Test FPR | Test recall [95 %] |
|---|---:|---:|---|
| base (`mse`, latent 5, seed 42) | 84.3 % | 0.955 % | 77.2 % [71.5, 82.1] |
| wynik `standardized` / `mahalanobis` | 84.7 % / 85.2 % | 0.990 % / 0.934 % | 76.4 % / 77.6 % |
| latent 3 / 8 | 83.9 % / 84.7 % | 0.923 % / 0.987 % | 78.5 % / 77.6 % |
| bez cechy godziny doby (29 wejść) | 85.6 % | 0.932 % | 78.5 % [72.8, 83.2] |
| 200 epok | 84.3 % | 0.999 % | 77.2 % |
| ziarna 0–3 (+ 42) | 83.1–84.3 % | 0.88–0.94 % | 75.9–77.2 % (średnia 76.5 %) |

Żaden wariant nie spełnia kryterium. Czułość testowa tej rodziny modeli wynosi 76–79 % przy górnych
granicach przedziałów ufności ≤ 83 %, podczas gdy walidacyjna połowa oszustw jest konsekwentnie łatwiejsza o 6–8 pp.
Rozrzut między ziarnami wynosi ±0,7 pp, więc różnica nie jest szumem. Wybór na podstawie walidacji (uczciwy
protokół) wskazałby `mahalanobis`, co daje 77,6 % na zbiorze testowym. Fazy 5–6 zatem porównują model
z liniami bazowymi PCA i Isolation Forest oraz raportują niedobór wraz z jego przyczynami zamiast
dalszego strojenia na zbiorze testowym.

### Faza 5: linie bazowe i ablacje (`fraud-ae baselines`, `fraud-ae compare`)

Błąd rekonstrukcji PCA(k) i 200-drzewowy Isolation Forest są dopasowywane na tych samych 169 952
prawidłowych wierszach uczących, progowane tym samym 0,9 % kwantylem val-legit i oceniane przez ten
sam ewaluator, więc każdy poniższy wiersz to jeden `runs/<name>/metrics.json`. Pełna tabela z ROC/PR-AUC,
czułością wzorcową (*oracle*) przy 1 % FPR i precyzją znajduje się w `results/v1/comparison.md`. Rysunki to
`report/figures/comparison_recall.png` i `report/figures/seed_variance.png`.

| Model (podział losowy, 237 oszustw testowych) | ROC-AUC | Test FPR | Test recall [Wilson 95 %] |
|---|---:|---:|---|
| **AE 31-20-10-5, `mse`** (`ae_base`) | 0.938 | 0.955 % | **77.2 %** [71.5, 82.1] |
| AE, latent 3 / bez cechy godziny (najlepsze warianty) | 0.931 / 0.929 | 0.92 % / 0.93 % | 78.5 % [72.8, 83.2] |
| AE + BatchNorm (`ae_batchnorm`) | 0.938 | 1.001 % | 75.9 % [70.1, 80.9] |
| PCA k = 15 (`baseline_pca_k15`, 55,8 % wariancji) | 0.940 | 0.953 % | 70.0 % [63.9, 75.5] |
| PCA k = 10 | 0.934 | 0.950 % | 59.9 % [53.6, 65.9] |
| PCA k = 5 (to samo wąskie gardło co w AE) | 0.934 | 0.909 % | 58.6 % [52.3, 64.7] |
| Isolation Forest (`baseline_iforest`) | 0.940 | 0.967 % | 56.1 % [49.8, 62.3] |

* Nieliniowy AE przewyższa liniowy autoenkoder o tym samym wąskim gardle o 19 pp, a
  Isolation Forest o 21 pp przy tym samym FPR, choć wszystkie ROC-AUC wynoszą ≈ 0,93–0,94. Różnica
  koncentruje się w obszarze niskiego FPR, który ma znaczenie. Żaden model nie spełnia kryterium.
* BatchNorm (ADR 6) kosztuje 1,3 pp i podnosi FPR do 1,001 %, czyli nie spełnia też połowy kryterium dotyczącej FPR.
* Wariancja między ziarnami (`ae_base`, ziarna 0–3 i 42): czułość val wynosi 83,7 % ± 0,6 %, czułość
  testowa 76,5 % ± 0,6 % (75,9–77,2 %). Różnica val–test wynosząca 7 pp jest więc systematyczna, a nie szumem ziaren.

Podział czasowy (`configs/ablations/ablation_temporal.toml`) polega na uczeniu na najwcześniejszych 60 % prawidłowego
ruchu, walidacji na kolejnych 20 % i teście na ostatnich 20 %. Oszustwa zachowują własny czas, a 342 z
473 wpadają do okna uczącego i są odrzucane, co daje 57 oszustw val i 74 test:

| Model (podział czasowy, 74 oszustwa testowe) | ROC-AUC | Test FPR | Test recall [95 %] | Recall @ oracle 1 % FPR |
|---|---:|---:|---|---:|
| AE 31-20-10-5 (`ae_temporal`) | 0.951 | 0.528 % | 73.0 % [61.9, 81.8] | 79.7 % |
| PCA k = 15 (`baseline_pca_k15_temporal`) | 0.963 | 0.558 % | 60.8 % [49.4, 71.1] | 78.4 % |
| PCA k = 5 / Isolation Forest | 0.954 / 0.951 | 0.55 % / 0.64 % | 43.2 % / 39.2 % | 55.4 % / 55.4 % |

Próg val-legit przenosi się na *niższy* FPR w późniejszym ruchu (0,53 % zamiast 0,9 %),
więc AE traci 7 pp czułości na skutek dryfu progu (73,0 % przy progu wobec 79,7 % przy
wzorcowym (*oracle*) 1 % FPR). Samo uszeregowanie jest równie dobre jak w podziale losowym. Przedziały są szerokie
przy 74 oszustwach. AE pozostaje przed każdą linią bazową w obu protokołach.

### Faza 6: utwardzanie i raport (`fraud-ae report`, `scripts/check.sh`)

* Plik `report/report.md` jest generowany z `report/report_template.md`. Każda liczba jest
  symbolem zastępczym, np. `{{ ${runs/ae/ae_base:at_threshold.recall} | pct1 }}`, rozwiązywanym na podstawie
  `metrics.json`, `threshold.json`, `train_summary.json` lub `data_report.json`
  (`src/fraud_ae/reporting/report.py`). Dozwolona jest prosta arytmetyka oraz `mean/std/min/max` w obrębie uruchomień,
  np. w tabeli wariancji między ziarnami. Należy edytować szablon, a nie raport.
* Test `tests/test_report.py` sprawdza silnik symboli zastępczych oraz to, że szablon odwołuje się tylko do
  lokalizacji artefaktów. Gdy dostępne są rzeczywiste uruchomienia, sprawdza też, że zatwierdzony `report.md`
  jest identyczny bajt w bajt z tym, co powstaje z artefaktów. Skrypt `scripts/check.sh` uruchamia sprawdzenie formatu,
  lint i pełny zestaw testów (109 testów).
* Raport podąża za konspektem z `ROADMAP.md`: problem i model zagrożeń z konsekwencją kryterium dla
  precyzji, dane i kontrole wycieku, model, próg, protokół
  ewaluacji, wyniki (główny werdykt, analiza uszeregowania, ablacje, wariancja ziaren, linie bazowe,
  podział czasowy, reszty dla poszczególnych cech), dyskusja, ograniczenia, wnioski,
  odtwarzalność i bibliografia.

### Faza 7: protokół zbiorczy, powtarzane podziały i diagnoza (`fraud-ae diagnose`, kamień milowy M4)

* Powód wprowadzenia nowego protokołu jest następujący. Próg v1 jest kwantylem wyników *prawidłowych* wierszy walidacyjnych, więc
  odłożenie połowy oszustw do walidacji nic nie dało, a kosztowało połowę próby.
  Plik `configs/v2/v2_pooled.toml` ustawia `fraud_val_fraction = 0`: walidacja zawiera tylko dane prawidłowe, a każde oszustwo
  jest oszustwem testowym. Przy tym samym ziarnie danych podział prawidłowych wierszy, a zatem wytrenowany model, są
  identyczne jak w `runs/ae/ae_base` (punkty kontrolne są identyczne bajt w bajt). Zmienia się tylko
  pomiar.
* Wynik na 473 oszustwach (`runs/ae/ae_pooled`): czułość **80,8 %** [77,0 %, 84,1 %] przy FPR
  0,955 % (TP 382, FP 541; kryterium wymaga 403). Połowa val z v1 (84,3 %) i połowa testowa
  (77,2 %) były dwoma losowaniami tej jednej liczby. Pięć podziałów prawidłowych wierszy (`--data-seed 0–3` oraz ziarno
  z konfiguracji) daje 79,7–82,0 %, średnia 80,5 % ± 1,0 %. Jeden podział kończy z FPR 1,008 %, więc
  margines 0,9 % ledwo pokrywa zmienność podziałów. Protokół literaturowy (bez deduplikacji, 492 oszustwa
  w teście, `configs/v2/v2_literature.toml`) daje 82,3 % [78,7 %, 85,4 %] przy FPR 0,865 %. Zbiorcze
  linie bazowe: PCA k = 15 73,2 %, k = 10 61,5 %, k = 5 60,5 %, Isolation Forest 57,5 %. Tabela:
  `results/v2/v2_protocol.md`, rysunki `report/figures/v2_protocol_*.png`.
* Diagnoza (`runs/ae/ae_pooled/diagnostics.json`, `report/figures/missed_frauds_ae_pooled.png`):
  91 pominiętych oszustw uzyskuje wyniki na poziomie 84. percentyla wyników prawidłowych (próg: 99,1.). Mają
  małe kwoty (mediana 4,49 wobec 12,31 wykrytych i 22,51 prawidłowych), są rozłożone na całą dobę i leżą
  blisko zera na cechach, które czynią pozostałe oszustwa oczywistymi (V17, V14, V12, V10, V16:
  średnie pominiętych +1,6 / −1,9 / −0,6 / −0,5 / +0,6 wobec −8,4 / −8,0 / −7,4 / −6,6 / −5,1 dla wykrytych
  oszustw). PCA k = 15 wychwytuje 2 z nich, PCA k = 5 jedno, a Isolation Forest 7. Suma wszystkich
  czterech detektorów osiąga 82,5 % dopiero przy 1,77 % FPR, a fuzja przez uśrednianie rang 79,1 % przy 1,00 %.
* Narzędzia obejmują następujące elementy. Opcja `--data-seed N` w `prepare` / `train` / `baselines` / `all` zapisuje nadpisanie w
  efektywnej konfiguracji uruchomienia, więc `threshold` / `evaluate` za nim podążają. Dodano też `baselines --suffix`,
  `compare --figure-prefix` z kolumnami „Data seed” i „Test frauds” oraz rodzinami `_dseed<n>`,
  `fraud-ae diagnose --run R --against B…` (`src/fraud_ae/evaluation/diagnose.py`) i `scripts/v2/run_v2_protocol.sh`.
  Katalogi uruchomień (`runs/ae/ae_pooled*`, `runs/ae/ae_literature`, `runs/baselines/baseline_*_pooled`) oraz
  katalogi podziałów (`data/processed/pooled*`, `data/processed/literature`) są ignorowane przez git i
  odtwarzane przez skrypt w ≈ 5 min. Liczba testów wynosi 122.
* Bramka G7: zbiorcze `meets_target` ma wartość false i żadna nienadzorowana kombinacja nie przekracza ≈ 82 %.
  Następna jest zatem Faza 8 (pułap metod nienadzorowanych), mierzona w protokole zbiorczym.

### Faza 8: pułap metod nienadzorowanych (`configs/v2/v2_unsup_*.toml`, `scripts/v2/run_v2_unsupervised.sh`)

Cztery pomysły oparte wyłącznie na danych prawidłowych są realizowane jako osobne konfiguracje w protokole zbiorczym i wybierane przez z góry zarejestrowaną
regułę, którą skrypt stosuje mechanicznie. Każdy kandydat jest uruchamiany na ziarnie danych 0, a najlepszy
(najwyższa zbiorcza czułość przy FPR < 1 %) jest uruchamiany ponownie na ziarnach danych 1–4 obok bazowego AE. Nic
nie jest później wybierane na nowo. Tabela: `results/v2/v2_unsupervised.md`. Rysunki:
`report/figures/v2_unsup_{comparison_recall,seed_variance}.png`.

| Kandydat (ziarno danych 0; bazowy AE 79,7 %) | Co się zmienia | Test recall [95 %] przy FPR |
|---|---|---|
| `train80` | podział prawidłowych 80/10/10 → 226 tys. wierszy uczących | **81.0 %** [77.2, 84.3] at 0.76 % |
| `by_hour` | `threshold.strategy = "quantile_by_hour"`: osobne 0,9 % kwantyle prawidłowych dla 00–06 h i dnia, wyniki zapisywane znormalizowane segmentami, próg 1,0 | 79.9 % at 0.94 % |
| `vae` | `model.kind = "vae"` (gaussowskie głowice enkodera/dekodera, cel −ELBO), `score.method = "recon_prob"` (−log p(x\|z) z 10 losowań, An & Cho 2015) | 79.3 % at 0.93 % |
| `latent_gmm8` / `latent_gmm4` | `score.method = "latent_gmm"`: z(log MSE) + z(NLL kodu w GMM dopasowanym do kodów val-legit) | 55.0 % / 51.6 % |
| `latent_nll` | sama gęstość kodu | 9.9 % |

* Potwierdzenie: `train80` na ziarnach 1–4 daje 82,5 / 80,3 / 80,3 / 81,2 % wobec bazowych 79,7 / 80,5 /
  82,0 / 81,8 %. Średnie z pięciu podziałów wynoszą **81,1 % ± 0,9 %** wobec 80,8 % ± 1,1 %, a sparowana różnica
  to +0,3 pp ze zmianami znaku między ziarnami. Najlepsze pojedyncze uruchomienie osiąga 82,5 % (390 z 473, potrzeba 403).
  Precyzja wierszy 80/10/10 (≈ 60 %) nie jest porównywalna z wierszami 60/20/20 (≈ 42 %), ponieważ zbiór
  testowy prawidłowych jest dwukrotnie mniejszy. Czułość przy ustalonym FPR jest natomiast liczbą porównywalną.
* Wyniki negatywne wskazują na następujące zjawiska. Kod 5-wymiarowego wąskiego gardła nie niesie użytecznego sygnału gęstości
  dla tej populacji oszustw: NLL latentne szereguje oszustwa ledwo powyżej przypadku przy niskim FPR
  i kosztuje 25–28 pp po dodaniu do reszty. Wariancja per cecha w VAE obniża wagę
  dokładnie tych cech, które ujawniają oczywiste oszustwa (tyle samo przy 1 % FPR, o 12 pp gorzej przy 0,1 %).
  Segment nocny ma o 32 % wyższy kwantyl prawidłowych, więc progi segmentowane godzinowo zamieniają 1 TP
  na 13 FP. Informacja, jaką autoenkoder ma o oszustwach, tkwi w reszcie, a
  diagnoza z Fazy 7 już pokazała, że reszta pominiętych oszustw wygląda jak prawidłowa.
* Bramka G8: żaden kandydat uczony tylko na danych prawidłowych nie osiąga 85 % w żadnym podziale, a pułap metod nienadzorowanych dla
  tego zestawu cech wynosi ≈ 81–82 % przy 1 % FPR. Następna jest Faza 9 (etykiety wewnątrz modelu), z
  AE z prostym MSE jako składnikiem AE. Implementacja: `VariationalAutoencoder` w `model.py`
  (wspólna pętla uczenia przez `model.loss`), `codes` / `fit_latent_gmm` / `gmm_nll` /
  `reconstruction_probability` w `scoring.py`, `hour_segmented_threshold` w `threshold.py`,
  `data.hours_from_features`. Polecenia `fraud-ae threshold --method / --strategy` akceptują nowe wartości.
  Liczba testów wynosi 138.

### Faza 9: etykiety wewnątrz modelu (`fraud-ae supervised` / `semi` / `few-label`, kamień milowy M5)

Protokół jest następujący. 473 oszustwa podziału zbiorczego są dzielone na pięć stałych foldów (`folds.json` w
każdym katalogu uruchomienia). Model fold-*k* jest dopasowywany na wszystkich 169 952 prawidłowych wierszach uczących oraz
378–379 oszustwach z pozostałych foldów. Jego próg jest 0,9 % kwantylem jego wyników na
prawidłowych wierszach walidacyjnych (nigdy etykietą oszustwa), a model ocenia tylko wiersze walidacyjne i
testowe fold-*k*. Wyniki są dzielone przez próg foldu, więc każde uruchomienie zawiera wyniki *out-of-fold*
ze wspólnym progiem 1,0, a zwykły ewaluator podaje zbiorczą czułość wraz z jej przedziałem
Wilsona. Hiperparametry są ustalone w `configs/v2/v2_supervised.toml`, a nic nie jest strojone na
wydzielonym foldzie. Każda metoda jest też uruchamiana z 25 / 50 / 100 etykietowanymi oszustwami na fold uczący.

| Metoda (out-of-fold, wszystkie etykiety, 473 oszustwa) | Recall [Wilson 95 %] | FPR | 25 / 50 / 100 etykiet |
|---|---|---:|---|
| `hybrid_hgb`: HGB na `[x, residual, AE score]` | **89.6 %** [86.6, 92.1] | 0.886 % | 82.0 / 83.9 / 83.9 % |
| `hgb`: HistGradientBoosting, ważony klasami | 89.2 % [86.1, 91.7] | 0.909 % | 82.0 / 84.6 / 85.2 % |
| `logreg`: regresja logistyczna, ważona klasami | 88.8 % [85.6, 91.3] | 0.918 % | 74.8 / 82.7 / 85.6 % |
| `hgb_under`: HGB, klasa prawidłowa niedopróbkowana 20:1 | 88.4 % [85.2, 91.0] | 0.920 % | 83.9 / 86.0 / 87.1 % |
| `hybrid_logreg`: LogReg na `[x, residual, AE score]` | 88.2 % [84.9, 90.8] | 0.879 % | 71.5 / 78.6 / 83.3 % |
| `neg_ae`: sam AE dostrojony z funkcją straty *margin loss* na oszustwach | 87.3 % [84.0, 90.0] | 0.941 % | 81.4 / 83.7 / 84.4 % |
| `mlp`: 31-20-10-1, zrównoważone mini-batche | 86.9 % [83.6, 89.6] | 0.803 % | 73.6 / 81.0 / 82.9 % |
| `sad_ae`: AE z członem latentnym Deep-SAD | 86.7 % [83.3, 89.4] | 0.902 % | 83.1 / 84.6 / 84.4 % |
| AE uczony tylko na prawidłowych (`ae_pooled`, Faza 7) | 80.8 % [77.0, 84.1] | 0.955 % | – |

* Kryterium zostało spełnione (kamień milowy M5). Wszystkie osiem metod przekracza 85 % czułości przy FPR < 1 % ze
  wszystkimi etykietami, a cztery utrzymują cały przedział powyżej 85 %. Sam AE, uruchomiony z ciepłego startu z
  `runs/ae/ae_pooled` i dostrajany przez 20 epok z funkcją straty *margin loss* na etykietowanych oszustwach,
  przekracza próg z wynikiem 87,3 %.
* Wpływ etykiet i wkład AE przedstawiają się następująco. Etykiety dają +8,8 pp dla najlepszego klasyfikatora i
  +6,5 pp dla AE. Już 25 etykiet na fold daje +1 do +3 pp dla modeli drzewiastych i
  dostrojonych AE, a do osiągnięcia 85 % potrzeba około 50 (`hgb_under`). Klasyfikatory liniowe i MLP
  potrzebują natomiast ≥ 100 etykiet, by w ogóle pokonać AE uczony tylko na prawidłowych. AE jako dodatkowa cecha
  zmienia wynik gradient boostingu o +0,4 pp przy wszystkich etykietach, a przy mniejszych budżetach nic lub mniej,
  i kosztuje model liniowy 0,6–4 pp. Gdy etykiety są dostępne, reszta nie wnosi nic mierzalnego.
* Pliki: `src/fraud_ae/models/supervised.py` (foldy, protokół, klasyfikatory, cechy hybrydowe, zapis
  uruchomień, tabela few-label), `src/fraud_ae/models/semi.py` (dostrajanie z funkcją straty margin / Deep-SAD),
  `configs/v2/v2_supervised.toml`, `scripts/v2/run_v2_supervised.sh` (≈ 25 min), śledzone wyniki
  `results/v2/v2_supervised.md`, `results/v2/v2_few_label.md`,
  `report/figures/{v2_few_label,v2_sup_comparison_recall}.png`. Katalogi uruchomień
  `runs/supervised/sup_<method>` są ignorowane przez git. Liczba testów wynosi 147.
* Przegląd: diff został niezależnie przejrzany, zanim liczby stały się ostateczne. Poprawki
  (pominięcie budżetu few-label, ograniczenie metod w `semi`, ograniczony człon Deep-SAD z zabezpieczeniem przed
  rozbieżnością, odrzucone niepełne batche, prawdopodobieństwa MLP w float64, ostrzeżenie o FPR dla każdego foldu) zostały wprowadzone,
  a dotknięte metody uruchomiono ponownie. Pozostałe zastrzeżenie dotyczy tego, że reszty AE na prawidłowych
  wierszach uczących są liczone na próbie uczącej (*in-sample*), przy train MSE 0,418 wobec val 0,420. Zastrzeżenie to jest opisane w `ARCHITECTURE.md`.
