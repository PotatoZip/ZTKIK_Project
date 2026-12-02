> *Tłumaczenie dokumentu ARCHITECTURE.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*

# Architektura: Projekt 12 (wykrywanie oszustw autoenkoderem)

## 1. Dlaczego projekt wygląda tak, a nie inaczej

Abstrakt wymaga czterech faz (przetwarzanie wstępne → uczenie na transakcjach prawidłowych → próg → ewaluacja) oraz twardego
kryterium (czułość ≥ 85 % przy FPR < 1 %). Trzy fakty kształtują wszystko, co opisano poniżej:

1. Klasy są skrajnie niezrównoważone (492 oszustwa w 284 807 wierszach). Sensowne są zatem tylko ROC-AUC, PR-AUC oraz czułość przy zadanym FPR,
   a każda wartość czułości wymaga przedziału ufności.
2. Próg musi pochodzić wyłącznie z prawidłowych danych walidacyjnych. W przeciwnym razie teza 85 % / 1 %
   jest przeciekiem ze zbioru testowego.
3. Kryterium jest graniczne dla zwykłego autoenkodera z MSE (literatura podaje czułość 0,80–0,90 przy
   1 % FPR). Dlatego projekt pozostawia konfigurowalne punktowanie i architekturę, aby lukę
   można było domknąć jawnymi, odtwarzalnymi ablacjami, a nie ręcznym strojeniem.

Skwantyfikowane kryterium (po Fazie 1, seed 42) wygląda następująco. Przy 56 650 prawidłowych wierszach testowych FPR < 1 %
dopuszcza ≤ 566 fałszywych alarmów. Przy 237 oszustwach testowych czułość ≥ 85 % oznacza ≥ 202 wykryte. Precyzja
w tym punkcie pracy wynosi ~26–40 %. Jest to normalne dla systemu alarmowego i należy to zaznaczyć
w raporcie.

## 2. Przepływ danych

```
dataset.zip ─unzip→ data/raw/creditcard.csv ─sha256→ DataFrame
  → usunięcie dokładnych duplikatów (1 081 wierszy, 19 z nich to oszustwa; deduplikacja PRZED podziałem)
  → cechy:     Amount → log1p(Amount)
               Time   → godzina doby → sin, cos      (konfiguracja data.time_feature = "sincos" | "drop")
               V1..V28 bez zmian
  → podział z ziarnem:  legit 60 / 20 / 20 % → train / val / test
                        fraud  0 / 50 / 50 %             (konfiguracja data.fraud_val_fraction)
     lub czasowy:       legit uporządkowane po Time, cięcie 60 / 20 / 20 %; oszustwa wg własnego Time,
                        oszustwa z okna uczącego odrzucane  (konfiguracja data.split = "temporal", ablacja)
  → StandardScaler dopasowany tylko na TRAIN
  → data/processed/{splits.npz, scaler.joblib, feature_names.json, data_report.json}
    + report/figures/eda_{class_ratio,amount_distribution,fraud_rate_by_hour}.png
  → train.py  → runs/<name>/{config.toml, model.pt, history.csv}
  → scoring.py + threshold.py → scores_{val,test}.npz, threshold.json
  → evaluate.py + plots.py    → metrics.json (meets_target), figures/*_test.png
  → baselines.py              → runs/baselines/baseline_{pca_k5,pca_k10,pca_k15,iforest}[_temporal]/…
  → baselines.write_comparison (fraud-ae compare) → results/v1/comparison.md,
                                 report/figures/{comparison_recall,seed_variance}.png
  → report.py (fraud-ae report) → report/report.md wyrenderowany z report/report_template.md
  → scripts/ablations/run_ablations.sh  → wszystkie warianty AE + linie bazowe + porównanie + raport za jednym razem

  Roadmap v2 (Faza 7, protokół pomiarowy):
  configs/v2/v2_pooled.toml (fraud_val_fraction = 0) → data/processed/pooled/ (val = tylko legit,
                                                     test = 56 650 legit + wszystkie 473 oszustwa)
  --data-seed N w prepare/train/baselines       → data/processed/pooled_dseedN/, runs/*_dseedN
  configs/v2/v2_literature.toml (bez deduplikacji) → data/processed/literature/, runs/ae/ae_literature
  → diagnose.py (fraud-ae diagnose) → runs/<run>/{diagnostics.json, figures/missed_frauds.png}
  → scripts/v2/run_v2_protocol.sh → results/v2/v2_protocol.md, report/figures/v2_protocol_*.png

  Roadmap v2 (Faza 8, pułap nienadzorowany: ten sam potok, nowe konfiguracje):
  configs/v2/v2_unsup_train80.toml   legit 80/10/10            → data/processed/pooled80_dseedN
  configs/v2/v2_unsup_vae.toml       model.kind = "vae", score.method = "recon_prob"
  configs/v2/v2_unsup_latent_*.toml  score.method = "latent_gmm" | "latent_nll" (GMM na kodach)
  configs/v2/v2_unsup_by_hour.toml   threshold.strategy = "quantile_by_hour"
  → scripts/v2/run_v2_unsupervised.sh (wybór na ziarnie danych 0, potwierdzenie na 1–4)
                                  → results/v2/v2_unsupervised.md, report/figures/v2_unsup_*.png

  Roadmap v2 (Faza 9, etykiety wewnątrz modelu: configs/v2/v2_supervised.toml):
  podział zbiorczy + runs/ae/ae_pooled → supervised.py / semi.py (fraud-ae supervised | semi)
    5 stałych foldów oszustw (folds.json) → jeden model na fold na train-legit + oszustwach z innych foldów
    → kwantyl val-legit per fold → wyniki out-of-fold znormalizowane progiem (próg 1.0)
    → runs/supervised/sup_<method>/{config.toml, folds.json, scores_*.npz, threshold.json, metrics.json,
                         train_summary.json, few_label.json, figures/}
  → fraud-ae few-label → results/v2/v2_few_label.md, report/figures/v2_few_label.png
  → scripts/v2/run_v2_supervised.sh → results/v2/v2_supervised.md, report/figures/v2_sup_*.png
```

Niezmienniki wymuszane przez `tests/test_data.py` są następujące. W zbiorze uczącym nie ma oszustw. Zbiory indeksów są parami rozłączne i
pokrywają całość. Podział jest odtwarzalny z ziarna. Statystyki skalera są równe statystykom zbioru uczącego. Żadne identyczne
wiersze cech nie występują w różnych podziałach. Niezgodność sha256 i błędy schematu są odrzucane. Plik `splits.npz` przechodzi cykl zapis–odczyt bez zmian.

Plik `data_report.json` zawiera wszystko, czego raport potrzebuje z tej fazy: sha256, liczby wierszy,
duplikaty, balans klas, rozmiary podziałów, podsumowanie kwot dla każdej klasy, ruch na godzinę i odsetek oszustw,
średnią i skalę skalera, ścieżki rysunków oraz migawkę konfiguracji `[data]`. Indeksy `idx_*` są pozycjami
w ramce po usunięciu duplikatów, więc każdy wiersz podziału można prześledzić do pliku CSV.

## 3. Komponenty (`src/fraud_ae/`)

| Moduł | Odpowiedzialność | Kluczowe API |
|---|---|---|
| `config.py` | zamrożone dataclasses z TOML (stdlib `tomllib`), walidacja zależności między polami | `load_config(path) -> Config` |
| `dataset/data.py` | potok Fazy 1 i wejście/wyjście artefaktów | `prepare(cfg, root, figures_dir) -> (Splits, report)`, `load_splits(dir)`, `split_table_markdown(report)` |
| `dataset/synthetic.py` | 2-tysięczna ramka podobna do creditcard dla testów i `prepare --synthetic` (ADR 9) | `make_synthetic_frame(n_legit, n_fraud, n_duplicates, seed)` |
| `models/model.py` | symetryczny autoenkoder MLP oraz wariacyjny AE z gaussowskimi głowicami (Faza 8) | `Autoencoder`, `VariationalAutoencoder` (`encode_dist`, `decode`, `loss`, `reconstruction_nll`), `build_model(input_dim, cfg)` wybierające po `cfg.kind` |
| `models/train.py` | seedowanie, ręczne seedowane mini-batche, `model.loss` (MSE lub −ELBO), wczesne zatrzymanie na MSE val-legit, najlepszy checkpoint, `ReduceLROnPlateau` | `train(cfg, X_train, X_val_legit, run_dir) -> Autoencoder`, `load_model(run_dir)`, `mse_per_sample(model, X)` |
| `scoring/scoring.py` | wyniki oparte na residuach, prawdopodobieństwo rekonstrukcji VAE, wyniki gęstości w przestrzeni latentnej oraz wejście/wyjście wyników i kalibracji | `residuals`, `codes`, `calibrate(model, X_val_legit, score_cfg, seed)`, `score(model, X, cfg, calib, seed)` z `mse` / `standardized` / `mahalanobis` / `recon_prob` / `latent_gmm` / `latent_nll`, `fit_latent_gmm`, `gmm_nll`, `save_scores` / `load_scores` |
| `scoring/threshold.py` | strategie wyboru progu, reguła alarmu `score > threshold`, kwantyle segmentowane godzinowo | `quantile_threshold`, `youden_threshold`, `max_f1_threshold`, `choose_threshold(scores_val, y_val, cfg, score_method) -> ThresholdResult`, `hour_segmented_threshold(...) -> (ThresholdResult, scores_val_n, scores_test_n)`, `save_threshold` / `load_threshold` |
| `evaluation/evaluate.py` | metryki, przedziały ufności i sprawdzenie kryterium | `evaluate(scores, y, threshold, cfg, seed) -> dict`, `recall_at_fpr`, `threshold_for_fpr`, `wilson_interval`, `bootstrap_ci`, `per_feature_summary`, `save_metrics` / `load_metrics` |
| `models/baselines.py` | rekonstrukcja PCA i Isolation Forest na tych samych podziałach oraz tabela porównawcza wszystkich przebiegów (rodziny `_seed<n>` / `_dseed<n>`) | `pca_scores`, `iforest_scores`, `run_baselines(cfg, splits, runs_root, suffix)`, `comparison_rows`, `seed_families`, `write_comparison(run_dirs, out_md, figures_dir, figure_prefix)` |
| `models/supervised.py` | Faza 9: stałe grupy (foldy) oszustw, protokół *out-of-fold* z progami kwantylowymi legit per fold, klasyfikatory nadzorowane (`logreg`, `hgb`, `hgb_under`, `mlp`), cechy hybrydowe na AE uczonym tylko na legit, zapis katalogu przebiegu, tabela „mało etykiet” | `make_folds`, `hybrid_features`, `fit_mlp`, `fit_score(method, cfg, Xl, Xf, X_eval, seed, ae)`, `run_oof`, `write_run`, `run_supervised(cfg, splits, runs_root, methods, budgets, ae, suffix)`, `few_label_markdown` |
| `models/semi.py` | Faza 9: AE uczony tylko na legit, dostrajany z etykietowanymi oszustwami przez stratę marginesową (`neg_ae`) lub człon latentny Deep-SAD (`sad_ae`) | `finetune(ae, cfg, Xl, Xf, seed, mode)`, `semi_scores(model, X, info)` |
| `evaluation/diagnose.py` | Faza 7: profil oszustw pomijanych przez przebieg (percentyl wyniku, kwota, godzina, rozdzielające cechy surowe), nakładanie się ze zbiorami pominiętymi w innych przebiegach i górne granice zespołów | `missed_masks`, `legit_percentile`, `group_profile`, `top_features`, `overlap_matrix`, `fusion_bounds`, `diagnose(run, against, processed_dir, root, fpr) -> (summary, arrays)`, `save_diagnostics` |
| `reporting/plots.py` | wszystkie rysunki, matplotlib w trybie bezekranowym, wspólna dwuklasowa paleta | jedna funkcja na rysunek; `eda_figures(df, out_dir)` |
| `reporting/report.py` | renderowanie `report/report.md` z `report/report_template.md`; symbole zastępcze rozwiązują się do wartości artefaktów JSON z arytmetyką i `mean/std/min/max` | `render(template, root)`, `render_report(root, template, out)`, `references(template)` |
| `cli.py` | `fraud-ae prepare|train [--epochs] [--seed]|threshold|evaluate|baselines [--suffix]|all` (wszystkie z `--synthetic`; `prepare`/`train`/`baselines`/`all` z `--data-seed`), `compare [--runs] [--out] [--figures-dir] [--figure-prefix]`, `report [--template] [--out]`, `diagnose --run [--against …] [--fpr]`, `supervised` / `semi --config [--methods] [--budgets] [--ae-run] [--suffix] [--data-seed] [--synthetic]`, `few-label --runs … [--out] [--figure] [--reference]` | `main(argv)`; ścieżki rozwiązywane względem bieżącego katalogu roboczego |
| `scripts/{ablations,v2}/` | `run_ablations.sh` uruchamia przez CLI każdy wariant AE z v1, oba zestawy linii bazowych, porównanie i raport; `run_v2_protocol.sh` uruchamia przebiegi Fazy 7, diagnozę i tabelę protokołu; `run_v2_unsupervised.sh` uruchamia kandydatów Fazy 8 ze z góry zarejestrowanym wyborem; `run_v2_supervised.sh` uruchamia metody Fazy 9, krzywą „mało etykiet” i tabelę zestawieniową; `check.sh` wykonuje sprawdzenie formatu, lint i testy | – |

### Model
Architektura to `input_dim (31 lub 29) → 20 → 10 → 5 → 10 → 20 → input_dim`, ELU, liniowe wyjście, 1 836 parametrów.
Parametry uczenia: Adam (lr 1e-3, wd 1e-5), strata MSE, batch 512, ≤ 100 epok, wczesne zatrzymanie z cierpliwością 10,
`ReduceLROnPlateau(factor 0.5, patience 5)`. Jedna epoka na 170 tys. wierszy uczących trwa wyraźnie krócej niż
sekundę na CPU, więc przeszukiwania są tanie.

### Wariacyjny autoenkoder (Faza 8, `model.kind = "vae"`)
Pień enkodera ma te same szerokości co w AE (`input_dim → 20 → 10`). Dwie liniowe głowice dają μ_z i log σ_z²
(po `latent_dim` każda). Pień dekodera `latent_dim → 10 → 20` ma dwie głowice dla μ_x i log σ_x²
na 31 wejściach, a log-wariancje są obcięte do [−6, 3] przeciw zapadaniu się wariancji. Cel uczenia
to ujemne ELBO na wiersz (gaussowskie NLL x pod dekoderem + KL do N(0, I)). Używana jest jedna
próbka z reparametryzacją na wiersz, losowana z tego samego seedowanego generatora co permutacja batchy,
dzięki czemu uczenie pozostaje odtwarzalne co do bitu. Metoda `forward` zwraca deterministyczną rekonstrukcję
μ_x(μ_z(x)). Zachowuje to to samo znaczenie wczesnego zatrzymania („MSE val-legit”), wyników z residuów i
analizy per cecha w przebiegach AE i VAE. Plik `history.csv` zapisuje
cel w kolumnie `train_mse`, a `train_summary.json` nazywa go (`objective`).

### Pętla uczenia (Faza 2)
* Dopasowywany jest wyłącznie `X_train` (legit). Wybór modelu używa MSE na prawidłowej części
  zbioru walidacyjnego (`X_val[y_val == 0]`). W trakcie uczenia nie jest czytana żadna etykieta oszustwa.
* Determinizm zapewnia `seed_everything`, który ustawia ziarno `random`/`numpy`/`torch` i włącza
  `torch.use_deterministic_algorithms(True)`. Batche pochodzą z `torch.randperm` sterowanego
  dedykowanym seedowanym `Generator` zamiast `DataLoader`, więc dwa przebiegi z tym samym ziarnem dają
  identyczne straty i identyczne co do bitu wagi (przetestowane; różni się tylko kolumna czasu zegarowego w
  `history.csv`).
* Najlepszy state dict (najniższe MSE val-legit) jest trzymany w pamięci i zapisywany raz na końcu,
  razem z `history.csv` i `train_summary.json` (liczba epok, najlepsza epoka, liczba
  parametrów, czas). Rysunek krzywych uczenia powstaje z `history.csv`.

### Punktowanie
* `mse` to średni kwadrat residuum na próbkę (metoda z abstraktu, podstawowa).
* `recon_prob` (Faza 8, tylko VAE) to prawdopodobieństwo rekonstrukcji według An i Cho (2015):
  −log p(x | z) pod gaussowskim dekoderem, uśrednione po `score.n_samples` = 10 losowaniach
  z ~ q(z | x) z generatora zasianego ziarnem uczenia (odtwarzalne wyniki). W przeciwieństwie do MSE
  waży każdą cechę własną wariancją dekodera dla danego wiersza.
* `latent_nll` (Faza 8) to ujemny logarytm wiarygodności kodu enkodera w mieszaninie gaussowskiej
  z pełną kowariancją (`score.gmm_components` ∈ {4, 8}) dopasowanej do kodów val-legit. Jest to estymata
  gęstości w 5-wymiarowej przestrzeni kodów, niezależna od residuum.
* `latent_gmm` (Faza 8, DAGMM-lite) to z(log MSE) + z(latent NLL), oba ustandaryzowane
  średnią i odchyleniem val-legit zapisanymi w `score_calibration.npz` razem z parametrami mieszaniny.
  Użyto sumy ustandaryzowanych składników zamiast średniej rang, ponieważ rangi nasycają się na 1 dla każdego
  wiersza powyżej maksimum val-legit i dawałyby remisy dla oszustw.
* `standardized` to residua wycentrowane i przeskalowane średnią i odchyleniem residuum per cecha
  z val-legit, podniesione do kwadratu i zsumowane (≈ χ² z `d` stopniami swobody dla wierszy legit).
* `mahalanobis` to kwadrat odległości Mahalanobisa wektora residuów względem średniej i
  (populacyjnej, ridge 1e-6) kowariancji residuów val-legit. Jest równy `standardized`, gdy
  kowariancja residuów jest diagonalna (przetestowane).
* Statystyki kalibracji są liczone wyłącznie na `X_val[y_val == 0]` i zapisywane w
  `score_calibration.npz`. Pliki `scores_{val,test}.npz` zawierają `scores` i `y` dla Fazy 4.

### Próg
* `quantile` (podstawowy) to kwantyl `(1 − target_fpr)` wyników val-legit, przy `target_fpr = 0.009`,
  aby zostawić margines i aby FPR na teście wylądował poniżej 1 %. Zaobserwowane dla `runs/ae/ae_base`: FPR na val 0,900 %.
* `quantile_by_hour` (Faza 8) to ten sam kwantyl liczony osobno dla nocy
  (`threshold.night_hours`, domyślnie 00–06 h) i dziennych prawidłowych wierszy walidacyjnych. Każdy wynik val i test
  jest dzielony przez kwantyl swojego segmentu, zapisane wyniki są więc
  znormalizowane segmentowo, a pojedynczy próg wynosi 1,0. Każdy segment leży na docelowym FPR, więc
  globalny FPR się nie zmienia, a czułość zostaje przeniesiona między nocnym skupiskiem oszustw
  a ruchem dziennym. Godzina jest odzyskiwana ze skalowanych wejść `hour_sin` / `hour_cos`
  przez skaler (`data.hours_from_features`), więc strategia wymaga
  `data.time_feature = "sincos"`. Surowe progi segmentów są przechowywane w
  `threshold.json["segments"]`, a wszystko dalej (evaluate, compare, report) widzi
  zwykły przebieg z progiem 1,0.
* `youden` i `max_f1` są półnadzorowane (używają oszustw z val) i raportowane tylko dla porównania. Progi z krzywych
  sklearn oznaczają `score >= t`. Są mapowane na ogólnoprojektową regułę `score > t`
  przez cofnięcie się do największego wyniku ściśle poniżej `t`.
* Plik `threshold.json` zapisuje strategię, cel, wartość, FPR i czułość na val, metodę punktowania oraz
  liczności klas val. Polecenie `threshold` czyta migawkę `config.toml` przebiegu (nie globalną
  konfigurację) i pozwala nadpisać pojedyncze pola przez `--method / --strategy / --target-fpr`.

### Ewaluacja (Faza 4)
* Etykiety testowe są tu czytane po raz pierwszy (`scores_test.npz` zapisane w Fazie 3).
* Metryki niezależne od progu opisują jakość rankingu wyniku: ROC-AUC, average precision (PR-AUC) oraz
  czułość przy FPR ∈ `eval.fpr_grid` = {0.1, 0.5, 1, 2} %. Dla siatki próg ustawiany jest na wynikach
  testowych legit tak, aby dokładnie `floor(fpr · n_legit)` wierszy legit wywołało alarm
  (`threshold_for_fpr`). Jest to punkt pracy typu *oracle* i tak jest raportowany.
* Przy progu z Fazy 3 (wybranym na val-legit, tu nigdy niekorygowanym) obliczane są macierz pomyłek,
  precyzja, czułość, FPR i F1, a także 95 % przedziały Wilsona dla czułości, FPR i precyzji oraz stratyfikowany
  bootstrap (`eval.bootstrap_samples` = 1 000 prób osobno z wierszy legit i oszustw,
  seedowany). Bootstrap daje percentylowe przedziały ufności dla czułości i FPR przy progu oraz dla recall@`target_fpr`.
* Wartość `meets_target` oznacza czułość ≥ `eval.target_recall` i FPR < `eval.target_fpr` dla estymat
  punktowych, dokładnie tak, jak abstrakt formułuje kryterium. Pole `criterion` zapisuje także
  `fp_allowed` i `tp_required`, aby werdykt dało się sprawdzić ręcznie. Przedziały ufności
  uściślają werdykt, ale go nie zmieniają.
* Wyjaśnialność zapewnia `per_feature`: średni kwadrat residuum na cechę wejściową dla wierszy legit i oszustw
  oraz pięć cech o największym stosunku oszustwo/legit.
* Rysunki (`figures/*_test.png`): ROC (oś FPR w skali log) i PR, czułość względem FPR z obszarem kryterium
  i punktem pracy wybranym na val, przeszukanie progu (czułość / FPR / precyzja),
  histogram wyników testowych oraz residua per cecha.
* Bramka decyzyjna działa następująco. Gdy `meets_target` jest fałszem, `scripts/ablations/run_ablations.sh` tworzy jeden katalog przebiegu
  na wariant (metoda punktowania, rozmiar przestrzeni latentnej, brak cechy czasu, 200 epok, pięć ziaren)
  tymi samymi trzema poleceniami CLI, a `scripts/summarize_runs.py` tabelaryzuje je. Warianty
  punktowania są uczone od nowa z własnej konfiguracji zamiast ponownie punktować `runs/ae/ae_base`. Uczenie
  jest deterministyczne, więc checkpoint jest identyczny co do bajtu, a każdy przebieg pozostaje samodzielny.

### Linie bazowe i porównanie (Faza 5)
* PCA(k), k ∈ {5, 10, 15}: `sklearn.decomposition.PCA(svd_solver="full")` dopasowane do zbioru uczącego
  legit. Wynik to średni kwadrat błędu rekonstrukcji na wiersz, czyli w tych samych jednostkach co `mse` AE.
  Jest to liniowy autoenkoder z tym samym wąskim gardłem informacyjnym co latent 5 w AE.
* Isolation Forest: 200 drzew, `max_samples="auto"` (256), seedowany, dopasowany do zbioru uczącego legit.
  Wynik to `−score_samples` (wyższy oznacza bardziej anomalny).
* Oba używają tego samego `choose_threshold` (0,9 % kwantyl val-legit) i tego samego `evaluate` oraz
  zapisują kontrakt katalogu przebiegu AE bez `model.pt` / `history.csv`, więc `write_comparison`
  nie wymaga przypadków szczególnych. Polecenie `fraud-ae baselines --config configs/ablations/ablation_temporal.toml` daje
  linie bazowe dla podziału czasowego (`runs/baselines/baseline_*` z `processed_dir` tej konfiguracji).
* Polecenie `fraud-ae compare` czyta każdy `runs/*/metrics.json` (przebiegi syntetyczne są wykluczone, `--runs` służy do
  wyboru), sortuje według czułości na teście, drukuje przedziały Wilsona i czułość *oracle* przy 1 % FPR, grupuje
  katalogi `<family>_seed<n>` w tabelę wariancji względem ziarna (średnia ± odchylenie z próby)
  i rysuje wykres słupkowy (`comparison_recall.png`) oraz wykres pudełkowy ziaren (`seed_variance.png`).
* Podział czasowy (`data.split = "temporal"`): wiersze legit są posortowane po `Time`, a cięcie następuje na 60 / 80 %.
  Oszustwa są przypisywane do val/test według własnego `Time`. Oszustwa w oknie uczącym są odrzucane i
  liczone w `data_report.json` (`rows.frauds_dropped_train_window`, `time_windows`). Jest to
  protokół zbliżony do produkcyjnego (uczenie na przeszłości, test na przyszłości), uruchamiany dla AE i
  linii bazowych. Ma mniej oszustw na podział, więc przedziały są szersze.

### Renderowanie raportu (Faza 6)
Plik `report/report_template.md` jest źródłem prawdy, a `report/report.md` jest generowany i
commitowany, aby czytelnicy nie potrzebowali artefaktów. Symbol zastępczy `{{ expr | fmt }}` zawiera odwołania
`${path:key.path}` (`path` to katalog przebiegu, czyli jego `metrics.json`, lub jawny plik JSON).
Wyrażenie `expr` może łączyć odwołania przez `+ - * /` oraz `mean/std/min/max/abs` (ewaluowane przez
białą listę `ast`, bez `eval`), a `fmt` ∈ `pct0..3`, `pp1`, `f0..4`, `int`, `verdict`, `str`.
Renderowanie kończy się niepowodzeniem w całości i wylicza każdy nierozwiązany symbol zastępczy. Commitowany raport
jest porównywany ze świeżym renderem w zestawie testów, ilekroć obecne są prawdziwe przebiegi.

### Sufit nienadzorowany (Faza 8)
Czterech kandydatów uczonych tylko na legit ma po jednej konfiguracji na protokół zbiorczy (*pooled*): więcej danych uczących
(`legit_fractions = [0.8, 0.1, 0.1]`, własny `processed_dir`), VAE z `recon_prob`,
wyniki gęstości latentnej (`latent_gmm` k = 4 / 8, `latent_nll`) oraz próg segmentowany godzinowo.
Skrypt `scripts/v2/run_v2_unsupervised.sh` uruchamia każdego kandydata i bazowy AE na ziarnie danych 0 i stosuje
z góry zarejestrowaną regułę mechanicznie (najwyższa czułość zbiorcza wśród kandydatów z FPR < 1 %).
Następnie ponawia tylko wybranego kandydata na ziarnach danych 1–4 obok bazowego AE i zapisuje
`results/v2/v2_unsupervised.md` z wyborem podanym na dole. Wyniki ziarna 0 dla
pozostałych kandydatów są raportowane, lecz nigdy ponownie nie wybierane. Zespoły i fuzja nie są uruchamiane ponownie,
ponieważ ich sufit zmierzono w Fazie 7 (`diagnostics.json`, ADR 27).

### Protokół nadzorowany (Faza 9)
* Foldy: oszustwa ze zbiorczego podziału testowego (wszystkie 473) są dzielone na `supervised.n_folds` = 5
  zrównoważonych foldów przez seedowaną permutację losowaną *jako pierwszą* ze świeżego generatora. Przypisanie
  zależy więc tylko od (posortowanych, surowych) identyfikatorów wierszy oszustw i jest identyczne dla każdego ziarna danych.
  Wiersze legit walidacji i testu dostają identyfikatory foldów z tego samego generatora później. Plik `folds.json`
  w każdym katalogu przebiegu zapisuje wiersze oszustw, ich foldy i rozmiary. Test jednostkowy sprawdza,
  że żadne oszustwo nie jest jednocześnie w zbiorze uczącym modelu foldu i w foldzie ewaluacyjnym tego modelu.
* Jeden model na fold: model foldu *k* jest dopasowywany do wszystkich uczących wierszy legit (169 952,
  nigdy nie ma wśród nich oszustwa) oraz oszustw z pozostałych foldów, opcjonalnie podpróbkowanych do budżetu etykiet
  ziarnem wyprowadzonym z `(train.seed, budget, k)`. Model punktuje prawidłowe wiersze
  walidacyjne, a jego próg to kwantyl `1 − target_fpr` tych wyników,
  czyli dokładnie reguła z v1, bez udziału etykiet oszustw. Następnie punktuje tylko wiersze walidacyjne
  i testowe foldu *k*. Każdy wiersz jest więc punktowany przez dokładnie jeden model, który go nie widział,
  a oszustwa są punktowane *out-of-fold*.
* Normalizacja: wyniki każdego foldu są dzielone przez jego własny próg (wyniki klasyfikatorów
  są prawdopodobieństwami, wyniki AE to MSE lub kwadrat odległości, wszystkie dodatnie), więc zapisane
  `scores_{val,test}.npz` są wynikami *out-of-fold* ze wspólnym progiem 1,0
  (`threshold.json`: strategia `quantile_oof`, surowe progi per fold w `segments`). Zwykły
  `evaluate` daje wtedy zbiorczą macierz pomyłek *out-of-fold*, przedział Wilsona
  dla wszystkich 473 oszustw i `meets_target`, a `compare` i raport nie wymagają przypadków szczególnych. W obrębie
  foldu ranking pozostaje nietknięty. Między foldami progi są wyrównane, co zrobiłoby
  wdrożenie pięciu modeli na pięciu częściach ruchu.
* Metody (`SupervisedConfig.methods`, hiperparametry ustalone w konfiguracji, nigdy niewybierane
  na foldzie odłożonym):
  * `logreg` (zbalansowana waga klas, C = 1),
  * `hgb` (`HistGradientBoostingClassifier`, 200 iteracji, zbalansowana waga klas, seedowany),
  * `hgb_under` (legit podpróbkowane do 20 × liczby etykietowanych oszustw, bez ważenia),
  * `mlp` (PyTorch 31→20→10→1 z szerokościami enkodera AE, zbalansowane mini-batche 480 legit + 32 oszustwa losowane
    ze zwracaniem, 10 epok, seedowany),
  * `hybrid_logreg` i `hybrid_hgb` (te same klasyfikatory na `[x, x − AE(x), mse(x)]` z AE uczonego tylko na legit
    w `supervised.ae_run`, który musi pochodzić z tego samego przetworzonego podziału, co jest sprawdzane),
  * `neg_ae` z `semi.py` (strata = MSE na batchu legit + λ · średnie relu(m − MSE) na batchu oszustw, margines *m* = kwantyl
    0,999 MSE legit ze zbioru uczącego pod modelem startowym, wynik = MSE),
  * `sad_ae` z `semi.py` (strata = MSE + η · (średnie ‖z_l − c‖² + średnie 1/(‖z_f − c‖² + ε)), środek *c* = średni kod legit
    modelu startowego, wynik = ‖z − c‖²).

  Oba dostrojone autoenkodery startują z checkpointu `ae_run`, przechodzą 20
  epok przy lr 1e-3 z 32-wierszowym batchem oszustw obok każdego 512-wierszowego batcha legit i są
  seedowane jak wszystko inne.
* Krzywa „mało etykiet”: każda metoda jest też uruchamiana przy `supervised.budgets` = 25 / 50 / 100
  etykietowanych oszustwach na fold uczący (budżety równe lub większe od dostępnych ≈ 378 są pomijane).
  Tylko przebieg ze wszystkimi etykietami dostaje pełny kontrakt katalogu przebiegu. Zbiorcza czułość
  dla danego budżetu, przedział Wilsona, FPR i werdykt trafiają do `few_label.json`. Polecenie `fraud-ae few-label` tabelaryzuje i
  rysuje je (`results/v2/v2_few_label.md`, `report/figures/v2_few_label.png`) z AE uczonym tylko na legit
  jako poziomą linią odniesienia.
* Znane obciążenie, zmierzone jako pomijalne: cechy hybrydowe uczących wierszy legit są
  *in-sample* dla AE (zostało na nich dopasowane), podczas gdy residua val/test są *out-of-sample*.
  MSE uczące AE (0,418) i MSE val-legit (0,420) różnią się o 0,5 %, więc przesunięcie, które
  klasyfikator mógłby wykorzystać, jest daleko poniżej różnicy residuów oszustwo/legit. Wiersze hybrydowe są czytane
  z tą świadomością, a czystym porównaniem są zwykłe klasyfikatory na `x`.
* Co jest porównywane: `results/v2/v2_supervised.md` zestawia AE uczony tylko na legit, klasyfikatory
  nadzorowane, hybrydy i dostrojone AE obok siebie przy tej samej regule FPR. Para
  hybryda i zwykły klasyfikator przy równych budżetach etykiet jest testem, czy AE cokolwiek wnosi,
  gdy etykiety już istnieją.

### Protokół pomiarowy v2 (Faza 7)
* Zbiorcze oszustwa: `data.fraud_val_fraction = 0` wkłada każde oszustwo do podziału testowego,
  a walidacja zawiera tylko prawidłowe wiersze. Nic więcej się nie zmienia. Próg kwantylowy, kalibracja
  i wczesne zatrzymanie nigdy nie czytają etykiety oszustwa, więc protokół zbiorczy jest wolny od przecieków tym samym
  argumentem co v1 i mierzy czułość na 473 zamiast 237 oszustw
  (`ThresholdResult.val_recall = None`, pokazywane jako `n/a`). Przy tym samym `data.seed` podział legit
  jest identyczny jak w v1, więc `runs/ae/ae_pooled` uczy się na nowo do checkpointu identycznego co do bajtu z `runs/ae/ae_base`.
  Różni się tylko pomiar. Strategie `youden` i `max_f1` są z założenia niedostępne.
* Powtarzane podziały legit: `--data-seed N` nadpisuje `data.seed` i dopisuje `_dseed<N>` do
  `data.processed_dir` (`prepare` zapisuje tam, `train` / `baselines` czytają stamtąd). Nadpisanie
  zmienia konfigurację, więc migawka przebiegu jest *efektywną* konfiguracją (ADR 17), a `threshold` /
  `evaluate` nie potrzebują flagi, bo czytają migawkę (ADR 13). Ziarno uczenia pozostaje
  niezmienione, aby rodziny `_dseed` izolowały wariancję podziału od wariancji inicjalizacji.
  Polecenie `compare` grupuje rodziny `_seed<n>` i `_dseed<n>` jednakowo.
* Wiersz literaturowy: `configs/v2/v2_literature.toml` zachowuje 1 081 duplikatów i wkłada wszystkie 492
  oszustwa do testu. Jest to protokół, którego używa większość opublikowanych wyników. Stanowi wyłącznie wiersz porównywalności
  (duplikaty mogą być w zbiorze uczącym i testowym), nigdy kandydata.
* Diagnoza (`fraud-ae diagnose --run R --against B…`): pominięte to oszustwa testowe z
  `score ≤ threshold`. Surowe wiersze są odzyskiwane przez `data_report.json["config"]`
  (`raw_csv`, `drop_duplicates`) i `idx_test`, więc kwota i godzina są dokładne dla każdego wariantu
  podziału. Dla każdej grupy (legit / wykryte / pominięte) liczone są: mediana wyniku, percentyl wśród wyników legit,
  kwota, udział nocy i histogram godzin, a także pięć cech surowych o największym
  |mean(detected) − mean(legit)| / std(legit) z trzema średnimi grup. Dla każdego przebiegu `--against`
  na tym samym podziale testowym (sprawdzane przez `y`) podawane jest, na ilu pominiętych oszustwach R wywołuje alarm
  przy swoim progu i przy FPR *oracle*. Obliczana jest też macierz Jaccarda zbiorów pominiętych oraz górne granice
  zespołów: suma przy własnych progach (FPR się sumuje), suma przy progach *oracle* per przebieg
  oraz fuzja średniej rang przy FPR *oracle*. Granice są liczbami *oracle* (progi ustawione na wynikach
  legit testu) i należy je czytać jako sufity, a nie wyniki.
* Tabela protokołu: `scripts/v2/run_v2_protocol.sh` tworzy `results/v2/v2_protocol.md` przez
  `fraud-ae compare --figure-prefix v2_protocol_`. Tabela pokazuje liczbę oszustw testowych
  na przebieg, aby wierszy v1 (237), zbiorczych (473) i literaturowych (492) nie dało się pomylić.

### Kontrakt katalogu przebiegu
```
runs/<name>/ config.toml  model.pt  history.csv  train_summary.json
             score_calibration.npz  scores_val.npz  scores_test.npz  threshold.json
             metrics.json  [diagnostics.json po fraud-ae diagnose]
             figures/{training_curves, score_histogram_val, roc_pr_test, recall_vs_fpr_test,
                      threshold_sweep_test, score_histogram_test, per_feature_residuals_test
                      [, missed_frauds]}.png
```
Plik `config.toml` jest wierną kopią konfiguracji, z której przebieg uruchomiono. Gdy nadpisanie z CLI
(`--epochs`, `--seed`, `--data-seed`) ją zmieniło, plik jest zamiast tego *efektywną* konfiguracją z nagłówkiem
wskazującym plik źródłowy, tak by katalog przebiegu nigdy nie deklarował ustawień, których nie użył.
Linie bazowe zapisują te same pliki (bez `model.pt` i `history.csv`), więc jedna procedura porównawcza działa
dla wszystkiego.

## 4. Rejestr decyzji architektonicznych

| ADR | Decyzja | Uzasadnienie |
|---|---|---|
| 1 | Pakiet Pythona + CLI; notebooki opcjonalne i pozbawione logiki | odtwarzalne, testowalne, odwzorowuje 1:1 fazy kursu |
| 2 | Próg = kwantyl val-legit przy 0,9 % | spełnia „FPR < 1 %” z konstrukcji, brak przecieku etykiet, margines na szum próbkowania |
| 3 | Oszustwa dzielone 50/50 na val/test (`fraud_val_fraction`) | uczciwe porównanie modeli na val, nietknięty test; ustawienie 0 kieruje wszystkie oszustwa do testu |
| 4 | Usuwanie duplikatów przed podziałem | identyczne wiersze trafiłyby w przeciwnym razie jednocześnie do zbioru uczącego i testowego |
| 5 | `Time` → godzina doby sin/cos, z ablacją | surowe sekundy w oknie 2 dni to zegar, a nie cecha |
| 6 | Domyślnie bez BatchNorm | statystyki batcha w czasie wnioskowania zniekształcają wyniki anomalii per próbka |
| 7 | torch tylko na CPU przez przypięty indeks uv | brak GPU na maszynie, a model jest malutki |
| 8 | Konfiguracje TOML przez stdlib `tomllib`, zamrożone dataclasses | zero dodatkowych zależności na Pythonie 3.11; niezmienna konfiguracja przebiegu |
| 9 | Testy i `prepare --synthetic` dzielą jedną wygenerowaną 2-tysięczną ramkę (`synthetic.py`) | zestaw testów nie potrzebuje pobierania 150 MB i działa w sekundach; ścieżkę CLI można przećwiczyć od początku do końca na dowolnej maszynie; wyjścia syntetyczne trafiają do `data/processed/synthetic/`, więc prawdziwe artefakty nigdy nie są nadpisywane |
| 10 | sha256 zbioru danych przypięty w każdej konfiguracji, sprawdzany przez `prepare` | inny CSV (ponowne pobranie, częściowe rozpakowanie) kończy się głośnym błędem zamiast cichej zmiany liczb |
| 11 | Ręczne seedowane mini-batche (`torch.randperm` + `Generator`) zamiast `DataLoader` | tensory mieszczą się w pamięci; brak procesów roboczych, brak niedeterminizmu tasowania, o jedną ruchomą część mniej dla kryterium wyjścia „to samo ziarno → te same straty” |
| 12 | Flaga `--synthetic` w `prepare`, `train` i `threshold` | każdą fazę można przetestować od początku do końca w sekundy na wygenerowanym 2-tysięcznym zbiorze przed dotknięciem prawdziwych danych |
| 13 | `threshold` czyta migawkę `config.toml` przebiegu, a nie `configs/*.toml` | punktowanie i próg zawsze odnoszą się do modelu, który faktycznie wytrenowano; warianty to jawne nadpisania CLI zapisane w `threshold.json` |
| 14 | Wyniki testowe są zapisywane w Fazie 3, ale etykiety testowe są czytane po raz pierwszy w Fazie 4 | jeden przebieg punktowania na run; kontrola przecieku „zbiór testowy dotknięty raz” nadal obowiązuje, bo żadna metryka nie jest tu liczona |
| 15 | Werdykt kryterium używa progu wybranego na val; siatka recall@FPR używa progów *oracle* na legit testu | werdykt musi odzwierciedlać to, co zrobiłoby wdrożenie (próg ustalony przed zobaczeniem danych testowych); siatka oddziela jakość rankingu od błędu przenoszenia progu |
| 16 | Przedziały Wilsona dla każdej proporcji plus stratyfikowany bootstrap | 237 oszustw testowych sprawia, że przedział ±5 pp jest nieunikniony; Wilson jest w postaci zamkniętej i dość dokładny, a bootstrap obejmuje też ponownie wyprowadzony próg w recall@FPR |
| 17 | Migawka `config.toml` = konfiguracja efektywna, gdy użyto nadpisań CLI | przebiegi z `--seed` / `--epochs` w przeciwnym razie niosłyby migawkę sprzeczną z `train_summary.json` |
| 18 | Jeden katalog przebiegu na eksperyment; ablacje to konfiguracje + `scripts/ablations/run_ablations.sh`, a nie flagi mutujące `runs/ae/ae_base` | każdy wiersz tabeli odpowiada jednemu `metrics.json` wytworzonemu tymi samymi trzema poleceniami; nic w przebiegu bazowym nie jest nadpisywane przez wariant |
| 19 | Linie bazowe używają reguły progu AE, ewaluatora i kontraktu katalogu przebiegu | porównanie jak z jak: te same podziały, ten sam 0,9 % kwantyl val-legit, te same przedziały ufności; kod porównania ma jedną ścieżkę |
| 20 | Wynik PCA = średni kwadrat błędu rekonstrukcji (te same jednostki co `mse` AE) | PCA jest liniowym przypadkiem szczególnym AE; identyczne punktowanie izoluje efekt nieliniowości |
| 21 | Podział czasowy odrzuca oszustwa z okna uczącego zamiast przenosić je do val/test | przeniesienie oznaczałoby ewaluację na oszustwach starszych niż dane uczące; odrzucenie zachowuje uczciwość „uczenie na przeszłości, test na przyszłości” kosztem mniejszej liczby oszustw testowych |
| 22 | `fraud-ae compare` zastępuje skrypt `summarize_runs.py` z Fazy 4 | jeden pisarz Markdown dla ablacji, linii bazowych i tabel raportu z Fazy 6; rysunki i statystyki ziaren pochodzą z tych samych wierszy |
| 23 | Raport jest renderowany z szablonu, którego liczby są odwołaniami do artefaktów, a wyrenderowany plik jest commitowany i testowany względem artefaktów | „każda liczba prześledzalna do `metrics.json`” staje się własnością mechaniczną zamiast wysiłku recenzenta; wielkości pochodne (różnice, średnie z ziaren) są liczone w czasie renderowania, nigdy wpisywane |
| 24 | Pomiar v2: wszystkie oszustwa w teście (`fraud_val_fraction = 0`), powtarzane podziały legit przez `--data-seed` zapisane w migawce przebiegu | próg nigdy nie czyta etykiety oszustwa, więc trzymanie oszustw w val tylko zmniejsza próbkę o połowę; ziarno danych jest nadpisaniem jak `--seed`, więc `threshold` / `evaluate` podążają za migawką i nie istnieje druga ścieżka kodu |
| 25 | Nazwy przebiegów linii bazowych przyjmują jawne `--suffix` (domyślnie: reguła z v1) | drugi protokół w przeciwnym razie po cichu nadpisałby `runs/baselines/baseline_*`, czyli ten sam błąd, w który uderzył podział czasowy w Fazie 5 |
| 26 | `diagnose` odzyskuje surowe wiersze przez `data_report.json` + `idx_test`, a nie przez odwracanie skalera | dokładna kwota i godzina dla każdego wariantu podziału (w tym `time_feature = "drop"` i syntetyczny CSV); ≈ 5 s na prawdziwym CSV jest tańsze niż drugi artefakt |
| 27 | Liczby zespołów w `diagnostics.json` są górnymi granicami *oracle*, a nie wynikami kandydatów | suma / fuzja rang z progami ustawionymi na wynikach legit testu mówią, co kombinacja *mogłaby* osiągnąć; prawdziwy zespół wymagałby własnego progu val-legit i katalogu przebiegu |
| 28 | VAE jest wartością `model.kind` na tym samym pniu, uczoną tą samą pętlą przez `model.loss`, z deterministycznym `forward` | jedna pętla uczenia, jeden format checkpointu, jedno kryterium wczesnego zatrzymania (MSE val-legit rekonstrukcji) dla obu modeli; wynik specyficzny dla VAE jest `score.method`, więc wyniki AE można policzyć na przebiegu VAE dla porównania |
| 29 | `quantile_by_hour` normalizuje zapisane wyniki zamiast przenosić kilka progów | kontrakt katalogu przebiegu, `evaluate`, `compare` i raport zakładają jeden próg; dzielenie przez kwantyl segmentu czyni regułę segmentową zwykłym `score > 1.0`, a surowe progi zostają w `threshold.json` |
| 30 | Selekcja w Fazie 8 jest wykonywana przez skrypt, a nie przez czytelnika tabeli | z góry zarejestrowana reguła (wybór na ziarnie danych 0, potwierdzenie na 1–4) jest wiarygodna tylko wtedy, gdy nic nie jest wybierane ponownie po zobaczeniu ziaren potwierdzających; zakodowanie jej w `run_v2_unsupervised.sh` usuwa pokusę |
| 31 | Wyniki *out-of-fold* są normalizowane progiem val-legit per fold i zapisywane z progiem 1,0 | jeden model na fold oznacza pięć progów; dzielenie przez nie zachowuje kontrakt katalogu przebiegu, ewaluator, `compare` i raport bez zmian i odzwierciedla wdrożenie pięciu modeli na pięciu częściach ruchu; surowe progi zostają w `threshold.json` |
| 32 | Modele foldów są dopasowywane do wszystkich uczących wierszy legit plus oszustw z innych foldów; wiersze legit val/test też są dzielone na foldy | wiersze legit nigdy nie niosą etykiety, którą metoda mogłaby przeciec, więc współdzielenie ich między foldami jest bezpieczne; podział legit val/test na foldy daje każdemu wierszowi dokładnie jeden wynik *out-of-fold* zamiast niejawnego zespołu pięciu modeli na ruchu legit |
| 33 | Dostrajane AE (`neg_ae`, `sad_ae`) startują z checkpointu uczonego tylko na legit zamiast uczyć się od zera | zachowuje AE jako model centralny (detektor tylko na legit plus kilka etykiet, a nie nowa architektura), jest 20× tańsze i czyni krzywą „mało etykiet” pomiarem tego, co etykiety dodają do istniejącego detektora |
| 34 | Hiperparametry każdej metody Fazy 9 są ustalone w `configs/v2/v2_supervised.toml` | gdy oszustwa są zarazem używane do uczenia i oceniane *out-of-fold*, każde strojenie na liczbie zbiorczej byłoby strojeniem na zbiorze testowym; ustalone ustawienia plus krzywa „mało etykiet” są uczciwą wersją |

## 5. Model zagrożeń i ograniczenia (do rozwinięcia w raporcie)
* Przeciwnik wykonuje nieautoryzowane transakcje, które łamią zwykły wzorzec posiadacza karty.
  AE modeluje „zwykły” wzorzec jako niski błąd rekonstrukcji na rozmaitości transakcji prawidłowych.
* Cechy V1–V28 są zaciemnione przez PCA i nie ma identyfikatora konta, więc cech
  prędkości i limitów per konto nie da się zbudować. Detektor jest zatem detektorem **anomalii punktowych**.
* Ewazja adwersaryjna (konstruowanie transakcji o niskim błędzie rekonstrukcji) jest omawiana, ale nie
  implementowana.
* Podział losowy jest protokołem porównywalnym z literaturą. Podział czasowy (uczenie na wcześniejszych
  transakcjach) jest uruchamiany jako ablacja, ponieważ lepiej odzwierciedla dryf koncepcji w produkcji.
* v2: protokół zbiorczy ocenia każde oszustwo raz na metodę. Połówki val/test z v1 były dwoma
  losowaniami tego samego detektora, a ich różnica 7 pp jest wariancją próbkowania, a nie własnością
  modelu. Liczby zbiorcze są więc raportowane obok liczb z v1, nigdy z nimi nie mieszane.
