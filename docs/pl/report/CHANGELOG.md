> *Tłumaczenie dokumentu CHANGELOG.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*

# Dziennik zmian – Projekt 12 (wykrywanie oszustw autoenkoderem)

Wszystkie istotne zmiany w projekcie są dokumentowane tutaj. Format opiera się na
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), a wersje odpowiadają fazom projektu z
`ROADMAP.md`. Daty są datami sesji roboczych.

## [Unreleased]

Planowane (Roadmap v2 w `ROADMAP.md`): faza 10 obejmuje kroczący próg, wariancję ziaren (*seed*) i ziaren
danych zwycięzców (`hgb`, `neg_ae`) oraz sondę uników. Faza 11 obejmuje raport v2 (sekcje 6.8–6.10, abstrakt
i wnioski zbudowane wokół pytania „co dają etykiety”).

## [1.3.0] - 2026-10-31

Roadmap v2, faza 9: etykiety wewnątrz modelu (kamień milowy M5).

### Dodane
- `fraud_ae.supervised`: stałe foldy oszustw (`make_folds`, `folds.json`) oraz protokół
  *out-of-fold* z progami będącymi kwantylami val-legit dla każdego foldu i wynikami
  znormalizowanymi względem progu (`run_oof`, strategia `quantile_oof`). Moduł zawiera metody `logreg`, `hgb`,
  `hgb_under`, `mlp` (PyTorch, zbalansowane mini-batche) oraz `hybrid_logreg` / `hybrid_hgb` na
  `[x, residual, AE score]` (`hybrid_features`). Zapisuje katalog przebiegu z `few_label.json`
  i udostępnia `few_label_markdown` oraz `needs_ae`.
- `fraud_ae.semi`: `finetune` AE uczonego wyłącznie na transakcjach prawidłowych ze stratą
  marginesową (`neg_ae`) lub składnikiem latentnym Deep-SAD (`sad_ae`, ε = 0,01, zabezpieczenie
  przed rozbieżnością) oraz `semi_scores`.
- Sekcja konfiguracji `[supervised]` (`SupervisedConfig`, z walidacją) i
  `configs/v2_supervised.toml`. Polecenia CLI `fraud-ae supervised` / `fraud-ae semi [--methods]
  [--budgets] [--ae-run] [--suffix] [--data-seed] [--synthetic]` oraz `fraud-ae few-label
  --runs … [--out] [--figure] [--reference]`. Funkcja `plots.few_label_curve` używa stałej ośmiokolorowej
  palety serii.
- `scripts/run_v2_supervised.sh`, śledzone `results/v2_supervised.md` (9 przebiegów),
  `results/v2_few_label.md` oraz `report/figures/{v2_few_label,v2_sup_comparison_recall}.png`.
- Testy `tests/test_supervised.py` (9). Sprawdzają pokrycie, zbalansowanie i deterministyczność foldów oraz to, że żadne
  oszustwo nie jest uczone i oceniane w tym samym foldzie. Sprawdzają też identyczne foldy oszustw dla różnych
  ziaren danych, cechy hybrydowe i każdy klasyfikator, dostrojone AE oraz składanie *out-of-fold* z
  progami dla każdego foldu i ziarnowanym podpróbkowaniem. Ponadto obejmują kontrakt katalogu przebiegu i regułę
  pomijania budżetów mało-etykietowych, walidację konfiguracji oraz CLI end-to-end wraz ze sprawdzeniem AE na
  tym samym podziale i ograniczeniem metod `semi`. Zestaw rośnie ze 138 do 147 testów.

### Zmienione
- `compare` oznacza przebiegi *out-of-fold* (`<method> (oof)`).
- Wersja 1.3.0. W ARCHITECTURE dodano przepływ danych, wiersze `supervised.py` / `semi.py`, sekcję
  „Supervised protocol” oraz ADR 31–34. W ROADMAP faza 9 jest oznaczona jako ukończona i ma wynik, a M5 jest osiągnięty.
  W README dodano wiersz z wynikiem v2 i sekcję fazy 9.

### Naprawione
Poprawki pochodzą z niezależnego przeglądu kodu zmian, wykonanego przed końcowym przebiegiem.
- Budżety „mało etykiet” są pomijane względem liczby etykiet najmniejszego foldu (wcześniej
  foldu 0).
- Polecenie `fraud-ae semi --methods` akceptuje wyłącznie metody dostrojonego AE.
- Składnik odpychający Deep-SAD jest ograniczony (ε = 0,01). Niefinitna strata zatrzymuje
  dostrajanie i jest zapisywana, a niefinitne wyniki zgłaszają czytelny błąd zamiast asercji.
- Pętle MLP i dostrajania pomijają ostatni niepełny batch transakcji prawidłowych. Prawdopodobieństwa
  MLP są liczone w float64, a wiersze walidacyjne są oceniane raz na fold. Dodano ostrzeżenie, gdy FPR na walidacji
  foldu znacznie odbiega od celu.

### Wyniki
Dane rzeczywiste, podział zbiorczy (*pooled*), 473 oszustwa *out-of-fold*, wszystkie etykiety.
- Metoda `hybrid_hgb` osiąga 89,6 % [86,6 %; 92,1 %] przy FPR 0,886 %, a `hgb` 89,2 % [86,1 %; 91,7 %] przy
  0,909 %. Pozostałe wyniki: `logreg` 88,8 %, `hgb_under` 88,4 %, `hybrid_logreg` 88,2 %, `neg_ae` 87,3 %
  [84,0 %; 90,0 %] przy 0,941 %, `mlp` 86,9 %, `sad_ae` 86,7 %. AE uczony tylko na transakcjach
  prawidłowych daje 80,8 %. Kryterium spełnia każda metoda z etykietami, co oznacza osiągnięcie kamienia milowego M5.
  Przy 25 etykietach na fold najlepszy wynik wynosi 83,9 % (`hgb_under`), przy 50 jest to 86,0 %, a przy 100 jest to 87,1 %.
  AE jako cecha dodaje +0,4 pp do HGB, a regresji logistycznej odbiera 0,6–4 pp.

## [1.2.0] - 2026-10-31

Roadmap v2, faza 8: nienadzorowany pułap.

### Dodane
- `model.kind = "vae"`: `VariationalAutoencoder` (gaussowskie głowice enkodera i dekodera na pniu
  AE, obcięte log-wariancje, cel w postaci ujemnego ELBO, deterministyczny `forward`,
  `reconstruction_nll`). Dodano `Autoencoder.loss`, a pętla uczenia wywołuje `model.loss(xb, gen)` i
  zapisuje `model_kind` / `objective` w `train_summary.json`.
- Metody wyniku `recon_prob` (prawdopodobieństwo rekonstrukcji, `score.n_samples`, ziarnowane
  losowania), `latent_nll` (GMM na kodach enkodera val-legit, `score.gmm_components`) i
  `latent_gmm` (z(log MSE) + z(latent NLL)). Dodano też `scoring.codes`, `fit_latent_gmm`, `gmm_nll` i
  `reconstruction_probability`. Struktura `ScoreCalibration` zyskuje parametry mieszaniny i statystyki
  standaryzacji, zapisywane tylko wtedy, gdy występują.
- Strategia progu `quantile_by_hour` (`threshold.night_hours`) wyznacza kwantyle transakcji prawidłowych
  dla segmentów. Wyniki są normalizowane segmentami ze wspólnym progiem 1,0, a surowe progi trafiają do
  `threshold.json["segments"]`. Dodano `threshold.hour_segmented_threshold`, `is_night`,
  `normalize_by_segment` oraz `data.hours_from_features` (godzina doby ze skalowanych wejść sin/cos).
- Konfiguracje `v2_unsup_{train80,vae,latent_gmm4,latent_gmm8,latent_nll,by_hour}.toml` oraz
  `scripts/run_v2_unsupervised.sh` (kandydaci na ziarnie danych 0, mechaniczny z góry
  zarejestrowany wybór, potwierdzenie na ziarnach danych 1–4, tabela). Dodano też `results/v2_unsupervised.md`
  (16 przebiegów) i `report/figures/v2_unsup_{comparison_recall,seed_variance}.png`.
- Walidacja konfiguracji: `recon_prob` wymaga `kind = "vae"`, `quantile_by_hour` wymaga cech
  godzinowych, wymagane są dodatnie `n_samples` / `gmm_components`, a `night_hours` musi leżeć w przedziale [0, 24].
- Testy obejmują kształty VAE, ziarnowany NLL i interfejs straty, zgodność `gmm_nll` ze sklearn, kalibrację
  latentną i zapis-odczyt, ziarnowanie `recon_prob` oraz to, że wytrenowany VAE rozdziela syntetyczne
  oszustwa. Sprawdzają też FPR w segmentach progu godzinowego i zapis-odczyt JSON, `hours_from_features`,
  niepoprawne kombinacje konfiguracji oraz dwa testy CLI end-to-end (by-hour, VAE + latent). Zestaw
  rośnie ze 122 do 138 testów.

### Zmienione
- Polecenia `fraud-ae threshold --method / --strategy` akceptują nowe wartości. Polecenie `compare` oznacza
  przebiegi VAE i progi `+hour`. Kolumna `train_mse` w `history.csv` zawiera cel uczenia (MSE lub
  −ELBO), a `val_legit_mse` pozostaje MSE deterministycznej rekonstrukcji.
- Wersja 1.2.0. W ARCHITECTURE dodano sekcje VAE, wyniku i progu, sekcję „Unsupervised ceiling” oraz
  ADR 28–30. W ROADMAP faza 8 jest oznaczona jako ukończona i ma wynik. W README dodano sekcję fazy 8.

### Wyniki
Dane rzeczywiste, protokół zbiorczy (*pooled*), 473 oszustwa testowe.
- Dla ziarna danych 0 uzyskano: `train80` 81,0 % przy FPR 0,76 %, `by_hour` 79,9 %, `vae` 79,3 %,
  `latent_gmm8` / `latent_gmm4` 55,0 % / 51,6 %, `latent_nll` 9,9 %, przy bazowym AE 79,7 %. Wybrano
  `train80`. Potwierdzenie na ziarnach 1–4 dało 82,5 / 80,3 / 80,3 / 81,2 % wobec bazowych
  79,7 / 80,5 / 82,0 / 81,8 %, czyli 81,1 % ± 0,9 % wobec 80,8 % ± 1,1 % (sparowana różnica +0,3 pp). Żaden
  przebieg nie spełnia kryterium, zatem bramka G8 kieruje do fazy 9 z AE z czystym MSE.

## [1.1.0] - 2026-10-29

Roadmap v2, faza 7: protokół pomiarowy i diagnoza (kamień milowy M4).

### Dodane
- `configs/v2_pooled.toml` (protokół zbiorczy oszustw: `fraud_val_fraction = 0`, wszystkie 473
  oszustwa w zbiorze testowym, walidacja wyłącznie z transakcji prawidłowych) i
  `configs/v2_literature.toml` (bez deduplikacji, 492 oszustwa w zbiorze testowym; wiersz
  porównywalności).
- Opcja `--data-seed N` w `prepare` / `train` / `baselines` / `all` nadpisuje `data.seed` i używa
  `<processed_dir>_dseed<N>`. Jest zapisywana w efektywnym `config.toml` przebiegu, więc
  `threshold` i `evaluate` podążają za nią bez flagi. Rysunki EDA ponownie wylosowanego podziału
  zostają w katalogu przetworzonych danych.
- Polecenia `fraud-ae baselines --suffix` (jawny sufiks nazwy przebiegu, domyślne zachowanie bez zmian) i
  `fraud-ae compare --figure-prefix`. Tabela porównawcza zyskuje kolumny „Data seed” i „Test
  frauds”, wartość `n/a` dla przebiegów bez oszustw walidacyjnych oraz rodziny `_dseed<n>` w tabeli i
  na rysunku wariancji ziaren.
- `fraud_ae.diagnose` i `fraud-ae diagnose --run R [--against B…] [--fpr]`. Moduł wyznacza maski
  pominiętych i wykrytych oszustw, percentyl wśród wyników transakcji prawidłowych, profil dla grup (wynik,
  kwota, godzina, odsetek nocnych) oraz najsilniej rozdzielające surowe cechy ze średnimi grup.
  Wyznacza też nakładanie Jaccarda zbiorów pominiętych, liczby oszustw wychwyconych przez inny detektor oraz górne
  ograniczenia zespołu (suma przy własnych progach, suma przy progach wzorcowych (*oracle*), fuzja
  przez uśrednianie rang). Zapisuje `diagnostics.json` i `figures/missed_frauds.png` (nowy
  rysunek `plots.missed_frauds`, trzeci kolor dla pominiętych oszustw).
- `scripts/run_v2_protocol.sh` (6 podziałów, 6 przebiegów AE, zbiorcze linie bazowe, diagnoza,
  tabela), `results/v2_protocol.md` (11 przebiegów) oraz `report/figures/{v2_protocol_comparison_recall,
  v2_protocol_seed_variance, missed_frauds_ae_pooled}.png`.
- Testy: `tests/test_diagnose.py` (8) oraz testy CLI fazy 7 (ziarno danych zapisane i respektowane,
  protokół zbiorczy end-to-end, sufiks linii bazowej i prefiks compare, dwa ziarna danych dają te
  same oszustwa). Dodano też rodzinę ziaren danych i `None` jako czułość na walidacji w porównaniu. Zestaw
  rośnie ze 109 do 122 testów.

### Zmienione
- `scripts/run_ablations.sh` przekazuje do `compare` jawną listę przebiegów v1, aby
  `results/comparison.md` zachowało swoje 21 wierszy v1 obok przebiegów v2.
- `.gitignore`: jedna reguła `data/processed_*/` dla każdego niedomyślnego katalogu
  przetworzonych danych.
- Wersja 1.1.0. W ARCHITECTURE dodano przepływ danych, wiersz `diagnose.py`, sekcję „Measurement
  protocol v2” oraz ADR 24–27. W ROADMAP faza 7 jest oznaczona jako ukończona i ma wynik, a M4 jest osiągnięty.
  W README dodano sekcję fazy 7.

### Wyniki
Dane rzeczywiste, `runs/ae_pooled` jest punktem kontrolnym identycznym bajt w bajt z `runs/ae_base`.
- Zbiorcza czułość wynosi 80,8 % [77,0 %; 84,1 %] przy FPR 0,955 % (382 z 473, potrzeba 403), zatem kryterium
  jest niespełnione. Pięć podziałów transakcji prawidłowych daje 80,5 % ± 1,0 % (79,7–82,0 %, FPR
  0,87–1,01 %). Protokół literaturowy daje 82,3 % [78,7 %; 85,4 %] przy 0,865 %. Zbiorcze linie
  bazowe PCA k = 15 / 10 / 5 osiągają 73,2 / 61,5 / 60,5 %, a *Isolation Forest* 57,5 %.
- Diagnoza wskazuje 91 pominiętych oszustw na 84. percentylu wyników transakcji prawidłowych. Mają one małe
  kwoty, są rozłożone na całą dobę i mają wartości ≈ 0 dla V17 / V14 / V12 / V10 / V16, gdzie wykryte oszustwa
  leżą na poziomie od −5 do −8. Inne detektory wychwytują 1–7 z nich. Suma czterech detektorów daje
  82,5 % przy 1,77 % FPR, a fuzja rang 79,1 % przy 1,00 %. Bramka G7 kieruje do fazy 8.

## [1.0.0] - 2026-10-27

Faza 6: utwardzenie i raport (kamień milowy M3).

### Dodane
- `fraud_ae.report`: silnik symboli zastępczych (odwołania `${path:key.path}` do `metrics.json`,
  `threshold.json`, `train_summary.json`, `data_report.json`; operatory `+ - * /` oraz `mean/std/min/max`
  przez białą listę `ast`; formaty `pct0..3`, `pp1`, `f0..4`, `int`, `verdict`, `str`),
  `render`, `render_report`, `references` oraz polecenie CLI `fraud-ae report [--template] [--out]`.
- `report/report_template.md` (źródło prawdy, ≈ 310 odwołań do artefaktów) i wyrenderowany
  `report/report.md`. Raport zawiera abstrakt, model zagrożeń i konsekwencje kryterium, dane i kontrole
  wycieku, model i uczenie, wynik i próg, protokół oceny, wyniki (werdykt podstawowy, analiza
  uszeregowania, ablacje, wariancja ziaren, linie bazowe, podział czasowy, reszty dla
  poszczególnych cech), dyskusję, ograniczenia, wnioski, powtarzalność i bibliografię oraz 10
  rysunków.
- `scripts/check.sh` (sprawdzenie formatu, lint, testy, wersja). Skrypt `scripts/run_ablations.sh`
  kopiuje teraz rysunki przebiegu bazowego i na końcu renderuje raport.
- Testy: `tests/test_report.py` (7). Sprawdzają formaty, wyrażenia, zbieranie błędów, zapis pliku, ścieżkę
  błędu CLI i statyczną kontrolę szablonu. Sprawdzają też, że zatwierdzony raport jest równoważny świeżemu renderowi, gdy istnieją
  przebiegi. Zestaw liczy 109 testów.

### Zmienione
- README: na górze dodano podsumowanie wyników i odnośnik do raportu, a także przepis na odtworzenie,
  sekcję fazy 6 i status „wszystkie sześć faz zakończone”. ROADMAP: dodano wynik fazy 6. ARCHITECTURE: dodano sekcję
  raportu i ADR 23.
- Wersja 0.5.0 została zmieniona na 1.0.0.

## [0.5.0] - 2026-10-27

Faza 5: linie bazowe i ablacje.

### Dodane
- `fraud_ae.baselines`: `fit_pca` / `pca_reconstruction_error` / `pca_scores` (k ∈ {5, 10, 15},
  te same jednostki MSE co AE), `fit_iforest` / `iforest_scores` (200 drzew, ziarnowane) oraz
  `run_baselines`, które zapisuje kontrakt katalogu przebiegu AE (bez `model.pt` / `history.csv`)
  z tym samym progiem będącym kwantylem val-legit i tym samym modułem oceny. Dodano też `comparison_rows`,
  `seed_families`, `comparison_markdown` oraz `write_comparison`, które zapisuje `results/comparison.md`.
- `plots.baseline_comparison` (słupki z wąsami Wilsona, znaczniki wzorcowej (*oracle*) czułości@1 %
  FPR) i `plots.seed_variance` (pudełko i punkty dla każdej rodziny ziaren).
- CLI: `fraud-ae baselines --config <toml> [--synthetic]` (nazwy przebiegów zawierają `_temporal` /
  `_synthetic`) oraz `fraud-ae compare [--runs …] [--out] [--figures-dir]`.
- Podział czasowy: `data.split = "temporal"` (`data.temporal_split_indices`). Oszustwa w oknie
  uczącym są odrzucane i liczone w `data_report.json` razem z oknami czasowymi. Dodano konfiguracje
  `ablation_temporal.toml` (własny `data/processed_temporal`) i `ablation_batchnorm.toml`.
- `scripts/run_ablations.sh` uruchamia teraz także BatchNorm, podział czasowy, oba zestawy linii
  bazowych i porównanie.
- Testy: `tests/test_baselines.py` (8), trzy testy podziału czasowego w `tests/test_data.py` oraz
  test CLI baselines i compare. Zestaw liczy 102 testy.
- Rzeczywiste wyniki (`results/comparison.md`, 21 przebiegów): na podziale losowym PCA k = 5 / 10 / 15
  daje 58,6 % / 59,9 % / 70,0 %, *Isolation Forest* 56,1 %, a AE 77,2 %. BatchNorm daje 75,9 % przy FPR
  1,001 %. Na podziale czasowym AE osiąga 73,0 % (wzorcowo (*oracle*) 79,7 %) wobec PCA k = 15 60,8 %.
  Wariancja ziaren wynosi 76,5 % ± 0,6 %. Dodano rysunki `report/figures/{comparison_recall,seed_variance}.png`
  oraz ADR 19–22.

### Zmienione
- `train.snapshot_config` jest publiczne (używane przez linie bazowe).
- Usunięto `scripts/summarize_runs.py`, a tabele zapisuje teraz `fraud-ae compare`
  (`results/ablations_phase4.md` zachowano jako zapis fazy 4).
- `.gitignore`: dodano `data/processed_temporal/`.
- Wersja 0.4.0 została zmieniona na 0.5.0.

## [0.4.0] - 2026-10-27

Faza 4: ocena i bramka decyzyjna (kamień milowy M2).

### Dodane
- `fraud_ae.evaluate`: `wilson_interval`, `threshold_for_fpr` / `recall_at_fpr` (wzorcowe (*oracle*)
  punkty pracy na prawidłowych transakcjach testowych), `confusion_at_threshold`,
  `rates_from_confusion`, `bootstrap_ci` (stratyfikowany, ziarnowany) oraz `evaluate`, które zapisuje
  `metrics.json` z ROC-AUC, PR-AUC, siatką czułość@FPR, macierzą pomyłek i wskaźnikami przy
  progu wybranym na walidacji, przedziałami ufności Wilsona i bootstrap, `criterion`
  (`fp_allowed`, `tp_required`) i `meets_target`. Dodano też `per_feature_summary` oraz
  `save_metrics` / `load_metrics`.
- `plots`: `roc_pr_curves` (oś FPR w skali logarytmicznej), `recall_vs_fpr` (obszar kryterium i
  punkt pracy), `threshold_sweep`, `per_feature_residuals`.
- CLI: `fraud-ae evaluate --run <dir> [--synthetic]` (pierwszy i jedyny czytelnik etykiet
  testowych), `train --seed`, `all --synthetic`. Polecenie `fraud-ae all` uruchamia teraz fazy 1–4.
- Polecenie `train` odrzuca przetworzone podziały, których liczba cech nie zgadza się z konfiguracją.
- Konfiguracje `ablation_score_standardized.toml` i `ablation_score_mahalanobis.toml`.
  Konfiguracja `ablation_no_time.toml` używa teraz własnego `data/processed_no_time`.
- `scripts/run_ablations.sh` (przebiegi bramki decyzyjnej przez CLI) i
  `scripts/summarize_runs.py`, które zapisuje śledzone `results/ablations_phase4.md`.
- Testy: `tests/test_evaluate.py` (17, dwa testy xfail z fazy 4 zmieniły się na zaliczone) oraz cztery testy
  CLI (evaluate end-to-end, brak progu kończy się kodem 1, `all --synthetic`, zabezpieczenie liczby cech).
- Rzeczywiste wyniki: w `runs/ae_base` czułość testowa wynosi 77,2 % [71,5 %; 82,1 %] przy FPR 0,955 %,
  zatem kryterium jest niespełnione. 11 przebiegów bramki daje wyniki 75,9–78,5 %. Dodano rysunki
  `report/figures/*_test_ae_base.png` oraz ADR 15–18 w `ARCHITECTURE.md`.

### Zmienione
- Migawka przebiegu `config.toml` jest *efektywną* konfiguracją (z nagłówkiem), gdy użyto
  nadpisań `--epochs` / `--seed`, zamiast dosłownej kopii sprzecznej z przebiegiem.
- `.gitignore`: dodano `data/processed_no_time/`.
- Wersja 0.3.0 została zmieniona na 0.4.0.

## [0.3.0] - 2026-10-27

Faza 3: wynik i próg.

### Dodane
- `fraud_ae.scoring`: `residuals`, `calibrate` (średnia, odchylenie standardowe reszt val-legit i
  kowariancja populacyjna z regularyzacją ridge), `score` z metodami `mse` / `standardized` /
  `mahalanobis` oraz wejście i wyjście `score_calibration.npz` i `scores_{val,test}.npz`.
- `fraud_ae.threshold`: `quantile_threshold` (podstawowy, wyłącznie val-legit), `youden_threshold`,
  `max_f1_threshold` (półnadzorowany, tylko do porównania) oraz `choose_threshold`, które zwraca `ThresholdResult`
  (zapisuje teraz także metodę wyniku i liczności klas na walidacji). Dodano wejście i wyjście
  `threshold.json`.
- `plots.score_histogram`: gęstości log-wyniku dla klas z progiem, FPR transakcji prawidłowych i
  czułością.
- CLI: `fraud-ae threshold --run <dir> [--method] [--strategy] [--target-fpr] [--synthetic]`
  czyta migawkę `config.toml` przebiegu, a `fraud-ae all` uruchamia teraz fazy 1–3.
- Testy: `tests/test_scoring.py` (11) i `tests/test_threshold.py` (10, xfail z fazy 3 zmienił się
  na zaliczony), dwa testy CLI end-to-end. Fixture `synthetic_splits` przeniesiono do
  `conftest.py`.
- Rzeczywisty przebieg `runs/ae_base`: `mse` z kwantylem daje próg 1,862, FPR na walidacji 0,900 %
  i czułość na walidacji 84,3 %. Metoda `standardized` daje 84,7 %, a `mahalanobis` 85,2 % przy tym samym FPR na
  walidacji. Rysunek skopiowano do `report/figures/score_histogram_val_ae_base.png`. Dodano ADR 13–14 w
  `ARCHITECTURE.md`.

### Zmienione
- CLI kończy się kodem 1 (zamiast śladu stosu) przy brakujących artefaktach przebiegu lub
  niepoprawnych nadpisaniach.
- Wersja 0.2.0 została zmieniona na 0.3.0.

## [0.2.0] - 2026-10-26

Faza 2: uczenie.

### Dodane
- `fraud_ae.train`: `seed_everything` (random/numpy/torch i algorytmy deterministyczne), ręczne
  ziarnowane mini-batche, Adam i `ReduceLROnPlateau`, `EarlyStopping` na MSE val-legit, najlepszy
  punkt kontrolny `model.pt`, `history.csv`, `train_summary.json`, dosłowna migawka `config.toml` oraz
  `load_model` / `load_history` / `load_summary` i `mse_per_sample`.
- `plots.training_curves`: MSE uczące i val-legit (skala logarytmiczna) z zaznaczoną najlepszą
  epoką i harmonogramem współczynnika uczenia w dolnym panelu.
- CLI: `fraud-ae train --run <dir> [--synthetic] [--epochs N]` z jednowierszowym podsumowaniem.
- `tests/test_train.py` (11 testów) obejmuje logikę wczesnego zatrzymania, artefakty katalogu przebiegu,
  zapis-odczyt punktu kontrolnego, zbieżność, różnicę rekonstrukcji oszustwa i transakcji prawidłowej na
  syntetycznym podziale, identyczne straty i wagi dla tego samego ziarna, wyzwolenie wczesnego
  zatrzymania oraz walidację kształtów. Dodano też dwa testy CLI end-to-end.
- Pierwszy rzeczywisty przebieg `runs/ae_base` (kamień milowy M1): MSE val-legit spadło z 0,770 do 0,420 w
  100 epokach i 31 s. Rysunek skopiowano do `report/figures/training_curves_ae_base.png`.
- `report/CHANGELOG.md` (ten plik) oraz ADR 11–12 w `ARCHITECTURE.md`.

### Zmienione
- `.gitignore`: dodano blok edytora i systemu operacyjnego oraz komentarz do reguły `*_log.md` (nie
  wpływa ona na już śledzony `report/prompt_log.md`).
- Wersja 0.1.0 została zmieniona na 0.2.0 (`pyproject.toml`, `fraud_ae.__version__`, `uv.lock`).

## [0.1.0] - 2026-10-26

Faza 1: dane.

### Dodane
- `fraud_ae.data`: rozpakowanie zip, sprawdzenie przypiętego sha256, sprawdzenie schematu,
  usuwanie duplikatów przed podziałem, `log1p(Amount)`, sin/cos godziny doby oraz ziarnowany podział
  tylko transakcji prawidłowych (60/20/20, oszustwa 50/50 walidacja/test). Moduł obejmuje `StandardScaler`
  dopasowany wyłącznie na zbiorze uczącym, artefakty `splits.npz` / `scaler.joblib` /
  `feature_names.json` / `data_report.json` oraz `split_table_markdown`.
- `fraud_ae.synthetic`: 2 050-wierszowa ramka podobna do creditcard, współdzielona przez testy i
  `fraud-ae prepare --synthetic` (zapis do `data/processed_synthetic/`).
- Rysunki EDA (`plots.eda_*`): proporcja klas, rozkład kwot dla klas oraz ruch i odsetek oszustw
  według godziny, zapisane jako `report/figures/eda_*.png`.
- `tests/test_data.py` (19 testów): niezmienniki podziału, kontrole wycieku, deterministyczność,
  zapis-odczyt artefaktów, błędy sumy kontrolnej i schematu.
- Przetworzono rzeczywisty zbiór danych: usunięto 1 081 duplikatów, zostało 473 oszustwa, a podział
  wynosi 169 952 / 56 887 / 56 887. Sha256 pliku CSV przypięto we wszystkich konfiguracjach.

### Zmienione
- Plik `cli.py` rozwiązuje ścieżki względem bieżącego katalogu roboczego w momencie wywołania, a błędy
  konfiguracji i danych kończą się kodem 1.
- README, ROADMAP i ARCHITECTURE zaktualizowano o zaobserwowane liczby (kryterium wynosi teraz
  ≤ 566 fałszywych alarmów i ≥ 202 z 237 oszustw testowych).

## [0.0.1] - 2026-10-25

Faza 0: szkielet.

### Dodane
- Układ pakietu `src/fraud_ae/` ze stubami modułów, projekt `uv` z indeksem torch tylko dla CPU,
  konfiguracje TOML (`base` i ablacje) parsowane do zamrożonych dataclass z walidacją, szkielet
  CLI `fraud-ae`, zestaw pytest na syntetycznej ramce, `ROADMAP.md`, `ARCHITECTURE.md` oraz
  `report/prompt_log.md`.
