> *Tłumaczenie dokumentu ROADMAP.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*

# Plan rozwoju (roadmap) – Projekt 12 (wykrywanie oszustw autoenkoderem)

Celem jest odtwarzalny potok i raport w języku angielskim, które wykazują **czułość (recall) ≥ 85 % przy FPR < 1 %**
na zbiorze Credit Card Fraud. Zastosowano głęboki autoenkoder uczony wyłącznie na transakcjach prawidłowych,
porównany z liniami bazowymi (*baseline*): rekonstrukcją PCA i *Isolation Forest*.

## Fazy

| # | Faza | Zakres | Rezultaty | Kryteria wyjścia | Nakład |
|---|---|---|---|---|---|
| 0 | Szkielet ✅ | układ katalogów, `pyproject`/uv, konfiguracje, szkielet pakietu, testy, dokumentacja | to repozytorium | `uv sync`, `fraud-ae --help`, `pytest`, `ruff` przechodzą bez błędów | 1 sesja |
| 1 | Dane (faza 1 abstraktu) ✅ | rozpakowanie i sha256, deduplikacja, `log1p(Amount)`, sin/cos godziny doby, podział z ziarnem (*seed*) (zbiór uczący zawiera tylko transakcje prawidłowe), skaler dopasowany na zbiorze uczącym, EDA | `data.py`, `synthetic.py`, `prepare [--synthetic]`, `data_report.json`, wykresy EDA (proporcje klas, rozkład Amount, odsetek oszustw wg godziny) | niezmienniki podziału przetestowane (`tests/test_data.py`, 19 testów przechodzi); tabela rozmiarów podziału w README; sha256 przypięte w konfiguracjach | 1 sesja |
| 2 | Uczenie (faza 2 abstraktu) ✅ | pętla uczenia, wczesne zatrzymanie na MSE walidacyjnym zbioru prawidłowych, punkty kontrolne (*checkpoint*), ustawianie ziarna (*seeding*) | `train.py`, `train [--synthetic] [--epochs]`, `runs/ae/ae_base/{config.toml,model.pt,history.csv,train_summary.json}`, `report/figures/training_curves_ae_base.png` | walidacyjne MSE zbiega (z 0,770 do 0,420); to samo ziarno daje identyczne straty i bajtowo identyczny `model.pt` (przetestowane) | 1 sesja |
| 3 | Próg (faza 3 abstraktu) ✅ | wyznaczanie wyniku (*score*) (`mse`, `standardized`, `mahalanobis`), strategie wyboru progu | `scoring.py`, `threshold.py`, `threshold [--method] [--strategy] [--target-fpr] [--synthetic]`, `runs/ae/ae_base/{scores_val,scores_test,score_calibration}.npz`, `threshold.json`, `report/figures/score_histogram_val_ae_base.png` | walidacyjny FPR wynosi 0,900 % przy strategii kwantylowej; testy własności kwantyla przechodzą (24 testy fazy 3) | 0,5 sesji |
| 4 | Ewaluacja (faza 4 abstraktu) ✅ | ROC/PR-AUC, siatka recall@FPR, macierz pomyłek, przedziały ufności Wilsona i bootstrap, wykresy, sprawdzenie kryterium | `evaluate.py`, `plots.py`, `evaluate [--synthetic]`, `train --seed`, `runs/ae/ae_base/metrics.json`, `report/figures/*_test_ae_base.png`, `scripts/ablations/run_ablations.sh`, `results/v1/ablations_phase4.md` | W punkcie kontrolnym podjęto decyzję: `meets_target` jest fałszywe na zbiorze testowym (czułość 77,2 % [71,5; 82,1] przy FPR 0,955 %). Warianty wyniku, przestrzeń latentna 3/8, brak czasu, 200 epok i 5 ziaren dają wyniki w przedziale 75,9–78,5 %. Niedobór udokumentowano, a faza 5 porównuje z liniami bazowymi | 1 sesja |
| 5 | Linie bazowe i ablacje ✅ | PCA (k ∈ {5, 10, 15}), *Isolation Forest*; ablacje: metoda wyniku, rozmiar przestrzeni latentnej, cecha Time, BatchNorm, 5 ziaren, podział czasowy | `baselines.py`, `baselines [--synthetic]`, `compare`, `configs/ablations/ablation_{batchnorm,temporal}.toml`, `data.split = "temporal"`, `results/v1/comparison.md` (21 przebiegów), `report/figures/{comparison_recall,seed_variance}.png` | tabela porównawcza jest kompletna i zawiera przedziały Wilsona; wariancja między ziarnami wynosi 76,5 % ± 0,6 % (5 ziaren); AE osiąga 77,2 %, a najlepsza linia bazowa (PCA k = 15) 70,0 % przy tym samym FPR | 1 sesja |
| 6 | Utwardzanie i raport ✅ | testy zielone, README ostateczne, `report/report.md` (angielski), `report/prompt_log.md`, omówienie ograniczeń i modelu zagrożeń | `report.py`, `fraud-ae report`, `report/report_template.md` i `report/report.md`, `scripts/check.sh`, README ostateczne, CHANGELOG 1.0.0 | każda liczba w raporcie jest symbolem zastępczym rozwiązywanym z artefaktu JSON (przetestowane: zatwierdzony raport jest równoważny wynikowi renderowania artefaktów); `fraud-ae all` i `scripts/ablations/run_ablations.sh` odtwarzają wszystko w ≈ 10 min; 109 testów, ruff bez uwag | 1 sesja |

Kamienie milowe: **M1** pierwszy wytrenowany AE (koniec fazy 2), M2 werdykt w sprawie kryterium (koniec fazy 4),
M3 pakiet do oddania (koniec fazy 6). Łącznie planowano ≈ 6–7 sesji roboczych.

### Wynik fazy 1 (2026-10-26)

* Zbiór danych rzeczywistych liczył 284 807 wierszy. Odrzucono 1 081 dokładnych duplikatów (w tym 19 oszustw), co dało
  283 726 wierszy i 473 oszustwa (0,167 %). Podział (seed 42) wygląda następująco: zbiór uczący 169 952 prawidłowych i 0 oszustw,
  walidacyjny 56 651 i 236, testowy 56 650 i 237. Polecenie `prepare` działa w ≈ 5 s na CPU.
* Konsekwencja dla kryterium: FPR < 1 % na zbiorze testowym dopuszcza ≤ 566 fałszywych alarmów, a czułość ≥ 85 %
  oznacza wykrycie ≥ 202 z 237 oszustw testowych.
* EDA wspiera ADR 5. Odsetek oszustw w godzinach 2–4 jest 6–9 razy większy niż ogółem, mimo że ruch jest
  wtedy najmniejszy. Kwoty oszustw są mniejsze w medianie (9,82 wobec 22,00), ale mają cięższe ogony.
* Polecenie `fraud-ae prepare --synthetic` uruchamia identyczny potok na wygenerowanej ramce 2 050 wierszy
  (`fraud_ae.synthetic`) i zapisuje wynik w `data/processed/synthetic/`. Zestaw testów używa tej samej ramki.

### Wynik fazy 2 (2026-10-26, kamień milowy M1)

* W `runs/ae/ae_base` AE o 1 836 parametrach został wytrenowany na 169 952 wierszach prawidłowych. Walidacyjne MSE zbioru prawidłowych
  spadło z 0,770 do 0,420 (najlepsza epoka 99 ze 100), MSE uczące wyniosło 0,418, a czas 31 s na CPU. Limit epok zadziałał przed
  wczesnym zatrzymaniem. Krzywa jest płaska, ale nadal się obniża, dlatego `train.epochs = 200` jest tanią
  ablacją fazy 4.
* Syntetyczny przebieg kontrolny (*smoke run*) (`--synthetic`, 1 200 wierszy) trwał 0,2 s i obejmował 100 epok. Oszustwa rekonstruują się z
  ponad dwukrotnie większym medianowym MSE niż wiersze prawidłowe (przetestowane), zatem przesłanka sprawdza się na zbiorze zabawkowym.
* Determinizm potwierdzają test jednostkowy na syntetycznym podziale oraz dwa 3-epokowe przebiegi na danych rzeczywistych.
  Dają one identyczne straty uczące i walidacyjne oraz bajtowo identyczne punkty kontrolne. Różni się tylko kolumna czasu.

### Wynik fazy 3 (2026-10-27)

* W `runs/ae/ae_base` dla `mse` i kwantyla (cel 0,9 %) próg wynosi 1,862, a walidacyjny FPR 0,900 %
  (510 z 56 651 wierszy prawidłowych). Walidacyjna czułość wynosi 84,3 % (199 z 236). Zwykłe MSE mieści się zatem dokładnie w
  paśmie granicznym przewidzianym w tabeli ryzyk.
* Warianty wyniku przy tym samym walidacyjnym FPR dają czułość 84,7 % dla `standardized` i 85,2 % dla `mahalanobis`
  (recall@val-FPR 0,1 % wzrasta z 55,5 % do 69,5 % przy Mahalanobisie). Strategie półnadzorowane: Youden daje 2,1–2,5 % FPR
  i 87 % czułości, a max-F1 ≈ 0,2 % FPR i 74–77 % czułości.
* Są to liczby walidacyjne, a decyzja w punkcie kontrolnym fazy 4 zapada na nietkniętym zbiorze testowym.
  Oczekiwano, że zwykłe MSE nieznacznie nie osiągnie 85 %, a Mahalanobis będzie pierwszym kandydatem do wypróbowania.
* W syntetycznym przebiegu kontrolnym walidacyjny FPR wynosi 1,0 % (ziarnistość 1/400), a walidacyjna czułość 100 %.
  Wszystkie trzy metody osiągają w testach ≥ 50 % czułości przy 5 % FPR.

### Wynik fazy 4 (2026-10-27, kamień milowy M2)

* W `runs/ae/ae_base` na nietkniętym zbiorze testowym (56 650 prawidłowych i 237 oszustw) przy progu 1,862 wybranym na walidacji
  uzyskano TP 183 i FP 541. Czułość wynosi **77,2 %** (Wilson [71,5 %; 82,1 %], bootstrap
  [71,7 %; 82,3 %]), FPR 0,955 % [0,878 %; 1,038 %], precyzja 25,3 %, ROC-AUC 0,938, PR-AUC
  0,538. Kryterium jest niespełnione, ponieważ wymaga TP ≥ 202 i FP ≤ 566, a spełniona jest tylko część dotycząca FPR.
* Ograniczeniem jest jakość rankingu, a nie transfer progu. Czułość przy wyroczni (*oracle*) dla testowego FPR 1 % również wynosi
  77,2 %. Krzywa osiąga plateau 77–79 % od 0,3 % do 2 % FPR i przekracza 85 % dopiero około 7 %.
  Około jedna piąta oszustw testowych rekonstruuje się jak wiersze prawidłowe. Największe ilorazy reszt oszustwo/prawidłowa
  dotyczą cech V17, V14, V12, V10 i V16.
* Punkt kontrolny wykonano skryptem `scripts/ablations/run_ablations.sh` (`results/v1/ablations_phase4.md`, 11 przebiegów,
  ≈ 40 s każdy). Wyniki: `standardized` 76,4 %, `mahalanobis` 77,6 %, przestrzeń latentna 3 / 8 daje 78,5 % / 77,6 %,
  bez cechy godziny doby 78,5 %, 200 epok 77,2 %, ziarna 0–3 dają 75,9–76,8 % (średnia z 5 ziaren
  76,5 %, rozrzut ±0,7 pp). Każda górna granica przedziału ufności wynosi ≤ 83,2 %. Walidacyjna czułość wynosi
  83–86 % dla wszystkich wariantów, zatem walidacyjna połowa oszustw jest systematycznie łatwiejsza niż
  testowa (o 6–8 pp). Przy 236 i 237 oszustwach na połowę mieści się to w zmienności próbkowania
  przewidzianej w tabeli ryzyk. Oznacza to jednak, że dla tej rodziny modeli nie można postawić twierdzenia o 85 %.
* Podczas wykonywania punktu kontrolnego stwierdzono, że `ablation_no_time.toml` współdzielił `data/processed` z wariantem bazowym,
  więc jego pierwszy przebieg po cichu uczył się na 31 cechach. Naprawiono to przez `processed_dir` w każdej konfiguracji oraz
  kontrolę liczby cech w `train` (przetestowane).
* W syntetycznym przebiegu kontrolnym (`evaluate --synthetic`) ROC-AUC wynosi 1,0, czułość 100 %, a FPR 1,5 %
  (6 z 400). Kwantyl 0,9 % na 400 wierszach walidacyjnych ma ziarnistość 0,25 %. Zbiór zabawkowy
  ćwiczy zatem ścieżkę kodu, lecz z konstrukcji jest zbyt mały, by spełnić część dotyczącą FPR.
* Konsekwencja dla faz 5–6: raport przedstawia konfigurację zwykłą i najlepszą z przedziałami
  ufności oraz porównuje je z PCA i *Isolation Forest*. Omawia też niedobór (detektor anomalii punktowych na cechach zaciemnionych przez PCA,
  podpopulacja oszustw nieodróżnialna błędem rekonstrukcji) zamiast stroić model na zbiorze testowym.

### Wynik fazy 5 (2026-10-27)

* Linie bazowe na podziale losowym (`fraud-ae baselines --config configs/base.toml`, < 1 s każda) dały testową czułość
  58,6 % / 59,9 % / 70,0 % dla PCA k = 5 / 10 / 15 przy FPR 0,91–0,95 % oraz 56,1 % przy 0,97 % dla *Isolation
  Forest* (200 drzew). AE (77,2 %) wyprzedza liniowy autoenkoder o tym samym
  wąskim gardle (PCA k = 5) o 19 pp, a las o 21 pp. Wszystkie ROC-AUC mieszczą się natomiast w
  przedziale 0,93–0,94, więc przewaga AE leży wyłącznie w obszarze niskiego FPR.
* Pozostałe ablacje: BatchNorm daje 75,9 % przy FPR 1,001 % (nie spełnia żadnej z połówek kryterium, co potwierdza ADR 6).
  Podział czasowy (`data.split = "temporal"`) odrzuca 342 z 473 oszustw, które wpadają w okno uczące,
  więc zostaje 57 oszustw walidacyjnych i 74 testowych. AE osiąga wtedy 73,0 % [61,9; 81,8] przy FPR 0,528 %, czułość
  wyroczni przy 1 % wynosi 79,7 %, PCA k = 15 daje 60,8 %, PCA k = 5 43,2 %, a *Isolation Forest* 39,2 %. Walidacyjny kwantyl
  zbioru prawidłowych przenosi się na mniej więcej połowę FPR przy późniejszym ruchu (dryf), co kosztuje AE 7 pp
  czułości. Ranking pozostaje bez zmian.
* Wariancja między ziarnami (5 ziaren) wynosi 83,7 % ± 0,6 % na walidacji i 76,5 % ± 0,6 % na teście. Siedmiopunktowa różnica
  między walidacją a testem jest systematyczna. Plik `results/v1/comparison.md` (21 przebiegów) i oba wykresy są generowane przez
  `fraud-ae compare`, a `scripts/ablations/run_ablations.sh` odtwarza każdy przebieg od zera
  (≈ 10 min na CPU).
* Znaleziony i naprawiony błąd: temporalne linie bazowe początkowo nadpisywały te z podziału losowego, ponieważ miały te same
  nazwy przebiegów. Nazwy przebiegów linii bazowych zawierają teraz podział (`_temporal`).
* Wniosek dla raportu: żaden model w tym badaniu nie osiąga 85 % czułości przy 1 % FPR na tym
  podziale. Głęboki AE jest najlepszym z porównanych detektorów nienadzorowanych z dużym marginesem.
  Niedobór jest własnością podpopulacji oszustw, która da się zrekonstruować ze struktury prawidłowej,
  a nie skutkiem wyboru progu, rozmiaru wąskiego gardła, kodowania czasu, normalizacji ani ziarna.

### Wynik fazy 6 (2026-10-27, kamień milowy M3)

* Moduł `src/fraud_ae/reporting/report.py` i polecenie `fraud-ae report` renderują `report/report.md` z
  `report/report_template.md`. Symbole zastępcze odwołują się do `runs/<run>/{metrics,threshold,
  train_summary}.json` i `data/processed/*/data_report.json`, z arytmetyką oraz
  `mean/std/min/max` dla wielkości pochodnych (statystyki ziaren, różnice w pp). Szablon zawiera
  około 310 odwołań. Test jednostkowy `test_tracked_report_matches_artifacts` kończy się niepowodzeniem, jeśli
  zatwierdzony raport i artefakty kiedykolwiek się rozejdą.
* Raport (≈ 3 900 słów, 10 wykresów, 7 tabel) podąża za zaplanowanym zarysem: model zagrożeń i
  konsekwencja kryterium dla precyzji, dane i kontrole wycieku, model, próg, protokół,
  werdykt główny, analiza rankingu, ablacje, wariancja ziaren, linie bazowe, podział czasowy,
  reszty dla poszczególnych cech, dyskusja, ograniczenia, wnioski, odtwarzalność, bibliografia.
* Utwardzanie obejmuje `scripts/check.sh` (sprawdzenie formatu, lint, testy, wersja). Skrypt `scripts/ablations/run_ablations.sh`
  kończy się kopiowaniem wykresów i `fraud-ae report`, więc jeden skrypt odtwarza od zera każdą tabelę,
  wykres i raport. Przechodzi 109 testów, a ruff format i check nie zgłaszają uwag.
* Ostateczny werdykt przeniesiono do raportu: czułość 77,2 % [71,5 %; 82,1 %] przy FPR 0,955 %, zatem
  kryterium jest niespełnione. AE jest najlepszym z porównanych detektorów (+7,2 pp względem PCA k = 15 i +21,1 pp względem
  *Isolation Forest* przy tym samym FPR).

## Plan rozwoju v2: osiągnięcie kryterium (fazy 7–11)

Wersja v1 zatrzymała się na 77,2 % testowej czułości i pokazała, że żadne tanie pokrętło jej nie podnosi. Przed planowaniem v2
przeprowadzono diagnozę artefaktów v1 w trybie tylko do odczytu (doraźna analiza z 2026-10-27 na testowej połówce v1).
Została ona odtworzona na wszystkich 473 oszustwach przez `fraud-ae diagnose` w fazie 7 (patrz wynik fazy 7
poniżej). Liczby w poniższej tabeli to oryginały z połówki v1.

| Ustalenie | Dowody (artefakty v1, podział testowy `runs/ae/ae_base`) |
|---|---|
| 54 pominięte oszustwa leżą na rozmaitości transakcji prawidłowych | średnie V14 / V17 / V12 / V10 wynoszą ≈ −1,8 / +1,7 / −0,7 / −0,5 dla pominiętych oszustw, wobec ≈ −8 dla wykrytych oszustw i ≈ 0 dla wierszy prawidłowych; mediana wyniku pominiętych oszustw wynosi 0,61, a mediana prawidłowych 0,29 (próg 1,86) |
| Żaden detektor nienadzorowany ich nie wykrywa | przy własnym FPR 1 %: PCA k = 15 wykrywa 1 z 54, *Isolation Forest* 5, Mahalanobis 2, przestrzeń latentna 3 daje 4, brak czasu daje 4, inne ziarno daje 2 |
| Fuzja i zespoły nie pomagają | uśrednienie rang AE + PCA + IF daje 77,6 %, zespół MSE z 5 ziaren 76,4 %; suma trzech detektorów osiąga 79,7 % dopiero przy 1,77 % FPR |
| Pominięte oszustwa są dzienne i dotyczą małych kwot | rozkład po godzinach jest płaski (wykryte oszustwa skupiają się w godzinach 02–04 i 11); mediana kwoty wynosi 4,79 wobec 14,46 dla wykrytych |
| Estymata łączna dla wszystkich 473 oszustw (próg tylko z prawidłowych) | 80,8 %; połówka walidacyjna (84,3 %) i testowa (77,2 %) to dwa losowania tego samego detektora |
| Etykiety pomagają, ale połówka testowa jest trudna | regresja logistyczna i gradient boosting uczone na train-legit i 236 oszustwach walidacyjnych dają 83,5 % i 82,3 % czułości przy 1 % FPR na połówce testowej; przy 100 oznaczonych oszustwach wynik wynosi 78,8 %, przy 50 jest to 75,9 %, a przy 25 jest to 70,3 % |

Z diagnozy wynikają dwa wnioski. Po pierwsze, ściśle nienadzorowany detektor anomalii punktowych na tych cechach ma
pułap bliski 80 % przy 1 % FPR. Uczciwym oczekiwaniem dla metod uczonych tylko na prawidłowych jest więc udokumentowanie
pułapu, a nie osiągnięcie 85 %. Po drugie, przekroczenie 85 % wymaga oznaczonych oszustw wewnątrz modelu,
oceniania *out-of-fold* oraz właściwego protokołu pomiaru (wszystkie oszustwa oceniane, powtarzane
podziały). Z właścicielem projektu podjęto następujące decyzje. Etykiety mogą być używane, a autoenkoder pozostaje
centralnym modelem narracji. W pełni nadzorowane klasyfikatory są kandydatami pierwszej kategorii,
ponieważ zbiór danych jest oznaczony, więc pytanie o to, co dają etykiety względem detektora uczonego tylko na prawidłowych,
rozstrzyga się wprost, a nie za pomocą referencyjnego pułapu. Ewaluacja przechodzi na łączone oszustwa z
powtarzanymi podziałami zbioru prawidłowych. Próg nigdy nie używa etykiety oszustwa, więc wszystkie 473 oszustwa mogą być
oszustwami testowymi (ADR 3, `fraud_val_fraction = 0`). Każda metoda, nienadzorowana lub nadzorowana, ma
próg wyznaczany tak samo (kwantyl zbioru prawidłowych z własnego wyniku) i jest oceniana według tego samego kryterium.

| # | Faza | Zakres | Rezultaty | Kryteria wyjścia / punkt decyzyjny | Nakład |
|---|---|---|---|---|---|
| 7 | Diagnoza i protokół pomiaru ✅ | protokół łączonych oszustw (`fraud_val_fraction = 0`), powtarzane podziały zbioru prawidłowych (`--data-seed`, 5 ziaren), `fraud-ae diagnose` (profile pominiętych oszustw, macierz nakładania, górne granice fuzji), replikacja protokołu z literatury (wszystkie oszustwa w teście, bez deduplikacji) | `configs/v2/v2_{pooled,literature}.toml`, `--data-seed` w `prepare/train/baselines/all` (`<processed_dir>_dseed<N>`; `threshold`/`evaluate` podążają za migawką przebiegu), `baselines --suffix`, `compare --figure-prefix`, `diagnose.py` i `fraud-ae diagnose` → `diagnostics.json` i `figures/missed_frauds.png`, `scripts/v2/run_v2_protocol.sh`, `results/v2/v2_protocol.md` | Podjęto G7: łączona czułość wynosi 80,8 % [77,0 %; 84,1 %] przy FPR 0,955 % (382 z 473, potrzeba 403); 5 ziaren danych daje 80,5 % ± 1,0 %. Diagnoza potwierdza, że pominięte oszustwa leżą na rozmaitości (91 pominiętych, mediana percentyla prawidłowych 83,7 %, V14/V17 ≈ −1,9/+1,6 wobec −8,0/−8,4 dla wykrytych). `meets_target` jest fałszywe, zatem następuje faza 8 | 1 sesja |
| 8 | Pułap nienadzorowany (uczenie tylko na prawidłowych) ✅ | więcej danych uczących (80/10/10), prawdopodobieństwo rekonstrukcji VAE, wynik gęstości latentnej (GMM na kodach), progi segmentowane godzinowo; wyniki negatywne udokumentowane | `model.kind = "vae"`, metody `scoring` `recon_prob` / `latent_gmm` / `latent_nll`, `threshold.strategy = "quantile_by_hour"`, `configs/v2/v2_unsup_*.toml` (6), `scripts/v2/run_v2_unsupervised.sh` (mechaniczny wybór zarejestrowany z góry), `results/v2/v2_unsupervised.md`, `report/figures/v2_unsup_*.png` | Podjęto G8: tabela dla ziarna 0 obejmuje 9,9–81,0 %. Wybrano `train80` (81,0 %) i potwierdzono na ziarnach 1–4: 81,1 % ± 0,9 % wobec bazowego 80,8 % ± 1,1 % (sparowana średnia +0,3 pp, znak zmienia się między ziarnami). VAE daje 79,3 %, wg godzin 79,9 %, latent GMM 51,6–55,0 %, latent NLL 9,9 %. Żaden przebieg nie spełnia kryterium, więc następuje faza 9 ze zwykłym MSE jako komponentem AE | 1 sesja |
| 9 | Uczenie nadzorowane i słabo nadzorowane ✅ | 5-krotna walidacja krzyżowa po 473 oszustwach; w pełni nadzorowane klasyfikatory (regresja logistyczna, gradient boosting, mały MLP; ważenie klas vs *undersampling*); AE z przykładami negatywnymi (strata z marginesem), człon latentny w stylu Deep-SAD; stacking hybrydowy `[x, residual, AE score]`; krzywa „mało etykiet” (25 / 50 / 100 / wszystkie) dla każdej metody | `fraud_ae/supervised.py`, `fraud_ae/semi.py`, `folds.json` w każdym przebiegu, `configs/v2/v2_supervised.toml`, `fraud-ae supervised` / `fraud-ae semi` / `fraud-ae few-label`, `scripts/v2/run_v2_supervised.sh`, `results/v2/v2_supervised.md`, `results/v2/v2_few_label.md`, `report/figures/v2_few_label.png` | Osiągnięto G9 (kamień milowy M5): każda metoda spełnia kryterium przy wszystkich etykietach, z czułością *out-of-fold* 86,7–89,6 % przy FPR 0,80–0,94 %. Najlepszy jest `hybrid_hgb` z 89,6 % [86,6 %; 92,1 %], zwykły `hgb` osiąga 89,2 % [86,1 %; 91,7 %], a AE ze stratą z marginesem 87,3 % [84,0 %; 90,0 %]. Cztery metody utrzymują cały przedział powyżej 85 %. Przy 25 etykietach na fold najlepsza metoda osiąga 83,9 %, a przy 100 etykietach kryterium przechodzą trzy metody. AE jako cecha nie dodaje nic mierzalnego (+0,4 pp dla HGB, od −0,6 do −4 pp dla regresji logistycznej) | 1,5 sesji |
| 10 | Odporność i realizm wdrożeniowy | walidacja czasowa z przesuwanym początkiem (*rolling-origin*) z przesuwną re-estymacją progu (naprawia dryf z fazy 5), wariancja ziarna i ziarna danych zwycięzcy, sonda unikania detekcji (minimalna perturbacja przekraczająca próg w dół) | `results/v2/v2_robustness.md`, wykres unikania detekcji | przesuwny próg utrzymuje FPR w przedziale [0,8 %; 1,0 %] w każdym oknie; tabele wariancji; raportowany medianowy budżet unikania detekcji | 0,5–1 sesja |
| 11 | Raport v2 | sekcje 6.8–6.10, zaktualizowane streszczenie i wnioski, każda liczba przez symbole zastępcze | `report/report_template.md` i `report/report.md`, CHANGELOG 2.0.0, linia z wynikiem w README | M6: raport wyrenderowany z artefaktów, a zatwierdzony raport jest równoważny świeżemu renderowi (istniejący test) | 0,5 sesji |

Kamienie milowe v2: **M4** protokół łączony i diagnoza (koniec fazy 7, osiągnięty 2026-10-29), M5
kryterium osiągnięte lub pułap udowodniony (koniec fazy 9, osiągnięty 2026-10-31: pułap metod uczonych tylko na prawidłowych
≈ 81–82 % udowodniono w fazie 8, a kryterium przekroczono z etykietami w fazie 9), M6 raport v2
(koniec fazy 11). Łącznie planowano ≈ 4–5 sesji.

### Faza 7: metody

* **Protokół łączonych oszustw.** Ustawienie `data.fraud_val_fraction = 0.0` powoduje, że walidacja zawiera tylko wiersze prawidłowe
  (`ThresholdResult.val_recall = None`, `evaluate` już obsługuje zero oszustw walidacyjnych). Strategie
  półnadzorowane `youden` i `max_f1` są z założenia wykluczone. Próg, kalibracja
  i wybór modelu pozostają oparte tylko na prawidłowych, a czułość jest mierzona raz dla każdej metody na wszystkich 473 oszustwach.
* **Powtarzane podziały zbioru prawidłowych.** Opcja `--data-seed N` w `prepare` / `train` / `baselines` zapisuje i
  odczytuje `<processed_dir>_dseed<N>` (ten sam wzorzec sufiksu co `--synthetic`, ta sama kontrola
  liczby cech). Nadpisanie jest zapisywane w efektywnej konfiguracji przebiegu, więc `threshold` i `evaluate`
  podążają za nim bez flagi. Pięć ziaren danych dla konfiguracji bazowej daje łączoną czułość: średnią ± odchylenie standardowe między
  ziarnami oraz przedział Wilsona na łączonych licznościach każdego przebiegu.
* **`fraud-ae diagnose --run <dir> [--against <dirs…>]`.** Polecenie ponownie wykorzystuje `scoring.load_scores`,
  `evaluate.threshold_for_fpr` i `idx_test` z `data.load_splits`, aby odwzorować pominięte oszustwa na surowe
  wiersze. Wyznacza percentyl wyniku wśród wierszy prawidłowych, kwotę, godzinę i delty dla cech o największych resztach,
  indeks Jaccarda nakładania się zbiorów pominiętych między przebiegami oraz czułość sumy i fuzji rang przy
  zadanym FPR jako górne granice dla zespołów. Zapisuje `diagnostics.json` i wykres.
* **Replikacja protokołu z literatury.** Jeden przebieg ma wszystkie oszustwa w teście, nie usuwa duplikatów
  i stosuje ten sam próg kwantylowy. Jest to wiersz porównywalności dla raportu, a nie kandydat.

### Wynik fazy 7 (2026-10-29, kamień milowy M4)

* **Protokół łączony** (`configs/v2/v2_pooled.toml`, `runs/ae/ae_pooled`). Podział zbioru prawidłowych jest podziałem v1,
  więc punkt kontrolny jest bajtowo identyczny z `runs/ae/ae_base` (zweryfikowano przez `cmp`). Zmienia się tylko
  pomiar. Na 56 650 prawidłowych i **wszystkich 473 oszustwach** przy progu v1 1,862 uzyskano TP 382 i
  FP 541, czyli czułość **80,8 %** [77,0 %; 84,1 %] (bootstrap [77,4 %; 84,4 %]), FPR 0,955 %,
  precyzję 41,4 %, ROC-AUC 0,951 i PR-AUC 0,660. Kryterium wymaga TP ≥ 403, zatem jest **niespełnione**. Czułość
  wyroczni przy dokładnie 1 % FPR jest taka sama, 80,8 %. Walidacyjna połówka v1 (84,3 %) i testowa
  (77,2 %) potwierdziły się jako dwa losowania jednego detektora o czułości 80,8 %.
* **Powtarzane podziały zbioru prawidłowych** (`--data-seed 0–3` oraz ziarno konfiguracji 42, ziarno uczenia ustalone na 42).
  Uzyskano 79,7 / 79,7 / 80,5 / 80,8 / 82,0 %, czyli **80,5 % ± 1,0 %** (min–maks 79,7–82,0 %), przy FPR
  0,87–1,01 %. Ziarno danych 2 daje 1,008 % przy walidacyjnym kwantylu 0,9 %, zatem margines
  progu pokrywa wariancję podziału tylko nieznacznie (jest to wkład do prac nad przesuwnym progiem w fazie 10).
  Żadne ziarno danych nie osiąga 403 TP, a najlepszy pojedynczy podział daje 388.
* **Protokół z literatury** (`configs/v2/v2_literature.toml`: bez deduplikacji, 284 807 wierszy, 492 oszustwa
  wszystkie w teście, 170 589 prawidłowych w zbiorze uczącym). Czułość wynosi 82,3 % [78,7 %; 85,4 %] przy FPR 0,865 %. Około
  1,5 pp pozornego zysku znanego z publikacji pochodzi ze zduplikowanych oszustw i z niższego FPR. Jest to
  wiersz porównywalności, a nie kandydat.
* **Łączone linie bazowe** (`--suffix _pooled`): PCA k = 15 daje 73,2 %, k = 10 61,5 %, k = 5 60,5 %,
  a *Isolation Forest* 57,5 %. Ranking i ≈ 8-punktowa przewaga AE nad najlepszą linią bazową utrzymują się na
  473 oszustwach z przedziałami o połowę węższymi niż w v1.
* **Diagnoza** (`fraud-ae diagnose --run runs/ae/ae_pooled --against` trzy łączone linie bazowe,
  `runs/ae/ae_pooled/diagnostics.json`, `report/figures/missed_frauds_ae_pooled.png`). Pominięto 91
  oszustw. Mediana ich wyniku wynosi 0,617 (prawidłowe 0,292, wykryte 11,4), co odpowiada 83,7. percentylowi
  wyników prawidłowych, podczas gdy próg leży na 99,1. percentylu. Mediana kwoty wynosi 4,49 (wykryte 12,31,
  prawidłowe 22,51). Udział nocny (00–06 h) wynosi 13 % wobec 27 % dla wykrytych i 8 % dla prawidłowych, zatem
  pominięte oszustwa są rozłożone w ciągu doby. Pięć najbardziej rozdzielających surowych cech (V17, V14, V12,
  V10, V16; wielkości efektu 6–11 σ) ma średnie dla wykrytych oszustw −8,4 / −8,0 / −7,4 / −6,6 / −5,1,
  natomiast średnie dla pominiętych oszustw wynoszą +1,6 / −1,9 / −0,6 / −0,5 / +0,6 przy ≈ 0 dla wierszy prawidłowych.
  Potwierdza to, że pominięte oszustwa leżą na rozmaitości transakcji prawidłowych. Spośród 91 pominiętych PCA k = 15 alarmuje dla 2,
  PCA k = 5 dla 1, a *Isolation Forest* dla 7 (identycznie przy ich wyroczniowych progach 1 %). Indeks Jaccarda
  zbiorów pominiętych AE i PCA k = 15 wynosi 0,69. Pułapy zespołów: suma czterech detektorów daje
  82,5 % przy 1,77 % FPR, a fuzja przez uśrednienie rang 79,1 % przy 1,00 %. Żadna kombinacja nienadzorowana
  nie osiąga więc 85 %, zgodnie z diagnozą z planowania.
* **Narzędzia.** Dodano `--data-seed` (zapisywane w migawce efektywnej konfiguracji, ADR 24),
  `baselines --suffix` (ADR 25), `compare --figure-prefix` z kolumnami „Data seed” i „Test frauds”
  oraz rodzinami `_dseed`, moduł `fraud_ae/diagnose.py` (ADR 26–27), `scripts/v2/run_v2_protocol.sh`
  (≈ 5 min CPU) i `results/v2/v2_protocol.md` (11 wierszy). Skrypt `scripts/ablations/run_ablations.sh` przekazuje teraz
  jawną listę przebiegów v1 do `compare`, więc `results/v1/comparison.md` zachowuje swoje 21 wierszy v1. Przechodzi 122 testy.
* **Decyzja G7.** Łączone `meets_target` jest fałszywe, a pułap kombinacji nienadzorowanych
  wynosi ≈ 82 %. Następuje więc faza 8 (pułap nienadzorowany: VAE, gęstość latentna, progi segmentowane godzinowo,
  więcej danych uczących), z wyborem na ziarnie danych 0 i potwierdzeniem na ziarnach 1–4 zgodnie ze
  wstępną rejestracją. Protokół łączony z `fraud_val_fraction = 0` jest odtąd pomiarem dla każdej
  fazy v2.

### Faza 8: metody (oczekiwany zysk w nawiasach)

1. **Więcej danych uczących.** Ustawienie `legit_fractions = [0.8, 0.1, 0.1]`. Walidacyjny zbiór 28 tys. wierszy prawidłowych nadal
   rozdziela kwantyl 0,9 % z dokładnością ±0,05 % (+0–1 pp).
2. **Wariacyjny AE z prawdopodobieństwem rekonstrukcji** (An & Cho 2015, własna referencja abstraktu). Stosuje się `model.kind = "vae"`, a wynik to −log p(x | z) uśredniony po L = 10 próbkach,
   czyli nowa metoda `scoring` `recon_prob` (+0–3 pp).
3. **Wynik gęstości latentnej** (DAGMM-lite). Mieszanina gaussowska (k ∈ {4, 8}) jest dopasowana do kodów enkodera
   zbioru val-legit, a wynik to uśrednienie rang MSE i latentnej ujemnej log-wiarygodności. Metoda jest ukierunkowana na oszustwa
   ze zwykłą resztą, ale nietypowym kodem. Kalibracja jest zapisana w `score_calibration.npz`
   (+1–3 pp).
4. **Progi segmentowane godzinowo.** Strategia `threshold.strategy = "quantile_by_hour"` wyznacza nocny (00–06 h)
   i dzienny kwantyl zbioru prawidłowych przy tym samym 0,9 %, z identycznym globalnym FPR. Czułość przesuwa się w stronę
   nocnego skupiska oszustw (±1 pp, tanio).
5. **Udokumentowane wyniki negatywne, bez nowych przebiegów.** Dotyczy to zespołów ziaren i wąskich gardeł oraz fuzji wyników
   (≤ 0 pp w powyższej diagnozie).

Reguła wyboru została zarejestrowana z góry: wybrać najlepszą metodę na ziarnie danych 0, potwierdzić na ziarnach danych
1–4 i nigdy nie wybierać ponownie na ziarnach potwierdzających. Wszystkie warianty stosują kontrakt katalogu przebiegu z v1, więc
`fraud-ae compare` i `fraud-ae report` działają bez zmian.

### Wynik fazy 8 (2026-10-31)

Wszyscy kandydaci uczą się tylko na prawidłowych i są mierzeni w protokole łączonym (473 oszustwa testowe, walidacja
zawiera tylko prawidłowe, walidacyjny kwantyl zbioru prawidłowych wynosi 0,9 %). Skrypt `scripts/v2/run_v2_unsupervised.sh` wykonał
zarejestrowaną z góry regułę samodzielnie. Każdy kandydat został uruchomiony na ziarnie danych 0, a najlepszy (najwyższa łączona czułość
przy FPR < 1 %) ponownie na ziarnach danych 1–4 obok bazowego AE. Plik `results/v2/v2_unsupervised.md`
(16 przebiegów) podaje wybór na końcu.

* **Podział selekcyjny (ziarno danych 0, bazowy AE 79,7 % przy FPR 0,964 %):**

  | Kandydat (konfiguracja `v2_unsup_*`) | Czułość testowa [Wilson 95 %] | FPR | Czułość @ wyrocznia 1 % / 0.1 % |
  |---|---|---:|---:|
  | `train80`: podział prawidłowych 80/10/10 (zbiór uczący 226 tys. wierszy) | **81.0 %** [77.2, 84.3] | 0.763 % | 81.6 % / 60.9 % |
  | `by_hour`: kwantyle noc/dzień (próg nocny 2.56 wobec dziennego 1.94) | 79.9 % [76.1, 83.3] | 0.941 % | 80.3 % / 55.4 % |
  | `vae`: prawdopodobieństwo rekonstrukcji, 10 losowań | 79.3 % [75.4, 82.7] | 0.932 % | 79.7 % / 44.2 % |
  | `latent_gmm8` / `latent_gmm4`: z(log MSE) + z(latentne NLL) | 55.0 % / 51.6 % | 0.90 % / 0.91 % | 56.9 % / 53.7 % |
  | `latent_nll`: sama gęstość kodu (ROC-AUC 0.834) | 9.9 % [7.6, 13.0] | 0.884 % | 12.9 % / 1.7 % |

* **Potwierdzenie (ziarna danych 1–4, sparowane z bazowym AE na tych samych podziałach).** Wariant `train80`
  daje 82,5 / 80,3 / 80,3 / 81,2 %, a bazowy AE 79,7 / 80,5 / 82,0 / 81,8 %. Na wszystkich pięciu podziałach
  wyniki wynoszą **81,1 % ± 0,9 %** wobec **80,8 % ± 1,1 %**. Sparowana różnica to +1,3 / +2,8 / −0,2 / −1,7 /
  −0,6 pp (średnia +0,3 pp), zatem przewaga z ziarna 0 nie przetrwała potwierdzenia. Najlepszy pojedynczy przebieg
  daje 82,5 % (390 z 473, kryterium wymaga 403). Precyzja dla 80/10/10 (≈ 60 %) nie jest
  porównywalna z wierszami 60/20/20 (≈ 42 %), ponieważ jej testowy zbiór prawidłowych jest o połowę mniejszy. Czułość przy
  ustalonym FPR jest natomiast liczbą porównywalną. Wariant `train80` daje też najmniejszy rozrzut FPR
  (0,76–0,99 %), ponieważ jego 28-tysięczny walidacyjny kwantyl zbioru prawidłowych nadal dobrze rozdziela 0,9 %.
* **Wyniki negatywne, udokumentowane.** (i) Kod latentny 5-wymiarowego wąskiego gardła nie niesie
  użytecznego sygnału gęstości dla tej populacji oszustw. Samo NLL z GMM szereguje oszustwa ledwie powyżej
  przypadku przy niskim FPR, a dodanie go do składnika reszt kosztuje 25–28 pp. Informacja, jaką AE
  ma o oszustwach, tkwi w reszcie, a nie w tym, *gdzie* leży kod. (ii) Prawdopodobieństwo
  rekonstrukcji VAE równa się zwykłemu MSE przy 1 % FPR (79,3 % wobec 79,7 %) i jest wyraźnie
  gorsze przy 0,1 % FPR (44 % wobec 56 %). Wyuczona wariancja na cechę obniża wagę właśnie tych
  cech o dużych resztach (V14, V17 i innych), które oddzielają oczywiste oszustwa. (iii) Progi segmentowane godzinowo
  przesuwają 1 TP kosztem −13 FP. Segment nocny (4 746 wierszy walidacyjnych) ma o 32 % wyższy kwantyl zbioru prawidłowych,
  więc realokacja alarmów w stronę nocnego skupiska nic nie daje przy 1 % FPR. (iv)
  Zespoły i fuzja nie były ponownie uruchamiane, ponieważ faza 7 zmierzyła ich pułap wyroczniowy na 82,5 % (suma
  przy 1,77 % FPR) i 79,1 % (fuzja rang przy 1 %).
* **Kontrole.** Walidacyjne MSE zbioru prawidłowych dla `train80` (0,412–0,424) jest na poziomie przebiegów 60/20/20,
  zatem 33 % więcej wierszy prawidłowych nie zmienia tego, czego uczy się AE. Trzy przebiegi latentne dzielą
  punkt kontrolny bazowy swojego podziału (to samo `best_val_legit_mse` 0,43734), więc ich spadek wynika wyłącznie
  z reguły wyznaczania wyniku. Syntetyczne przebiegi kontrolne wszystkich sześciu konfiguracji kończą się powodzeniem. Przechodzi także 138 testów.
* **Decyzja G8.** Żaden kandydat uczony tylko na prawidłowych nie osiąga 85 % na żadnym podziale. Pułap nienadzorowany
  dla tego zestawu cech wynosi **≈ 81–82 % przy 1 % FPR** (średnie z pięciu podziałów 80,8–81,1 %, najlepszy pojedynczy
  podział 82,5 %), zgodnie z diagnozą z fazy 7, że pominięte oszustwa są
  nieodróżnialne od wierszy prawidłowych przez rekonstrukcję. Następuje więc faza 9 (etykiety wewnątrz
  modelu) ze zwykłym AE opartym na MSE jako komponentem AE. Podział 80/10/10 nie zostaje przyjęty, ponieważ
  jego zysk mieści się w szumie, a zmniejsza o połowę testowy zbiór prawidłowych.

### Faza 9: metody

Oszustwa (473) są dzielone na 5 stałych foldów (`folds.json`). Metoda widzi
oszustwa z folda uczącego, a odłożony fold jest łączony do ewaluacji. W ten sposób uzyskuje się czułość *out-of-fold* na wszystkich 473
oszustwach z przedziałem Wilsona. Podział zbioru prawidłowych pozostaje bez zmian, a próg to nadal kwantyl
zbioru prawidłowych z własnego wyniku metody (prawdopodobieństwo lub wynik anomalii), więc FPR < 1 % zachodzi
z konstrukcji dla każdej metody. Hiperparametry są ustalone z góry lub wybierane wewnątrz foldów
uczących, nigdy na odłożonym foldzie. Test jednostkowy zapewnia, że żaden indeks oszustwa nie występuje
w foldzie uczącym i we własnym foldzie ewaluacyjnym. Krzywa „mało etykiet” (25 / 50 / 100 / wszystkie
oszustwa folda uczącego) jest rezultatem dla każdej metody, ponieważ ~380 etykiet uczących na fold jest
optymistyczne dla realnego wdrożenia.

0. **W pełni nadzorowane klasyfikatory (kandydaci pierwszej kategorii).** Są uczone na train-legit i oszustwach folda uczącego.
   Należą do nich regresja logistyczna z wagami klas (odniesienie liniowe), `HistGradientBoostingClassifier`
   (oczekiwany najsilniejszy model tabelaryczny) oraz mały MLP w PyTorch z architekturą enkodera AE.
   Niezbalansowanie obsługuje się wagami klas oraz, jako wariant, losowym *undersamplingiem*
   wierszy prawidłowych (Dal Pozzolo i in. 2015). Diagnoza daje 82–84 % na trudnej testowej połówce v1
   przy 236 etykietach, a łącznie po foldach oczekuje się 85–88 %. Rezultatem jest `fraud_ae/supervised.py`
   i `fraud-ae supervised` z tym samym kontraktem katalogu przebiegu.
1. **AE z przykładami negatywnymi.** Strata to MSE na prawidłowych + λ · max(0, m − MSE) na oszustwach folda uczącego,
   z marginesem m wziętym z kwantyla wyniku zbioru prawidłowych. Wariant z członem w stylu Deep-SAD
   przyciąga kody prawidłowych do centrum i odpycha kody oszustw (`train.labelled_frauds =
   true`). Oczekuje się, że sam AE przekroczy plateau dla oszustw podobnych do oznaczonych.
2. **Stacking hybrydowy.** Cechy `[x, residual vector, AE score]` trafiają do regresji logistycznej z wagami klas
   i do `HistGradientBoostingClassifier` (scikit-learn jest już zależnością).
   Próg to kwantyl zbioru prawidłowych z wyniku klasyfikatora. Oczekuje się, że hybryda da większość zysku napędzanego etykietami.
3. **AE jako cecha dla modeli nadzorowanych.** Hybryda z punktu 2 jest też testem tego,
   czy AE uczony tylko na prawidłowych cokolwiek dodaje, gdy etykiety istnieją. Porównuje się gradient boosting na samym `x`
   (punkt 0) z gradient boosting na `[x, residual, AE score]` przy równych budżetach etykiet.
   Jeśli wynik AE nic nie dodaje, raport tak stwierdza.

### Wynik fazy 9 (2026-10-31, kamień milowy M5)

Protokół zrealizowano zgodnie z rejestracją z góry (`configs/v2/v2_supervised.toml`, `scripts/v2/run_v2_supervised.sh`,
≈ 25 min CPU). Zastosowano podział łączony (ziarno danych 42, podział `runs/ae/ae_pooled`) oraz 473 oszustwa w pięciu stałych
foldach (95 / 95 / 95 / 94 / 94, `folds.json` w każdym katalogu przebiegu). Jeden model na fold jest dopasowany
na wszystkich 169 952 prawidłowych wierszach uczących i 378–379 oszustwach z pozostałych foldów. Próg to 0,9 %
walidacyjny kwantyl zbioru prawidłowych tego modelu. Każdy wiersz walidacyjny i testowy jest oceniany przez dokładnie jeden model,
który go nie widział, a wyniki są znormalizowane progiem folda (wspólny próg 1,0, ADR 31).
Hiperparametry ustalono w konfiguracji i nic nie było strojone na odłożonych foldach.

* **Wszystkie osiem metod spełnia kryterium przy wszystkich etykietach** (`results/v2/v2_supervised.md`;
  wymagane TP 403 z 473, dopuszczalne FP 566 z 56 650):

  | Metoda (out-of-fold, wszystkie etykiety) | Czułość [Wilson 95 %] | FPR | TP | Czułość @ wyrocznia 0.1 % FPR |
  |---|---|---:|---:|---:|
  | `hybrid_hgb`: HGB na `[x, residual, AE score]` | **89.6 %** [86.6, 92.1] | 0.886 % | 424 | 85.4 % |
  | `hgb`: HistGradientBoosting, zbalansowany | **89.2 %** [86.1, 91.7] | 0.909 % | 422 | 85.6 % |
  | `logreg`: regresja logistyczna, zbalansowana | **88.8 %** [85.6, 91.3] | 0.918 % | 420 | 83.3 % |
  | `hgb_under`: HGB, prawidłowe z undersamplingiem 20:1 | **88.4 %** [85.2, 91.0] | 0.920 % | 418 | 85.2 % |
  | `hybrid_logreg`: LogReg na `[x, residual, AE score]` | 88.2 % [84.9, 90.8] | 0.879 % | 417 | 80.8 % |
  | `neg_ae`: AE dostrojony stratą z marginesem | 87.3 % [84.0, 90.0] | 0.941 % | 413 | 62.8 % |
  | `mlp`: 31-20-10-1, zbalansowane batche | 86.9 % [83.6, 89.6] | 0.803 % | 411 | 82.9 % |
  | `sad_ae`: AE z członem latentnym Deep-SAD | 86.7 % [83.3, 89.4] | 0.902 % | 410 | 80.5 % |
  | `ae_pooled`: AE uczony tylko na prawidłowych (faza 7) | 80.8 % [77.0, 84.1] | 0.955 % | 382 | 55.8 % |

  Cztery metody utrzymują cały przedział powyżej 85 % (`hybrid_hgb`, `hgb`, `logreg`,
  `hgb_under`). Metody oparte na AE przechodzą w estymacie punktowym, z dolnymi granicami 83–84 %.
  Precyzja w tym punkcie pracy wynosi 44–48 % dla każdej metody z etykietami (41 % dla uczonej tylko na prawidłowych).
  Kolumna 0,1 % FPR pokazuje, gdzie strata z marginesem przestaje pomagać. Dostrojony AE przepycha
  oszustwa podobne do oznaczonych przez próg 1 %, ale nie zmienia porządku w skrajnym ogonie.
* **Krzywa „mało etykiet”** (`results/v2/v2_few_label.md`, `report/figures/v2_few_label.png`; etykiety na
  fold uczący, te same foldy i progi):

  | Etykiet na fold | najlepsza metoda | czułość | metody ≥ 85 % |
  |---:|---|---:|---|
  | 0 (AE uczony tylko na prawidłowych) | – | 80.8 % | brak |
  | 25 | `hgb_under` | 83.9 % | brak (`sad_ae` 83.1 %, `hgb` / `hybrid_hgb` 82.0 %, `neg_ae` 81.4 %; `logreg` 74.8 %, `mlp` 73.6 %, `hybrid_logreg` 71.5 %) |
  | 50 | `hgb_under` | 86.0 % | `hgb_under` |
  | 100 | `hgb_under` | 87.1 % | `hgb_under`, `logreg` 85.6 %, `hgb` 85.2 % |
  | wszystkie (378–379) | `hybrid_hgb` | 89.6 % | wszystkie osiem |

  Modele drzewiaste i dostrojone AE degradują łagodnie, ponieważ 25 etykiet nadal daje +1 do +3 pp względem
  braku etykiet. Klasyfikatory liniowe i MLP potrzebują ≥ 100 etykiet, by w ogóle pokonać AE uczony tylko na prawidłowych.
  *Undersampling* bije ważenie klas przy małych budżetach (83,9 % wobec 82,0 % przy 25 etykietach), a
  przy pełnych etykietach traci 0,8 pp.
* **Co AE daje, gdy etykiety istnieją.** Nic mierzalnego. Porównanie `hybrid_hgb` z `hgb` daje +0,4 pp
  przy wszystkich etykietach (2 oszustwa) oraz 0 / −0,7 / −1,3 pp przy 25 / 50 / 100 etykietach. Dla `hybrid_logreg` wobec
  `logreg` wyniki to −0,6 / −3,3 / −4,1 / −2,3 pp. Reszta i wynik AE są już funkcjami
  `x`, których gradient boosting może się nauczyć, a modelowi liniowemu dodają szum. Raport
  tak to stwierdzi.
* **Co etykiety dają ponad AE.** Najlepszy klasyfikator zyskuje +8,8 pp przy pełnych etykietach (89,6 % wobec 80,8 %),
  a sam AE (`neg_ae`) +6,5 pp. AE potrzebuje wszystkich ≈ 378 oznaczonych oszustw na
  fold, by przekroczyć 85 %, natomiast najlepszy model drzewiasty około 50. Pułap fazy 8 (≈ 81–82 %) był
  więc pułapem ustawienia *tylko z prawidłowymi*, a nie zestawu cech.
* **Przegląd implementacji.** Niezależny przegląd kodu wykonano na diffie, zanim liczby były ostateczne. Ustalenia naprawiono, a dotknięte metody uruchomiono ponownie. Pomijanie budżetu few-label
  używało liczby etykiet folda 0 (teraz najmniejszego folda). Polecenie `fraud-ae semi` akceptowało metody inne niż AE
  (teraz jest ograniczone). Człon odpychania Deep-SAD był nieograniczony (ε = 0,01 go ogranicza,
  a nieskończona strata zatrzymuje dostrajanie i jest zapisywana). Ostatni niepełny batch prawidłowych jest odrzucany
  w pętlach MLP i dostrajania. Wiersze walidacyjne są oceniane raz na fold, prawdopodobieństwa MLP
  są liczone w float64, a ostrzeżenie o FPR walidacyjnym na fold chroni przed remisami wyników.
  Kontrola przebiegu AE i podziału oraz ograniczenie `semi` są pokryte testami. Udokumentowano bez zmiany, że
  cechy hybrydowe uczących wierszy prawidłowych są dla AE *in-sample* (MSE uczące
  0,418 wobec walidacyjnego 0,420 jest pomijalne). Przechodzi 147 testów.
* **Decyzja G9 i osiągnięcie kamienia milowego M5.** Kryterium *czułość ≥ 85 % przy FPR < 1 %* jest spełnione
  na wszystkich 473 oszustwach, *out-of-fold*, przez każdą metodę, która widzi oznaczone oszustwa, w tym
  przez sam autoenkoder ze stratą z marginesem. Faza 10 przyjmuje **`hgb`** jako zwycięzcę nadzorowanego
  (zwykłe cechy: `hybrid_hgb` jest lepszy o 0,4 pp, ale nie konsekwentnie, a wymaga AE)
  i `neg_ae` jako zwycięzcę opartego na AE do kontroli odporności (przesuwny próg,
  wariancja ziarna i ziarna danych, sonda unikania detekcji).

### Faza 10: metody

* **Przesuwny próg.** Kwantyl zbioru prawidłowych jest ponownie szacowany na przesuwnym oknie najnowszego
  ruchu prawidłowego, a ewaluacja stosuje przesuwany początek (uczenie na przeszłości, ocena następnego okna). Celem jest
  FPR w przedziale [0,8 %; 1,0 %] w każdym oknie (podział czasowy v1 dryfował do 0,53 %).
* **Wariancja.** Dla metody zwycięskiej stosuje się pięć ziaren modelu i pięć ziaren danych oraz raportuje średnią ± odchylenie standardowe.
* **Sonda unikania detekcji.** Spadek gradientowy po wejściu każdego wykrytego oszustwa minimalizuje jego wynik
  poniżej progu przy budżecie L2. Raportuje się medianowy budżet i to, które cechy się przesuwają.
  Dzięki temu dyskusja o modelu zagrożeń staje się zmierzonym ograniczeniem.

## Ryzyka

| Ryzyko | Środek zaradczy |
|---|---|
| AE ze zwykłym MSE ląduje na 80–84 % czułości @ 1 % FPR (pasmo z literatury 0,80–0,90) | Ryzyko zmaterializowało się i było gorsze, niż się obawiano (77 % na teście, 84 % na walidacji). Warianty wyniku, przegląd wąskiego gardła, usunięcie `Time` i 5 ziaren dają wyniki 76–79 %. Raportuje się konfigurację zwykłą i najlepszą z przedziałami ufności, bez dalszego strojenia na zbiorze testowym |
| Testowy FPR nieco powyżej 1 % z szumu próbkowania | próg celuje w 0,9 % na walidacji; raportuje się przedział ufności |
| Wyciek (skaler, duplikaty, próg strojony na teście) | niezmienniki objęte testami jednostkowymi; zbiór testowy użyty raz w fazie 4 |
| Niedeterminizm | ziarna i deterministyczny torch; wariancja ziaren raportowana |
| Instalacja torch ściąga koła CUDA | indeks CPU przypięty w `pyproject.toml` |
| v2: wyciek etykiet w fazie 9 (oszustwo zarówno w foldzie uczącym, jak i we własnym foldzie ewaluacyjnym) | foldy ustalone w `folds.json`; test jednostkowy rozłączności foldów; próg nadal oparty tylko na prawidłowych |
| v2: wybór na łączonych liczbach testowych (strojenie na zbiorze testowym w przebraniu) | reguła zarejestrowana z góry: wybór na ziarnie danych 0, potwierdzenie na ziarnach danych 1–4; oba pokazane w tabeli wyników |
| v2: w praktyce dostępnych jest mało etykiet | krzywa „mało etykiet” (25 / 50 / 100 / wszystkie) jest rezultatem fazy 9 dla każdej metody, także nadzorowanej |
| v2: modele nadzorowane uczą się dwudniowych kampanii oszustw, a nie oszustw w ogóle | walidacja z przesuwanym początkiem z fazy 10 obejmuje także zwycięzcę nadzorowanego; raport przedstawia wyniki nadzorowane i tylko-na-prawidłowych jako komplementarne (etykiety dają czułość na znane wzorce, a AE pokrywa odchylenia od normalnego ruchu) |
| v2: niestabilność uczenia VAE / straty z marginesem | ziarno, wczesne zatrzymanie na walidacyjnej stracie zbioru prawidłowych, powrót do zwykłego wyniku AE przy NaN |
| v2: liczby łączone odczytane jako „ten sam zbiór testowy co w v1” | raport stwierdza, że łączone oszustwa są oceniane raz dla każdej metody; liczby v1 pozostają w raporcie dla porównywalności |

## Zarys raportu (faza 6)
1. Problem, model zagrożeń i kryterium 85 % / 1 % (wraz z jego konsekwencją dla precyzji)
2. Zbiór danych i przetwarzanie wstępne (duplikaty, cechy, protokół podziału, kontrole wycieku)
3. Model i uczenie
4. Wybór progu (dlaczego walidacyjny kwantyl zbioru prawidłowych)
5. Wyniki: AE vs linie bazowe, przedziały ufności, wykresy, ablacje, wariancja ziaren
6. Ograniczenia (detektor anomalii punktowych, cechy zaciemnione przez PCA, brak historii konta, unikanie detekcji przez przeciwnika) i wnioski

Delta raportu v2 (faza 11) obejmuje następujące elementy. Sekcja 6.8 dotyczy protokołu łączonych oszustw i powtarzanych podziałów
(dlaczego połówki walidacyjna i testowa v1 się różnią, estymata łączna z przedziałem ufności, wiersz protokołu z literatury).
Sekcja 6.9 dotyczy pułapu nienadzorowanego (VAE, gęstość latentna, progi segmentowane godzinowo, wyniki negatywne).
Sekcja 6.10 dotyczy wyników nadzorowanych, hybrydowych i słabo nadzorowanego AE *out-of-fold* z krzywą „mało etykiet”,
a także wyników przesuwnego progu i unikania detekcji. Streszczenie i wnioski zostaną przepisane wokół pytania „co dają etykiety”:
AE jest linią bazową uczoną tylko na prawidłowych, a klasyfikator nadzorowany górną linią z etykietami.
