> *Tłumaczenie dokumentu report_template.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*

<!-- SZABLON: każda liczba wewnątrz symbolu z podwójnymi nawiasami klamrowymi jest odczytywana z artefaktu JSON przez `fraud-ae report`.
     Edytuj ten plik, nie report.md. Składnia symboli zastępczych: zob. src/fraud_ae/reporting/report.py. -->
# Wykrywanie oszustw w transakcjach bankowych za pomocą głębokiego autoenkodera

**ZTKIK, Projekt 12.** Głęboki autoenkoder jest trenowany wyłącznie na prawidłowych transakcjach kartowych.
Oszustwo sygnalizuje wysoki błąd rekonstrukcji. Kod, konfiguracje i wszystkie artefakty, na których
opiera się raport, znajdują się w katalogu głównym repozytorium (`README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `report/CHANGELOG.md`).

## Streszczenie

Autoenkoder (AE) o architekturze 31-20-10-5-10-20-31 trenuje się w PyTorch na {{ ${runs/ae/ae_base/train_summary.json:n_train} | int }}
prawidłowych transakcjach ze zbioru Kaggle *Credit Card Fraud Detection*. Transakcję oznacza się jako oszukańczą, gdy jej błąd
rekonstrukcji przekracza próg wybrany wyłącznie na prawidłowych danych walidacyjnych. Kryterium projektu to czułość
(*recall*) co najmniej 85 % przy odsetku fałszywych alarmów (FPR) poniżej 1 % na wydzielonym zbiorze testowym. Na {{ ${runs/ae/ae_base:n_fraud} }}
oszukańczych transakcjach testowych i {{ ${runs/ae/ae_base:n_legit} | int }} prawidłowych transakcjach testowych AE osiąga czułość
**{{ ${runs/ae/ae_base:at_threshold.recall} | pct1 }}** (przedział ufności Wilsona 95 %
{{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.0} | pct1 }} – {{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.1} | pct1 }})
przy FPR wynoszącym {{ ${runs/ae/ae_base:at_threshold.fpr} | pct3 }}. Spełniony jest zatem warunek dotyczący FPR,
natomiast warunek dotyczący czułości nie jest spełniony. Jedenaście ujawnionych wariantów (metoda oceny, rozmiar wąskiego gardła, kodowanie czasu,
BatchNorm, długość treningu, pięć ziaren losowości) mieści się w przedziale
{{ min(${runs/ae/ae_base_seed2:at_threshold.recall}, ${runs/ae/ae_base_seed3:at_threshold.recall}, ${runs/ae/ae_batchnorm:at_threshold.recall}) | pct1 }} –
{{ max(${runs/ae/ae_latent_3:at_threshold.recall}, ${runs/ae/ae_no_time:at_threshold.recall}) | pct1 }},
co oznacza, że niedobór ma charakter systematyczny. AE mimo to wyraźnie przewyższa klasyczne linie bazowe przy tym samym
FPR. Rekonstrukcja PCA z tym samym pięciowymiarowym wąskim gardłem wykrywa
{{ ${runs/baselines/baseline_pca_k5:at_threshold.recall} | pct1 }} oszustw, a Isolation Forest wykrywa
{{ ${runs/baselines/baseline_iforest:at_threshold.recall} | pct1 }}. W raporcie wyjaśnia się, dlaczego około jednej piątej oszustw jest
rekonstruowana równie dobrze jak ruch prawidłowy. Przedstawiono także eksperyment z podziałem czasowym oraz omówiono model zagrożeń
i ograniczenia detektora anomalii punktowych na cechach poddanych przekształceniu PCA.

## 1. Problem, model zagrożeń i kryterium sukcesu

Zautomatyzowane systemy przeciwdziałania oszustwom w bankowości elektronicznej oceniają każdą transakcję kartową
i generują alarmy, które są weryfikowane przez analityków lub przetwarzane przez silniki reguł. Etykiety oszustw są rzadkie,
opóźnione i kosztowne w pozyskaniu. Dlatego w projekcie przyjęto podejście *nienadzorowane*. Oznacza ono, że system uczy się modelu
ruchu prawidłowego, a odchylenia od niego traktuje się jako podejrzane.

Przeciwnikiem jest oszust finansowy, który wykonuje nieautoryzowane transakcje z użyciem skradzionych danych karty.
Transakcje te odbiegają od typowego wzorca posiadacza karty pod względem kwoty, pory dnia i profilu sprzedawcy.
Atakujący nie ma dostępu do modelu. Detektor po stronie obrony musi rozstrzygnąć na podstawie wektora cech pojedynczej
transakcji, czy jest ona anomalią. Rozważa się dwa koszty operacyjne: przeoczone oszustwo, które powoduje bezpośrednią
stratę finansową, oraz fałszywy alarm, który utrudnia obsługę prawidłowego klienta i zajmuje czas analityka. Kryterium
określone w specyfikacji projektu wyznacza kompromis między tymi kosztami:
**należy wykryć co najmniej 85 % oszustw, przy czym fałszywie oznaczonych zostaje mniej niż 1 % prawidłowych transakcji.**

Zbiór testowy zawiera {{ ${runs/ae/ae_base:n_legit} | int }} transakcji prawidłowych i {{ ${runs/ae/ae_base:n_fraud} }}
oszustw. FPR poniżej 1 % dopuszcza najwyżej {{ ${runs/ae/ae_base:criterion.fp_allowed} }} fałszywych alarmów,
a czułość co najmniej 85 % wymaga wykrycia co najmniej {{ ${runs/ae/ae_base:criterion.tp_required} }} oszustw. Detektor spełniający oba
warunki miałby precyzję wynoszącą około
{{ ${runs/ae/ae_base:criterion.tp_required} / (${runs/ae/ae_base:criterion.tp_required} + ${runs/ae/ae_base:criterion.fp_allowed}) | pct0 }}.
Oznacza to, że około trzy alarmy na cztery dotyczyłyby transakcji prawidłowych. Wynika to ze wskaźnika bazowego
{{ ${data/processed/base/data_report.json:class_balance.fraud_rate} | pct3 }}. Taki reżim pracy jest typowy dla systemu alarmowego, dlatego precyzję należy podawać razem z wynikiem czułości.

## 2. Dane i przetwarzanie wstępne

Zbiorem danych jest kolekcja Kaggle *Credit Card Fraud Detection* (ULB Machine Learning Group). Zawiera ona dwa dni europejskich transakcji kartowych:
{{ ${data/processed/base/data_report.json:rows.raw} | int }} wierszy, 28 cech przekształconych metodą PCA `V1..V28`, surową kwotę `Amount`,
upływający czas `Time` w sekundach oraz etykietę `Class`. Plik CSV jest weryfikowany względem przypiętego skrótu SHA-256 przed użyciem.

Dokładne duplikaty usuwa się przed podziałem, ponieważ identyczne wiersze mogłyby trafić jednocześnie do danych uczących i testowych.
Spośród wszystkich wierszy {{ ${data/processed/base/data_report.json:rows.duplicates_dropped} | int }} to duplikaty innego wiersza.
Po ich usunięciu zostaje {{ ${data/processed/base/data_report.json:rows.after_dedupe} | int }} wierszy, z czego {{ ${data/processed/base/data_report.json:class_balance.fraud} }}
to oszustwa ({{ ${data/processed/base/data_report.json:class_balance.fraud_rate} | pct3 }}).

Model otrzymuje 31 informacji wejściowych. Cechy `V1..V28` są używane bez zmian. Kwotę `Amount` przekształca się do postaci
`log1p(Amount)` ze względu na silnie prawostronnie skośny rozkład (mediana
{{ ${data/processed/base/data_report.json:amount.all.median} | f2 }}, maksimum {{ ${data/processed/base/data_report.json:amount.all.max} | int }}).
Czas `Time` zamienia się na godzinę doby i koduje parą `sin`/`cos`. Surowy `Time` jest zegarem w dwudniowym oknie i działałby
jak identyfikator wiersza. Godzina doby niesie natomiast rzeczywisty sygnał: *odsetek* oszustw o 02:00 wynosi
{{ ${data/processed/base/data_report.json:by_hour.fraud_rate.2} | pct2 }}, a o 04:00
{{ ${data/processed/base/data_report.json:by_hour.fraud_rate.4} | pct2 }}, wobec
{{ ${data/processed/base/data_report.json:class_balance.fraud_rate} | pct3 }} ogółem, podczas gdy natężenie ruchu jest najmniejsze w nocy
(Rysunek 1). Kwoty oszustw są mniejsze w medianie
({{ ${data/processed/base/data_report.json:amount.fraud.median} | f2 }} wobec
{{ ${data/processed/base/data_report.json:amount.legit.median} | f2 }}), lecz mają cięższy ogon.

Wiersze prawidłowe są mieszane z ziarnem 42 i dzielone w proporcji 60 / 20 / 20 % na zbiory uczący, walidacyjny i testowy.
Oszustwa dzieli się w proporcji 50 / 50 między walidację i test. Transakcje oszukańcze **nigdy nie trafiają do treningu**.
`StandardScaler` dopasowuje się wyłącznie do wierszy uczących.

| Podział | Prawidłowe | Oszustwa | Razem |
|---|---:|---:|---:|
| uczący | {{ ${data/processed/base/data_report.json:splits.train.legit} | int }} | {{ ${data/processed/base/data_report.json:splits.train.fraud} }} | {{ ${data/processed/base/data_report.json:splits.train.total} | int }} |
| walidacyjny | {{ ${data/processed/base/data_report.json:splits.val.legit} | int }} | {{ ${data/processed/base/data_report.json:splits.val.fraud} }} | {{ ${data/processed/base/data_report.json:splits.val.total} | int }} |
| testowy | {{ ${data/processed/base/data_report.json:splits.test.legit} | int }} | {{ ${data/processed/base/data_report.json:splits.test.fraud} }} | {{ ${data/processed/base/data_report.json:splits.test.total} | int }} |

Następujące kontrole wycieków danych zweryfikowano testami jednostkowymi:

* w zbiorze uczącym nie występuje żadne oszustwo,
* trzy zbiory indeksów są rozłączne i razem pokrywają zdeduplikowaną ramkę danych,
* podział jest odtwarzalny z ziarna,
* statystyki skalera są równe statystykom zbioru uczącego,
* w różnych zbiorach nie występują identyczne wiersze cech,
* próg wybiera się wyłącznie na danych walidacyjnych,
* etykiety zbioru testowego są odczytywane dokładnie raz, przez krok ewaluacji.

![Rysunek 1: natężenie ruchu i odsetek oszustw według godziny doby](../../report/figures/eda_fraud_rate_by_hour.png)

*Rysunek 1. Natężenie ruchu (góra) i odsetek oszustw (dół) według godziny doby. Odsetek oszustw osiąga maksimum,
gdy ruch jest najmniejszy.*

## 3. Model i trening

Modelem jest symetryczny wielowarstwowy autoenkoder perceptronowy, 31 → 20 → 10 → **5** → 10 → 20 → 31, z aktywacjami ELU
i liniową warstwą wyjściową, liczący {{ ${runs/ae/ae_base/train_summary.json:n_parameters} | int }} parametrów. Normalizację wsadową (BatchNorm) domyślnie
wyłączono, ponieważ statystyki wsadu obliczane w czasie wnioskowania zniekształcają wyniki anomalii dla pojedynczych próbek.
Wybór ten przetestowano w ablacji (sekcja 6.3).

Funkcją straty jest błąd średniokwadratowy (MSE) na {{ ${runs/ae/ae_base/train_summary.json:n_train} | int }}
prawidłowych wierszach uczących. Optymalizatorem jest Adam, dla którego współczynnik uczenia wynosi 10⁻³, a zanik wag 10⁻⁵.
Rozmiar wsadu wynosi 512, a liczba epok do 100, z wczesnym zatrzymaniem (cierpliwość 10) i harmonogramem obniżania współczynnika
uczenia przy stagnacji. Wybór modelu opiera się na MSE na {{ ${runs/ae/ae_base/train_summary.json:n_val_legit} | int }} *prawidłowych* wierszach walidacyjnych,
zatem żadna etykieta oszustwa nie wpływa na trening. Trening jest deterministyczny dla danego ziarna, ponieważ losowanie wsadów
ma ustalone ziarno, a jądra PyTorch są deterministyczne. Oznacza to, że dwa przebiegi z tym samym ziarnem dają identyczne straty
i bajtowo identyczny punkt kontrolny.

Błąd MSE na walidacji spada do {{ ${runs/ae/ae_base/train_summary.json:best_val_legit_mse} | f3 }}
(najlepsza epoka to {{ ${runs/ae/ae_base/train_summary.json:best_epoch} }} z
{{ ${runs/ae/ae_base/train_summary.json:epochs_run} }}, a MSE na treningu wynosi
{{ ${runs/ae/ae_base/train_summary.json:final_train_mse} | f3 }}) po
{{ ${runs/ae/ae_base/train_summary.json:wall_seconds} | f0 }} s na CPU (Rysunek 2). Limit liczby epok zostaje osiągnięty przed uruchomieniem
wczesnego zatrzymania. Przebieg 200-epokowy (sekcja 6.3) obniża MSE do
{{ ${runs/ae/ae_epochs_200/train_summary.json:best_val_legit_mse} | f3 }}, nie zmieniając wyniku detekcji.

![Rysunek 2: krzywe treningu](../../report/figures/training_curves_ae_base.png)

*Rysunek 2. MSE na zbiorze uczącym i walidacyjnym (wiersze prawidłowe) w kolejnych epokach. Poniżej przedstawiono współczynnik uczenia.*

## 4. Ocena wyniku i wybór progu

Podstawowym wynikiem anomalii jest średni kwadrat reszty rekonstrukcji dla pojedynczej transakcji,
`mse(x) = ‖x − AE(x)‖² / 31`, zgodnie z wymaganiami projektu. Zaimplementowano także dwa warianty, które wybielają resztę
za pomocą statystyk reszt prawidłowych danych walidacyjnych. Wariant `standardized` oznacza z-wyniki dla każdej cechy, podniesione do kwadratu
i zsumowane, a wariant `mahalanobis` wykorzystuje pełną macierz kowariancji reszt. We wszystkich trzech przypadkach wyższa wartość oznacza większą anomalię.

Reguła alarmowa ma postać `score > τ`. Próg τ jest kwantylem (1 − 0,009) wyników *prawidłowych wierszy walidacyjnych*. Z konstrukcji
około 0,9 % ruchu prawidłowego generuje alarm, co pozostawia margines poniżej limitu 1 % na szum próbkowania. Etykiety oszustw
nie są przy tym w ogóle brane pod uwagę. Na zbiorze walidacyjnym daje to τ = {{ ${runs/ae/ae_base/threshold.json:value} | f3 }}, FPR
{{ ${runs/ae/ae_base/threshold.json:val_fpr} | pct3 }} oraz czułość walidacyjną
{{ ${runs/ae/ae_base/threshold.json:val_recall} | pct1 }} na {{ ${runs/ae/ae_base/threshold.json:n_val_fraud} }} oszustwach walidacyjnych
(Rysunek 3). Czułość walidacyjną podaje się wyłącznie dla informacji, a nie do strojenia. Dwie alternatywy półnadzorowane (indeks Youdena J, maksymalne F1) wykorzystują etykiety oszustw ze zbioru
walidacyjnego i zostały ocenione wyłącznie porównawczo. Indeks Youdena daje FPR na poziomie 2–2,5 %, zatem nie może spełnić kryterium.

![Rysunek 3: rozkład wyników na zbiorze walidacyjnym](../../report/figures/score_histogram_val_ae_base.png)

*Rysunek 3. Rozkład log₁₀(MSE) dla prawidłowych i oszukańczych transakcji walidacyjnych wraz z wybranym progiem.*

## 5. Protokół ewaluacji

Wszystkie liczby ze zbioru testowego pochodzą z jednego przebiegu ewaluacji na przebieg (`metrics.json`) przy progu
wybranym na walidacji. Raportowane są następujące wielkości:

* przy progu: macierz pomyłek, czułość, FPR, precyzja i F1, przedziały ufności Wilsona 95 % dla każdego odsetka oraz
  stratyfikowany bootstrap na 1 000 próbkach (wiersze prawidłowe i oszukańcze losowane osobno) jako kontrola krzyżowa,
* wielkości niezależne od progu (jakość rankingu): ROC-AUC, średnia precyzja (PR-AUC) oraz czułość optymalna (*oracle*)
  przy FPR 0,1 / 0,5 / 1 / 2 %, czyli czułość przy progu ustawionym na wynikach prawidłowych wierszy testowych;
  porównanie czułości optymalnej przy 1 % z czułością przy przeniesionym progu rozdziela sytuacje „wynik nie potrafi uszeregować oszustw”
  i „próg się nie przeniósł”,
* werdykt `meets_target`, który oznacza czułość co najmniej 85 % i FPR poniżej 1 % dla oszacowań punktowych, dokładnie tak, jak sformułowano kryterium;
  przedziały ufności uzupełniają ten werdykt.

Bramka decyzyjna jest ustalona z góry. Jeżeli wstępnie zarejestrowana konfiguracja nie spełnia kryterium, uruchamia się
ujawnione warianty (metoda oceny, wąskie gardło 3/8, brak cechy czasu, pięć ziaren) i raportuje się wszystkie.
Nigdy nie stroi się parametrów na zbiorze testowym.

## 6. Wyniki

### 6.1 Wynik główny: kryterium {{ ${runs/ae/ae_base:meets_target} | verdict }}

| Zbiór testowy: {{ ${runs/ae/ae_base:n_legit} | int }} prawidłowych / {{ ${runs/ae/ae_base:n_fraud} }} oszukańczych | Wartość |
|---|---:|
| Prawdziwie dodatnie / fałszywie dodatnie / prawdziwie ujemne / fałszywie ujemne | {{ ${runs/ae/ae_base:at_threshold.tp} }} / {{ ${runs/ae/ae_base:at_threshold.fp} }} / {{ ${runs/ae/ae_base:at_threshold.tn} | int }} / {{ ${runs/ae/ae_base:at_threshold.fn} }} |
| Czułość (Wilson 95 %) | **{{ ${runs/ae/ae_base:at_threshold.recall} | pct1 }}** [{{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| Czułość, bootstrap 95 % | [{{ ${runs/ae/ae_base:bootstrap.recall_at_threshold.ci_lo} | pct1 }}, {{ ${runs/ae/ae_base:bootstrap.recall_at_threshold.ci_hi} | pct1 }}] |
| FPR (Wilson 95 %) | {{ ${runs/ae/ae_base:at_threshold.fpr} | pct3 }} [{{ ${runs/ae/ae_base:at_threshold.fpr_ci_wilson.0} | pct3 }}, {{ ${runs/ae/ae_base:at_threshold.fpr_ci_wilson.1} | pct3 }}] |
| Precyzja / F1 | {{ ${runs/ae/ae_base:at_threshold.precision} | pct1 }} / {{ ${runs/ae/ae_base:at_threshold.f1} | f3 }} |
| ROC-AUC / PR-AUC | {{ ${runs/ae/ae_base:roc_auc} | f3 }} / {{ ${runs/ae/ae_base:pr_auc} | f3 }} |
| Czułość optymalna przy FPR 0,1 % / 0,5 % / 1 % / 2 % | {{ ${runs/ae/ae_base:recall_at_fpr.0.recall} | pct1 }} / {{ ${runs/ae/ae_base:recall_at_fpr.1.recall} | pct1 }} / {{ ${runs/ae/ae_base:recall_at_fpr.2.recall} | pct1 }} / {{ ${runs/ae/ae_base:recall_at_fpr.3.recall} | pct1 }} |
| Kryterium (TP ≥ {{ ${runs/ae/ae_base:criterion.tp_required} }}, FP ≤ {{ ${runs/ae/ae_base:criterion.fp_allowed} }}) | {{ ${runs/ae/ae_base:meets_target} | verdict }} (część FPR: {{ ${runs/ae/ae_base:criterion.meets_fpr} | verdict }}; część czułości: {{ ${runs/ae/ae_base:criterion.meets_recall} | verdict }}) |

Próg przeniósł się zgodnie z założeniem, ponieważ FPR na zbiorze testowym wynosi {{ ${runs/ae/ae_base:at_threshold.fpr} | pct3 }},
czyli jest niższy niż 1 %. Detektor znajduje jednak {{ ${runs/ae/ae_base:at_threshold.tp} }} z {{ ${runs/ae/ae_base:n_fraud} }} oszustw testowych,
podczas gdy wymagane było {{ ${runs/ae/ae_base:criterion.tp_required} }}. Górny kraniec przedziału ufności
({{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.1} | pct1 }}) leży poniżej 85 %, zatem chybienie nie jest przypadkiem próbkowania.

### 6.2 Analiza rankingu: jedna piąta oszustw wygląda jak prawidłowa

Czułość optymalna przy FPR 1 % wynosi {{ ${runs/ae/ae_base:recall_at_fpr.2.recall} | pct1 }}, czyli tyle samo co czułość przy przeniesionym progu.
Krzywa czułości względem FPR (Rysunek 4) jest niemal płaska między 0,3 % a 2 % FPR
({{ ${runs/ae/ae_base:recall_at_fpr.1.recall} | pct1 }} przy 0,5 % i {{ ${runs/ae/ae_base:recall_at_fpr.3.recall} | pct1 }} przy 2 %).
Przekracza ona 85 % dopiero przy około 7 % FPR. Ograniczeniem jest zatem *ranking*: około
{{ 1 - ${runs/ae/ae_base:recall_at_fpr.3.recall} | pct0 }} oszustw testowych uzyskuje błędy rekonstrukcji nieodróżnialne od ruchu
prawidłowego i żaden wybór progu nie jest w stanie ich odzyskać. Przegląd progów (Rysunek 5) pokazuje to samo plateau od drugiej
strony, a histogram wyników testowych (Rysunek 6) przedstawia dwumodalny rozkład oszustw, który za nim stoi.

![Rysunek 4: czułość a FPR](../../report/figures/recall_vs_fpr_test_ae_base.png)

*Rysunek 4. Czułość jako funkcja FPR na zbiorze testowym (oś logarytmiczna). Zacieniowany prostokąt to obszar kryterium,
a kropka to punkt pracy wybrany na walidacji.*

![Rysunek 5: przegląd progów](../../report/figures/threshold_sweep_test_ae_base.png)

*Rysunek 5. Czułość, FPR i precyzja jako funkcje progu.*

![Rysunek 6: rozkład wyników na zbiorze testowym](../../report/figures/score_histogram_test_ae_base.png)

*Rysunek 6. Rozkład log₁₀(MSE) na zbiorze testowym wraz z progiem wybranym na walidacji.*

![Rysunek 7: krzywe ROC i precyzja-czułość](../../report/figures/roc_pr_test_ae_base.png)

*Rysunek 7. Krzywe ROC (oś log FPR) oraz precyzja-czułość modelu bazowego na zbiorze testowym.*

### 6.3 Ablacje (bramka decyzyjna)

Każdy wariant to osobny katalog przebiegu, wygenerowany tymi samymi trzema poleceniami. Próg jest zawsze 0,9-procentowym
kwantylem prawidłowych wyników walidacyjnych, wyliczonym z wyników danego wariantu.

| Wariant | Czułość walidacyjna | FPR testowy | Czułość testowa [Wilson 95 %] |
|---|---:|---:|---|
| Bazowy: `mse`, wąskie gardło 5, 31 wejść, ziarno 42 | {{ ${runs/ae/ae_base/threshold.json:val_recall} | pct1 }} | {{ ${runs/ae/ae_base:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_base:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| Wynik `standardized` | {{ ${runs/ae/ae_score_standardized/threshold.json:val_recall} | pct1 }} | {{ ${runs/ae/ae_score_standardized:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_score_standardized:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_score_standardized:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_score_standardized:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| Wynik `mahalanobis` | {{ ${runs/ae/ae_score_mahalanobis/threshold.json:val_recall} | pct1 }} | {{ ${runs/ae/ae_score_mahalanobis:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_score_mahalanobis:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_score_mahalanobis:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_score_mahalanobis:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| Wąskie gardło 3 | {{ ${runs/ae/ae_latent_3/threshold.json:val_recall} | pct1 }} | {{ ${runs/ae/ae_latent_3:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_latent_3:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_latent_3:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_latent_3:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| Wąskie gardło 8 | {{ ${runs/ae/ae_latent_8/threshold.json:val_recall} | pct1 }} | {{ ${runs/ae/ae_latent_8:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_latent_8:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_latent_8:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_latent_8:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| Bez cechy godziny doby (29 wejść) | {{ ${runs/ae/ae_no_time/threshold.json:val_recall} | pct1 }} | {{ ${runs/ae/ae_no_time:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_no_time:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_no_time:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_no_time:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| BatchNorm | {{ ${runs/ae/ae_batchnorm/threshold.json:val_recall} | pct1 }} | {{ ${runs/ae/ae_batchnorm:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_batchnorm:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_batchnorm:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_batchnorm:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| 200 epok | {{ ${runs/ae/ae_epochs_200/threshold.json:val_recall} | pct1 }} | {{ ${runs/ae/ae_epochs_200:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_epochs_200:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_epochs_200:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_epochs_200:at_threshold.recall_ci_wilson.1} | pct1 }}] |

Żaden wariant nie spełnia kryterium. Jedyną uczciwą regułą wyboru jest wybór na podstawie walidacji. Wskazałby on wynik Mahalanobisa
({{ ${runs/ae/ae_score_mahalanobis/threshold.json:val_recall} | pct1 }} na walidacji), który daje {{ ${runs/ae/ae_score_mahalanobis:at_threshold.recall} | pct1 }}
na zbiorze testowym. Dwa najlepsze wyniki testowe (wąskie gardło 3, brak cechy czasu) mieszczą się w szerokości jednego przedziału
ufności od modelu bazowego i nie zostały wybrane żadnym sygnałem walidacyjnym. BatchNorm obniża czułość i podnosi FPR do
{{ ${runs/ae/ae_batchnorm:at_threshold.fpr} | pct3 }}, zatem nie spełnia obu połówek kryterium, co przemawia za jego wyłączeniem.
Dłuższy trening zmienia błąd rekonstrukcji, ale nie zmienia wyniku detekcji.

### 6.4 Wariancja między ziarnami

Konfigurację bazową wytrenowano pięcioma ziarnami (0, 1, 2, 3, 42):

| | Średnia ± odchylenie próbkowe | Minimum i maksimum |
|---|---:|---|
| Czułość walidacyjna | {{ mean(${runs/ae/ae_base_seed0/threshold.json:val_recall}, ${runs/ae/ae_base_seed1/threshold.json:val_recall}, ${runs/ae/ae_base_seed2/threshold.json:val_recall}, ${runs/ae/ae_base_seed3/threshold.json:val_recall}, ${runs/ae/ae_base/threshold.json:val_recall}) | pct1 }} ± {{ std(${runs/ae/ae_base_seed0/threshold.json:val_recall}, ${runs/ae/ae_base_seed1/threshold.json:val_recall}, ${runs/ae/ae_base_seed2/threshold.json:val_recall}, ${runs/ae/ae_base_seed3/threshold.json:val_recall}, ${runs/ae/ae_base/threshold.json:val_recall}) | pct1 }} | {{ min(${runs/ae/ae_base_seed0/threshold.json:val_recall}, ${runs/ae/ae_base_seed1/threshold.json:val_recall}, ${runs/ae/ae_base_seed2/threshold.json:val_recall}, ${runs/ae/ae_base_seed3/threshold.json:val_recall}, ${runs/ae/ae_base/threshold.json:val_recall}) | pct1 }} – {{ max(${runs/ae/ae_base_seed0/threshold.json:val_recall}, ${runs/ae/ae_base_seed1/threshold.json:val_recall}, ${runs/ae/ae_base_seed2/threshold.json:val_recall}, ${runs/ae/ae_base_seed3/threshold.json:val_recall}, ${runs/ae/ae_base/threshold.json:val_recall}) | pct1 }} |
| Czułość testowa | {{ mean(${runs/ae/ae_base_seed0:at_threshold.recall}, ${runs/ae/ae_base_seed1:at_threshold.recall}, ${runs/ae/ae_base_seed2:at_threshold.recall}, ${runs/ae/ae_base_seed3:at_threshold.recall}, ${runs/ae/ae_base:at_threshold.recall}) | pct1 }} ± {{ std(${runs/ae/ae_base_seed0:at_threshold.recall}, ${runs/ae/ae_base_seed1:at_threshold.recall}, ${runs/ae/ae_base_seed2:at_threshold.recall}, ${runs/ae/ae_base_seed3:at_threshold.recall}, ${runs/ae/ae_base:at_threshold.recall}) | pct1 }} | {{ min(${runs/ae/ae_base_seed0:at_threshold.recall}, ${runs/ae/ae_base_seed1:at_threshold.recall}, ${runs/ae/ae_base_seed2:at_threshold.recall}, ${runs/ae/ae_base_seed3:at_threshold.recall}, ${runs/ae/ae_base:at_threshold.recall}) | pct1 }} – {{ max(${runs/ae/ae_base_seed0:at_threshold.recall}, ${runs/ae/ae_base_seed1:at_threshold.recall}, ${runs/ae/ae_base_seed2:at_threshold.recall}, ${runs/ae/ae_base_seed3:at_threshold.recall}, ${runs/ae/ae_base:at_threshold.recall}) | pct1 }} |
| FPR testowy | {{ mean(${runs/ae/ae_base_seed0:at_threshold.fpr}, ${runs/ae/ae_base_seed1:at_threshold.fpr}, ${runs/ae/ae_base_seed2:at_threshold.fpr}, ${runs/ae/ae_base_seed3:at_threshold.fpr}, ${runs/ae/ae_base:at_threshold.fpr}) | pct3 }} ± {{ std(${runs/ae/ae_base_seed0:at_threshold.fpr}, ${runs/ae/ae_base_seed1:at_threshold.fpr}, ${runs/ae/ae_base_seed2:at_threshold.fpr}, ${runs/ae/ae_base_seed3:at_threshold.fpr}, ${runs/ae/ae_base:at_threshold.fpr}) | pct3 }} | {{ min(${runs/ae/ae_base_seed0:at_threshold.fpr}, ${runs/ae/ae_base_seed1:at_threshold.fpr}, ${runs/ae/ae_base_seed2:at_threshold.fpr}, ${runs/ae/ae_base_seed3:at_threshold.fpr}, ${runs/ae/ae_base:at_threshold.fpr}) | pct3 }} – {{ max(${runs/ae/ae_base_seed0:at_threshold.fpr}, ${runs/ae/ae_base_seed1:at_threshold.fpr}, ${runs/ae/ae_base_seed2:at_threshold.fpr}, ${runs/ae/ae_base_seed3:at_threshold.fpr}, ${runs/ae/ae_base:at_threshold.fpr}) | pct3 }} |

Zmienność między ziarnami wynosi poniżej jednego punktu procentowego, natomiast czułość walidacyjna przewyższa czułość testową
o około
{{ mean(${runs/ae/ae_base_seed0/threshold.json:val_recall}, ${runs/ae/ae_base_seed1/threshold.json:val_recall}, ${runs/ae/ae_base_seed2/threshold.json:val_recall}, ${runs/ae/ae_base_seed3/threshold.json:val_recall}, ${runs/ae/ae_base/threshold.json:val_recall}) - mean(${runs/ae/ae_base_seed0:at_threshold.recall}, ${runs/ae/ae_base_seed1:at_threshold.recall}, ${runs/ae/ae_base_seed2:at_threshold.recall}, ${runs/ae/ae_base_seed3:at_threshold.recall}, ${runs/ae/ae_base:at_threshold.recall}) | pp1 }}
dla każdego ziarna i każdego wariantu (Rysunek 8). Losowa połowa oszustw przypisana do walidacji jest systematycznie łatwiejsza
niż połowa przypisana do testu. Przy 236 / 237 oszustwach w każdej połowie mieści się to w oczekiwanej zmienności
próbkowania przy podziale oszustw 50/50. To właśnie z tego powodu oszacowania walidacyjnego „około 84 %” nie udało się
potwierdzić na zbiorze testowym.

![Rysunek 8: wariancja między ziarnami](../../report/figures/seed_variance.png)

*Rysunek 8. Czułość walidacyjna i testowa konfiguracji bazowej dla pięciu ziaren.*

### 6.5 Linie bazowe

Rekonstrukcję PCA (liniowy autoenkoder) z k = 5, 10, 15 składowymi oraz Isolation Forest z 200 drzewami dopasowano
do tych samych wierszy uczących. Progi wyznaczono tym samym kwantylem prawidłowych wierszy walidacyjnych, a ocenę wykonano tym samym ewaluatorem.

| Model (podział losowy, {{ ${runs/ae/ae_base:n_fraud} }} oszustw testowych) | ROC-AUC | FPR testowy | Czułość testowa [Wilson 95 %] |
|---|---:|---:|---|
| Autoenkoder (bazowy) | {{ ${runs/ae/ae_base:roc_auc} | f3 }} | {{ ${runs/ae/ae_base:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_base:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| PCA k = 15 ({{ ${runs/baselines/baseline_pca_k15/train_summary.json:explained_variance_ratio} | pct1 }} wariancji) | {{ ${runs/baselines/baseline_pca_k15:roc_auc} | f3 }} | {{ ${runs/baselines/baseline_pca_k15:at_threshold.fpr} | pct3 }} | {{ ${runs/baselines/baseline_pca_k15:at_threshold.recall} | pct1 }} [{{ ${runs/baselines/baseline_pca_k15:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/baselines/baseline_pca_k15:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| PCA k = 10 ({{ ${runs/baselines/baseline_pca_k10/train_summary.json:explained_variance_ratio} | pct1 }} wariancji) | {{ ${runs/baselines/baseline_pca_k10:roc_auc} | f3 }} | {{ ${runs/baselines/baseline_pca_k10:at_threshold.fpr} | pct3 }} | {{ ${runs/baselines/baseline_pca_k10:at_threshold.recall} | pct1 }} [{{ ${runs/baselines/baseline_pca_k10:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/baselines/baseline_pca_k10:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| PCA k = 5 ({{ ${runs/baselines/baseline_pca_k5/train_summary.json:explained_variance_ratio} | pct1 }} wariancji; to samo wąskie gardło co w AE) | {{ ${runs/baselines/baseline_pca_k5:roc_auc} | f3 }} | {{ ${runs/baselines/baseline_pca_k5:at_threshold.fpr} | pct3 }} | {{ ${runs/baselines/baseline_pca_k5:at_threshold.recall} | pct1 }} [{{ ${runs/baselines/baseline_pca_k5:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/baselines/baseline_pca_k5:at_threshold.recall_ci_wilson.1} | pct1 }}] |
| Isolation Forest (200 drzew) | {{ ${runs/baselines/baseline_iforest:roc_auc} | f3 }} | {{ ${runs/baselines/baseline_iforest:at_threshold.fpr} | pct3 }} | {{ ${runs/baselines/baseline_iforest:at_threshold.recall} | pct1 }} [{{ ${runs/baselines/baseline_iforest:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/baselines/baseline_iforest:at_threshold.recall_ci_wilson.1} | pct1 }}] |

Przy tym samym FPR nieliniowy AE wykrywa
{{ ${runs/ae/ae_base:at_threshold.recall} - ${runs/baselines/baseline_pca_k5:at_threshold.recall} | pp1 }} więcej
oszustw niż liniowy autoenkoder z tym samym pięciowymiarowym wąskim gardłem oraz
{{ ${runs/ae/ae_base:at_threshold.recall} - ${runs/baselines/baseline_iforest:at_threshold.recall} | pp1 }} więcej
niż Isolation Forest, chociaż wszystkie wartości ROC-AUC mieszczą się w przedziale
{{ min(${runs/ae/ae_base:roc_auc}, ${runs/baselines/baseline_pca_k5:roc_auc}, ${runs/baselines/baseline_pca_k10:roc_auc}, ${runs/baselines/baseline_pca_k15:roc_auc}, ${runs/baselines/baseline_iforest:roc_auc}) | f3 }} –
{{ max(${runs/ae/ae_base:roc_auc}, ${runs/baselines/baseline_pca_k5:roc_auc}, ${runs/baselines/baseline_pca_k10:roc_auc}, ${runs/baselines/baseline_pca_k15:roc_auc}, ${runs/baselines/baseline_iforest:roc_auc}) | f3 }}.
ROC-AUC uśrednia wszystkie punkty pracy i ukrywa tę różnicę. Przewaga AE koncentruje się natomiast w obszarze niskiego FPR, który ma
znaczenie dla systemu alarmowego (Rysunek 9). Żadna z linii bazowych nie zbliża się do kryterium.

![Rysunek 9: porównanie](../../report/figures/comparison_recall.png)

*Rysunek 9. Czułość testowa przy progu wybranym na walidacji dla każdego przebiegu, z przedziałami ufności Wilsona 95 %.
Puste znaczniki pokazują czułość optymalną przy FPR 1 %.*

### 6.6 Podział czasowy (dryf pojęciowy)

Podział losowy jest protokołem stosowanym w literaturze dotyczącej tego zbioru danych. Wdrożony system jest jednak trenowany na
przeszłości i stosowany do przyszłości. W wariancie czasowym prawidłowe transakcje są uporządkowane według `Time` i dzielone
w proporcji 60 / 20 / 20 %. Oszustwa są przypisywane do okna walidacyjnego lub testowego według własnego znacznika czasu, a
{{ ${data/processed/temporal/data_report.json:rows.frauds_dropped_train_window} }} oszustw, które wpadają w okno uczące, jest odrzucanych,
ponieważ trening pozostaje wyłącznie na danych prawidłowych. W rezultacie zostaje
{{ ${data/processed/temporal/data_report.json:splits.val.fraud} }} oszustw walidacyjnych i
{{ ${data/processed/temporal/data_report.json:splits.test.fraud} }} oszustw testowych, więc przedziały ufności są szerokie.

| Model (podział czasowy, {{ ${runs/ae/ae_temporal:n_fraud} }} oszustw testowych) | ROC-AUC | FPR testowy | Czułość testowa [Wilson 95 %] | Czułość optymalna przy FPR 1 % |
|---|---:|---:|---|---:|
| Autoenkoder | {{ ${runs/ae/ae_temporal:roc_auc} | f3 }} | {{ ${runs/ae/ae_temporal:at_threshold.fpr} | pct3 }} | {{ ${runs/ae/ae_temporal:at_threshold.recall} | pct1 }} [{{ ${runs/ae/ae_temporal:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/ae/ae_temporal:at_threshold.recall_ci_wilson.1} | pct1 }}] | {{ ${runs/ae/ae_temporal:recall_at_fpr.2.recall} | pct1 }} |
| PCA k = 15 | {{ ${runs/baselines/baseline_pca_k15_temporal:roc_auc} | f3 }} | {{ ${runs/baselines/baseline_pca_k15_temporal:at_threshold.fpr} | pct3 }} | {{ ${runs/baselines/baseline_pca_k15_temporal:at_threshold.recall} | pct1 }} [{{ ${runs/baselines/baseline_pca_k15_temporal:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/baselines/baseline_pca_k15_temporal:at_threshold.recall_ci_wilson.1} | pct1 }}] | {{ ${runs/baselines/baseline_pca_k15_temporal:recall_at_fpr.2.recall} | pct1 }} |
| PCA k = 10 | {{ ${runs/baselines/baseline_pca_k10_temporal:roc_auc} | f3 }} | {{ ${runs/baselines/baseline_pca_k10_temporal:at_threshold.fpr} | pct3 }} | {{ ${runs/baselines/baseline_pca_k10_temporal:at_threshold.recall} | pct1 }} [{{ ${runs/baselines/baseline_pca_k10_temporal:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/baselines/baseline_pca_k10_temporal:at_threshold.recall_ci_wilson.1} | pct1 }}] | {{ ${runs/baselines/baseline_pca_k10_temporal:recall_at_fpr.2.recall} | pct1 }} |
| PCA k = 5 | {{ ${runs/baselines/baseline_pca_k5_temporal:roc_auc} | f3 }} | {{ ${runs/baselines/baseline_pca_k5_temporal:at_threshold.fpr} | pct3 }} | {{ ${runs/baselines/baseline_pca_k5_temporal:at_threshold.recall} | pct1 }} [{{ ${runs/baselines/baseline_pca_k5_temporal:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/baselines/baseline_pca_k5_temporal:at_threshold.recall_ci_wilson.1} | pct1 }}] | {{ ${runs/baselines/baseline_pca_k5_temporal:recall_at_fpr.2.recall} | pct1 }} |
| Isolation Forest | {{ ${runs/baselines/baseline_iforest_temporal:roc_auc} | f3 }} | {{ ${runs/baselines/baseline_iforest_temporal:at_threshold.fpr} | pct3 }} | {{ ${runs/baselines/baseline_iforest_temporal:at_threshold.recall} | pct1 }} [{{ ${runs/baselines/baseline_iforest_temporal:at_threshold.recall_ci_wilson.0} | pct1 }}, {{ ${runs/baselines/baseline_iforest_temporal:at_threshold.recall_ci_wilson.1} | pct1 }}] | {{ ${runs/baselines/baseline_iforest_temporal:recall_at_fpr.2.recall} | pct1 }} |

Obserwuje się dwa zjawiska. Po pierwsze, próg wyznaczony na prawidłowych danych walidacyjnych przenosi się na późniejszy ruch
z FPR wynoszącym zaledwie {{ ${runs/ae/ae_temporal:at_threshold.fpr} | pct3 }}. Rozkład wyników prawidłowych transakcji dryfuje
w dół w ciągu dwóch dni, zatem stały kwantyl staje się zachowawczy i kosztuje AE
{{ ${runs/ae/ae_temporal:recall_at_fpr.2.recall} - ${runs/ae/ae_temporal:at_threshold.recall} | pp1 }}
czułości względem optymalnego punktu pracy przy 1 % FPR. W produkcji kwantyl byłby ponownie szacowany na kroczącym oknie
ostatniego ruchu. Po drugie, sam ranking nie ulega zmianie. Czułość optymalna przy 1 % FPR ({{ ${runs/ae/ae_temporal:recall_at_fpr.2.recall} | pct1 }})
jest zgodna z wynikiem dla podziału losowego ({{ ${runs/ae/ae_base:recall_at_fpr.2.recall} | pct1 }}), a AE pozostaje przed każdą linią bazową.

### 6.7 Które cechy napędzają detekcję

Średni kwadrat reszty dla każdej cechy wejściowej (Rysunek 10) jest w porównaniu z ruchem prawidłowym największy dla cech
{{ ${runs/ae/ae_base:per_feature.top_features.0} }},
{{ ${runs/ae/ae_base:per_feature.top_features.1} }}, {{ ${runs/ae/ae_base:per_feature.top_features.2} }},
{{ ${runs/ae/ae_base:per_feature.top_features.3} }} i {{ ${runs/ae/ae_base:per_feature.top_features.4} }}.
Są to składowe, które badania nadzorowane na tym zbiorze danych również uznają za najbardziej dyskryminujące.
Cecha `Amount` i para godziny doby wnoszą niewiele, co jest zgodne z wynikiem ablacji bez cechy czasu.

![Rysunek 10: reszty dla poszczególnych cech](../../report/figures/per_feature_residuals_test_ae_base.png)

*Rysunek 10. Średni kwadrat reszty rekonstrukcji dla każdej cechy w przypadku prawidłowych i oszukańczych transakcji
testowych, posortowany według stosunku obu wartości.*

## 7. Dyskusja

Detektory oparte na błędzie rekonstrukcji oznaczają transakcje leżące poza rozmaitością ruchu prawidłowego. Oszustwa, których AE nie wykrywa,
to te, które leżą na niej. Ich profil cech `V`, kwota i godzina nie wyróżniają się pojedynczo. Ablacje pokazują, że przyczyną nie jest
pojemność modelu (wąskie gardło 3 wobec 8), optymalizacja (100 wobec 200 epok), normalizacja, wybielanie wyników ani ziarno, ponieważ
każda konfiguracja przeoczała tę samą piątą część oszustw. Rozróżnienie tych oszustw wymaga informacji, której wiersz nie zawiera,
czyli historii posiadacza karty, prędkości transakcji, sprzedawcy i urządzenia. Jest to zatem wykrywanie anomalii *kontekstowych*,
a nie *punktowych*. Z tego powodu 85 % jest poza zasięgiem tej rodziny detektorów.

Wstępnie zarejestrowany protokół projektu (próg i wybór modelu na walidacji, jednorazowy przebieg
ewaluacji na teście) ujawnił lukę 7 punktów procentowych między dwiema połowami oszustw. Luka ta byłaby niewidoczna, gdyby próg
strojono na teście albo gdyby oszustwa połączono. Raportuje się ją jako wynik i nie dzieli się danych ponownie, dopóki luka nie zniknie.

Opublikowane autoenkodery oparte na błędzie rekonstrukcji osiągają na tym zbiorze danych czułość rzędu
0,80–0,90 przy około 1 % FPR w podziałach losowych, z wszystkimi oszustwami w zbiorze testowym, progami łączonymi i bez usuwania
duplikatów. Scenariusz przyjęty w tym projekcie jest w każdym z tych punktów surowszy. Kierunek i wielkość wynikającej z tego różnicy są zgodne
z obserwowaną tutaj luką walidacja–test.

## 8. Ograniczenia i omówienie modelu zagrożeń

* Detektor ocenia każdą transakcję osobno, jest więc detektorem anomalii punktowych. Atakujący, który utrzymuje pojedyncze transakcje
  w typowych granicach posiadacza karty (małe kwoty, zwyczajne godziny), jest z konstrukcji niewidoczny. Takie wzorce
  można wykryć wyłącznie na podstawie historii konta.
* Cechy są zaciemnione. `V1..V28` są składowymi PCA nieujawnionych oryginalnych pól. Brak identyfikatorów sprzedawcy,
  kraju, kanału i konta, więc nie da się zbudować cech prędkości ani cech opartych na limitach. Wyniki nie przenoszą się
  bezpośrednio na surowe dane banku.
* Zbiór obejmuje dwa dni danych i jedną geografię. Eksperyment czasowy pokazuje mierzalny dryf w ciągu 48 godzin, zatem próg produkcyjny musi być
  stale ponownie szacowany. Efektów sezonowych ten zbiór danych nie jest w stanie pokazać.
* Przeciwnik może unikać wykrycia. Model jest różniczkowalny, a wynik jest gładką funkcją wejścia, więc atakujący
  z dostępem do zapytań mógłby szukać transakcji o niskim błędzie rekonstrukcji, stosując metody gradientowe lub naśladując
  statystyki prawidłowego ruchu. Utwardzanie (losowanie wyników, zespoły modeli, ograniczanie liczby zapytań, ponowny trening)
  jest omawiane w literaturze, ale tutaj nie zostało zaimplementowane.
* Etykiety zbioru danych są same wynikiem procesu oszustw, a wskaźnik bazowy
  ({{ ${data/processed/base/data_report.json:class_balance.fraud_rate} | pct3 }}) oznacza, że nawet przy spełnionym kryterium trzy alarmy na cztery
  byłyby fałszywe. Ogranicza to wartość operacyjną dowolnego detektora przy tym punkcie pracy.
* Moc statystyczna jest ograniczona. {{ ${runs/ae/ae_base:n_fraud} }} oszustw testowych daje przedziały o szerokości ±5 punktów procentowych,
  zatem różnic mniejszych niż ta nie da się rozstrzygnąć między wariantami.

## 9. Wnioski

1. Autoenkoder o 1 836 parametrach, trenowany wyłącznie na prawidłowych transakcjach, z progiem ustawionym na prawidłowych danych
   walidacyjnych, wykrywa **{{ ${runs/ae/ae_base:at_threshold.recall} | pct1 }}**
   ({{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.0} | pct1 }} – {{ ${runs/ae/ae_base:at_threshold.recall_ci_wilson.1} | pct1 }})
   oszustw testowych przy FPR wynoszącym {{ ${runs/ae/ae_base:at_threshold.fpr} | pct3 }}. Kryterium FPR jest
   {{ ${runs/ae/ae_base:criterion.meets_fpr} | verdict }}, natomiast kryterium czułości 85 % jest
   {{ ${runs/ae/ae_base:criterion.meets_recall} | verdict }}, a przedział ufności je wyklucza.
2. Niedobór ma charakter systematyczny: jedenaście ujawnionych wariantów i pięć ziaren mieści się w przedziale
   {{ min(${runs/ae/ae_base_seed2:at_threshold.recall}, ${runs/ae/ae_base_seed3:at_threshold.recall}, ${runs/ae/ae_batchnorm:at_threshold.recall}) | pct1 }}
   – {{ max(${runs/ae/ae_latent_3:at_threshold.recall}, ${runs/ae/ae_no_time:at_threshold.recall}) | pct1 }}.
   Około jednej piątej oszustw jest rekonstruowana jak ruch prawidłowy i jest nieosiągalna przy żadnym progu.
3. Autoenkoder jest mimo to najlepszym nienadzorowanym detektorem w badaniu. Przewaga wynosi +{{ ${runs/ae/ae_base:at_threshold.recall} - ${runs/baselines/baseline_pca_k15:at_threshold.recall} | pp1 }}
   względem najlepszej linii bazowej PCA oraz
   +{{ ${runs/ae/ae_base:at_threshold.recall} - ${runs/baselines/baseline_iforest:at_threshold.recall} | pp1 }}
   względem Isolation Forest przy tym samym FPR, zarówno w podziale losowym, jak i czasowym.
4. Przy podziale czasowym jakość rankingu się utrzymuje, lecz stały próg kwantylowy staje się zachowawczy w ciągu dwóch dni.
   Wdrożenie wymaga zatem progu kroczącego.
5. Osiągnięcie celu 85 % / 1 % na tych danych wymaga informacji wykraczającej poza pojedynczą transakcję (historia konta,
   cechy kontekstowe) lub danych etykietowanych. Większy autoenkoder nie jest w tym celu wystarczający.

## 10. Powtarzalność

Każda liczba powyżej jest generowana z artefaktu JSON przez `fraud-ae report` (szablon:
`report/report_template.md`). Test jednostkowy kończy się niepowodzeniem, jeśli zatwierdzony raport i artefakty
są ze sobą niezgodne. Pełne badanie można odtworzyć na CPU w około dziesięć minut:

```bash
uv sync --group dev
uv run fraud-ae all --config configs/base.toml --run runs/ae/ae_base   # phases 1–4
scripts/ablations/run_ablations.sh                                           # all variants, baselines, comparison, report
scripts/check.sh                                                   # format, lint, tests
```

Mapa artefaktów: `data/processed/*/data_report.json` (sekcja 2), `runs/<run>/train_summary.json`
(sekcja 3), `runs/<run>/threshold.json` (sekcja 4, kolumny walidacyjne),
`runs/<run>/metrics.json` (sekcje 5–6), `results/v1/comparison.md` (wszystkie 21 przebiegów w jednej tabeli).
Dziennik promptów z rozwoju wspomaganego przez AI znajduje się w `report/prompt_log.md`. Decyzje projektowe
są zapisane w `ARCHITECTURE.md`.

## 11. Bibliografia

1. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability
   with undersampling for unbalanced classification. *IEEE Symposium Series on Computational
   Intelligence (SSCI)*, 159–166.
2. ULB Machine Learning Group. *Credit Card Fraud Detection* dataset. Kaggle,
   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
3. An, J., & Cho, S. (2015). Variational autoencoder based anomaly detection using
   reconstruction probability. *Special Lecture on IE*, 2(1), 1–18.
4. Sakurada, M., & Yairi, T. (2014). Anomaly detection using autoencoders with nonlinear
   dimensionality reduction. *Proceedings of the MLSDA Workshop*, 4–11.
5. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *IEEE International
   Conference on Data Mining (ICDM)*, 413–422.
6. Chandola, V., Banerjee, A., & Kumar, V. (2009). Anomaly detection: A survey. *ACM Computing
   Surveys*, 41(3), 1–58.
7. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference.
   *Journal of the American Statistical Association*, 22(158), 209–212.
8. Dokumentacja PyTorch, https://pytorch.org/docs/ ; dokumentacja scikit-learn,
   https://scikit-learn.org/stable/
