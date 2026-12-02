## Projekt 12: Wykrywanie anomalii i oszustw w transakcjach bankowych z użyciem autoenkodera[cite: 4]

*Nazwa angielska: Project 12: Financial Fraud Detection Using Deep Autoencoders*[cite: 4]

**Słownik skrótów: AE (autoenkoder), wykrywanie oszustw (Fraud Detection), MSE (błąd średniokwadratowy, Mean Squared Error).**[cite: 4]

| Kategoria | Szczegóły |
| :--- | :--- |
| **Opis i cel badawczy:** | Trenowanie głębokiego autoenkodera w PyTorch wyłącznie na prawidłowych transakcjach bankowych. Wykrywanie oszustw odbywa się na podstawie wysokiego błędu rekonstrukcji (MSE).[cite: 4] |
| **Formalny model zagrożeń:** | Atakujący dopuszczający się oszustw finansowych / anomalii. Przeciwnik wykonuje nieautoryzowane transakcje przekraczające standardowe limity.[cite: 4] |
| **Scenariusz / kontekst:** | Zautomatyzowane systemy antyfraudowe w bankowości elektronicznej i kartach płatniczych.[cite: 4] |
| **Fazy realizacji (Phases):** | 1. Przetwarzanie wstępne bazy Credit Card Fraud; 2. Trenowanie autoenkodera na transakcjach prawidłowych; 3. Wyznaczenie progu błędu MSE; 4. Ocena czułości na transakcje oszukańcze.[cite: 4] |
| **Próba ataku / kryterium:** | Wykrycie ponad 85% transakcji oszukańczych przy utrzymaniu odsetka fałszywych alarmów < 1%.[cite: 4] |
| **Baza danych i odnośnik:** | Credit Card Fraud Detection Dataset – https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud[cite: 4] |

### Literatura naukowa (IEEE/APA):[cite: 4]
* An, J., & Cho, S. (2015). Variational autoencoder based anomaly detection using reconstruction probability. Special Lecture on IE, 2(1), 1-18.[cite: 4]
* ULB Machine Learning Group (2024). Credit Card Fraud Detection Dataset. Kaggle.[cite: 4]
* PyTorch Documentation (2024). Building Autoencoders with PyTorch. https://pytorch.org[cite: 4]
