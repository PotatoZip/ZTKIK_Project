> *Tłumaczenie dokumentu v2_few_label.md z języka angielskiego; w razie rozbieżności wiarygodna jest wersja oryginalna.*
# Krzywa „mało etykiet” – czułość out-of-fold a liczba etykietowanych oszustw w foldzie uczącym

Zbiorcza czułość out-of-fold dla wszystkich oszustw testowych przy progu będącym kwantylem val-legit dla każdego foldu (FPR < 1 % z konstrukcji); przedziały Wilsona 95 %; `all` = każde oszustwo spoza ocenianego foldu. Wygenerowano poleceniem `fraud-ae few-label` na podstawie `runs/*/few_label.json`.

| Metoda | 25 etykiet | 50 etykiet | 100 etykiet | wszystkie etykiety |
|---|---|---|---|---|
| `sup_logreg` – LogReg (balanced) | **74.8%** [70.7%, 78.5%] @ 0.89% | **82.7%** [79.0%, 85.8%] @ 1.00% | **85.6%** [82.2%, 88.5%] @ 0.93% ✅ | **88.8%** [85.6%, 91.3%] @ 0.92% ✅ |
| `sup_hgb` – HGB (balanced) | **82.0%** [78.3%, 85.2%] @ 0.89% | **84.6%** [81.0%, 87.5%] @ 0.92% | **85.2%** [81.7%, 88.1%] @ 0.95% ✅ | **89.2%** [86.1%, 91.7%] @ 0.91% ✅ |
| `sup_hgb_under` – HGB (under-sampled legit) | **83.9%** [80.4%, 87.0%] @ 0.89% | **86.0%** [82.6%, 88.9%] @ 0.94% ✅ | **87.1%** [83.8%, 89.8%] @ 0.93% ✅ | **88.4%** [85.2%, 91.0%] @ 0.92% ✅ |
| `sup_mlp` – MLP 31-20-10-1 (balanced batches) | **73.6%** [69.4%, 77.3%] @ 1.01% | **81.0%** [77.2%, 84.3%] @ 0.87% | **82.9%** [79.2%, 86.0%] @ 0.87% | **86.9%** [83.6%, 89.6%] @ 0.80% ✅ |
| `sup_hybrid_logreg` – LogReg on [x, residual, AE score] | **71.5%** [67.2%, 75.3%] @ 0.90% | **78.6%** [74.7%, 82.1%] @ 0.99% | **83.3%** [79.7%, 86.4%] @ 0.87% | **88.2%** [84.9%, 90.8%] @ 0.88% ✅ |
| `sup_hybrid_hgb` – HGB on [x, residual, AE score] | **82.0%** [78.3%, 85.2%] @ 0.95% | **83.9%** [80.4%, 87.0%] @ 0.92% | **83.9%** [80.4%, 87.0%] @ 0.91% | **89.6%** [86.6%, 92.1%] @ 0.89% ✅ |
| `sup_neg_ae` – AE + margin loss on frauds | **81.4%** [77.6%, 84.6%] @ 0.98% | **83.7%** [80.1%, 86.8%] @ 0.98% | **84.4%** [80.8%, 87.4%] @ 0.97% | **87.3%** [84.0%, 90.0%] @ 0.94% ✅ |
| `sup_sad_ae` – AE + Deep-SAD latent term | **83.1%** [79.4%, 86.2%] @ 0.87% | **84.6%** [81.0%, 87.5%] @ 0.91% | **84.4%** [80.8%, 87.4%] @ 0.90% | **86.7%** [83.3%, 89.4%] @ 0.90% ✅ |

Odniesienie wyłącznie z transakcjami prawidłowymi `ae_pooled`: 80.8% [77.0%, 84.1%] przy FPR 0.95% (bez etykiet).
