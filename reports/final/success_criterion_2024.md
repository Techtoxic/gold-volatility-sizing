# Success criterion (brief 7.3, word for word)

> Machine learning adds value only if an ML model's 2024 QLIKE is lower than HAR's **and** its Holm-adjusted one-sided DM p-value is below 0.05. Otherwise the result is reported as a tie or a loss. Either answer is valid. The app uses the model with the best 2023 QLIKE, whatever 2024 shows.

(The last sentence, the app model, is replaced by the lead's app rule; see final.yaml.)

| Model | QLIKE 2024 | HAR QLIKE | Lower? | Holm p vs HAR | < 0.05? | Verdict | HAR-X QLIKE | Lower than HAR-X? | p vs HAR-X (one-sided) | Holm p vs HAR-X |
|---|---|---|---|---|---|---|---|---|---|---|
| lgbm | 0.1454 | 0.2004 | True | 5.503e-07 | True | **adds value** | 0.1629 | True | 5.329e-15 | 1.066e-14 |
| lstm | 0.1537 | 0.2004 | True | 1.417e-05 | True | **adds value** | 0.1629 | True | 8.831e-06 | 8.831e-06 |
