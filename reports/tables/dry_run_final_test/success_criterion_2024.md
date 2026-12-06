# Success criterion (brief 7.3, word for word)

> Machine learning adds value only if an ML model's 2024 QLIKE is lower than HAR's **and** its Holm-adjusted one-sided DM p-value is below 0.05. Otherwise the result is reported as a tie or a loss. Either answer is valid. The app uses the model with the best 2023 QLIKE, whatever 2024 shows.

(The last sentence, the app model, is replaced by the lead's app rule; see final.yaml.)

| Model | QLIKE 2024 | HAR QLIKE | Lower? | Holm p vs HAR | < 0.05? | Verdict | HAR-X QLIKE | Lower than HAR-X? | p vs HAR-X (one-sided) | Holm p vs HAR-X |
|---|---|---|---|---|---|---|---|---|---|---|
| lgbm | 0.1582 | 0.2815 | True | 0.239 | False | **tie** | 0.1551 | False | 0.6714 | 1 |
| lstm | 0.1592 | 0.2815 | True | 0.239 | False | **tie** | 0.1551 | False | 0.6625 | 1 |
