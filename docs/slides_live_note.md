# Slide note: what the live demo shows

The live log shows the system running on today's market. Every hour, before the hour starts, the model writes its
forecast of the next hour's gold volatility to `live/forecasts.csv` and never edits it. After the hour ends, the
realised value is added beside it. A few days of log show that the pipeline works end to end on real prices. They
are far too few hours to judge whether the model is good.

The evidence for the model comes from the two out-of-sample tests:

- **2024:** the pre-registered test (`reports/final/`).
- **January 2025 - 13 November 2026:** the pre-declared extra test (`reports/extra/`).

Lot sizes in the app use only the balance and risk typed into the app. The price feed is read-only.
