# Slides outline (numbers from result files; source in brackets)

## 1. The headline: size by forecast, not by a fixed lot

Share of hours where a trader on the wrong side loses more than 1% of the balance (target 1%, stop 2 x forecast
move):

| | Fixed lot (previous year's average move) | Forecast-based lot (HAR, HAR-X, LightGBM) |
|---|---|---|
| 2024 test | **11.3%** | **4.5-4.8%** (HAR 4.5, HAR-X 4.8, LightGBM 4.8) |
| Jan 2025 - 13 Nov 2026 | **29.0%** | **5.0-5.3%** (LightGBM 5.0, HAR 5.1, HAR-X 5.3) |

- Sources: `reports/final/sizing_2024.csv` and `reports/extra/sizing_2025_2026.csv`.
- A fixed lot breaks when volatility changes: in 2025-26 its worst hour would have lost 35% of the balance.
  Forecast sizing stayed near 5% in both periods.

## 2. Did machine learning help? (the pre-registered criterion, then the honest comparison)

| | ML vs HAR (the success criterion) | ML vs HAR-X (linear model with the news calendar) |
|---|---|---|
| 2024 | LightGBM 0.1454 vs 0.2004, p < 0.0001; LSTM 0.1537, p < 0.0001: **adds value** | LightGBM 0.1454 vs 0.1630, **p < 0.0001** |
| 2025-26 | LightGBM 0.1810 vs 0.2120, Holm p = 0.0004; LSTM 0.1836, Holm p = 0.0008: **adds value** | LightGBM 0.1810 vs 0.1837, **p = 0.18**; LSTM 0.1836, **p = 0.49: no significant edge** |

- QLIKE, lower is better.
- Sources: `reports/final/success_criterion_2024.csv` and `reports/extra/dm_2025_2026.csv`.
- **ML beat HAR in both tests.** Its edge over HAR-X held in 2024 but not in 2025-26.
- On the 58 news hours of 2025-26, HAR-X was better than LightGBM (QLIKE 0.395 vs 0.672; exceedance 5.2% vs
  13.8%). The LSTM was best there (0.374).
- **So the app now sizes lots with HAR-X and shows LightGBM beside it.** This choice was made after seeing the
  2025-26 results (DECISIONS.md, 2026-12-06), and the slide must say so.

## 3. Small accounts

- **$2,000 account, 0.01-lot minimum:** even the smallest lot risks more than 1% in many hours. The forecast arms
  must skip **43-45% of hours in 2025-26** (1.2-1.6% in 2024).
  - Source: `sizing_rounding_*.csv`.
  - Gold's dollar moves grew with its price, so on a small account the main contribution is saying "skip".
- **$20,000 account:** almost no skips.

## 4. Where the gain came from in 2024 (post-hoc description, no model changed)

- **The hour HAR-X gets worst is fixed in UTC, not New York time:** 01:00-02:00 UTC, which is 09:00 Beijing, when
  the Shanghai Gold Exchange's day session opens. HAR-X's QLIKE there is about 0.5, against 0.15-0.21 in the
  neighbouring hours.
- **LightGBM's biggest gain follows that hour through the year:** 21:00 New York in US summer (gap 0.177) and 20:00
  New York in US winter (0.099).
  - HAR-X's New York-hour terms can't follow the one-hour shift; LightGBM also sees the UTC hour.
- Source: `reports/final/posthoc_asia_open_by_dst_2024.csv`. Label on the slide: "post-hoc, descriptive".

## 5. Why LightGBM lost on news hours in 2025-26 (post-hoc, descriptive)

- **LightGBM under-forecast news hours:**
  - mean realised / forecast variance was 1.70;
  - 87% of its news-hour QLIKE came from hours it under-forecast.
- **HAR-X over-forecast them** (0.73).
- **But no news hour exceeded the highest realised RV in its training window** (0 of 58 in 2025-26, 0 of 32 in
  2024). So "trees can't forecast above what they've seen" is not the explanation on its own.
- LightGBM's largest news-hour forecast was well below the largest realised one; HAR-X's was not.
- Source: `reports/extra/posthoc_news_underforecast.csv`.

## 6. Live demo

- See `docs/slides_live_note.md`: the live log shows the system running on today's market. The evidence for the
  model is the two tests above.
- **Feed check:** MT5 and HistData hourly RV correlate 0.999 at lag 0 (0.47 at +-1 h). Mean RV ratio 0.980.
- **Calibration on MT5 alone** (8 weeks, 900 hours, out-of-sample walk-forward fits), mean realised / mean forecast
  variance:
  - HAR-X 0.971;
  - LightGBM 0.945, so forecasts were slightly high there.
  - Source: `reports/live/mt5_calibration.csv`.
- **Demo news hours** (`reports/live/demo_news_hours.csv`):
  - FOMC: Wed 9 Dec, 22:00-23:00 Nairobi;
  - CPI: Thu 10 Dec, 16:00-17:00 Nairobi (confirmed on BLS).

## 7. Limitations

- One instrument, bid-only minute bars, hourly horizon only.
- The simulation ignores spreads and commissions.
- **LightGBM ran about 5% low in 2024 (1.055)**, so its lots ran slightly large. This is likely why it isn't safer
  than HAR despite better QLIKE. It is not corrected, because changing the model after the test isn't allowed.
- HistData's November 2026 file ends on the 13th.
- The app-model change to HAR-X was made after seeing the 2025-26 results.
