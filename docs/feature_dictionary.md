# Feature dictionary

Inputs of the global LightGBM model (Step 5), built by `src/features.py`. A test checks that this list matches `features.FEATURE_COLUMNS` exactly.

**Target:** log1p of `sales_model` (raw sales with the confirmed recording error replaced, missing on unrecorded days). Closed and unrecorded days are not training targets.

**Rules every feature follows:**

- Anything derived from sales is at least 16 days old: a row dated t reads sales on t-16 or earlier. A model trained on rows up to a cutoff therefore forecasts all 16 window days from sales up to the cutoff only.
- Everything else is known in advance for the target date: the calendar, the location-aware holiday calendar and the promotion counts, which the competition data supplies for future dates.
- Inside sales features, closed days (`is_closed`) and unrecorded days (`is_unrecorded`) are missing, never zero. Windows skip them.
- Sales features are missing when no observed day falls in their window, for example before a series' first sale or during a long closure. LightGBM sends missing values down a learned branch, so nothing is imputed.
- Not used: oil prices and transactions. Neither is known for future dates, so they could enter only with lags of at least 16 days. Transactions count the same store visits that the lagged sales already reflect, and oil is one national series with no store or family detail. Both were left out to keep the model simple; lagged versions are a possible extension.

"How far back" is relative to the target date t.

## Sales history

| Feature | Source | Definition | How far back | Missing policy |
|---|---|---|---|---|
| `sales_lag_16` | panel `sales_model` | sales on t-16 | t-16 | missing if that day is closed, unrecorded or before the first sale |
| `sales_lag_17` | panel `sales_model` | sales on t-17 | t-17 | as above |
| `sales_lag_21` | panel `sales_model` | sales on t-21 (same weekday three weeks back) | t-21 | as above |
| `sales_lag_28` | panel `sales_model` | sales on t-28 (same weekday four weeks back) | t-28 | as above |
| `sales_lag_35` | panel `sales_model` | sales on t-35 (same weekday five weeks back) | t-35 | as above |
| `sales_lag_364` | panel `sales_model` | sales on t-364 (same weekday one year back) | t-364 | as above; missing in the first year of a series and where 2013 to May 2015 data was unrecorded |
| `sales_roll_mean_7` | panel `sales_model` | mean over the 7 days t-22 to t-16 | t-22 | skips missing days; missing if all 7 are missing |
| `sales_roll_std_7` | panel `sales_model` | standard deviation over t-22 to t-16 | t-22 | skips missing days; missing with fewer than 2 observed days |
| `sales_roll_min_7` | panel `sales_model` | minimum over t-22 to t-16 | t-22 | skips missing days |
| `sales_roll_max_7` | panel `sales_model` | maximum over t-22 to t-16 | t-22 | skips missing days |
| `sales_roll_zero_share_7` | panel `sales_model` | share of observed days with zero sales over t-22 to t-16 | t-22 | share of observed days only |
| `sales_roll_mean_14` | panel `sales_model` | mean over the 14 days t-29 to t-16 | t-29 | skips missing days |
| `sales_roll_std_14` | panel `sales_model` | standard deviation over t-29 to t-16 | t-29 | skips missing days; missing with fewer than 2 observed days |
| `sales_roll_min_14` | panel `sales_model` | minimum over t-29 to t-16 | t-29 | skips missing days |
| `sales_roll_max_14` | panel `sales_model` | maximum over t-29 to t-16 | t-29 | skips missing days |
| `sales_roll_zero_share_14` | panel `sales_model` | share of observed zero-sales days over t-29 to t-16 | t-29 | share of observed days only |
| `sales_roll_mean_28` | panel `sales_model` | mean over the 28 days t-43 to t-16 | t-43 | skips missing days |
| `sales_roll_std_28` | panel `sales_model` | standard deviation over t-43 to t-16 | t-43 | skips missing days; missing with fewer than 2 observed days |
| `sales_roll_min_28` | panel `sales_model` | minimum over t-43 to t-16 | t-43 | skips missing days |
| `sales_roll_max_28` | panel `sales_model` | maximum over t-43 to t-16 | t-43 | skips missing days |
| `sales_roll_zero_share_28` | panel `sales_model` | share of observed zero-sales days over t-43 to t-16 | t-43 | share of observed days only |
| `sales_scale_364` | panel `sales_model` | mean over the 364 days t-379 to t-16: the long-run level of the series | t-379 | skips missing days; missing with fewer than 28 observed days |

## Calendar (known in advance)

| Feature | Source | Definition | How far back | Missing policy |
|---|---|---|---|---|
| `day_of_week` | date | 0 (Monday) to 6 (Sunday) | t | never missing |
| `day_of_month` | date | 1 to 31 | t | never missing |
| `month` | date | 1 to 12 | t | never missing |
| `week_of_year` | date | ISO week number, 1 to 53 | t | never missing |
| `is_payday_15` | panel flag | t is the 15th (public sector payday) | t | never missing |
| `is_payday_month_end` | panel flag | t is the last day of its month (public sector payday) | t | never missing |
| `days_to_payday` | date | days from t to the next payday, 0 on a payday | t to t+16 | never missing |
| `is_month_start` | date | t is day 1 to 5 of its month, which sell 10 to 15% more than comparable days (Step 2) | t | never missing |

## Holidays and events (known in advance, matched to the store's location)

| Feature | Source | Definition | How far back | Missing policy |
|---|---|---|---|---|
| `hol_national_other` | holidays_events.csv via panel | national day off (Holiday, Transfer or Bridge, transferred dates removed) other than Carnival | t | never missing |
| `is_carnival` | holidays_events.csv | celebrated Carnival day; it moves with Easter and broke the seasonal naive in fold 6 | t | never missing |
| `hol_regional` | holidays_events.csv via panel | regional day off in the store's state | t | never missing |
| `hol_local` | holidays_events.csv via panel | local day off in the store's city | t | never missing |
| `hol_additional` | holidays_events.csv via panel | an Additional day around a holiday (for example the days before Christmas) at the store's location | t | never missing |
| `hol_work_day` | holidays_events.csv via panel | a Work Day that makes up for a Bridge day | t | never missing |
| `hol_event` | holidays_events.csv via panel | an event (for example Black Friday, Cyber Monday, Mother's Day, World Cup matches and the earthquake days) | t | never missing |
| `is_earthquake_period` | holidays_events.csv via panel | 2016-04-16 to 2016-05-16, the weeks after the earthquake; set only in training data, so it absorbs that one-off period | t | never missing |
| `days_to_holiday` | holiday_calendar.parquet | days from t to the next day off at the store's location (0 on a day off), capped at 30 | t to t+30 | 30 when no day off is within 30 days or the calendar ends (2017-08-31) |
| `days_since_holiday` | holiday_calendar.parquet | days since the last day off at the store's location (0 on a day off), capped at 30 | t-30 to t | 30 when none is within 30 days |

## Promotions (known in advance)

Promotion counts are recorded from April 2014 and are zero everywhere before then. Training rows start on 2014-05-01, so every training row's 28-day promotion window lies in the recorded period.

| Feature | Source | Definition | How far back | Missing policy |
|---|---|---|---|---|
| `onpromotion` | train.csv | number of items of the family on promotion in the store on t | t | never missing |
| `promo_mean_28` | train.csv | mean of `onpromotion` over the 28 days t-27 to t; promotion counts up to the target date are known in advance | t-27 | mean over the days the series exists |
| `promo_relative` | train.csv | `onpromotion` / (`promo_mean_28` + 1): how unusual the promotion level on t is for the series | t-27 | never missing |

## Store and family (categories)

Integer codes of fixed category lists taken from stores.csv and the family names in train.csv, never fitted on a fold's data. LightGBM treats them as categorical.

| Feature | Source | Definition | How far back | Missing policy |
|---|---|---|---|---|
| `store_nbr` | train.csv | store number, 1 to 54 | static | never missing |
| `family` | train.csv | product family (33 values) | static | never missing |
| `store_type` | stores.csv | store type A to E | static | never missing |
| `cluster` | stores.csv | store cluster, 1 to 17 | static | never missing |
| `city` | stores.csv | city of the store (22 values) | static | never missing |
| `state` | stores.csv | state of the store (16 values) | static | never missing |
