# Data quality log

## Raw file inventory (Step 0)

Downloaded with the Kaggle CLI (competition `store-sales-time-series-forecasting`) and checked with DuckDB. The archive held seven flat CSV files and nothing else.

| File | Size (bytes) | Rows | Columns | Date range |
|---|---:|---:|---|---|
| train.csv | 121,800,373 | 3,000,888 | id, date, store_nbr, family, sales, onpromotion | 2013-01-01 to 2017-08-15 (1,684 dates) |
| test.csv | 1,022,269 | 28,512 | id, date, store_nbr, family, onpromotion | 2017-08-16 to 2017-08-31 (16 dates) |
| sample_submission.csv | 342,153 | 28,512 | id, sales | none |
| stores.csv | 1,387 | 54 | store_nbr, city, state, type, cluster | none |
| oil.csv | 20,580 | 1,218 | date, dcoilwtico | 2013-01-01 to 2017-08-31 (weekdays only) |
| holidays_events.csv | 22,309 | 350 | date, type, locale, locale_name, description, transferred | 2012-03-02 to 2017-12-26 (312 dates) |
| transactions.csv | 1,552,637 | 83,488 | date, store_nbr, transactions | 2013-01-01 to 2017-08-15 (1,682 dates) |

First observations (each is resolved in the Step 1 table below):

- train.csv has 54 stores, 33 families and 1,782 series, with exactly 1,782 rows on every date present.
- Four calendar dates are absent from train.csv: 25 December 2013, 2014, 2015 and 2016. Each is missing for every store, not only some.
- No null values in train.csv. Sales range from 0 to 124,717 with no negative values; 939,130 rows are zero and 462,113 rows have fractional sales.
- onpromotion ranges from 0 to 741.
- Total sales in train.csv: 1,073,644,952.2 (the reference total for the cleaning checks).
- oil.csv has rows on weekdays only and 43 missing prices.
- transactions.csv has no rows for 1 January 2016 and 3 January 2016, and 83,488 store-days against 83,606 store-days with positive sales in train.csv.
- holidays_events.csv: 31 dates carry more than one entry; types are Holiday (221), Event (56), Additional (51), Transfer (12), Bridge (5) and Work Day (5); locales are National (174), Local (152) and Regional (24); 12 rows are marked transferred.
- test.csv ids continue from train.csv (3,000,888 to 3,029,399) and cover all 1,782 series on each of its 16 dates.

## Cleaning (Step 1)

Every rule that depends on sales values was fitted on development dates only (up to 2017-07-30, the day before the final 16-day holdout) and then applied to all rows. Refitting each rule on all dates gives the same inactive series, first-sale dates and closures (see the last row). Counts come from notebooks/01_data_and_exploration.ipynb.

| Issue | Rows affected | Decision | Reason |
|---|---|---|---|
| 25 December 2013 to 2016 missing for every store | 7,128 grid rows inserted; 5,820 remain after leading zeros are dropped | Inserted with sales 0, `row_inserted`, `is_closed`, reason `christmas`; not used as training targets or in metrics | Stores are closed on Christmas Day; explicit rows keep each series' calendar unbroken |
| 1 January: whole stores with zero sales | 196 store-days (45, 47, 52 and 52 stores in 2014 to 2017); 5,686 panel rows | Marked `is_closed`, reason `new_year`; sales stay 0 | A store selling nothing in all 33 families is closed, not facing zero demand; the stores that do open sell very little |
| 1 January 2013 is the first date of the data | Stores with no sale that day | Counted as leading zeros and dropped | A store's opening date is its first sale, so the day before cannot be told apart from "not open yet" |
| Temporary store closures (whole store at zero on other dates) | 9 runs, 405 store-days, 12,209 panel rows: store 18 (110 days, 2016), 24 (101, 2014), 25 (66, 2016), 12 (60, 2015), 14 (38, 2014), 30 (23, 2013), 43 (4), 17 (2), 1 (1) | Marked `is_closed`, reason `store_closure`; sales stay 0 | Long runs look like refurbishments; none falls in the holdout period |
| Zeros in some families of an open store | Not counted separately | Kept as real zero sales, except in the recording gaps found in Step 2 (see below) | Only a whole-store zero day signals a closure |
| Leading zeros before each series' first sale | 466,956 original rows in 1,712 series | Dropped | The store or family did not exist yet; the dropped rows sum to 0, so the sales total is unchanged at 1,073,644,952.2 |
| Series with no sale on any development date | 53 series (BOOKS 28, BABY CARE 12, LADIESWEAR 10, LAWN AND GARDEN 3); 89,252 rows | Removed from the panel; listed as `inactive` in data/processed/series_status.csv; forecast is a constant 0 | No history to model; none of them sells in the holdout either (the build stops if a dropped row carries sales) |
| Series with no sale in the last 28 development days | 55 series (mostly SCHOOL AND OFFICE SUPPLIES, BOOKS, BABY CARE, LAWN AND GARDEN) | Kept, listed as `dormant` | Only leading zeros are dropped; trailing zeros are real zeros |
| Fractional sales | 456,984 development rows in 9 families (MEATS and POULTRY 99%, DELI and PRODUCE about 70%, down to GROCERY I at 16%) | Kept as float64 | These families are sold by weight |
| Negative sales | 0 rows | None needed | Checked |
| Largest values: GROCERY I after the earthquake (store 2: 124,717 on 2016-05-02; store 20, store 45) | 5 of the 10 largest values | Kept | Bulk buying of relief goods; covered by the earthquake flag |
| Store 39 MEATS on 2016-10-07: 89,576 kg against 120 to 224 on the days around it, no promotion, holiday or earthquake, no level shift | 1 row | Raw `sales` kept; confirmed as a recording error in Step 2 and replaced in `sales_model` by the median of the same series' open days in the 28 days before it (169.5 kg); flagged `is_corrected` | A single isolated day about 500 times its usual level is not demand; every model, lag and metric uses `sales_model`, so the correction is shared; the replacement looks only backward |
| Store 24 PRODUCE jumps from about 5 kg a day to thousands on reopening (2014-07-24) | Level shift, not a single day | Kept | The new level persists, so it reflects stocking or recording, not an error |
| Days over 50 times the series' local level (centred 31-day median of positive sales) | 40 development days | Kept | Mostly single-day bulk orders in small families (CELEBRATION, LIQUOR, HOME AND KITCHEN, SCHOOL AND OFFICE SUPPLIES) |
| Transferred holidays | 12 rows | Row dropped; the matching `Transfer` row marks the observed day | The holiday was not celebrated on its original date |
| Regional and local holidays | 24 regional and 152 local rows | Joined on `state` and `city` respectively | They apply only to stores in that location; every regional and local name matches at least one store |
| Several holiday entries on one date | 31 dates | Collapsed to one row per date and store, one flag per kind | One calendar row per store-day |
| Earthquake events "Terremoto Manabi" to "+30" | 2016-04-16 to 2016-05-16, 51,229 panel rows | `is_earthquake_period` for every store; excluded from `hol_event` | Treated as one event period, not noise |
| Oil price gaps (weekends and 43 missing weekdays) | 529 of 1,704 days have no observed price | Forward-filled in data/processed/oil.parquet with an `oil_price_observed` flag; 2013-01-01 stays missing; not in the panel | Forward fill only looks backward; oil is unknown for future dates |
| Transactions missing for store-days with sales | 118 store-days on 8 dates (53 stores on 2016-01-03, 39 on 2016-01-04, 17 on 2016-01-02, a few others) | Left missing in data/processed/transactions.parquet; not in the panel | Unknown for future dates; no transactions row exists on a store-day without sales |
| Rules fitted on development dates versus all dates | Inactive series, first-sale dates, closures and top outliers identical; dormant list differs in 22 series; spike count 40 versus 35 | Development fit used | The dormant window ends on a different date; the 5 extra spikes are SCHOOL AND OFFICE SUPPLIES in stores 46 and 49 on the last 3 development days, an edge effect of the centred window |

## Exploration (Step 2)

Found while exploring the development data in notebooks/01_data_and_exploration.ipynb, Part 2. Rules are fitted on development dates.

| Issue | Rows affected | Decision | Reason |
|---|---|---|---|
| Recording gaps: in whole calendar months, PRODUCE and eleven small families (CELEBRATION, HOME CARE, PET SUPPLIES, PLAYERS AND ELECTRONICS, LADIESWEAR, SCHOOL AND OFFICE SUPPLIES, MAGAZINES, BABY CARE, HOME AND KITCHEN I and II) have zero or near-zero sales in every store, and BEVERAGES is at about 75% of its usual share | 22 incomplete months (all of 2013; February, April to June and August 2014; January to May 2015); 127 family-months, 157,095 rows, 41.4 million units of raw sales (3.9%, almost all BEVERAGES recorded in part) | Detected by comparing each family's share of monthly sales with its usual share (`data.find_recording_gaps`); flagged `is_unrecorded`; raw `sales` kept; `sales_model` missing; not used as training targets, lags or in metrics | The months switch on and off on the 1st in every store at once, and the share of the other families rises by the same amount: these are missing records, not demand. A false zero would teach the models a collapse that never happened |
| The eleven small families have no rows in 2013 | Their 2013 rows, among the leading zeros dropped in Step 1 | No further change | Their first sale is in January 2014 in every store at once, so 2013 was not recorded; dropping those rows as leading zeros already keeps them out of every model |
| Totals that mix recorded and unrecorded months | Every month before June 2015 | Growth and month-to-month patterns are measured on the 21 families recorded in every month (69% of recorded sales); the trend figure shades incomplete months | A change in what was recorded must not be read as a change in sales |
| Possible partial recording gaps after May 2015, where no month is incomplete and the gap rule cannot fire (checked in Step 3) | 5 family-months: BREAD/BAKERY, EGGS and MEATS in December 2015, BREAD/BAKERY and MEATS in December 2016, at 0.75 to 0.78 of their usual share | No flag added; data from June 2015 on is treated as fully recorded | The dips occur only in December, when FROZEN FOODS and the other December families sell up to four times their usual share, so the staples' share falls while their own sales do not. A recording failure removes a family in every store for a whole month in any season. The BEVERAGES months recorded at about 75% (2013 to April 2015) are all flagged `is_unrecorded` already |
| Promotions are not recorded before 1 April 2014 | Every row before that date has `onpromotion` = 0 | Kept as recorded; noted for feature building | A zero there means unknown, not "no promotion"; models trained on those dates cannot learn a promotion effect from them |
