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

First observations, to be acted on in Step 1:

- train.csv has 54 stores, 33 families and 1,782 series, with exactly 1,782 rows on every date present.
- Four calendar dates are absent from train.csv: 25 December 2013, 2014, 2015 and 2016. Each is missing for every store, not only some.
- No null values in train.csv. Sales range from 0 to 124,717 with no negative values; 939,130 rows are zero and 462,113 rows have fractional sales.
- onpromotion ranges from 0 to 741.
- Total sales in train.csv: 1,073,644,952.2 (the reference total for the cleaning checks).
- oil.csv has rows on weekdays only and 43 missing prices.
- transactions.csv has no rows for 1 January 2016 and 3 January 2016, and 83,488 store-days against 83,606 store-days with positive sales in train.csv.
- holidays_events.csv: 31 dates carry more than one entry; types are Holiday (221), Event (56), Additional (51), Transfer (12), Bridge (5) and Work Day (5); locales are National (174), Local (152) and Regional (24); 12 rows are marked transferred.
- test.csv ids continue from train.csv (3,000,888 to 3,029,399) and cover all 1,782 series on each of its 16 dates.
