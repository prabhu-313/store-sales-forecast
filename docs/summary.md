# Store Sales Forecasting: Summary

## The question

A supermarket chain in Ecuador has 54 stores, each selling 33 product families. Every day someone has to
decide how much of each family to have on the shelf. Too little and customers leave without buying;
too much and food spoils or money sits in unsold stock. This project asks three things: how well can we
predict daily sales two weeks ahead, how sure can we be of each prediction, and how much should we order
given that prediction?

## What was done

Using four and a half years of public sales data, the project:

1. **Cleaned the data,** separating closed days, days that were never recorded and genuine zero-sales days,
   and marking holidays, paydays and the 2016 earthquake.
2. **Set aside the last 16 days as a final exam,** untouched until the very end.
3. **Tested many forecasting methods** on eight earlier two-week periods, from simple rules ("same as last
   week") to classical statistical models and one machine learning model that learns from all stores and
   products at once.
4. **Put a range around every forecast,** meant to contain the real sales 8 times out of 10, and checked
   that it does.
5. **Turned forecasts into orders.** For perishable food an unsold item is costly, so the rule orders a
   little below the expected sales. For packaged goods running out is the bigger cost, so it orders a
   little above. The costs are reasonable assumptions, because the data contains no prices or margins.
6. **Locked everything,** with a digital fingerprint of each file, then took the final exam exactly once.

## What we found

- **The machine learning model is the most accurate.** On the final 16 days its typical error was
  12.7% of sales, against 17.6% for the best simple rule: about 28% less error.
- **The ranges are honest.** They were meant to contain the real sales 80% of the time and did so 82.8% of
  the time.
- **Cost-aware ordering is cheaper.** Under the assumed costs, ordering by the cost-aware rule cost 3.5% of
  sales, against 3.9% for ordering the plain forecast and 5.5% for repeating last week's sales.
- **Two weaknesses remain.** The model is slow to follow sudden growth: in earlier test periods with fast
  growth it predicted about 5% too little. It also does poorly on rarely sold products such as books.

## What this does not show

- Sales are not the same as demand. When a shelf is empty, lost sales are invisible in the data.
- The costs are assumptions, so the savings figures show how the rules compare, not money a store would
  save.
- The final exam covered one quiet two-week period. It does not prove that the growth weakness is gone.
- A real ordering system would also need delivery lead times, shelf life, minimum order sizes, product
  substitution and budgets.

## How to look at it

The README explains every step and how to rebuild the project. A small app shows, for any store and
product family, the recent sales, the forecast with its range, and how the suggested order changes when
the cost assumptions change. It is a demonstration on public data, not a working ordering system.
