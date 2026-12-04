---
doc_type: metric
---
# Metric definitions

## Revenue
Revenue = SUM(units * sell_price) in USD. When a user says "sales" without a unit, report
revenue. When they say "units", "volume" or "demand", report SUM(units).

## Year-over-year (YoY) change
YoY % = (value this period - value same period last year) / value same period last year * 100.
Compare equal periods. 2011 starts on 2011-01-29 and 2016 ends on 2016-05-22, so full-year
comparisons are only valid for 2012-2015; for 2011 or 2016 compare matching date ranges
(for example 2015-01-01..2015-05-22 vs 2016-01-01..2016-05-22).

## Average daily units
Average daily units = SUM(units) / number of distinct days in the period. Use it to compare
periods of different length (for example SNAP days vs non-SNAP days).

## SNAP lift
SNAP (Supplemental Nutrition Assistance Program) benefits are paid on 10 fixed days each
month, and the days differ by state: in this data CA uses days 1-10, TX days
1, 3, 5, 6, 7, 9, 11, 12, 13 and 15, and WI days 2, 3, 5, 6, 8, 9, 11, 12, 14 and 15.
SNAP lift % for a state = (average daily units on that state's SNAP days - average daily
units on its non-SNAP days) / average daily units on non-SNAP days * 100.
Use the snap flag of the store's own state (snap_ca for CA stores, and so on).

## Event effect
Event effect % = (units on the event date - average units on the same weekday in the
4 weeks before) / that average * 100. Compare per year; the same event falls on
different weekdays in different years.

## Share
Share % = part / total * 100, for example a store's share of its state's revenue.

## Price change
Price change % between two weeks = (new sell_price - old sell_price) / old sell_price * 100.

## Forecast accuracy terms
RMSE (root mean squared error) and MAE (mean absolute error) measure forecast error in
units per item per day; lower is better. The seasonal-naive baseline predicts each day
with the units sold on the same weekday one week earlier.
