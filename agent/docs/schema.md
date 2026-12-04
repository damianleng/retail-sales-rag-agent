---
doc_type: schema
---
# Tables and columns

## fact_sales
One row per item, store and day on which the item was on sale. About 47 million rows.
- `units`: units sold that day (integer, 0 is common: most items sell rarely).
- `sell_price`: the item's shelf price that week in that store (USD). Prices change weekly, not daily.
- `revenue`: `units * sell_price` (USD).
- `state_id`, `year`: partition columns. Filtering on them lets DuckDB skip files.
- Days before an item was first stocked in a store are not in the table (they have no price).

## dim_item
3,049 items. `item_id` looks like `FOODS_3_090`: category, department number, item number.
Each item belongs to exactly one department (`dept_id`) and one category (`cat_id`).
The items are anonymized by Walmart: there are no product names, brands or descriptions.

## dim_store
10 stores: `CA_1`, `CA_2`, `CA_3`, `CA_4`, `TX_1`, `TX_2`, `TX_3`, `WI_1`, `WI_2`, `WI_3`.
`state_id` is the store's state. Store names, sizes and locations are not part of the data.

## dim_calendar
One row per date from 2011-01-29 to 2016-06-19. Sales end on 2016-05-22; the last 28
dates are the forecast horizon.
- `wm_yr_wk`: Walmart's week id. A Walmart week runs Saturday to Friday.
- `weekday`, `month`, `year`.
- `event_name_1`, `event_type_1`, `event_name_2`, `event_type_2`: holidays and events on that
  date (most dates have none; a few dates have two).
- `snap_ca`, `snap_tx`, `snap_wi`: 1 when that date is a SNAP benefit day in the state.

## agg_store_dept_daily
Store x department x day totals of `units` and `revenue`, precomputed from fact_sales.
It also carries `state_id` and `cat_id`, so state and category questions need no join.
Use it for any store, department, category or state question by day, week, month or year.
Join `dim_calendar` on `date` for weeks, events or SNAP flags.

## agg_state_cat_weekly
State x category x Walmart week totals of `units` and `revenue`, with `week_start` (the
Saturday the week begins) and `days` (days of data in the week). Fastest table for state or
category trends. The last week, starting 2016-05-21, holds only 2 days of data (`days` = 2), so
leave it out of week-over-week comparisons.

## forecasts
Predicted daily units per item and store for the 28 days after the data ends, written
by each Spark MLlib model and tagged with the MLflow `run_id`. Query it through the
`get_forecast` tool so the champion model is selected.
