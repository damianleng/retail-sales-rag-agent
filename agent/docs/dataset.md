---
doc_type: dataset
---
# About the dataset

## Source
The M5 Forecasting dataset: real daily unit sales from Walmart, released for the M5
forecasting competition (2020). This copy is the Zenodo mirror of the Kaggle data
(doi:10.5281/zenodo.12636070), licensed CC BY 4.0.

## Coverage
- 10 stores in 3 states: California (4), Texas (3), Wisconsin (3).
- 3,049 items in 3 categories (FOODS, HOBBIES, HOUSEHOLD) and 7 departments.
- Daily sales from 2011-01-29 to 2016-05-22 (1,941 days).
- Weekly prices per item and store; a calendar of holidays, events and SNAP days.

## Caveats
- Items, stores and departments are anonymized: there are no product names, store
  addresses or store sizes. Questions about specific brands or products can't be answered.
- There are no transactions, baskets, customers, costs or margins: only units sold and
  shelf prices. Revenue is units times shelf price, not actual register receipts.
- Many items sell zero units on most days (intermittent demand).
- 2011 and 2016 are partial years.
- Christmas Day has near-zero sales because stores are closed.
- The forecast horizon (2016-05-23 to 2016-06-19) has predictions but no actual sales.
