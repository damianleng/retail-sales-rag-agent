## Storage: DuckDB on Parquet vs PostgreSQL

46,881,677 fact rows. DuckDB 2.0.1, PostgreSQL 16.15 (Debian 16.15-1.pgdg12+2). Warm = median of 2 repeat runs.

| | Size on disk |
|---|---|
| Raw CSV (3 files) | 0.33 GB |
| Parquet fact_sales | 0.11 GB |
| Postgres fact table | 4.37 GB |
| Postgres indexes | 1.01 GB |

Postgres load 30.8 s, indexes 59.8 s, VACUUM ANALYZE 6.3 s.

| Query | DuckDB first s | DuckDB warm s | Postgres first s | Postgres warm s | Postgres / DuckDB | Same answer |
|---|---|---|---|---|---|---|
| Total revenue, one year | 0.0347 | 0.0163 | 1.9315 | 1.707 | 104.7x | True |
| Units by state, one year | 0.0301 | 0.016 | 1.6705 | 1.7044 | 106.5x | True |
| One store, one day (point lookup) | 0.0207 | 0.0145 | 0.0253 | 0.001 | 0.069x (Postgres 14.5x faster) | True |
| One item's daily history in one store | 0.0114 | 0.0095 | 0.0111 | 0.0004 | 0.042x (Postgres 23.8x faster) | True |
| Monthly revenue per store, one year | 0.0614 | 0.0574 | 3.1531 | 2.0452 | 35.6x | True |
| Top 5 departments in a state (join) | 0.0664 | 0.0418 | 2.386 | 2.1065 | 50.4x | True |
| Weekly category units in a state (join) | 0.0296 | 0.0133 | 1.8725 | 1.9217 | 144.5x | True |
| SNAP lift, whole history (two-level aggregate) | 0.0659 | 0.0436 | 2.2118 | 2.1861 | 50.1x | True |
| Largest single item-day sale, one year (sort) | 0.0659 | 0.0382 | 1.9739 | 1.9264 | 50.4x | True |
| Items with zero sales in a month at one store | 0.0432 | 0.0084 | 0.0643 | 0.0248 | 3.0x | True |
