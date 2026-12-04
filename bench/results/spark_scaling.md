## Spark scalability

Machine: 10 cores, driver memory 8g. Seconds are Spark job time from the ETL and feature reports (JVM start included).

### Data size (10 cores)

| States | Cores | Fact rows | ETL s | Features s | Total s | Rows/s (ETL) | Speedup | Efficiency |
|---|---|---|---|---|---|---|---|---|
| WI | 10 | 13,979,388 | 39.1 | 21.6 | 60.7 | 357,529 |  |  |
| TX+WI | 10 | 28,322,391 | 53.5 | 32.8 | 86.3 | 529,390 |  |  |
| CA+TX+WI | 10 | 46,881,677 | 100.2 | 55.8 | 156.0 | 467,881 |  |  |

### Cores (WI)

| States | Cores | Fact rows | ETL s | Features s | Total s | Rows/s (ETL) | Speedup | Efficiency |
|---|---|---|---|---|---|---|---|---|
| WI | 1 | 13,979,388 | 54.8 | 36.6 | 91.4 | 255,098 | 1.00x | 100% |
| WI | 2 | 13,979,388 | 50.4 | 31.4 | 81.8 | 277,369 | 1.12x | 56% |
| WI | 4 | 13,979,388 | 45.3 | 26.8 | 72.1 | 308,596 | 1.27x | 32% |
| WI | 8 | 13,979,388 | 41.7 | 25.5 | 67.2 | 335,237 | 1.36x | 17% |
| WI | 10 | 13,979,388 | 39.1 | 21.6 | 60.7 | 357,529 | 1.51x | 15% |
