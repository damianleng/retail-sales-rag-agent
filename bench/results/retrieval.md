## Retrieval (pgvector, top-4)

30 test queries, 228 documents.

| Pass | doc_type | Queries | Hit@1 | Recall@4 | MRR@4 | Median ms |
|---|---|---|---|---|---|---|
| open | all | 30 | 0.767 | 0.967 | 0.861 | 31.8 |
| open | dataset | 3 | 0.333 | 1.0 | 0.611 | 29.2 |
| open | event | 9 | 0.889 | 1.0 | 0.944 | 34.1 |
| open | metric | 8 | 0.75 | 0.875 | 0.812 | 32.0 |
| open | schema | 7 | 0.714 | 1.0 | 0.857 | 29.9 |
| open | summary | 3 | 1.0 | 1.0 | 1.0 | 67.7 |
| filtered | all | 30 | 0.867 | 0.967 | 0.917 | 30.1 |
| filtered | dataset | 3 | 1.0 | 1.0 | 1.0 | 34.8 |
| filtered | event | 9 | 0.889 | 1.0 | 0.944 | 26.5 |
| filtered | metric | 8 | 0.75 | 0.875 | 0.812 | 45.8 |
| filtered | schema | 7 | 0.857 | 1.0 | 0.929 | 24.2 |
| filtered | summary | 3 | 1.0 | 1.0 | 1.0 | 30.6 |

Missed in the open pass (expected -> what came back):

- How do you measure how much a holiday changed demand? -> expected *Event effect*, got Price change, Year-over-year (YoY) change, Caveats, fact_sales
