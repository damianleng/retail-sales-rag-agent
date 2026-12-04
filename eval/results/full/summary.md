| Config | Accuracy % | Partial % | Traps % | Unsupported numbers % | Consistent % | p50 s | p95 s | Steps | Cost / answer |
|---|---|---|---|---|---|---|---|---|---|
| A Plain LLM | 13.3 | 15.8 | 50.0 | 8.3 | None | 1.07 | 2.42 | 0 | $0.00013 |
| B One-shot text-to-SQL | 91.7 | 91.7 | 75.0 | 20.0 | None | 3.29 | 8.03 | 1 | $0.00047 |
| C ReAct + SQL | 98.3 | 98.3 | 100.0 | 6.7 | None | 2.62 | 6.61 | 1.55 | $0.00048 |
| D ReAct + SQL + retrieval | 100.0 | 100.0 | 100.0 | 8.3 | None | 2.7 | 6.54 | 1.85 | $0.00054 |
| E Full system | 100.0 | 100.0 | 100.0 | 5.6 | 100.0 | 2.38 | 5.81 | 1.62 | $0.00048 |

Accuracy % by category

| Config | definition | extreme | forecast | lookup | ranking | trap | trend |
|---|---|---|---|---|---|---|---|
| A | 12.5 | 0.0 | 16.7 | 8.3 | 10.0 | 50.0 | 0.0 |
| B | 75.0 | 100.0 | 83.3 | 100.0 | 100.0 | 75.0 | 100.0 |
| C | 87.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| D | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| E | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

Total cost: $0.1856 (agent $0.1831, grader $0.0025)
