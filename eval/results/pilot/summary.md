| Config | Accuracy % | Partial % | Traps % | Unsupported numbers % | Consistent % | p50 s | p95 s | Steps | Cost / answer |
|---|---|---|---|---|---|---|---|---|---|
| A Plain LLM | 10.0 | 10.0 | 0.0 | 10.0 | None | 1.31 | 2.41 | 0 | $0.00013 |
| B One-shot text-to-SQL | 100.0 | 100.0 | 100.0 | 10.0 | None | 3.48 | 5.58 | 1 | $0.00047 |
| C ReAct + SQL | 90.0 | 95.0 | 100.0 | 10.0 | None | 3.27 | 4.79 | 1.3 | $0.00047 |
| D ReAct + SQL + retrieval | 100.0 | 100.0 | 100.0 | 20.0 | None | 3.19 | 6.93 | 1.4 | $0.00055 |
| E Full system | 100.0 | 100.0 | 100.0 | 10.0 | None | 2.42 | 6.98 | 1.5 | $0.00054 |

Accuracy % by category

| Config | definition | extreme | forecast | lookup | ranking | trap | trend |
|---|---|---|---|---|---|---|---|
| A | 0.0 | 0.0 | 0.0 | 0.0 | 50.0 | 0.0 | 0.0 |
| B | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| C | 100.0 | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| D | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| E | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

Total cost: $0.0216 (agent $0.0216, grader $0.0000)
