| Split | Tasks | base pass@1 | base_repeat pass@1 |
|---|---:|---:|---:|
| eval_queue_clean (headline) | 32 | 0/32 = 0.0% | 0/32 = 0.0% |
| eval_queue_exposed | 4 | 0/4 = 0.0% | 0/4 = 0.0% |
| eval_queue (all) | 36 | 0/36 = 0.0% | 0/36 = 0.0% |
| eval_recent_gold | 17 | 1/17 = 5.9% | 1/17 = 5.9% |
| all Keras ops (53) | 53 | 1/53 = 1.9% | 1/53 = 1.9% |
| eval_heldout (synthetic) | 128 | 0/128 = 0.0% | 0/128 = 0.0% |

| Failure cause (all Keras ops) | base | base_repeat |
|---|---:|---:|
| passed | 1 | 1 |
| invented API path | 16 | 12 |
| forbidden import | 13 | 19 |
| cut off (rambling) | 21 | 19 |
| undefined name | 0 | 0 |
| contract (Gate 1) | 0 | 0 |
| wrong logic | 2 | 2 |

Tasks solved by base_repeat but not base: 0
