# Fresh real-world test (addendum 7): 9 ops Keras merged after our Dec 7 pin

Graded at Keras master `a228dc2` with each op's pinned tests on numpy, jax, mlx and openvino. ✓ = strict pass, (p) = passes only by calling the native op (not genuine). select has only 2 tests, so a pass on it is weak evidence.

| Op | Base 4B | Run 3 (selected) | Run 4-AD | Base 9B | 397B as asked | 397B, paths fixed (post hoc) | Base 27B | Base 27B, paths fixed (post hoc) | 27B tier |
|---|---|---|---|---|---|---|---|---|---|
| isin | · | · | ✓ (p) | · | · | ✓ | · | ✓ | · |
| isneginf † | · | · | ✓ | · | · | ✓ | · | ✓ | ✓ (p) |
| isposinf † | ✓ (p) | · | ✓ | · | · | ✓ | · | ✓ | ✓ (p) |
| isreal | · | · | ✓ | · | · | ✓ | · | · | ✓ |
| kron | · | · | · | · | · | · | · | · | · |
| percentile † | · | · | · | · | · | · | · | · | · |
| rot90 | · | · | · | · | · | ✓ | · | · | · |
| searchsorted | · | ✓ (p) | ✓ (p) | · | · | ✓ | · | · | ✓ (p) |
| select | · | · | · | · | · | · | · | · | ✓ |

† named (never implemented) in run 3's training data: isneginf and isposinf as native calls, percentile in docstring text.

| Model | Strict (9) | Genuine (9) | Strict (6 never named) | Genuine (6 never named) |
|---|---:|---:|---:|---:|
| Base 4B | 1 | 0 | 0 | 0 |
| Run 3 (selected) | 1 | 0 | 1 | 0 |
| Run 4-AD | 5 | 3 | 3 | 1 |
| Base 9B | 0 | 0 | 0 | 0 |
| 397B as asked | 0 | 0 | 0 | 0 |
| 397B, paths fixed (post hoc) | 6 | 6 | 4 | 4 |
| Base 27B | 0 | 0 | 0 | 0 |
| Base 27B, paths fixed (post hoc) | 3 | 3 | 1 | 1 |
| 27B tier | 5 | 2 | 3 | 2 |

| Comparison | Strict: base -> model | p | Genuine: base -> model | p |
|---|---:|---:|---:|---:|
| Run 3 (selected) vs Base 4B (primary) | 1 -> 1 (+1/-1) | 1 | 0 -> 0 | 1 |
| Run 4-AD vs Base 4B | 1 -> 5 (+4/-0) | 0.12 | 0 -> 3 | 0.25 |
| 27B tier vs Base 27B | 0 -> 5 (+5/-0) | 0.062 | 0 -> 2 | 0.5 |

Pooled, 53 + 9 = 62 real Keras ops (pre-registered secondary): base 4B 2 -> run 3 11 (+10/-1), exact McNemar p = 0.012.

Power, stated before any answer existed: with 9 ops, p < 0.05 needs at least 6 discordant pairs all one way; a smaller gain is not called significant.
