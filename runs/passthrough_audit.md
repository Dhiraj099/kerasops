| Split | Base 4B | Base 9B | Run 1 | Run 2b | Run 2a | Run 3 |
|---|---:|---:|---:|---:|---:|---:|
| Clean queue (32) | 0/32 | 0/32 | 4/32 | 7/32 | 5/32 (6) | 5/32 |
| Exposed queue (4) | 0/4 | 0/4 | 0/4 | 1/4 | 0/4 | 0/4 (1) |
| All queue (36) | 0/36 | 0/36 | 4/36 | 8/36 | 5/36 (6) | 5/36 (6) |
| Recent gold (17) | 1/17 | 0/17 | 2/17 (3) | 3/17 (4) | 4/17 (6) | 3/17 (4) |
| All Keras ops (53) | 1/53 | 0/53 | 6/53 (7) | 11/53 (12) | 9/53 (12) | 8/53 (10) |

Cells: passes Keras's tests (strict) AND the fallback does its own computation; in brackets, the Keras-test count when it differs.
- Run 1: passes Keras's tests but the fallback calls the native op: `empty_like`
- Run 2b: passes Keras's tests but the fallback calls the native op: `gcd`
- Run 2a: passes Keras's tests but the fallback calls the native op: `empty_like`, `gcd`, `cross`
- Run 3: passes Keras's tests but the fallback calls the native op: `gcd`, `arctanh`
