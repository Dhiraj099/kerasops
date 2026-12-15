| Split | Run 4-AD |
|---|---:|
| Clean queue (32) | 4/32 (5) |
| Exposed queue (4) | 0/4 |
| All queue (36) | 4/36 (5) |
| Recent gold (17) | 4/17 |
| All Keras ops (53) | 8/53 (9) |

Cells: passes Keras's tests (strict) AND the fallback does its own computation; in brackets, the Keras-test count when it differs.
- Run 4-AD: passes Keras's tests but the fallback calls the native op: `cross`
