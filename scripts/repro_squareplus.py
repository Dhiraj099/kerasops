"""Repro: keras.ops.squareplus backend-agnostic fallback truncates integer inputs.

Native path promotes int -> float (matches jax.nn.squareplus); the fallback
`_squareplus` in keras/src/ops/nn.py casts the result back to x.dtype.
Run: KERAS_BACKEND=jax python repro_squareplus.py   (also numpy/torch)
"""
import numpy as np
from keras.src.backend import config
from keras.src.ops import nn

x = np.array([1, 2, 3], dtype="int32")
config._set_use_backend_agnostic_ops(False)
native = nn.squareplus(x)
config._set_use_backend_agnostic_ops(True)
fallback = nn.squareplus(x)
print("native  :", native.dtype, np.asarray(native).tolist())
print("fallback:", fallback.dtype, np.asarray(fallback).tolist())
assert str(fallback.dtype) == str(native.dtype), "dtype mismatch between native and backend-agnostic squareplus"
