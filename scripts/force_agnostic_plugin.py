"""pytest plugin: force Keras's backend-agnostic op path for EVERY test.

Keras tests parameterized with BACKEND_AGNOSTIC_OPS flip the flag and reset it
to False in cleanup, and many dtype tests are not parameterized at all, so a
plain `KERAS_USE_BACKEND_AGNOSTIC_OPS=1` run silently falls back to native ops
for part of the suite. This plugin pins the flag to True and turns the setter
into a no-op, so every selected test exercises the `_<op>()` fallback.

Use: PYTHONPATH=<this dir> pytest -p force_agnostic_plugin ...
"""


def pytest_configure(config):  # noqa: ARG001 (pytest hook signature)
    from keras.src.backend import config as kconfig

    kconfig._USE_BACKEND_AGNOSTIC_OPS = True
    kconfig._set_use_backend_agnostic_ops = lambda value: None
