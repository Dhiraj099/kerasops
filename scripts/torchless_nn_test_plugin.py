"""pytest plugin: collect keras/src/ops/nn_test.py when torch is NOT installed.

nn_test.py imports three torch-only helpers at module level (for its
`TorchNNDistributedTest` class), so without torch the whole file fails to
collect and none of its backend-independent tests can run. When `import torch`
fails, this plugin registers stub modules for exactly those three imports:

  keras.src.backend.torch.distributed_test_utils.TorchDistributedTestMixin
  keras.src.backend.torch.distribution_lib.distribute_data_input
  keras.src.backend.torch.ops.core.get_device

The stubs raise if called, so a test that really needs torch fails loudly
instead of passing. Tests selected with `-k test_<op>` for ordinary ops never
touch them. If torch IS importable the plugin does nothing.

Use: PYTHONPATH=<this dir> pytest -p torchless_nn_test_plugin ...
"""

import sys
import types


def _torch_missing(*args, **kwargs):
    raise RuntimeError(
        "torch is not installed; this symbol is a stub registered by "
        "torchless_nn_test_plugin"
    )


class _TorchDistributedTestMixinStub:
    @classmethod
    def setUpClass(cls):
        _torch_missing()


_STUBS = {
    "keras.src.backend.torch.distributed_test_utils": {
        "TorchDistributedTestMixin": _TorchDistributedTestMixinStub
    },
    "keras.src.backend.torch.distribution_lib": {
        "distribute_data_input": _torch_missing
    },
    "keras.src.backend.torch.ops.core": {"get_device": _torch_missing},
}


def pytest_configure(config):  # noqa: ARG001 (pytest hook signature)
    try:
        import torch  # noqa: F401
    except ImportError:
        pass
    else:
        return
    for name, attrs in _STUBS.items():
        if name in sys.modules:
            continue
        mod = types.ModuleType(name, "stub (torch not installed)")
        mod.__dict__.update(attrs)
        sys.modules[name] = mod
