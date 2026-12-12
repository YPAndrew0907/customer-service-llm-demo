"""Select the production NumPy runtime or the original local PyTorch runtime."""
import importlib
import os
import sys

_runtime = os.environ.get("LLMDEMO_RUNTIME", "torch")
if _runtime not in ("torch", "lite"):
    raise ValueError("LLMDEMO_RUNTIME must be torch or lite")
# Alias the module itself so existing callers and test monkeypatches see one implementation.
_impl = importlib.import_module(f".{'lite' if _runtime == 'lite' else 'torch'}_generate", __package__)
sys.modules[__name__] = _impl
