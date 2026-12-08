"""Backend / precision selection (OOPAO.runtime)."""
import sys
import types
from unittest import mock

import numpy as np
import pytest

from OOPAO import runtime


# ----------------------------------------------------------------- precision

@pytest.mark.parametrize("value, expected", [("32", 32), ("64", 64)])
def test_precision_bits_from_env(monkeypatch, value, expected):
    monkeypatch.setenv("OOPAO_PRECISION", value)
    assert runtime.precision_bits() == expected


@pytest.mark.parametrize("value", ["16", "128", "abc", "64.0", " 64"])
def test_precision_bits_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("OOPAO_PRECISION", value)
    with pytest.raises(ValueError, match="32 or 64"):
        runtime.precision_bits()


# ----------------------------------------------------------------- backend selection

def test_select_backend_cpu():
    assert runtime._select_backend("cpu") == (np, False)


def test_select_backend_rejects_unknown_mode():
    with pytest.raises(ValueError, match="auto, cpu, or cuda"):
        runtime._select_backend("opencl")


def test_select_backend_without_cupy(monkeypatch):
    # a None entry in sys.modules makes `import cupy` raise ImportError
    monkeypatch.setitem(sys.modules, "cupy", None)
    assert runtime._select_backend("auto") == (np, False)
    with pytest.raises(RuntimeError, match="CuPy is unavailable"):
        runtime._select_backend("cuda")


def _fake_cupy(device_count):
    class FakeCudaError(Exception):
        pass

    rt = types.SimpleNamespace(CUDARuntimeError=FakeCudaError,
                               getDeviceCount=lambda: device_count)
    return types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=rt))


def test_select_backend_no_visible_device(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", _fake_cupy(0))
    assert runtime._select_backend("auto") == (np, False)
    with pytest.raises(RuntimeError, match="no device is visible"):
        runtime._select_backend("cuda")


def test_select_backend_uses_cupy_when_device_present(monkeypatch):
    fake = _fake_cupy(1)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    xp, gpu = runtime._select_backend("auto")
    assert xp is fake and gpu is True


def test_backend_is_fixed_for_the_process(monkeypatch):
    first = runtime.array_backend()
    monkeypatch.setenv("OOPAO_BACKEND", "cuda" if first[1] is False else "cpu")
    with pytest.warns(RuntimeWarning, match="fixed for the process"):
        assert runtime.array_backend() == first


def test_gpu_resident_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("OOPAO_GPU_RESIDENT", "yes")
    with pytest.raises(ValueError):
        runtime.gpu_resident()


# ----------------------------------------------------------------- array helpers (CPU path)

def test_to_numpy_and_backend_of_on_cpu():
    a = np.arange(4.0)
    assert runtime.backend_of(a) is np
    assert runtime.to_numpy(a) is a or np.shares_memory(runtime.to_numpy(a), a)
    assert runtime.to_backend(3.0, np) == 3.0


def test_stack_squeeze():
    assert runtime.stack_squeeze([None, None]) is None
    out = runtime.stack_squeeze([np.ones((2, 2))])
    assert out.shape == (2, 2)
    assert runtime.stack_squeeze([np.ones(3), np.zeros(3)]).shape == (2, 3)


def test_fft_kwargs_on_cpu():
    with mock.patch.object(runtime, "array_backend", return_value=(np, False)):
        assert runtime.fft_kwargs(4) == {"workers": 4}
