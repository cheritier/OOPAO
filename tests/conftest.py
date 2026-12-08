"""Shared fixtures for the OOPAO test suite.

The backend is pinned to the CPU and float64 *before* OOPAO is imported, because
OOPAO fixes its array backend at first use (see OOPAO/runtime.py). Tests that
need another backend or precision run their model in a subprocess.

Systems are kept tiny (32-64 px pupils, 4-8 subapertures) so the whole suite runs
in well under a minute on a laptop. Tests marked ``slow`` run short closed loops.
"""
import contextlib
import io
import os
import sys
from pathlib import Path

# Test the checkout this file lives in, whether or not OOPAO is pip-installed
# (plain `pytest` only puts tests/ on sys.path, not the repository root).
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("OOPAO_BACKEND", "cpu")
os.environ.setdefault("OOPAO_PRECISION", "64")
os.environ.setdefault("OOPAO_GPU_RESIDENT", "0")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: closed-loop / end-to-end tests (deselect with -m 'not slow')")
    # Keep OOPAO free of these NumPy deprecations (np.math was removed in NumPy 2,
    # np.matrix is slated for removal). Narrow message filters so that deprecations
    # coming from other packages in the user's environment do not fail the suite.
    config.addinivalue_line("filterwarnings", "error:.*np\\.math.*:DeprecationWarning")
    config.addinivalue_line("filterwarnings", "error:the matrix subclass is not the recommended way:PendingDeprecationWarning")


@contextlib.contextmanager
def quiet():
    """OOPAO prints property tables on every object creation; silence them."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@pytest.fixture
def tel():
    from OOPAO.Telescope import Telescope
    with quiet():
        return Telescope(resolution=32, diameter=4, samplingTime=1e-3)


@pytest.fixture
def ngs():
    from OOPAO.Source import Source
    with quiet():
        return Source(optBand="I", magnitude=8, display_properties=False)


@pytest.fixture
def tel_ngs(tel, ngs):
    with quiet():
        ngs * tel
    return tel, ngs


@pytest.fixture
def atm(tel_ngs):
    from OOPAO.Atmosphere import Atmosphere
    tel, _ = tel_ngs
    with quiet():
        a = Atmosphere(telescope=tel, r0=0.15, L0=25, windSpeed=[10],
                       fractionalR0=[1.0], windDirection=[0], altitude=[0])
        a.initializeAtmosphere(tel)
    return a


@pytest.fixture
def dm(tel_ngs):
    from OOPAO.DeformableMirror import DeformableMirror
    tel, _ = tel_ngs
    with quiet():
        return DeformableMirror(telescope=tel, nSubap=4, print_dm_properties=False)


@pytest.fixture
def rng():
    return np.random.RandomState(1234)
