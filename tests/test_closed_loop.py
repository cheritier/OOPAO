"""End-to-end: calibrate a small AO system and check the loop actually corrects."""
import numpy as np
import pytest

from OOPAO.Atmosphere import Atmosphere
from OOPAO.BioEdge import BioEdge
from OOPAO.calibration.InteractionMatrix import InteractionMatrix
from OOPAO.calibration.compute_KL_modal_basis import compute_KL_basis
from OOPAO.DeformableMirror import DeformableMirror
from OOPAO.Pyramid import Pyramid
from OOPAO.ShackHartmann import ShackHartmann
from OOPAO.Source import Source
from OOPAO.Telescope import Telescope

from conftest import quiet

pytestmark = pytest.mark.slow


def run_loop(kind, n_iter=50, gain=0.4, n_modes=40, seed=1):
    with quiet():
        tel = Telescope(resolution=48, diameter=8, samplingTime=1e-3)
        ngs = Source("I", 8, display_properties=False)
        ngs * tel
        dm = DeformableMirror(tel, nSubap=8, print_dm_properties=False)
        if kind == "sh":
            wfs = ShackHartmann(nSubap=8, telescope=tel, lightRatio=0.5)
        elif kind == "pyramid":
            wfs = Pyramid(nSubap=8, telescope=tel, modulation=3, lightRatio=0.5)
        else:  # Bi-O Edge with slopes maps (diverged before the grabQuadrant / slopes fix)
            wfs = BioEdge(nSubap=8, telescope=tel, modulation=3, grey_width=0,
                          lightRatio=0.5, n_pix_separation=4, postProcessing="slopesMaps")
        atm = Atmosphere(tel, r0=0.5, L0=25, windSpeed=[5], fractionalR0=[1.0],
                         windDirection=[0], altitude=[0])
        atm.initializeAtmosphere(tel)
        atm.generateNewPhaseScreen(seed=seed)
        M2C = compute_KL_basis(tel, atm, dm)[:, :n_modes]
        ngs * tel
        calib = InteractionMatrix(ngs, tel, dm, wfs, M2C, stroke=1e-9, nMeasurements=20)
        reconstructor = M2C @ calib.M

        tel + atm
        dm.coefs = 0
        open_loop, closed_loop = [], []
        for _ in range(n_iter):
            atm.update()
            ngs ** atm * tel
            open_loop.append(np.std(ngs.OPD[tel.pupil]))
            ngs ** atm * tel * dm * wfs
            closed_loop.append(np.std(ngs.OPD[tel.pupil]))
            dm.coefs = dm.coefs - gain * reconstructor @ wfs.signal
    return np.array(open_loop), np.array(closed_loop)


@pytest.mark.parametrize("kind", ["sh", "pyramid", "bioedge"])
def test_loop_reduces_residual(kind):
    ol, cl = run_loop(kind)
    # first iteration: DM is flat, so residual == turbulence
    assert cl[0] == pytest.approx(ol[0], rel=1e-10)
    assert np.all(np.isfinite(cl))
    # converged loop at least halves the RMS wavefront error
    assert cl[-20:].mean() < 0.5 * ol[-20:].mean()


def test_loop_is_deterministic():
    a = run_loop("sh", n_iter=10)
    b = run_loop("sh", n_iter=10)
    np.testing.assert_array_equal(a[1], b[1])
