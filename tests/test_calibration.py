"""Calibration: CalibrationVault (SVD inversion), KL basis, InteractionMatrix."""
import numpy as np
import pytest

from OOPAO.calibration.CalibrationVault import CalibrationVault
from OOPAO.calibration.InteractionMatrix import InteractionMatrix
from OOPAO.calibration.compute_KL_modal_basis import compute_KL_basis
from OOPAO.DeformableMirror import DeformableMirror
from OOPAO.ShackHartmann import ShackHartmann

from conftest import quiet


# ----------------------------------------------------------------- CalibrationVault

def test_vault_pseudo_inverse_matches_numpy(rng):
    D = rng.randn(40, 12)
    v = CalibrationVault(D)
    np.testing.assert_allclose(v.M, np.linalg.pinv(D), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(v.D, D, atol=1e-12)
    assert v.cond == pytest.approx(v.s[0] / v.s[-1])


def test_vault_truncation(rng):
    D = rng.randn(40, 12)
    v = CalibrationVault(D, nTrunc=3)
    assert v.Mtrunc.shape == (12, 40)
    assert np.linalg.matrix_rank(v.Mtrunc) == 9
    assert v.cond == pytest.approx(v.s[0] / v.s[-4])
    # the truncated inverse is the pinv of the rank-9 reconstruction
    np.testing.assert_allclose(v.Mtrunc, np.linalg.pinv(v.Dtrunc, rcond=1e-10), rtol=1e-6, atol=1e-10)


def test_vault_without_inversion(rng):
    D = rng.randn(5, 3)
    v = CalibrationVault(D, invert=False)
    assert v.D is D
    assert not hasattr(v, "M")


# ----------------------------------------------------------------- KL basis + interaction matrix

@pytest.fixture(scope="module")
def ao():
    from OOPAO.Atmosphere import Atmosphere
    from OOPAO.Source import Source
    from OOPAO.Telescope import Telescope
    with quiet():
        tel = Telescope(resolution=48, diameter=8, samplingTime=1e-3)
        ngs = Source("I", 8, display_properties=False)
        ngs * tel
        atm = Atmosphere(tel, r0=0.15, L0=25, windSpeed=[10], fractionalR0=[1.0],
                         windDirection=[0], altitude=[0])
        atm.initializeAtmosphere(tel)
        dm = DeformableMirror(tel, nSubap=8, print_dm_properties=False)
        wfs = ShackHartmann(nSubap=8, telescope=tel, lightRatio=0.5)
        M2C = compute_KL_basis(tel, atm, dm)
    return tel, ngs, atm, dm, wfs, M2C


def test_kl_basis_shape(ao):
    _, _, _, dm, _, M2C = ao
    assert M2C.shape[0] == dm.nValidAct
    assert 10 < M2C.shape[1] <= dm.nValidAct


def test_kl_modes_are_orthogonal_in_pupil(ao):
    tel, _, _, dm, _, M2C = ao
    B = (dm.modes @ M2C)[tel.pupilLogical[0]]
    G = B.T @ B
    off = G - np.diag(np.diag(G))
    assert np.abs(off).max() < 1e-8 * np.diag(G).max()


def test_kl_modes_are_piston_free(ao):
    tel, _, _, dm, _, M2C = ao
    B = (dm.modes @ M2C)[tel.pupilLogical[0]]
    rms = B.std(axis=0)
    np.testing.assert_allclose(B.mean(axis=0) / rms, 0, atol=1e-6)


def test_interaction_matrix_shape_and_inverse(ao):
    tel, ngs, _, dm, wfs, M2C = ao
    n = 20
    with quiet():
        ngs * tel
        calib = InteractionMatrix(ngs, tel, dm, wfs, M2C[:, :n], stroke=1e-9, nMeasurements=10)
    assert calib.D.shape == (wfs.nSignal, n)
    np.testing.assert_allclose(calib.M @ calib.D, np.eye(n), atol=1e-6)


def test_interaction_matrix_matches_finite_difference(ao):
    """Column k of D must equal the push-pull response of mode k divided by the stroke."""
    tel, ngs, _, dm, wfs, M2C = ao
    stroke = 1e-9
    with quiet():
        ngs * tel
        calib = InteractionMatrix(ngs, tel, dm, wfs, M2C[:, :5], stroke=stroke, nMeasurements=5)
        k = 3
        dm.coefs = M2C[:, k] * stroke
        ngs ** tel * dm * wfs
        sp = wfs.signal.copy()
        dm.coefs = -M2C[:, k] * stroke
        ngs ** tel * dm * wfs
        sm = wfs.signal.copy()
        dm.coefs = 0
    np.testing.assert_allclose(calib.D[:, k], (sp - sm) / (2 * stroke), rtol=1e-6,
                               atol=1e-6 * np.abs(calib.D[:, k]).max())


def test_interaction_matrix_batching_does_not_matter(ao):
    tel, ngs, _, dm, wfs, M2C = ao
    with quiet():
        ngs * tel
        a = InteractionMatrix(ngs, tel, dm, wfs, M2C[:, :12], stroke=1e-9, nMeasurements=1)
        b = InteractionMatrix(ngs, tel, dm, wfs, M2C[:, :12], stroke=1e-9, nMeasurements=12)
    np.testing.assert_allclose(a.D, b.D, rtol=1e-8, atol=1e-8 * np.abs(a.D).max())


def test_reconstructor_recovers_applied_modes(ao):
    tel, ngs, _, dm, wfs, M2C = ao
    n = 20
    with quiet():
        ngs * tel
        calib = InteractionMatrix(ngs, tel, dm, wfs, M2C[:, :n], stroke=1e-9, nMeasurements=10)
        true = np.random.RandomState(5).randn(n) * 2e-9
        dm.coefs = M2C[:, :n] @ true
        ngs ** tel * dm * wfs
        estimate = calib.M @ wfs.signal
        dm.coefs = 0
    np.testing.assert_allclose(estimate, true, atol=0.01 * np.abs(true).max())
