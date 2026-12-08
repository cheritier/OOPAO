"""Zernike: Noll indexing, normalisation and orthogonality on the pupil."""
import numpy as np
import pytest

from OOPAO.Telescope import Telescope
from OOPAO.Zernike import Zernike

from conftest import quiet


@pytest.fixture(scope="module")
def zern():
    with quiet():
        tel = Telescope(resolution=64, diameter=8)
    Z = Zernike(tel, 15)
    Z.computeZernike(tel)
    return tel, Z


@pytest.mark.parametrize("j, nm", [(1, [0, 0]), (2, [1, 1]), (3, [1, -1]), (4, [2, 0]),
                                   (5, [2, -2]), (6, [2, 2]), (11, [4, 0])])
def test_noll_index(j, nm):
    assert Zernike.zernIndex(None, j) == nm


def test_shapes(zern):
    tel, Z = zern
    assert Z.modes.shape == (tel.pixelArea, 15)
    assert Z.modesFullRes.shape == (tel.resolution, tel.resolution, 15)


def test_zero_mean_unit_rms(zern):
    _, Z = zern
    np.testing.assert_allclose(Z.modes.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.modes.std(axis=0), 1, rtol=1e-10)


def test_near_orthonormal_on_sampled_pupil(zern):
    _, Z = zern
    gram = Z.modes.T @ Z.modes / Z.modes.shape[0]
    np.testing.assert_allclose(gram, np.eye(15), atol=0.05)


def test_zero_outside_pupil(zern):
    tel, Z = zern
    assert np.all(Z.modesFullRes[~tel.pupil] == 0)


def test_tip_tilt_are_linear_ramps(zern):
    tel, Z = zern
    for k in (0, 1):
        m = Z.modesFullRes[:, :, k]
        x, y = np.nonzero(tel.pupil)
        A = np.c_[x, y, np.ones_like(x)]
        coef, res, *_ = np.linalg.lstsq(A, m[tel.pupil], rcond=None)
        assert np.sqrt(res[0] / len(x)) < 1e-10


def test_defocus_is_rotationally_symmetric(zern):
    _, Z = zern
    d = Z.modesFullRes[:, :, 2]
    np.testing.assert_allclose(d, d.T, atol=1e-10)
    np.testing.assert_allclose(d, d[::-1, :], atol=1e-10)


def test_mode_names():
    Z = Zernike.__new__(Zernike)
    assert Z.modeName(0) == "Tip"
    assert Z.modeName(2) == "Defocus"
    assert Z.modeName(-1) == "Incorrent index!"  # sic, matches the library
    assert Z.modeName(50) == ("Z", 52)
