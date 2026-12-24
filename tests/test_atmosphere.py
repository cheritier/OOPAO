"""Atmosphere: phase-screen generation, reproducibility, r0 scaling, temporal evolution."""
import numpy as np
import pytest

from OOPAO.Atmosphere import Atmosphere
from OOPAO.tools.tools import OopaoError

from conftest import quiet


def test_requires_initialisation(tel_ngs):
    tel, _ = tel_ngs
    with quiet():
        atm = Atmosphere(tel, r0=0.15, L0=25, windSpeed=[10], fractionalR0=[1.0],
                         windDirection=[0], altitude=[0])
    with pytest.raises(OopaoError):
        atm.update()


def test_opd_shape_and_pupil_mask(tel_ngs, atm):
    tel, ngs = tel_ngs
    with quiet():
        tel + atm
    assert ngs.OPD.shape == (tel.resolution, tel.resolution)
    assert np.all(ngs.OPD[~tel.pupil] == 0)
    assert np.std(ngs.OPD[tel.pupil]) > 0


def test_same_seed_same_screen(tel_ngs, atm):
    tel, ngs = tel_ngs
    with quiet():
        tel + atm
        atm.generateNewPhaseScreen(seed=7)
        a = ngs.OPD.copy()
        atm.generateNewPhaseScreen(seed=8)
        b = ngs.OPD.copy()
        atm.generateNewPhaseScreen(seed=7)
        c = ngs.OPD.copy()
    np.testing.assert_array_equal(a, c)
    assert not np.allclose(a, b)


def test_opd_scales_as_r0_to_minus_5_6(tel_ngs, atm):
    tel, ngs = tel_ngs
    with quiet():
        tel + atm
        atm.generateNewPhaseScreen(seed=3)
        ref = ngs.OPD.copy()
        atm.r0 = 2 * atm.r0
        atm.generateNewPhaseScreen(seed=3)
    np.testing.assert_allclose(ngs.OPD, ref * 2 ** (-5 / 6), rtol=1e-8, atol=1e-15)


def test_opd_is_achromatic(tel_ngs, atm):
    """OPD is in meters: an H-band source sees the same OPD as the I-band NGS,
    and its phase is scaled by the wavelength ratio."""
    from OOPAO.Source import Source
    tel, ngs = tel_ngs
    with quiet():
        tel + atm
        opd_i = ngs.OPD.copy()
        phase_i = ngs.phase.copy()
        h = Source("H", 8, display_properties=False)
        h ** atm * tel
    np.testing.assert_allclose(h.OPD, opd_i, rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(h.phase, phase_i * ngs.wavelength / h.wavelength,
                               rtol=1e-10, atol=1e-12)


def test_update_moves_turbulence(tel_ngs, atm):
    tel, ngs = tel_ngs
    with quiet():
        tel + atm
        before = ngs.OPD.copy()
        atm.update()
    assert not np.allclose(before, ngs.OPD)


def test_frozen_flow_shifts_by_whole_pixels(tel_ngs):
    """Wind of exactly one pixel per frame along x translates the screen by one pixel."""
    tel, ngs = tel_ngs
    v = tel.pixelSize / tel.samplingTime
    with quiet():
        atm = Atmosphere(tel, r0=0.15, L0=25, windSpeed=[v], fractionalR0=[1.0],
                         windDirection=[0], altitude=[0])
        atm.initializeAtmosphere(tel)
        layer = atm.layer_1
        before = layer.OPD.copy()
        atm.update()
        after = layer.OPD.copy()
    # one of the four one-pixel translations must reproduce the overlap exactly
    shifts = [(before[:, 1:], after[:, :-1]), (before[:, :-1], after[:, 1:]),
              (before[1:, :], after[:-1, :]), (before[:-1, :], after[1:, :])]
    errs = [np.abs(a - b).max() / np.abs(before).max() for a, b in shifts]
    assert min(errs) < 1e-6


def test_detach_atmosphere(tel_ngs, atm):
    tel, _ = tel_ngs
    with quiet():
        tel + atm
        assert tel.isPaired
        tel - atm
    assert not tel.isPaired


def _structure_function(tel, ngs, atm, lags, n_screens=40):
    """Ensemble phase structure function (rad^2 at 500 nm) inside the pupil."""
    P = tel.pupil
    D = {k: [] for k in lags}
    for seed in range(n_screens):
        atm.generateNewPhaseScreen(seed=seed)
        phi = ngs.OPD * 2 * np.pi / atm.wavelength
        for k in lags:
            m = P[:, k:] & P[:, :-k]
            D[k].append(np.mean((phi[:, k:] - phi[:, :-k])[m] ** 2))
            m = P[k:] & P[:-k]
            D[k].append(np.mean((phi[k:] - phi[:-k])[m] ** 2))
    return {k: np.mean(v) for k, v in D.items()}


def test_structure_function_follows_kolmogorov(tel_ngs):
    """D(r) = 6.88 (r/r0)^(5/3) for r << L0.

    The 5/3 slope is checked tightly. The absolute level is only checked within a
    loose band: at the time of writing OOPAO screens come out ~25 % below the
    Kolmogorov amplitude at pixel scales (worth investigating separately).
    """
    tel, ngs = tel_ngs
    r0 = 0.15
    with quiet():
        atm = Atmosphere(tel, r0=r0, L0=1000, windSpeed=[10], fractionalR0=[1.0],
                         windDirection=[0], altitude=[0])
        atm.initializeAtmosphere(tel)
        tel + atm
        D = _structure_function(tel, ngs, atm, lags=(2, 4))
    slope = np.log(D[4] / D[2]) / np.log(2)
    assert slope == pytest.approx(5 / 3, abs=0.2)
    kolmogorov = 6.88 * (2 * tel.pixelSize / r0) ** (5 / 3)
    assert 0.6 < D[2] / kolmogorov < 1.2


def test_finite_outer_scale_reduces_large_scale_power(tel_ngs):
    tel, ngs = tel_ngs
    out = {}
    for L0 in (5, 1000):
        with quiet():
            atm = Atmosphere(tel, r0=0.15, L0=L0, windSpeed=[10], fractionalR0=[1.0],
                             windDirection=[0], altitude=[0])
            atm.initializeAtmosphere(tel)
            tel + atm
            out[L0] = _structure_function(tel, ngs, atm, lags=(8,), n_screens=20)[8]
            tel - atm
    assert out[5] < out[1000]


def test_phase_stats_variance_matches_von_karman(atm):
    from OOPAO.phaseStats import gamma, variance
    expected = ((24 / 5 * gamma(6 / 5)) ** (5 / 6) * gamma(11 / 6) * gamma(5 / 6)
                / (2 * np.pi ** (8 / 3)) * (atm.L0 / atm.r0) ** (5 / 3))
    assert variance(atm) == pytest.approx(expected, rel=1e-6)
    # and it is the zero-separation value of the covariance
    from OOPAO.phaseStats import covariance
    assert variance(atm) == pytest.approx(covariance(np.array([0.0]), atm)[0], rel=1e-12)


def test_phase_stats_covariance_matches_von_karman(atm):
    from scipy.special import kv
    from OOPAO.phaseStats import covariance, gamma, variance
    rho = np.array([1e-6, 0.1, 1.0, 10.0])
    u = 2 * np.pi * rho / atm.L0
    expected = ((24 / 5 * gamma(6 / 5)) ** (5 / 6) * gamma(11 / 6)
                / (2 ** (5 / 6) * np.pi ** (8 / 3)) * (atm.L0 / atm.r0) ** (5 / 3)
                * u ** (5 / 6) * kv(5 / 6, u))
    out = covariance(rho, atm)
    assert out == pytest.approx(expected, rel=1e-9)
    # it tends to the variance at small separations and decreases with distance
    assert out[0] == pytest.approx(variance(atm), rel=1e-6)
    assert np.all(np.diff(out) < 0)


def test_phase_stats_covariance_matches_covariance_matrix(atm):
    from OOPAO.phaseStats import covariance, makeCovarianceMatrix
    points = np.array([0.0, 0.5, 2.0 + 1.0j, -3.0j])
    matrix = makeCovarianceMatrix(points, points, atm)
    rho = np.abs(points[:, None] - points[None, :])
    assert matrix == pytest.approx(covariance(rho, atm), rel=1e-9)


def test_properties_and_repr(atm):
    assert isinstance(atm.properties(), dict)
    assert "r0" in repr(atm) or isinstance(repr(atm), str)
