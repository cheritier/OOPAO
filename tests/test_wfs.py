"""Wavefront sensors: Shack-Hartmann, Pyramid and BioEdge share the same contract.

* a flat wavefront gives (numerically) zero signal after calibration,
* the signal is (close to) linear and odd in a small aberration,
* a tip/tilt shows up in one half of the slope vector only.
"""
import numpy as np
import pytest

from OOPAO.OPD_map import OPD_map
from OOPAO.Pyramid import Pyramid
from OOPAO.ShackHartmann import ShackHartmann
from OOPAO.Source import Source
from OOPAO.Telescope import Telescope
from OOPAO.Zernike import Zernike

from conftest import quiet

N_SUBAP = 8


@pytest.fixture(scope="module")
def system():
    with quiet():
        tel = Telescope(resolution=6 * N_SUBAP, diameter=8, samplingTime=1e-3)
        src = Source("I", 8, display_properties=False)
        src * tel
        Z = Zernike(tel, 6)
        Z.computeZernike(tel)
    return tel, src, Z


def make_wfs(kind, tel):
    with quiet():
        if kind == "sh":
            return ShackHartmann(nSubap=N_SUBAP, telescope=tel, lightRatio=0.5)
        if kind == "sh_geo":
            return ShackHartmann(nSubap=N_SUBAP, telescope=tel, lightRatio=0.5, is_geometric=True)
        if kind == "pyramid":
            return Pyramid(nSubap=N_SUBAP, telescope=tel, modulation=3, lightRatio=0.5)
        if kind == "bioedge":
            from OOPAO.BioEdge import BioEdge
            return BioEdge(nSubap=N_SUBAP, telescope=tel, modulation=3, grey_width=0,
                           lightRatio=0.5, n_pix_separation=4)
    raise ValueError(kind)


def measure(tel, src, wfs, opd=None):
    with quiet():
        if opd is None:
            src ** tel * wfs
        else:
            src ** tel * OPD_map(opd) * wfs
    return np.array(wfs.signal, dtype=float).copy()


KINDS = ["sh", "sh_geo", "pyramid", "bioedge"]


@pytest.fixture(scope="module", params=KINDS)
def wfs(request, system):
    tel, _, _ = system
    return request.param, make_wfs(request.param, tel)


def test_flat_wavefront_gives_zero_signal(system, wfs):
    tel, src, _ = system
    _, w = wfs
    s = measure(tel, src, w)
    assert s.shape == (w.nSignal,)
    assert np.abs(s).max() < 1e-8


def test_signal_is_odd(system, wfs):
    tel, src, Z = system
    kind, w = wfs
    aberration = Z.modesFullRes[:, :, 2] * 10e-9  # defocus, 10 nm RMS
    sp = measure(tel, src, w, aberration)
    sm = measure(tel, src, w, -aberration)
    assert np.linalg.norm(sp) > 0
    # SH is exactly odd; Fourier-filtering sensors are only approximately so
    tol = 1e-8 if kind.startswith("sh") else 0.1
    assert np.linalg.norm(sp + sm) / np.linalg.norm(sp) < tol


def test_signal_is_linear_for_small_aberrations(system, wfs):
    tel, src, Z = system
    _, w = wfs
    aberration = Z.modesFullRes[:, :, 3] * 5e-9
    s1 = measure(tel, src, w, aberration)
    s2 = measure(tel, src, w, 2 * aberration)
    assert np.linalg.norm(s2 - 2 * s1) / np.linalg.norm(2 * s1) < 0.05


def test_tip_appears_in_one_slope_direction(system, wfs):
    tel, src, Z = system
    _, w = wfs
    s = measure(tel, src, w, Z.modesFullRes[:, :, 0] * 20e-9)
    h = len(s) // 2
    a, b = np.linalg.norm(s[:h]), np.linalg.norm(s[h:])
    assert max(a, b) > 3 * min(a, b)


def test_tip_and_tilt_are_orthogonal_in_signal_space(system, wfs):
    tel, src, Z = system
    _, w = wfs
    s_tip = measure(tel, src, w, Z.modesFullRes[:, :, 0] * 20e-9)
    s_tilt = measure(tel, src, w, Z.modesFullRes[:, :, 1] * 20e-9)
    cos = s_tip @ s_tilt / (np.linalg.norm(s_tip) * np.linalg.norm(s_tilt))
    assert abs(cos) < 0.2


# ----------------------------------------------------------------- Shack-Hartmann specifics

def test_sh_valid_subapertures(system):
    tel, src, _ = system
    sh = make_wfs("sh", tel)
    assert 0 < sh.nValidSubaperture <= N_SUBAP ** 2
    assert sh.nSignal == 2 * sh.nValidSubaperture


def test_sh_default_is_linear(system):
    """Default SH (no CoG threshold) is linear for calibration-sized aberrations."""
    tel, src, Z = system
    sh = make_wfs("sh", tel)
    mode = Z.modesFullRes[:, :, 4] * 1e-9  # astigmatism: worst case with a threshold
    ref = measure(tel, src, sh, mode)
    for a in np.linspace(0.5, 10, 20):
        s = measure(tel, src, sh, a * mode)
        assert np.linalg.norm(s - a * ref) / np.linalg.norm(s) < 1e-3


def test_sh_cog_threshold_breaks_small_signal_linearity(system):
    """Documents why the default is 0: a 1 % threshold makes edge subapertures jump."""
    tel, src, Z = system
    with quiet():
        sh = ShackHartmann(nSubap=N_SUBAP, telescope=tel, lightRatio=0.5, threshold_cog=0.01)
    mode = Z.modesFullRes[:, :, 4] * 1e-9
    ref = measure(tel, src, sh, mode)
    worst = max(np.linalg.norm(measure(tel, src, sh, a * mode) - a * ref) /
                np.linalg.norm(measure(tel, src, sh, a * mode))
                for a in np.linspace(0.5, 10, 20))
    assert worst > 0.5


def test_sh_geometric_agrees_with_diffractive(system):
    tel, src, Z = system
    diff = make_wfs("sh", tel)
    geo = make_wfs("sh_geo", tel)
    opd = Z.modesFullRes[:, :, 3] * 10e-9
    a = measure(tel, src, diff, opd)
    b = measure(tel, src, geo, opd)
    assert np.corrcoef(a, b)[0, 1] > 0.98


def test_sh_lower_light_ratio_keeps_more_subapertures(system):
    tel, _, _ = system
    with quiet():
        strict = ShackHartmann(nSubap=N_SUBAP, telescope=tel, lightRatio=0.9)
        loose = ShackHartmann(nSubap=N_SUBAP, telescope=tel, lightRatio=0.1)
    assert loose.nValidSubaperture >= strict.nValidSubaperture


# ----------------------------------------------------------------- Pyramid specifics

def test_pyramid_modulation_reduces_tip_gain(system):
    """A larger modulation radius widens the linear range and lowers the optical gain."""
    tel, src, Z = system
    with quiet():
        p_small = Pyramid(nSubap=N_SUBAP, telescope=tel, modulation=2, lightRatio=0.5)
        p_large = Pyramid(nSubap=N_SUBAP, telescope=tel, modulation=6, lightRatio=0.5)
    tip = Z.modesFullRes[:, :, 0] * 5e-9
    g_small = np.linalg.norm(measure(tel, src, p_small, tip))
    g_large = np.linalg.norm(measure(tel, src, p_large, tip))
    assert g_large < g_small


def test_pyramid_camera_frame_conserves_flux(system):
    tel, src, _ = system
    p = make_wfs("pyramid", tel)
    measure(tel, src, p)
    flux = src.nPhoton * tel.samplingTime * tel.pixelArea * tel.pixelSize ** 2
    assert p.cam.frame.sum() == pytest.approx(flux, rel=0.02)
