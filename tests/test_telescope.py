"""Telescope: pupil geometry, OPD handling and PSF computation."""
import numpy as np
import pytest

from OOPAO.OPD_map import OPD_map
from OOPAO.Source import Source
from OOPAO.Telescope import Telescope

from conftest import quiet


def make_tel(**kw):
    kw.setdefault("resolution", 64)
    kw.setdefault("diameter", 8)
    with quiet():
        return Telescope(**kw)


def couple(tel, band="H", mag=5):
    with quiet():
        src = Source(band, mag, display_properties=False)
        src * tel
    return src


def test_basic_geometry():
    tel = make_tel(resolution=64, diameter=8)
    assert tel.pupil.shape == (64, 64)
    assert tel.pupil.dtype == bool
    assert tel.pixelSize == pytest.approx(8 / 64)
    # filled disc: area close to pi R^2 (in pixels)
    assert tel.pixelArea == pytest.approx(np.pi * 32 ** 2, rel=0.03)
    assert tel.pixelArea == tel.pupil.sum()
    assert len(tel.pupilLogical[0]) == tel.pixelArea


def test_pupil_is_symmetric():
    tel = make_tel()
    np.testing.assert_array_equal(tel.pupil, tel.pupil[::-1, :])
    np.testing.assert_array_equal(tel.pupil, tel.pupil[:, ::-1])
    np.testing.assert_array_equal(tel.pupil, tel.pupil.T)


def test_central_obstruction_removes_area():
    full = make_tel()
    obs = make_tel(centralObstruction=0.3)
    expected = full.pixelArea * (1 - 0.3 ** 2)
    assert obs.pixelArea == pytest.approx(expected, rel=0.05)
    c = obs.resolution // 2
    assert not obs.pupil[c, c]


def test_spiders_reduce_pupil_area():
    tel = make_tel()
    before = tel.pixelArea
    with quiet():
        tel.apply_spiders(angle=[0, 90, 180, 270], thickness_spider=0.2)
    assert tel.pixelArea < before
    # spiders only remove pixels
    assert not np.any(tel.pupil & ~tel.initial_pupil)


def test_user_defined_pupil():
    pupil = np.zeros((32, 32), dtype=bool)
    pupil[8:24, 8:24] = True
    tel = make_tel(resolution=32, diameter=4, pupil=pupil)
    np.testing.assert_array_equal(tel.pupil, pupil)
    assert tel.pixelArea == 256


def test_flat_wavefront_psf_is_centred_and_symmetric():
    tel = make_tel(resolution=32, diameter=4)
    couple(tel)
    with quiet():
        tel.computePSF(zeroPaddingFactor=4)
    psf = tel.PSF
    assert psf.shape == (128, 128)
    # the PSF is centred between the four central pixels (half-pixel convention)
    peak = np.unravel_index(np.argmax(psf), psf.shape)
    assert all(p in (63, 64) for p in peak)
    np.testing.assert_allclose(psf, psf[::-1, ::-1], atol=psf.max() * 1e-10)
    np.testing.assert_allclose(psf, psf.T, atol=psf.max() * 1e-10)


def test_psf_field_of_view_matches_padding():
    tel = make_tel(resolution=32, diameter=4)
    src = couple(tel)
    with quiet():
        tel.computePSF(zeroPaddingFactor=4)
    fov = tel.xPSF_arcsec[1] - tel.xPSF_arcsec[0]
    # FoV = N_pix_psf * lambda / (zpf * D) = resolution * lambda / D
    expected = 32 * src.wavelength / 4 * 206264.806
    assert fov == pytest.approx(expected, rel=1e-3)


def test_aberration_lowers_psf_peak():
    tel = make_tel(resolution=32, diameter=4)
    src = couple(tel)
    with quiet():
        tel.computePSF(zeroPaddingFactor=2)
    peak_ref = tel.PSF.max()
    opd = np.random.RandomState(1).randn(32, 32) * 100e-9
    with quiet():
        src ** tel * OPD_map(opd)
        tel.computePSF(zeroPaddingFactor=2)
    assert tel.PSF.max() < 0.95 * peak_ref


def test_opd_map_is_added_inside_pupil():
    tel = make_tel(resolution=32, diameter=4)
    src = couple(tel)
    opd = np.full((32, 32), 50e-9)
    with quiet():
        src ** tel * OPD_map(opd)
    np.testing.assert_allclose(src.OPD[tel.pupil], 50e-9)
    np.testing.assert_allclose(src.OPD[~tel.pupil], 0)
    assert [name for name, _ in src.optical_path][-1] == "OPD_map"


def test_properties_and_repr():
    tel = make_tel()
    assert isinstance(tel.properties(), dict)
    assert isinstance(repr(tel), str)
