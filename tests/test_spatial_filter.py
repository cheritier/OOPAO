"""SpatialFilter: size of the masks, centring on the PSF, use with the Pyramid."""
import numpy as np
import pytest
from scipy.special import j0, j1

from OOPAO.OPD_map import OPD_map
from OOPAO.Pyramid import Pyramid
from OOPAO.Source import Source
from OOPAO.SpatialFilter import SpatialFilter
from OOPAO.Telescope import Telescope

from conftest import quiet


@pytest.fixture(scope="module")
def tel_src():
    with quiet():
        tel = Telescope(resolution=64, diameter=4)
        src = Source("I", 8, display_properties=False)
        src * tel
    return tel, src


def make_sf(tel, shape, diameter, zpf=8, **kw):
    with quiet():
        sf = SpatialFilter(tel, shape, diameter, zeroPaddingFactor=zpf)
        if kw:
            sf.set_spatial_filter(zpf, **kw)
    return sf


def energy_in_mask(tel, sf, phase=None, centred_on_4_pixels=False):
    """Fraction of the PSF energy transmitted by the mask (Parseval in the focal plane)."""
    N, n = sf.resolution, tel.resolution
    e = (N - n) // 2
    field = np.zeros((N, N), complex)
    field[e:e + n, e:e + n] = tel.pupil * np.exp(1j * (0 if phase is None else phase))
    I = np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2
    return (I * np.abs(sf.mask) ** 2).sum() / I.sum()


@pytest.mark.parametrize("diameter", [2, 4, 6])
def test_circular_diameter_matches_airy_encircled_energy(tel_src, diameter):
    """A circular filter of diameter d lambda/D transmits the Airy energy within radius d/2."""
    tel, _ = tel_src
    sf = make_sf(tel, "circular", diameter)
    r = np.pi * diameter / 2
    assert energy_in_mask(tel, sf) == pytest.approx(1 - j0(r) ** 2 - j1(r) ** 2, abs=3e-3)


def test_square_full_width(tel_src):
    tel, _ = tel_src
    zpf, d = 8, 4
    sf = make_sf(tel, "square", d, zpf=zpf)
    row = np.abs(sf.mask[sf.center]) > 0
    # pixels whose centre lies within +-d/2 lambda/D of the PSF centre
    assert row.sum() == d * zpf + 1


def test_foucault_transmits_half_plane(tel_src):
    tel, _ = tel_src
    sf = make_sf(tel, "foucault", 1)
    open_rows = np.abs(sf.mask).sum(axis=1) > 0
    assert open_rows[:sf.center].all() and not open_rows[sf.center:].any()


def test_invalid_shape(tel_src):
    tel, _ = tel_src
    with pytest.raises(ValueError, match="circular"):
        make_sf(tel, "hexagonal", 4)


@pytest.mark.parametrize("shape", ["circular", "square"])
def test_standalone_filter_is_centred_on_the_psf(tel_src, shape):
    """src*tel*sf: opposite tilts must lose the same amount of light."""
    tel, src = tel_src
    sf = make_sf(tel, shape, 4, zpf=4)
    y, x = np.mgrid[0:64, 0:64] - 31.5

    def transmitted(opd):
        with quiet():
            src ** tel * OPD_map(opd) * sf
        return float(np.sum(np.asarray(src.amplitude_filtered) ** 2))

    for ramp in (x, y):
        t = ramp / 64 * src.wavelength  # 1 lambda/D tilt
        assert transmitted(t) == pytest.approx(transmitted(-t), rel=1e-6)


@pytest.mark.parametrize("psf_centering", [True, False])
def test_filter_centred_in_the_pyramid_focal_plane(tel_src, psf_centering):
    tel, _ = tel_src
    with quiet():
        wfs = Pyramid(nSubap=16, telescope=tel, modulation=0, lightRatio=0,
                      psfCentering=psf_centering, n_pix_separation=2, n_pix_edge=1)
        sf = SpatialFilter(tel, "circular", 4)
        sf.set_spatial_filter(wfs.zeroPaddingFactor, psf_centering=wfs.psfCentering)
    N = wfs.mask.shape[-1]
    assert sf.mask.shape == (N, N)
    c0 = (N - 64) // 2
    y, x = np.mgrid[0:64, 0:64] - 31.5

    def transmitted(t, ramp):
        sup = np.zeros((N, N), complex)
        sup[c0:c0 + 64, c0:c0 + 64] = tel.pupil * np.exp(2j * np.pi * t * ramp / 64)
        ft = (np.fft.fft2(sup * np.asarray(wfs.phasor)) if psf_centering
              else np.fft.fftshift(np.fft.fft2(sup)))
        I = np.abs(ft) ** 2
        return (I * np.abs(sf.mask) ** 2).sum() / I.sum()

    for ramp in (x, y):
        assert transmitted(1, ramp) == pytest.approx(transmitted(-1, ramp), rel=1e-9)


def test_pyramid_with_spatial_filter_runs(tel_src):
    tel, src = tel_src
    with quiet():
        wfs = Pyramid(nSubap=16, telescope=tel, modulation=3, lightRatio=0.1)
        sf = SpatialFilter(tel, "circular", 8)
        sf.set_spatial_filter(wfs.zeroPaddingFactor, psf_centering=wfs.psfCentering)
        wfs.spatialFilter = sf.mask
        src ** tel * wfs
    assert np.abs(wfs.signal).max() < 1e-10
