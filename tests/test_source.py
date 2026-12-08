"""Source: photometry, flux/magnitude bookkeeping, OPD/phase conversions."""
import numpy as np
import pytest

from OOPAO.Source import Source
from OOPAO.tools.tools import OopaoError

from conftest import quiet


def make(band="V", mag=0.0, **kw):
    with quiet():
        return Source(optBand=band, magnitude=mag, display_properties=False, **kw)


@pytest.mark.parametrize("band, wavelength", [("V", 0.55e-6), ("I", 0.79e-6),
                                              ("H", 1.654e-6), ("K", 2.179e-6)])
def test_photometry_wavelengths(band, wavelength):
    assert make(band).wavelength == pytest.approx(wavelength)


def test_unknown_band_raises():
    with pytest.raises(OopaoError):
        make("NOT_A_BAND")


def test_non_string_band_raises():
    with pytest.raises(OopaoError):
        make(42)


def test_magnitude_zero_gives_zero_point_flux():
    src = make("V", 0)
    assert src.nPhoton == pytest.approx(src.zeroPoint)


def test_five_magnitudes_is_factor_100_in_flux():
    assert make("I", 5).nPhoton / make("I", 10).nPhoton == pytest.approx(100.0)


def test_setting_magnitude_updates_nphoton():
    src = make("H", 5)
    with quiet():
        src.magnitude = 10
    assert src.nPhoton == pytest.approx(src.zeroPoint * 10 ** (-0.4 * 10))


def test_setting_nphoton_updates_magnitude():
    src = make("H", 5)
    with quiet():
        src.nPhoton = src.zeroPoint * 1e-4
    assert src.magnitude == pytest.approx(10.0)


def test_default_is_ngs_on_axis():
    src = make()
    assert src.type == "NGS"
    assert np.isinf(src.altitude)
    assert list(src.coordinates) == [0, 0]


def test_lgs_altitude_is_sodium_weighted():
    na = np.array([[85e3, 90e3, 95e3], [0.25, 0.5, 0.25]])
    src = make("Na", 8, Na_profile=na, fwhm_spot_up=1.0)
    assert src.type == "LGS"
    assert src.altitude == pytest.approx(90e3)


def test_phase_opd_round_trip(tel):
    src = make("H")
    with quiet():
        src * tel
    opd = np.random.RandomState(0).randn(tel.resolution, tel.resolution) * 1e-7
    src.OPD = opd
    np.testing.assert_allclose(src.phase, opd * 2 * np.pi / src.wavelength)
    src.phase = src.phase * 2
    np.testing.assert_allclose(src.OPD, 2 * opd)


def test_coupling_to_telescope_sets_flux_map(tel):
    src = make("I", 8)
    with quiet():
        src * tel
    assert tel.src is src
    assert src.fluxMap.shape == (tel.resolution, tel.resolution)
    # flux is confined to the pupil and totals nPhoton * area * dt
    assert np.all(src.fluxMap[~tel.pupil] == 0)
    expected = src.nPhoton * tel.samplingTime * tel.pixelArea * tel.pixelSize ** 2
    assert src.fluxMap.sum() == pytest.approx(expected, rel=1e-10)


def test_reset_clears_propagation_state(tel):
    src = make()
    with quiet():
        src * tel
    src.reset()
    assert src.OPD is None and src.OPD_no_pupil is None
    assert src.mask == 1


def test_pow_restarts_optical_path(tel):
    src = make()
    with quiet():
        src * tel
        src ** tel
    names = [name for name, _ in src.optical_path]
    assert names.count("telescope") == 1


def test_repr():
    src = make("K", 3)
    text = repr(src)
    assert "Source" in text and "NGS" in text
    assert isinstance(src.prop, dict)


def test_properties_returns_dict():
    assert isinstance(make("K", 3).properties(), dict)
