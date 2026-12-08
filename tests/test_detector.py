"""Detector: flux conservation, binning, QE, integration, noise reproducibility."""
import numpy as np
import pytest

from OOPAO.Detector import Detector
from OOPAO.tools.tools import OopaoError

from conftest import quiet


def make_cam(**kw):
    kw.setdefault("psf_sampling", 2)
    with quiet():
        return Detector(**kw)


def image(tel, src, cam):
    with quiet():
        src ** tel * cam
    return cam.frame.copy()


def total_flux(tel, src):
    return src.nPhoton * tel.samplingTime * tel.pixelArea * tel.pixelSize ** 2


def test_invalid_sensor():
    with pytest.raises(OopaoError):
        make_cam(sensor="PHOTOGRAPHIC_PLATE")


def test_frame_conserves_photons(tel_ngs):
    tel, ngs = tel_ngs
    frame = image(tel, ngs, make_cam())
    assert frame.sum() == pytest.approx(total_flux(tel, ngs), rel=1e-8)


def test_shannon_sampling_shape(tel_ngs):
    tel, ngs = tel_ngs
    frame = image(tel, ngs, make_cam(psf_sampling=2))
    assert frame.shape == (2 * tel.resolution, 2 * tel.resolution)


@pytest.mark.parametrize("binning", [2, 4])
def test_binning_reduces_size_and_keeps_flux(tel_ngs, binning):
    tel, ngs = tel_ngs
    ref = image(tel, ngs, make_cam())
    binned = image(tel, ngs, make_cam(binning=binning))
    assert binned.shape == (ref.shape[0] // binning, ref.shape[1] // binning)
    assert binned.sum() == pytest.approx(ref.sum(), rel=1e-10)


def test_quantum_efficiency_scales_signal(tel_ngs):
    tel, ngs = tel_ngs
    ref = image(tel, ngs, make_cam())
    half = image(tel, ngs, make_cam(QE=0.5))
    np.testing.assert_allclose(half, 0.5 * ref, rtol=1e-10)


def test_integration_time_accumulates_frames(tel_ngs):
    tel, ngs = tel_ngs
    cam = make_cam(integrationTime=3 * tel.samplingTime)
    sums = [image(tel, ngs, cam).sum() for _ in range(3)]
    assert sums[0] == 0 and sums[1] == 0
    assert sums[2] == pytest.approx(3 * total_flux(tel, ngs), rel=1e-8)


def test_integration_shorter_than_loop_raises(tel_ngs):
    tel, ngs = tel_ngs
    with pytest.raises(OopaoError, match="integration time"):
        image(tel, ngs, make_cam(integrationTime=tel.samplingTime / 10))


def test_photon_noise_is_integer_and_reproducible(tel_ngs):
    tel, ngs = tel_ngs
    cam = make_cam(photonNoise=True)
    cam.random_state_photon_noise = np.random.RandomState(42)
    a = image(tel, ngs, cam)
    cam.random_state_photon_noise = np.random.RandomState(42)
    b = image(tel, ngs, cam)
    cam.random_state_photon_noise = np.random.RandomState(43)
    c = image(tel, ngs, cam)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    np.testing.assert_array_equal(a, np.round(a))
    # Poisson noise keeps the mean flux: relative error ~ 1/sqrt(N)
    n = total_flux(tel, ngs)
    assert abs(a.sum() - n) < 6 * np.sqrt(n)


def test_readout_noise_statistics(tel_ngs):
    tel, ngs = tel_ngs
    ngs_dark = ngs
    with quiet():
        ngs_dark.magnitude = 40  # effectively no light
    cam = make_cam(readoutNoise=5)
    cam.random_state_readout_noise = np.random.RandomState(0)
    frame = image(tel, ngs_dark, cam)
    assert np.std(frame) == pytest.approx(5, rel=0.1)
    assert abs(np.mean(frame)) < 0.5


def test_bits_digitalisation_bounds(tel_ngs):
    tel, ngs = tel_ngs
    frame = image(tel, ngs, make_cam(bits=8, FWC=1000))
    assert frame.max() <= 2 ** 8 - 1
    assert frame.min() >= 0


def test_non_integer_fwc_and_gain_are_accepted():
    cam = make_cam(bits=12, FWC=3.5e4, gain=1.5)
    text = repr(cam)
    assert "35000" in text and "1.5" in text


def test_properties_and_repr():
    cam = make_cam()
    assert isinstance(cam.properties(), dict)
    assert isinstance(repr(cam), str)
