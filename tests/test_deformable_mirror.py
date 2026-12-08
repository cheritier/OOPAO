"""DeformableMirror: actuator grid, influence functions, linearity, mis-registration."""
import numpy as np
import pytest

from OOPAO.DeformableMirror import DeformableMirror
from OOPAO.MisRegistration import MisRegistration
from OOPAO.tools.tools import OopaoError

from conftest import quiet


def test_fried_geometry_actuator_count(tel_ngs, dm):
    tel, _ = tel_ngs
    # (nSubap+1)^2 Fried grid, minus corners outside the pupil
    assert 0 < dm.nValidAct <= (4 + 1) ** 2
    assert dm.modes.shape == (tel.resolution ** 2, dm.nValidAct)


def test_flat_at_init(dm):
    assert np.all(dm.OPD == 0)


def test_scalar_zero_resets(dm, rng):
    dm.coefs = rng.randn(dm.nValidAct) * 1e-8
    dm.coefs = 0
    assert np.all(dm.OPD == 0)
    assert dm.coefs.shape == (dm.nValidAct,)


def test_opd_is_linear_in_coefs(dm, rng):
    c1 = rng.randn(dm.nValidAct) * 1e-8
    c2 = rng.randn(dm.nValidAct) * 1e-8
    dm.coefs = c1
    o1 = dm.OPD.copy()
    dm.coefs = c2
    o2 = dm.OPD.copy()
    dm.coefs = 2 * c1 - 3 * c2
    np.testing.assert_allclose(dm.OPD, 2 * o1 - 3 * o2, rtol=1e-10, atol=1e-20)


def test_opd_equals_modes_times_coefs(tel_ngs, dm, rng):
    tel, _ = tel_ngs
    c = rng.randn(dm.nValidAct) * 1e-8
    dm.coefs = c
    np.testing.assert_allclose(dm.OPD.ravel(), dm.modes @ c, rtol=1e-10, atol=1e-20)


def test_influence_function_peak_is_normalised(dm):
    # influence functions are normalised to 1 at the actuator location
    peaks = dm.modes.max(axis=0)
    assert np.allclose(peaks, 1, atol=0.1)


def test_2d_coefs_give_a_cube(tel_ngs, dm, rng):
    tel, _ = tel_ngs
    dm.coefs = rng.randn(dm.nValidAct, 3) * 1e-8
    assert dm.OPD.shape == (tel.resolution, tel.resolution, 3)


def test_set_coefs_value(dm):
    dm.coefs = 0
    dm.set_coefs_value([0, 2], [1e-8, -1e-8])
    assert dm.coefs[0] == pytest.approx(1e-8)
    assert dm.coefs[2] == pytest.approx(-1e-8)
    np.testing.assert_allclose(dm.OPD.ravel(), dm.modes @ dm.coefs, atol=1e-20)
    with pytest.raises(OopaoError):
        dm.set_coefs_value([0, 1], [1e-8])


def test_dm_adds_its_opd_to_the_source(tel_ngs, dm, rng):
    tel, ngs = tel_ngs
    dm.coefs = rng.randn(dm.nValidAct) * 1e-8
    with quiet():
        ngs ** tel * dm
    np.testing.assert_allclose(ngs.OPD, dm.OPD * tel.pupil, rtol=1e-10, atol=1e-20)


def test_sign_flips_opd(tel_ngs, rng):
    tel, _ = tel_ngs
    with quiet():
        a = DeformableMirror(tel, nSubap=4, print_dm_properties=False)
        b = DeformableMirror(tel, nSubap=4, sign=-1, print_dm_properties=False)
    c = rng.randn(a.nValidAct) * 1e-8
    a.coefs = c
    b.coefs = c
    np.testing.assert_allclose(b.OPD, -a.OPD, atol=1e-20)


def test_user_defined_modes(tel_ngs):
    tel, _ = tel_ngs
    modes = np.random.RandomState(0).randn(tel.resolution ** 2, 5)
    with quiet():
        dm = DeformableMirror(tel, nSubap=4, modes=modes,
                              coordinates=np.zeros((5, 2)), pitch=1.0,
                              print_dm_properties=False)
    assert dm.nValidAct == 5
    dm.coefs = np.eye(5)[1]
    np.testing.assert_allclose(dm.OPD.ravel(), modes[:, 1])


def test_misregistration_shifts_influence_functions(tel_ngs):
    tel, _ = tel_ngs
    mis = MisRegistration()
    mis.shiftX = tel.pixelSize * 2
    with quiet():
        ref = DeformableMirror(tel, nSubap=4, print_dm_properties=False)
        shifted = DeformableMirror(tel, nSubap=4, misReg=mis, print_dm_properties=False)
    assert shifted.nValidAct == ref.nValidAct
    assert not np.allclose(ref.modes, shifted.modes)
    # same influence functions, only displaced: the total energy is preserved
    np.testing.assert_allclose((shifted.modes ** 2).sum(), (ref.modes ** 2).sum(), rtol=0.05)
