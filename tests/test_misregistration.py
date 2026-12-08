"""MisRegistration: construction, arithmetic, magnification bookkeeping."""
import numpy as np
import pytest

from OOPAO.MisRegistration import MisRegistration

FIELDS = MisRegistration._FIELDS


def from_dict(**kw):
    d = {f: 0 for f in FIELDS}
    d.update(kw)
    return MisRegistration(d)


def test_default_is_zero():
    m = MisRegistration()
    assert np.all(m.as_array() == 0)


def test_from_dict():
    m = from_dict(rotationAngle=1.5, shiftX=0.1, shiftY=-0.2)
    assert (m.rotationAngle, m.shiftX, m.shiftY) == (1.5, 0.1, -0.2)


def test_copy_constructor_is_independent():
    a = from_dict(shiftX=0.3, magnification=0.01)
    b = MisRegistration(a)
    assert a == b
    b.shiftX = 0
    assert a.shiftX == 0.3


def test_invalid_input_raises():
    with pytest.raises(TypeError):
        MisRegistration([1, 2, 3])


def test_add_and_sub_are_inverse():
    a = from_dict(rotationAngle=1, shiftX=0.1, radialScaling=0.02)
    b = from_dict(rotationAngle=-0.5, shiftY=0.05, tangentialScaling=0.01)
    assert (a + b) - b == a
    np.testing.assert_allclose((a + b).as_array(), a.as_array() + b.as_array())
    assert np.all((a - a).as_array() == 0)


def test_cannot_combine_with_other_types():
    with pytest.raises(TypeError):
        MisRegistration() + 1


def test_magnification_moves_both_scalings():
    m = MisRegistration()
    m.magnification = 0.02
    assert m.radialScaling == pytest.approx(0.02)
    assert m.tangentialScaling == pytest.approx(0.02)
    # idempotent: setting the same value again does not accumulate
    m.magnification = 0.02
    assert m.radialScaling == pytest.approx(0.02)
    m.magnification = 0
    assert m.radialScaling == pytest.approx(0)


def test_dict_magnification_applies_on_top_of_scalings():
    m = from_dict(radialScaling=0.01, magnification=0.02)
    assert m.radialScaling == pytest.approx(0.03)
    assert m.tangentialScaling == pytest.approx(0.02)


def test_equality():
    assert MisRegistration() == MisRegistration()
    assert from_dict(shiftX=1) != MisRegistration()
    assert MisRegistration() != "not a misregistration"


def test_name_encodes_values():
    name = from_dict(rotationAngle=1, shiftX=0.5).misRegName
    assert name.startswith("rot_1.00_sX_0.50_m")
    assert "mR_1.00" in name


def test_repr():
    assert "Misregistration" in repr(MisRegistration())
