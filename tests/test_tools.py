"""Generic helpers in OOPAO.tools.tools."""
import numpy as np
import pytest

from OOPAO.tools import tools


def test_cart_pol_round_trip():
    x, y = np.array([1.0, -2.0, 0.5]), np.array([0.0, 3.0, -1.5])
    rho, phi = tools.cart2pol(x, y)
    np.testing.assert_allclose(rho, np.hypot(x, y))
    xr, yr = tools.pol2cart(rho, phi)
    np.testing.assert_allclose(xr, x, atol=1e-15)
    np.testing.assert_allclose(yr, y, atol=1e-15)


@pytest.mark.parametrize("n, expected", [(3, 4), (4, 4), (5, 8), (17, 32), (1024, 1024)])
def test_find_next_power_of_2(n, expected):
    assert tools.findNextPowerOf2(n) == expected


def test_zero_pad_array_centres_input():
    a = np.arange(16.0).reshape(4, 4)
    out = tools.zero_pad_array(a, 3)
    assert out.shape == (10, 10)
    assert out.dtype == a.dtype
    np.testing.assert_array_equal(out[3:7, 3:7], a)
    assert out.sum() == a.sum()


def test_zero_pad_array_rejects_non_2d():
    with pytest.raises(ValueError):
        tools.zero_pad_array(np.zeros(4), 2)


def test_crop_2d_and_3d():
    a = np.arange(64.0).reshape(8, 8)
    np.testing.assert_array_equal(tools.crop(a, 4, axis=0), a[2:6, 2:6])
    cube = np.random.RandomState(0).rand(8, 8, 3)
    np.testing.assert_array_equal(tools.crop(cube, 4, axis=2), cube[2:6, 2:6, :])
    cube0 = np.moveaxis(cube, 2, 0)
    np.testing.assert_array_equal(tools.crop(cube0, 4, axis=0), cube0[:, 2:6, 2:6])


def test_bsxfun_minus():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0])
    np.testing.assert_array_equal(tools.bsxfunMinus(a, b), a[:, None] - b[None, :])


def test_reshape_2d():
    cube = np.random.RandomState(0).rand(4, 4, 3)
    flat = tools.reshape_2D(cube)
    assert flat.shape == (16, 3)
    np.testing.assert_array_equal(flat[:, 1], cube[:, :, 1].ravel())


def test_fits_round_trip(tmp_path):
    data = np.random.RandomState(0).rand(5, 7)
    path = tmp_path / "x.fits"
    tools.write_fits(data, str(path), header_name="test")
    np.testing.assert_array_equal(tools.read_fits(str(path)), data)


def test_create_folder(tmp_path, capsys):
    target = tmp_path / "a" / "b"
    tools.createFolder(str(target) + "/")
    assert target.is_dir()
