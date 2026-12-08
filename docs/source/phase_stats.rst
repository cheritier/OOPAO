Phase Statistics
================

.. currentmodule:: OOPAO.phaseStats

Overview
--------

The ``phaseStats`` module provides functions for computing Von Kármán atmospheric phase statistics — variance, covariance, covariance matrices and power spectral density — and FFT phase screens, used by :class:`~OOPAO.Atmosphere.Atmosphere` to generate and extend its phase screens. All quantities are at the wavelength of ``atm.r0`` (500 nm).

Selected API reference
----------------------

.. function:: variance(atm)

   Compute the total Von Kármán phase variance from an atmosphere object (equal to ``covariance(0, atm)``).

   :param atm: Atmosphere object.
   :type atm: Atmosphere
   :returns: Phase variance in rad² (at 500 nm).
   :rtype: float

.. function:: covariance(rho, atm)

   Compute the Von Kármán phase covariance at baseline ``rho``.

   :param rho: Separation array in metres.
   :type rho: numpy.ndarray
   :param atm: Atmosphere object.
   :type atm: Atmosphere
   :returns: Phase covariance values in rad².
   :rtype: numpy.ndarray

.. function:: spectrum(f, atm)

   Von Kármán phase power spectral density at spatial frequency ``f``.

   :param f: Spatial frequencies in m⁻¹.
   :type f: numpy.ndarray
   :param atm: Atmosphere object.
   :type atm: Atmosphere
   :returns: PSD in rad² m².
   :rtype: numpy.ndarray

.. function:: ft_phase_screen(atm, N, delta, l0=1e-10, seed=None, return_PSD=False, backend=np)

   Generate a single Fourier-transform phase screen with Von Kármán statistics (``r0`` and ``L0`` taken from ``atm``).
   ``ft_sh_phase_screen(atm, resolution, pixel_size, ...)`` has the same interface and adds sub-harmonics to restore the low frequencies.

   :param atm: Atmosphere object providing ``r0`` and ``L0``.
   :type atm: Atmosphere
   :param N: Screen size in pixels.
   :type N: int
   :param delta: Pixel scale in metres per pixel.
   :type delta: float
   :param l0: Inner scale in metres. Default ``1e-10``.
   :type l0: float
   :param seed: Random seed. Default ``None``.
   :type seed: int or None
   :param return_PSD: Also return the PSD used to draw the screen. Default ``False``.
   :type return_PSD: bool
   :param backend: Array module (``numpy`` or ``cupy``) of the returned screen. Default ``numpy``.
   :returns: 2-D phase screen in radians at 500 nm (and the PSD if ``return_PSD``).
   :rtype: numpy.ndarray

.. function:: makeCovarianceMatrix(rho1, rho2, atm)

   Phase covariance matrix between two sets of points, used by :class:`~OOPAO.Atmosphere.Atmosphere` to extend its phase screens. Computed at the reference ``atm.r0_def`` and rescaled to the actual ``r0`` by the atmosphere.

   :param rho1: Complex coordinates (``x + 1j*y``, in metres) of the first set of points.
   :type rho1: numpy.ndarray
   :param rho2: Complex coordinates of the second set of points.
   :type rho2: numpy.ndarray
   :param atm: Atmosphere object.
   :type atm: Atmosphere
   :returns: Covariance matrix of shape ``(len(rho1), len(rho2))`` in rad².
   :rtype: numpy.ndarray
