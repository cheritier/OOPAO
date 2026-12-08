SPRINT
======

.. currentmodule:: OOPAO.SPRINT

Overview
--------

:class:`SPRINT` (System Parameter Recurrent INvasive Tracking) estimates DM–WFS mis-registration parameters from sensitivity matrices. It computes the gradient of the interaction matrix with respect to each mis-registration degree of freedom, then inverts the problem to identify the actual mis-registration from a measured interaction matrix.

The algorithm supports up to 6 degrees of freedom: shift X, shift Y, rotation, anamorphosis, radial scaling, and tangential scaling.

Quick start
~~~~~~~~~~~

.. code-block:: python

   from OOPAO.SPRINT import SPRINT

   # obj carries obj.ngs, obj.tel, obj.atm, obj.wfs and obj.dm;
   # basis carries basis.modes (DM commands of the modes used for the estimation)
   sprint = SPRINT(obj, basis)

   # Estimate mis-registration from WFS signals measured on the system
   sprint.estimate(obj, on_sky_slopes=measured_signals, n_iteration=3)
   print(sprint.mis_registration_out)

API reference
-------------

.. class:: SPRINT(obj, basis, nameFolder=None, nameSystem=None, mis_registration_zero_point=None, n_mis_reg=3, recompute_sensitivity=False, dm_input=None, ind_mis_reg=None, epsilon_mis_registration=None)

   DM/WFS mis-registration identification algorithm.

   :param obj: AO system object with attributes ``ngs``, ``tel``, ``atm``, ``wfs`` and ``dm``.
   :type obj: object
   :param basis: Modal basis object with a ``modes`` attribute.
   :type basis: object
   :param nameFolder: Folder to save/load sensitivity matrices. Default ``None`` (uses ``param['pathInput']``).
   :type nameFolder: str or None
   :param nameSystem: System identifier for file naming. Default ``None``.
   :type nameSystem: str or None
   :param mis_registration_zero_point: Reference :class:`~OOPAO.MisRegistration.MisRegistration`. Default ``None`` (uses ``dm.misReg``).
   :type mis_registration_zero_point: MisRegistration or None
   :param n_mis_reg: Number of mis-registration degrees of freedom to estimate. Default ``3`` (shiftX, shiftY, rotation).
   :type n_mis_reg: int
   :param recompute_sensitivity: Force recomputation of sensitivity matrices even if saved files exist. Default ``False``.
   :type recompute_sensitivity: bool
   :param dm_input: DM used to compute the sensitivity matrices. Default ``None`` (``obj.dm``).
   :type dm_input: DeformableMirror or None
   :param ind_mis_reg: Indices of the mis-registration DOF to estimate. Default ``None`` (first ``n_mis_reg``).
   :type ind_mis_reg: numpy.ndarray or None
   :param epsilon_mis_registration: Mis-registration amplitudes used to compute the sensitivity matrices by finite differences. Default ``None`` (derived from ``dm.pitch``).
   :type epsilon_mis_registration: MisRegistration or None

   **Key attributes**

   .. attribute:: mis_registration_out
      :type: MisRegistration

      Estimated mis-registration from the last :meth:`estimate` call.

   **Methods**

   .. method:: estimate(obj, on_sky_slopes, n_iteration=3, n_update_zero_point=0, precision=3, gain_estimation=1, dm_input=None, tolerance=1 / 50, display=True, plot=True)

      Estimate the mis-registration parameters from WFS signals measured on the system.

      :param obj: AO system object (same as for the constructor).
      :type obj: object
      :param on_sky_slopes: Measured WFS signals of the modes of ``basis`` (one column per mode, per unit of command).
      :type on_sky_slopes: numpy.ndarray
      :param n_iteration: Number of iterations of the estimation. Default ``3``.
      :type n_iteration: int
      :param n_update_zero_point: Number of times the sensitivity matrices are recomputed around the current estimate. Default ``0``.
      :type n_update_zero_point: int
      :param precision: Number of decimals kept in the estimated values. Default ``3``.
      :type precision: int
      :param gain_estimation: Gain applied to each update of the estimate. Default ``1``.
      :type gain_estimation: float
      :param tolerance: Convergence tolerance. Default ``1/50``.
      :type tolerance: float

   .. note::

      Tutorial: ``tutorials/how_to_SPRINT.py``
