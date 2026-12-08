Asterism
========

.. currentmodule:: OOPAO.Asterism

Overview
--------

An :class:`Asterism` is a collection of :class:`~OOPAO.Source.Source` objects representing multiple guide stars (NGS and/or LGS). It can be coupled to a :class:`~OOPAO.Telescope.Telescope` in place of a single source, enabling multi-source and tomographic AO simulations.

When an asterism is coupled to a telescope and an atmosphere, each source in the asterism receives an independent OPD slice computed from the atmosphere layers, accounting for each source's altitude and sky coordinates.

Quick start
~~~~~~~~~~~

.. code-block:: python

   from OOPAO.Source import Source
   from OOPAO.Asterism import Asterism

   from OOPAO.Telescope import Telescope

   # off-axis sources must lie inside the telescope field of view:
   # Telescope(..., fov=fov_arcsec) with fov_arcsec >= 2 x the largest zenith angle
   tel = Telescope(resolution=120, diameter=8, fov=60)

   src_on  = Source('H', magnitude=8, coordinates=[0, 0])
   src_gs1 = Source('R', magnitude=9, coordinates=[30, 0])
   src_gs2 = Source('R', magnitude=9, coordinates=[30, 120])
   src_gs3 = Source('R', magnitude=9, coordinates=[30, 240])

   ast = Asterism([src_gs1, src_gs2, src_gs3])

   # Propagate through the chain — relay() called on each source independently
   ast * tel * wfs

   # Reset all source EM fields and optical paths, then propagate
   ast ** atm * tel * wfs

API reference
-------------

.. class:: Asterism(list_src, is_single_source=False)

   Collection of :class:`~OOPAO.Source.Source` objects for multi-source simulations.

   :param list_src: List of :class:`~OOPAO.Source.Source` objects. May mix NGS and LGS types.
   :type list_src: list[Source]
   :param is_single_source: How a WFS measures the asterism. ``False`` (default): each source is measured independently, as if it were on-axis, giving one signal per source. ``True``: the sources are propagated with their off-axis tip/tilt and their frames are summed into a single measurement (e.g. an extended object).
   :type is_single_source: bool

   **Key properties**

   .. attribute:: src
      :type: list[Source]

      List of constituent source objects.

   .. attribute:: n_source
      :type: int

      Number of sources in the asterism.

   .. attribute:: coordinates
      :type: list

      Sky coordinates ``[radius, angle]`` of each source.

   .. attribute:: wavelength
      :type: float

      Wavelength of the first source (used for reference).

   .. attribute:: tag
      :type: str

      Always ``'asterism'``.

   **Operator summary**

   +-----------------------------+------------------------------------------------------------------+
   | Expression                  | Effect                                                           |
   +=============================+==================================================================+
   | ``ast * obj``               | Call ``obj.relay(src)`` for each source in the asterism          |
   +-----------------------------+------------------------------------------------------------------+
   | ``ast ** obj``              | Reset EM field and optical path for each source, then relay      |
   +-----------------------------+------------------------------------------------------------------+
   | ``ast * tel * wfs``         | Propagate all sources through telescope then WFS                 |
   +-----------------------------+------------------------------------------------------------------+
   | ``ast ** atm * tel * wfs``  | Full reset + atmosphere + telescope + WFS for all sources        |
   +-----------------------------+------------------------------------------------------------------+
