Spatial Filter
==============

.. currentmodule:: OOPAO.SpatialFilter

Overview
--------

A :class:`SpatialFilter` applies a focal-plane amplitude mask to the electromagnetic field, filtering out high spatial frequencies before the field reaches a downstream WFS. Shapes available are circular, square, and Foucault knife-edge.

API reference
-------------

.. class:: SpatialFilter(telescope, shape, diameter, zeroPaddingFactor=2)

   Focal-plane spatial filter.

   :param telescope: Associated telescope.
   :type telescope: Telescope
   :param shape: Mask shape. One of ``'circular'``, ``'square'``, ``'foucault'``.
   :type shape: str
   :param diameter: Size of the filter in λ/D (``diameter * zeroPaddingFactor`` pixels of the focal plane): the diameter of the disc for ``'circular'``, the full width of the square for ``'square'``. Not used by ``'foucault'``, a knife edge through the PSF centre transmitting one half of the focal plane.
   :type diameter: float
   :param zeroPaddingFactor: Zero-padding factor for the focal-plane FFT, i.e. number of focal-plane pixels per λ/D. Default ``2``.
   :type zeroPaddingFactor: int

   All masks are centred on the PSF.

   .. method:: set_spatial_filter(zeroPaddingFactor, psf_centering=False)

      Rebuild the mask for another focal-plane sampling, e.g. to match a wavefront sensor.

      :param zeroPaddingFactor: Number of focal-plane pixels per λ/D.
      :type zeroPaddingFactor: float
      :param psf_centering: ``False`` (default): PSF centred on one pixel, the convention of ``src * tel * sf`` and of a Pyramid or Bi-O Edge with ``psfCentering=False``. ``True``: PSF centred between four pixels, the convention of a Pyramid or Bi-O Edge with ``psfCentering=True`` (their default).
      :type psf_centering: bool

      .. code-block:: python

         # spatial filter in front of a Pyramid WFS
         sf = SpatialFilter(tel, shape='circular', diameter=8)
         sf.set_spatial_filter(wfs.zeroPaddingFactor, psf_centering=wfs.psfCentering)
         wfs.spatialFilter = sf.mask

   .. attribute:: mask
      :type: numpy.ndarray

      Complex 2-D focal-plane mask.

   **Operator summary**

   +-------------------------------+----------------------------------------------+
   | Expression                    | Effect                                       |
   +===============================+==============================================+
   | ``src * tel * sf * wfs``      | Filter high frequencies before WFS sensing   |
   +-------------------------------+----------------------------------------------+
