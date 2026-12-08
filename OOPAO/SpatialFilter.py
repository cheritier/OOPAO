# -*- coding: utf-8 -*-
"""
Created on Tue Jun 29 11:04:18 2021

@author: cheritie
"""

import numpy as np
from .runtime import precision_bits, backend_of, to_backend


class SpatialFilter():
    def __init__(self,
                 telescope,
                 shape,
                 diameter,
                 zeroPaddingFactor=2):
        precision = precision_bits()
        if precision == 64:
            self.precision = np.float64
        else:
            self.precision = np.float32
        if self.precision is np.float32:
            self.precision_complex = np.complex64
        else:
            self.precision_complex = np.complex128
        self.tag = 'spatialFilter'
        self.telescope_resolution = telescope.resolution
        self.diameter = diameter
        self.shape = shape
        # set up an initial filter
        self.set_spatial_filter(zeroPaddingFactor=zeroPaddingFactor)

    def set_spatial_filter(self, zeroPaddingFactor, psf_centering=False):
        """Build the focal-plane mask.

        The focal plane is sampled with zeroPaddingFactor pixels per lambda/D and every
        mask is centred on the PSF:
            - 'circular': disc of diameter self.diameter [lambda/D]
            - 'square'  : square of full width self.diameter [lambda/D]
            - 'foucault': knife edge through the PSF centre, transmitting the half plane
                          above it (self.diameter unused)

        psf_centering : bool
            False (default): PSF centred on pixel resolution//2, the convention of
            SpatialFilter.relay (src*tel*sf) and of a Pyramid/BioEdge with psfCentering=False.
            True: PSF centred between the 4 central pixels (resolution//2 - 0.5), the
            convention of a Pyramid/BioEdge with psfCentering=True (their default): use
            set_spatial_filter(wfs.zeroPaddingFactor, psf_centering=wfs.psfCentering)
            before wfs.spatialFilter = sf.mask.
        """
        self.zeroPaddingFactor = zeroPaddingFactor
        self.psf_centering = psf_centering
        self.diameter_padded = self.diameter*zeroPaddingFactor
        self.resolution = int(self.telescope_resolution*zeroPaddingFactor)
        self.center = self.resolution//2
        # pixel offsets from the PSF centre
        offset = np.arange(self.resolution) - self.center + (0.5 if psf_centering else 0.0)
        xx, yy = np.meshgrid(offset, offset)
        radius = self.diameter_padded / 2
        if self.shape == 'circular':
            SF = (xx**2 + yy**2) <= radius**2
        elif self.shape == 'square':
            SF = (np.abs(xx) <= radius) & (np.abs(yy) <= radius)
        elif self.shape == 'foucault':
            SF = yy < 0
        else:
            raise ValueError("The input shape: '"+str(self.shape)+"' is not valid. The valid inputs are: 'circular', 'square', 'foucault'.")
        SF = SF.astype(float)
        self.mask = (SF + 1j*SF) / np.sqrt(2)
        # fftshift-ed mask on the backend in use, rebuilt when the filter changes
        self._mask_cache = None
        return

    def _shifted_mask(self, backend):
        """fftshift(self.mask) on `backend`, at the working precision."""
        cache = self._mask_cache
        if cache is None or cache[0] is not self.mask or cache[1] is not backend:
            shifted = backend.asarray(np.fft.fftshift(self.mask).astype(self.precision_complex))
            cache = (self.mask, backend, shifted)
            self._mask_cache = cache
        return cache[2]

    def relay(self, src):
        if src.tag == 'source':
            src_list = [src]
        elif src.tag == 'asterism':
            src_list = src.src
        for src in src_list:
            # computed on the backend of the source (NumPy, or CuPy with GPU residency)
            backend = backend_of(src.OPD_no_pupil)
            n_pix = src.OPD.shape[0]
            n_extra_pix = (self.resolution - n_pix)//2
            pupil = slice(n_extra_pix, n_extra_pix + n_pix)
            em_field_in = backend.zeros([self.resolution, self.resolution], dtype=self.precision_complex)
            # src.intensity = fluxMap * scintillation (the amplitude used by the wave-front sensors)
            amplitude = backend.sqrt(to_backend(src.intensity, backend))
            em_field_in[pupil, pupil] = amplitude*backend.exp(1j*(to_backend(src.OPD_no_pupil, backend)*2*np.pi/src.wavelength))
            em_field_focal_plane_filtered = backend.fft.fft2(em_field_in)*self._shifted_mask(backend)
            em_field_out = backend.fft.ifft2(em_field_focal_plane_filtered)
            src.em_field_filtered = em_field_out[pupil, pupil]
            # filtered field: its amplitude carries the flux (amplitude_filtered**2 is the filtered intensity)
            src.phase_filtered = ((backend.angle(src.em_field_filtered)))*to_backend(src.mask, backend)
            src.amplitude_filtered = backend.abs(src.em_field_filtered)
            src.spatialFilter = self
        return