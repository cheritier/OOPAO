# -*- coding: utf-8 -*-
"""
Created on Wed Apr  3 14:18:03 2024

@authors: astriffl & cheritie
"""

import numpy as np
import time
import weakref
import zlib
from OOPAO.tools.tools import set_binning, warning, OopaoError, get_array_module
from OOPAO.runtime import array_backend, gpu_resident

# GPU random generators, one set per Detector. They are kept outside the objects because
# CuPy generators hold a thread lock and cannot be deep-copied (deepcopy(wfs) must keep working).
_GPU_RANDOM_STATES = weakref.WeakKeyDictionary()


class Detector:
    def __init__(self,
                 nRes: int = None,
                 integrationTime: float = None,
                 bits: int = None,
                 output_precision: int = None,
                 FWC: int = None,
                 gain: int = 1,
                 sensor: str = 'CCD',
                 QE: float = 1.,
                 binning: int = 1,
                 psf_sampling: float = 2.,
                 darkCurrent: float = 0.,
                 readoutNoise: float = 0,
                 photonNoise: bool = False,
                 backgroundNoise: bool = False,
                 backgroundFlux: float = None,
                 backgroundMap: float = None,
                 log_scale:bool = False):
        '''
        The Detector allows to simulate the effects ot a real detector (noise, quantification...).


        Parameters
        ----------
        nRes : int
            Resolution in pixel of the detector. This value is ignored for the computation of PSFs using the Telescope class (see Telescope class for further documentation).
            In that case, the sampling of the detector is driven by the psf_sampling property
        integrationTime : float, optional
        Integration time of the detector object in [s].

            - If integrationTime is None, the value is set to the AO loop
            frequency defined by the samplingTime property of the Telescope.

            - If integrationTime >= samplingTime is requested, the Detector
            frames are concatenated into the buffer_frames property.
            When the integration is completed, the frames are summed together
            and readout by the Detector.

            - If integrationTime < samplingTime an error is raised.

            The default is None.
        bits : int, optional
            Quantification of the pixel in [bits] to simulate the finite
            precision of the Detector. If set to None the effect is ignored
            The default is None.
        FWC : int, optional
            Full Well Capacity of the pixels in [e-] to simulate the
            saturation of the pixels. If set to None the effect is ignored.
            The default is None.
        gain : int, optional
            Gain of the detector. The default is 1.
        sensor : str, optional
            Flag to specify if the sensor is a CCD/CMOS/EMCCD. This is used to
            simulate the associated noise effects when the gain property is set.
            The default is 'CCD'.
        QE : float, optional
            Quantum efficiency of the Detector. The default is 1.
        binning : int, optional
            Binning factor of the Detector. The default is 1.
        psf_sampling : float, optional
            ZeroPadding factor of the FFT to compute PSFs from a Telescope (see Telescope class for further documentation).
            The default is 2 (Shannon-sampled PSFs).
        darkCurrent : float, optional
            Dark current of the Detector in [e-/pixel/s]. The default is 0.
        readoutNoise : float, optional
            Readout noise of the detector in [e-/pixel]. The default is 0.
        photonNoise : bool, optional
            Flag to apply the photon noise to the detector frames.
            The default is False.
        backgroundNoise : bool, optional
            Flag to apply the background Noise to the detector frames.
            The default is False.
        backgroundFlux : float, optional
            Background 2D map to consider to apply the background noise.
            The default is None.
        backgroundFlux : float, optional
            Background 2D map to consider to be substracted to each frame.
            The default is None.
        log_scale : bool, optional
            flag to enable the log10 scale of the detector frames.
            The default is False.

        -------
        None.

        '''
        self.gpu_available = array_backend()[1]
        # keep GPU frames on the GPU (noise included) when GPU residency is enabled;
        # otherwise GPU frames are brought back to the CPU as before
        self.gpu_resident = self.gpu_available and gpu_resident()
        self.resolution = nRes
        self.integrationTime = integrationTime
        self.bits = bits
        self.output_precision = output_precision
        self.FWC = FWC
        self.gain = gain
        self.sensor = sensor
        self.psf_sampling = psf_sampling
        if self.sensor not in ['EMCCD', 'CCD', 'CMOS']:
            raise OopaoError("Sensor must be 'EMCCD', 'CCD', or 'CMOS'")
        self.QE = QE
        self.binning = binning
        self.darkCurrent = darkCurrent
        self.readoutNoise = readoutNoise
        self.photonNoise = photonNoise
        self.backgroundNoise = backgroundNoise
        self.backgroundFlux = backgroundFlux
        self.backgroundMap = backgroundMap
        self.log_scale = log_scale
        if self.resolution is not None:
            self.frame = np.zeros([self.resolution, self.resolution])
        else:
            self.frame = None

        self.saturation = 0
        self.tag = 'detector'
        self.buffer_frame = []
        self._integrated_time = 0
        self.fov_arcsec = None
        self.pixel_size_rad = None
        self.pixel_size_arcsec = None

        # noise initialisation
        self.quantification_noise = 0
        self.photon_noise = 0
        self.dark_shot_noise = 0

        # random state to create random values for the noise
        self.random_state_photon_noise = np.random.RandomState(
            seed=int(time.time()))      # random states to reproduce sequences of noise
        self.random_state_readout_noise = np.random.RandomState(
            seed=int(time.time()))      # random states to reproduce sequences of noise
        self.random_state_background_noise = np.random.RandomState(
            seed=int(time.time()))      # random states to reproduce sequences of noise
        self.random_state_dark_shot_noise = np.random.RandomState(
            seed=int(time.time()))      # random states to reproduce sequences of noise
        self.print_properties()

    def relay(self, src):
        if src.tag == 'source':
            src.optical_path.append([self.tag, self])
            tel = next(obj for tag, obj in src.optical_path if tag == "telescope")

        elif src.tag == 'asterism':
            for _src in src.src:
                _src.optical_path.append([self.tag, self])

            tel = next(obj for tag, obj in _src.optical_path if tag == "telescope")

        tel.computePSF(detector=self)
        self.fov_arcsec = tel.xPSF_arcsec[1] - tel.xPSF_arcsec[0]
        self.fov_rad = tel.xPSF_rad[1] - tel.xPSF_rad[0]
        if self.integrationTime is not None:
            if self.integrationTime < tel.samplingTime:
                raise OopaoError('The Detector integration time is smaller than the AO loop sampling Time. ')
        self._integrated_time += tel.samplingTime
        if tel.PSF.ndim == 3:
            self.integrate(get_array_module(tel.PSF).sum(tel.PSF, axis=0))
        else:
            self.integrate(tel.PSF)

        tel.PSF = self.frame


    def rebin(self, arr, new_shape):
        shape = (new_shape[0], arr.shape[0] // new_shape[0],
                 new_shape[1], arr.shape[1] // new_shape[1])
        out = (arr.reshape(shape).mean(-1).mean(1)) * \
            (arr.shape[0] // new_shape[0]) * (arr.shape[1] // new_shape[1])
        return out

    def set_binning(self, array, binning_factor, mode='sum'):
        frame = set_binning(array, binning_factor, mode)
        return frame

    def set_sampling(self, array):
        sx, sy = array.shape
        pad_x = int(np.round((sx * (self.psf_sampling-1)) / 2))
        pad_y = int(np.round((sy * (self.psf_sampling-1)) / 2))
        array_padded = np.pad(array, (pad_x, pad_y))
        return array_padded

    def set_output_precision(self):
        if self.output_precision is None:
            value = self.bits

            if value == 8:
                self.output_precision = np.uint8
                self.clip_unsigned = 0
            elif value == 16:
                self.output_precision = np.uint16
                self.clip_unsigned = 0
            elif value == 32:
                self.output_precision = np.uint32
                self.clip_unsigned = 0

            elif value == 64:
                self.output_precision = np.uint64
                self.clip_unsigned = 0
            else:
                self.output_precision = float
                self.clip_unsigned = -np.inf

        return

    def conv_photon_electron(self, frame):
        frame = (frame * self.QE)
        return frame

    def _random_state(self, name, frame):
        """Random generator for one noise source, on the backend of `frame`.

        CPU frames use the NumPy RandomState self.<name>, as before. GPU frames use a CuPy generator
        seeded from that NumPy state (and from the noise name, so the noise sources stay independent):
        seeding self.<name> therefore also makes the GPU noise reproducible, although the random
        numbers differ from the CPU ones. Assigning a new NumPy state re-seeds the GPU generator.
        """
        cpu_state = getattr(self, name)
        backend = get_array_module(frame)
        if backend is np:
            return cpu_state
        states = _GPU_RANDOM_STATES.setdefault(self, {})
        cached = states.get(name)
        if cached is None or cached[0] is not cpu_state:
            seed = (int(cpu_state.randint(0, 2**31 - 1)) + zlib.crc32(name.encode())) % (2**63)
            cached = (cpu_state, backend.random.RandomState(seed))
            states[name] = cached
        return cached[1]

    def set_saturation(self, frame):
        # one read-back of the frame maximum (needed for the warning)
        frame_max = float(frame.max())
        self.saturation = (100*frame_max/self.FWC)
        if frame_max > self.FWC:
            warning('The detector is saturating, %.1f %%' %
                    self.saturation)
        return get_array_module(frame).clip(frame, 0, self.FWC)

    def digitalization(self, frame):
        backend = get_array_module(frame)
        if self.FWC is None:
            self.quantification_noise = 0
            return (frame / frame.max() * 2**self.bits)
        else:
            self.quantification_noise = self.FWC * \
                2**(-self.bits) / np.sqrt(12)
            # one read-back of the frame maximum (needed for the warning)
            frame_max = float(frame.max())
            self.saturation = (100*frame_max/self.FWC)
            if frame_max > self.FWC:
                warning('The ADC is saturating (gain applyed %i), %.1f %%' % (
                    self.gain, self.saturation))
            frame = (frame / self.FWC * (2**self.bits-1))
            return backend.clip(frame, backend.maximum(frame.min(), self.clip_unsigned), 2**self.bits-1)

    def set_photon_noise(self, frame):
        self.photon_noise = np.sqrt(self.signal)
        return self._random_state('random_state_photon_noise', frame).poisson(frame)

    def set_background_noise(self, frame):
        if hasattr(self, 'backgroundFlux') is False or self.backgroundFlux is None:
            raise OopaoError('The background map backgroundFlux is not properly set. A map of shape '+str(frame.shape)+' is expected')
        else:
            backend = get_array_module(frame)
            self.backgroundNoiseAdded = self._random_state('random_state_background_noise', frame).poisson(
                backend.asarray(self.backgroundFlux))
            frame += self.backgroundNoiseAdded
            return frame

    def set_readout_noise(self, frame):
        backend = get_array_module(frame)
        noise = (backend.round(self._random_state('random_state_readout_noise', frame).randn(
            frame.shape[0], frame.shape[1])*self.readoutNoise)).astype(int)  # before np.int64(...)
        frame += noise
        return frame

    def _exposure_time(self):
        """Exposure of the frame being read out [s].

        The time actually integrated since the last readout (one AO frame when
        integrationTime is None), or integrationTime when frames were integrated
        without going through a propagation (no time accumulated).
        """
        if self._integrated_time > 0:
            return self._integrated_time
        if self.integrationTime is not None:
            return self.integrationTime
        raise OopaoError('The exposure time of the frame is unknown: propagate the light to the Detector '
                         '(e.g. src*tel*cam) or set its integrationTime property.')

    def set_dark_shot_noise(self, frame):
        backend = get_array_module(frame)
        exposure = self._exposure_time()
        self.dark_shot_noise = np.sqrt(self.darkCurrent * exposure)
        dark_current_map = backend.ones(frame.shape) * (self.darkCurrent * exposure)
        dark_shot_noise_map = self._random_state('random_state_dark_shot_noise', frame).poisson(dark_current_map)
        frame += dark_shot_noise_map
        return frame

    def remove_bakground(self, frame):
        try:
            frame -= get_array_module(frame).asarray(self.backgroundMap)
            return frame
        except:
            raise OopaoError('The shape of the backgroung map does not match the detector frame resolution')

    def readout(self):
        backend = get_array_module(self.buffer_frame[0])
        if backend is not np and not self.gpu_resident:
            # Preserve the CPU noise model and its NumPy random streams.
            quiet = (self.darkCurrent == 0 and self.FWC is None and
                     self.sensor != 'EMCCD' and self.binning == 1 and
                     self.readoutNoise == 0 and self.bits is None and
                     not self.log_scale and self.backgroundMap is None)
            if quiet:
                frame = backend.sum(backend.stack(self.buffer_frame), axis=0)
                self.set_output_precision()
                frame = (frame * self.gain).astype(self.output_precision)
                self.frame = backend.asnumpy(frame)
                self.perfect_frame = backend.asnumpy(self.perfect_frame)
                self.flux_max_px = float(self.flux_max_px)
                self.signal = float(self.signal)
                self.buffer = [backend.asnumpy(item) for item in self.buffer_frame]
                if self.resolution is None:
                    self.resolution = self.frame.shape[0]
                if self.fov_arcsec is not None:
                    self.pixel_size_rad = self.fov_rad/self.resolution
                    self.pixel_size_arcsec = self.fov_arcsec/self.resolution
                self.buffer_frame = []
                self._integrated_time = 0
                return
            self.buffer_frame = [backend.asnumpy(item) for item in self.buffer_frame]
            self.perfect_frame = backend.asnumpy(self.perfect_frame)
            self.flux_max_px = float(self.flux_max_px)
            self.signal = float(self.signal)
            backend = np
        # From here on the frame stays on its backend: NumPy, or CuPy when GPU residency is enabled
        if backend is np:
            frame = np.sum(self.buffer_frame, axis=0)
        elif len(self.buffer_frame) == 1:
            frame = self.buffer_frame[0].copy()
        else:
            frame = backend.stack(self.buffer_frame).sum(axis=0)

        if self.darkCurrent != 0:
            frame = self.set_dark_shot_noise(frame)

        # Simulate the saturation of the detector (without blooming and smearing)
        if self.FWC is not None:
            frame = self.set_saturation(frame)

        # If the sensor is EMCCD the applyed gain is before the analog-to-digital conversion
        if self.sensor == 'EMCCD':
            frame = np.random.poisson(frame) if backend is np else backend.random.poisson(frame)  # EMCCD amplification noise
            frame *= self.gain

        # Simulate hardware binning of the detector
        if self.binning != 1:
            frame = set_binning(frame, self.binning)

        # set precision of output
        self.set_output_precision()

        # Apply readout noise
        if self.readoutNoise != 0:
            frame = self.set_readout_noise(frame)

        # Apply the CCD/CMOS gain
        if self.sensor == 'CCD' or self.sensor == 'CMOS':
            frame *= self.gain

        # Apply the digital quantification of the detector
        if self.bits is not None:
            frame = self.digitalization(frame)

        if self.log_scale:
            frame = backend.log10(frame)
        frame = frame.astype(self.output_precision)

        # Remove the dark fromthe detector
        if self.backgroundMap is not None:
            frame = self.remove_bakground(frame)
        # Save the integrated frame and buffer
        self.frame = frame.copy()
        self.buffer = self.buffer_frame.copy()
        if self.resolution is None:
            self.resolution = self.frame.shape[0]*self.binning
        if self.fov_arcsec is not None:
            self.pixel_size_rad = self.fov_rad/self.resolution*self.binning
            self.pixel_size_arcsec = self.fov_arcsec/self.resolution*self.binning

        # reset the buffer and _integrated_time property
        self.buffer_frame = []
        self._integrated_time = 0

    def integrate(self, frame):
        backend = get_array_module(frame)
        if backend is not np and not self.gpu_resident and (self.photonNoise != 0 or self.backgroundNoise is True):
            # without GPU residency the noise is drawn on the CPU with the NumPy random streams
            frame = backend.asnumpy(frame)
        self.perfect_frame = frame.copy()
        self.flux_max_px = self.perfect_frame.max()
        self.signal = self.QE * self.flux_max_px
        # Apply photon noise
        if self.photonNoise != 0:
            frame = self.set_photon_noise(frame)

        # Apply background noise
        if self.backgroundNoise is True:
            frame = self.set_background_noise(frame)

        # Simulate the quantum efficiency of the detector (photons to electrons)
        frame = self.conv_photon_electron(frame)

        self.buffer_frame.append(frame)

        if self.integrationTime is None:
            self.readout()
        else:            
            if self.frame is None:
               self.frame =  self.perfect_frame.copy()*0
            if self._integrated_time >= self.integrationTime:
                self.readout()

    def computeSNR(self):
        if self.FWC is not None:
            self.SNR_max = self.FWC / np.sqrt(self.FWC)
        else:
            self.SNR_max = np.nan

        self.SNR = self.signal / np.sqrt(self.quantification_noise**2 + self.photon_noise**2 + self.readoutNoise**2 + self.dark_shot_noise**2)
        print()
        print('Theoretical maximum SNR: %.2f' % self.SNR_max)
        print('Current SNR: %.2f' % self.SNR)

    def displayNoiseError(self):
        print()
        print('------------ Noise error ------------')
        if self.bits is not None:
            print('{:^25s}|{:^9.4f}'.format(
                'Quantization noise [e-]', self.quantification_noise))
        if self.photonNoise is True:
            print('{:^25s}|{:^9.4f}'.format(
                'Photon noise [e-]', self.photon_noise))
        if self.darkCurrent != 0:
            print('{:^25s}|{:^9.4f}'.format(
                'Dark shot noise [e-]', self.dark_shot_noise))
        if self.readoutNoise != 0:
            print('{:^25s}|{:^9.1f}'.format(
                'Readout noise [e-]', self.readoutNoise))
        print('-------------------------------------')
        pass

    def __mul__(self, obj) -> None:
        if obj.tag == 'GSC':
            if obj.calibration_ready is False:
                obj.calibration(self.frame)
                obj.detector_properties = self.properties()
            else:
                obj.compute_optical_gains(self.frame)
        else:
            raise OopaoError(f'Coupled object should be a "GSC" but is {obj.tag}')

    @property
    def backgroundNoise(self):
        return self._backgroundNoise

    @backgroundNoise.setter
    def backgroundNoise(self, val):
        self._backgroundNoise = val
        if val is True:
            if hasattr(self, 'backgroundFlux') is False or self.backgroundFlux is None:
                warning('The background noise is enabled but no property backgroundFlux is set.\nA map of shape ' +
                        str(self.frame.shape)+' is expected')
            else:
                print('Background Noise enabled! Using the following backgroundFlux:')
                print(self.backgroundFlux)

    @property
    def integrationTime(self):
        return self._integrationTime

    @integrationTime.setter
    def integrationTime(self, val):
        self._integrationTime = val
        self._integrated_time = 0
        self.buffer_frame = []

    # for backward compatibility
    def print_properties(self):
        print(self)

    def properties(self) -> dict:
        self.prop = dict()
        self.prop['sensor'] = f"{'Sensor type':<25s}|{self.sensor:^9s}"
        if self.resolution is not None:
            self.prop['resolution'] = f"{'Resolution [px]':<25s}|{int(self.resolution//self.binning):^9d}"
        if self.integrationTime is not None:
            self.prop['exposure'] = f"{'Exposure time [ms]':<25s}|{self.integrationTime*1000:^9.2f}"
        if self.bits is not None:
            self.prop['quantization'] = f"{'Quantization [bits]':<25s}|{int(self.bits):^9d}"
        if self.FWC is not None:
            self.prop['FWC'] = f"{'Full well capacity [e-]':<25s}|{self.FWC:^9g}"
        self.prop['gain'] = f"{'Gain':<25s}|{self.gain:^9g}"
        self.prop['QE'] = f"{'Quantum efficiency [%]':<25s}|{int(self.QE*100):^9d}"
        self.prop['binning'] = f"{'Binning':<25s}|{str(self.binning)+'x'+str(self.binning):^9s}"
        self.prop['dark_current'] = f"{'Dark current [e-/px/s]':<25s}|{self.darkCurrent:^9.2f}"
        self.prop['photon_noise'] = f"{'Photon noise':<25s}|{str(self.photonNoise):^9s}"
        self.prop['bkg_noise'] = f"{'Bkg noise [e-]':<25s}|{str(self.backgroundNoise):^9s}"
        self.prop['readout_noise'] = f"{'Readout noise [e-/px]':<25s}|{self.readoutNoise:^9.1f}"
        return self.prop

    def __repr__(self) -> str:
        self.properties()
        str_prop = str()
        n_char = len(max(self.prop.values(), key=len))
        for i in range(len(self.prop.values())):
            str_prop += list(self.prop.values())[i] + '\n'

        title = f'{"Detector":-^{n_char}}\n'
        end_line = f'{"":-^{n_char}}\n'
        table = title + str_prop + end_line
        return table