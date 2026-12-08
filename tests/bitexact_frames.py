"""Bit-exact regression frames: run a few AO configurations for some frames and save every output.

    python tests/bitexact_frames.py CONFIG OUT.npz        (OOPAO_BACKEND, OOPAO_GPU_RESIDENT, OOPAO_PRECISION
                                                          select the backend, as usual)
    python tests/bitexact_frames.py --compare A.npz B.npz

Used to check that a change meant to be numerically neutral (fewer host syncs or copies, constants
cached on the device, ...) leaves every output identical to the bit: generate the frames with the
code before the change, then after, and compare (no tolerance).

CONFIG: pyr0 (unmodulated pyramid), pyr3 (modulated pyramid), sh (diffractive Shack-Hartmann), each
with a 2-layer atmosphere, a zonal DM and a science PSF; modal (modal mirrors around a zonal DM, a science
source in another band, a science camera at a non-integer sampling, 5 layers, frames with and without the
atmosphere). Photon and read noise are off (no random draws besides the phase screens' seeds).

The type of every output is recorded too: a public attribute that was a NumPy array must stay one.
"""
import contextlib
import io
import sys

import numpy as np

N_FRAMES = 6


def host(a):
    if hasattr(a, '__cuda_array_interface__'):
        return a.get()
    # also records the type: a public attribute must stay NumPy where it was NumPy
    return np.array(a, copy=True)


def type_name(a):
    return 'cupy' if hasattr(a, '__cuda_array_interface__') else type(a).__name__


def generic(kind):
    from OOPAO.Atmosphere import Atmosphere
    from OOPAO.DeformableMirror import DeformableMirror
    from OOPAO.Detector import Detector
    from OOPAO.Source import Source
    from OOPAO.Telescope import Telescope
    ngs = Source('I', 8, display_properties=False)
    src = Source('K', 8, display_properties=False)
    tel = Telescope(resolution=48, diameter=4, samplingTime=1 / 1000, centralObstruction=0.1)
    ngs * tel
    atm = Atmosphere(telescope=tel, r0=0.15, L0=25, windSpeed=[10, 4], fractionalR0=[0.6, 0.4],
                     windDirection=[0, 72], altitude=[0, 8000])
    atm.initializeAtmosphere(tel)
    atm.generateNewPhaseScreen(seed=10)
    tel + atm
    dm = DeformableMirror(telescope=tel, nSubap=12, mechCoupling=0.35)
    if kind == 'sh':
        from OOPAO.ShackHartmann import ShackHartmann
        ngs ** tel
        wfs = ShackHartmann(nSubap=12, telescope=tel, lightRatio=0.5, shannon_sampling=True,
                            is_geometric=False)
    else:
        from OOPAO.Pyramid import Pyramid
        ngs ** tel
        wfs = Pyramid(nSubap=24, telescope=tel, lightRatio=0.5, modulation=3 if kind == 'pyr3' else 0,
                      n_pix_separation=4, n_pix_edge=2, postProcessing='fullFrame_sum_flux')
    cam = Detector(nRes=tel.resolution * 3, psf_sampling=3, integrationTime=tel.samplingTime)
    rng = np.random.default_rng(1)
    frames = []
    for i in range(N_FRAMES):
        dm.coefs = rng.standard_normal(dm.nValidAct) * 20e-9
        atm.update()
        ngs ** atm * tel * dm * wfs
        out = dict(wfs_frame=wfs.cam.frame, wfs_signal=wfs.signal, ngs_opd=ngs.OPD, atm_opd=atm.OPD)
        if i % 2:                                   # also the path without the atmosphere
            ngs ** tel * dm * wfs
            out.update(wfs_frame_noatm=wfs.cam.frame, wfs_signal_noatm=wfs.signal)
        src ** atm * tel * dm
        tel * cam
        out.update(src_opd=src.OPD, sci=cam.frame, psf_norma=tel.PSF_norma, psf_list=tel.PSF_list,
                   delta_tt=tel.delta_TT)
        frames.append({**{k: host(v) for k, v in out.items()},
                       **{k + '_type': np.array(type_name(v)) for k, v in out.items()}})
    return frames


def modal():
    """A chain with modal mirrors around a zonal DM (as a tip-tilt mirror and a static aberration would be), a
    science source in another band than the guide star, a science camera at a non-integer sampling, 5 layers,
    and frames with and without the atmosphere."""
    from OOPAO.Atmosphere import Atmosphere
    from OOPAO.DeformableMirror import DeformableMirror
    from OOPAO.Detector import Detector
    from OOPAO.Pyramid import Pyramid
    from OOPAO.Source import Source
    from OOPAO.Telescope import Telescope
    ngs = Source('R', 0, display_properties=False)
    src = Source('R2', 0, display_properties=False)
    tel = Telescope(resolution=64, diameter=0.6, samplingTime=1 / 1000)
    ngs * tel
    atm = Atmosphere(telescope=tel, r0=0.05, L0=30, windSpeed=[5, 4, 8, 10, 2],
                     fractionalR0=[0.45, 0.1, 0.1, 0.25, 0.1], windDirection=[0, 72, 144, 216, 288],
                     altitude=[0, 1000, 5000, 10000, 12000])
    atm.initializeAtmosphere(tel)
    atm.generateNewPhaseScreen(seed=10)
    tel + atm
    dm = DeformableMirror(telescope=tel, nSubap=10, mechCoupling=0.35)
    r = (np.arange(tel.resolution) - (tel.resolution - 1) / 2) / (tel.resolution / 2)
    rx, ry = np.meshgrid(r, r)
    tilt = DeformableMirror(telescope=tel, nSubap=2, modes=np.column_stack([rx.ravel(), ry.ravel()]))
    static = DeformableMirror(telescope=tel, nSubap=2,
                              modes=np.column_stack([(rx * ry).ravel() * 50e-9, (rx ** 2 + ry ** 2).ravel() * 1e-9]))
    static.coefs = np.array([1.0, 30.0])
    ngs ** tel
    wfs = Pyramid(nSubap=32, telescope=tel, lightRatio=0.5, modulation=0, n_pix_separation=8, n_pix_edge=4,
                  postProcessing='fullFrame_sum_flux')
    sampling = src.wavelength / tel.D / (30e-3 * np.pi / 180 / 3600)       # 30 mas pixels: ~7.45 per lambda/D
    cam = Detector(2 * int(tel.resolution * sampling // 2))
    cam.psf_sampling = sampling
    cam.integrationTime = tel.samplingTime
    rng = np.random.default_rng(1)
    frames = []
    for i in range(N_FRAMES):
        dm.coefs = rng.standard_normal(dm.nValidAct) * 20e-9
        tilt.coefs = rng.standard_normal(2) * 1e-7
        if i % 2:
            ngs ** tel * tilt * dm * static * wfs
            src ** tel * tilt * dm
        else:
            atm.update()
            ngs ** atm * tel * tilt * dm * static * wfs
            src ** atm * tel * tilt * dm
        out = dict(wfs_frame=wfs.cam.frame, wfs_signal=wfs.signal, ngs_opd=ngs.OPD, src_opd=src.OPD)
        tel * cam
        out.update(sci=cam.frame, psf_norma=tel.PSF_norma, psf_list=tel.PSF_list, delta_tt=tel.delta_TT)
        frames.append({**{k: host(v) for k, v in out.items()},
                       **{k + '_type': np.array(type_name(v)) for k, v in out.items()}})
    return frames


def generate(config, path):
    with contextlib.redirect_stdout(io.StringIO()):
        frames = modal() if config == 'modal' else generic(config)
    flat = {f'{i:02d}_{k}': v for i, f in enumerate(frames) for k, v in f.items()}
    np.savez(path, **flat)
    print(f'{config}: {len(frames)} frames, {len(flat)} arrays -> {path}')


def compare(a, b):
    A, B = np.load(a), np.load(b)
    bad = []
    for k in sorted(set(A.files) | set(B.files)):
        if k not in A.files or k not in B.files:
            bad.append(f'{k}: only in {"B" if k not in A.files else "A"}')
            continue
        x, y = A[k], B[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            bad.append(f'{k}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}')
        elif x.dtype.kind in 'US':                  # the recorded types (cupy, ndarray, ...)
            if x != y:
                bad.append(f'{k}: {x} vs {y}')
        elif not np.array_equal(x, y, equal_nan=True):
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            bad.append(f'{k}: differs, {np.count_nonzero(d)} values, max |diff| {np.nanmax(d):.3g}')
    print(f'{a} vs {b}: ' + ('IDENTICAL' if not bad else f'{len(bad)} DIFFERENT'))
    for line in bad[:20]:
        print('   ', line)
    return not bad


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    generate(sys.argv[1], sys.argv[2])
