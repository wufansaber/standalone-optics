"""Scalar Huygens MTF from tangent wavelets on the physical detector plane.

Each traced ray contributes exp(i 2π (OPL/λ + k·x)). The angular coordinates
are nonuniform. Gaussian gridding evaluates this sum on a regular image grid
without replacing the actual directions by a linear pupil mapping.
"""
import math
from functools import lru_cache

import numpy as np

HALF_WIDTH = 10
BETA = 0.25


def _spread(grid, xy, coeff, offsets, beta):
    width = len(offsets)
    wx = np.empty(width)
    wy = np.empty(width)
    mask = len(grid) - 1  # The oversampled grid is a power of two.
    for j in range(len(xy)):
        x, y = xy[j]
        ix, iy = int(np.floor(x + .5)), int(np.floor(y + .5))
        for t in range(width):
            wx[t] = math.exp(-beta * (ix + offsets[t] - x)**2)
            wy[t] = math.exp(-beta * (iy + offsets[t] - y)**2)
        for t in range(width):
            row = (iy + offsets[t]) & mask
            value = coeff[j] * wy[t]
            for s in range(width):
                grid[row, (ix + offsets[s]) & mask] += value * wx[s]


@lru_cache(maxsize=1)
def _cpu_kernel():
    try:
        from numba import njit
    except ImportError:
        return _spread_numpy
    try:
        return njit(cache=True, nogil=True)(_spread)
    except RuntimeError:
        return njit(cache=False, nogil=True)(_spread)


def _spread_numpy(grid, xy, coeff, offsets, beta):
    nearest = np.floor(xy + .5).astype(int)
    frac = nearest - xy
    wx, wy = np.exp(-beta*(frac[:, :, None]+offsets)**2).transpose(1, 0, 2)
    ix, iy = nearest.T
    for t, dy in enumerate(offsets):
        row = (iy+dy) % len(grid)
        for s, dx in enumerate(offsets):
            np.add.at(grid, (row, (ix+dx) % len(grid)), coeff*wy[:, t]*wx[:, s])


def wavelet_image(k, coeff, size, pitch, device, check):
    """Type-1 nonuniform Fourier sum, with 2x oversampling and deconvolution."""
    side = 2 * size
    xy = np.ascontiguousarray(np.remainder(k * (pitch * side), side))
    coeff = np.ascontiguousarray(coeff, dtype=np.complex128)
    grid = None
    backend = 'CPU'
    if device == 'gpu' or (device == 'auto' and len(k) >= 32000):
        from .huygens_opencl import gpu_grid, GPUUnavailable
        try:
            grid, backend = gpu_grid(xy, coeff, side, HALF_WIDTH, BETA, check)
        except GPUUnavailable:
            if device == 'gpu':
                raise
    if grid is None:
        grid = np.zeros((side, side), dtype=np.complex128)
        offsets = np.arange(-HALF_WIDTH, HALF_WIDTH + 1)
        kernel = _cpu_kernel()
        for first in range(0, len(k), 8192):
            check()
            kernel(grid, xy[first:first+8192], coeff[first:first+8192], offsets, BETA)
    check()
    j = np.arange(size) - size // 2
    inv = np.sqrt(BETA / np.pi) * np.exp((np.pi*j/side)**2 / BETA)
    amplitude = np.fft.ifft2(grid)[np.ix_(j % side, j % side)] * side**2
    amplitude *= inv[:, None] * inv
    return abs(amplitude)**2, backend


def _difference(grid, axis):
    """Centered derivative in the pupil interior and one-sided at apertures."""
    a = np.swapaxes(grid, 0, axis)
    right = np.full_like(a, np.nan)
    left = np.full_like(a, np.nan)
    right[:-1] = left[1:] = np.diff(a, axis=0)
    both = np.isfinite(right) & np.isfinite(left)
    diff = np.where(both, .5*(right + left), np.where(np.isfinite(right), right, left))
    return np.swapaxes(diff, 0, axis)


def _wavelets(system, wave, launch, axes, pupil, disk, center):
    rays = system._shoot(wave, pupil, *launch)
    failed = np.flatnonzero(~rays.valid & (rays.reason != 'aperture'))
    if len(failed):
        j = failed[0]
        raise ValueError(f'Huygens ray failed at surface {rays.failed_surface[j]+1}: {rays.reason[j]}')
    valid = rays.valid
    if valid.sum() < 4:
        raise ValueError('Insufficient transmitted pupil for Huygens integration.')
    dirs = rays.directions[valid]
    n = system.indices[wave, -1]
    lam = system.wavelengths[wave] * .001
    opl = rays.opl_mm[valid]
    phase = ((opl - opl[0]) - n*np.einsum('ij,ij->i', rays.points[valid]-center, dirs))/lam
    k = (n/lam) * (dirs[:, :2] @ axes)
    k -= k.mean(axis=0)  # A common phase ramp does not affect monochromatic intensity.
    locations = np.flatnonzero(disk)[valid]
    mesh = np.full(disk.shape + (3,), np.nan)
    mesh.reshape(-1, 3)[locations] = np.column_stack((k, phase))
    dx = _difference(mesh, 1).reshape(-1, 3)[locations]
    dy = _difference(mesh, 0).reshape(-1, 3)[locations]
    det = dx[:, 0]*dy[:, 1] - dx[:, 1]*dy[:, 0]
    if not np.isfinite(det).all() or np.any(det == 0) or np.any(np.signbit(det) != np.signbit(det[0])):
        raise ValueError('Unresolved or folded angular pupil. Increase pupil sampling or check the prescription.')
    amp = system.pupil_weights(pupil[valid], None, for_spot=False)
    # |det| is angular-frequency area per entrance cell. Its square root gives
    # Parseval-consistent flux per ray even with pupil distortion and vignetting.
    coeff = amp * np.sqrt(np.abs(det)) * np.exp((2j*np.pi)*(phase-phase[0]))
    diffs = [np.abs(np.diff(mesh, axis=ax)) for ax in (0, 1)]
    step = max(float(np.nanmax(d[..., 2])) for d in diffs)
    dk = max(float(np.nanmax(d[..., 0]+d[..., 1])) for d in diffs)
    return k, coeff, {'cutoff_lpmm_sagittal_tangential': np.ptp(k, axis=0).tolist(),
                      'negativeSegmentRays': int(np.count_nonzero(rays.negative_segment_count[valid])),
                      'maximum_neighbor_opd_step_waves': step,
                      'opd_peak_to_valley_waves': float(np.ptp(phase)),
                      'maxAngularStepLpMm': dk, 'transmittedRays': int(valid.sum())}


def diffraction_mtf(system, field_xy, samples, frequency, image_samples, delta_um, device,
                    check=lambda: None, *, wave=None):
    if type(samples) is not int or samples % 2 or not 16 <= samples <= 1024:
        raise ValueError('Use an even pupil sampling from 16 to 1024.')
    if type(image_samples) is not int or image_samples not in (64,128,256,512,1024):
        raise ValueError('Use an image grid of 64, 128, 256, 512 or 1024 pixels per axis.')
    if not np.isfinite(delta_um) or not 0 <= delta_um <= 1000 or device not in ('auto','cpu','gpu'):
        raise ValueError('Use a pitch from 0 (auto) to 1000 µm and device auto, cpu or gpu.')
    field = np.array(field_xy, dtype=float)
    if field.shape != (2,) or not np.isfinite(field).all():
        raise ValueError('Field must contain two finite coordinates.')
    weights = np.asarray(system.model.get('wavelength_weights',np.ones(len(system.wavelengths))), dtype=float)
    if wave is not None:
        if not isinstance(wave,(int,np.integer)) or not 0 <= wave < len(system.wavelengths):
            raise ValueError('Wavelength index is outside the model.')
        weights = np.zeros(len(system.wavelengths))
        weights[wave] = 1.
    if (weights.shape != (len(system.wavelengths),) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.any(weights > 0)):
        raise ValueError('Use one finite nonnegative weight per wavelength and positive total weight.')
    waves = np.flatnonzero(weights > 0)
    reference = int(waves[0]) if len(waves) == 1 else system.primary
    launch = system.launch_field(field, reference)
    chief = system._shoot(reference, np.zeros((1, 2)), *launch)
    if not chief.valid[0]:
        raise ValueError('Reference chief ray does not reach the detector.')
    tangent = field / np.linalg.norm(field) if field[0] else np.array([0., 1.])
    axes = np.column_stack(([tangent[1], -tangent[0]], tangent))
    axis = (np.arange(samples)+.5)*(2./samples)-1
    x, y = np.meshgrid(axis, axis)
    disk = x*x+y*y <= 1.
    pupil = np.column_stack((x[disk], y[disk])) @ axes.T
    data = [_wavelets(system, w, launch, axes, pupil, disk, chief.points[0]) for w in waves]
    support = max(max(s['cutoff_lpmm_sagittal_tangential']) for _, _, s in data)
    if frequency is None:
        maximum = min(support, 500./delta_um) if delta_um else support
        frequency = np.linspace(0., maximum, 101)
    frequency = np.asarray(frequency,dtype=float)
    if frequency.ndim != 1 or not len(frequency) or not np.all(np.isfinite(frequency)) or np.any(frequency < 0):
        raise ValueError('Use a finite, nonnegative image frequency vector in lp/mm.')
    phase_step = max(s['maximum_neighbor_opd_step_waves'] for _, _, s in data)
    if phase_step > .5:
        raise ValueError(f'Huygens pupil phase is undersampled ({phase_step:.4g} waves per step). Increase pupil sampling.')
    pitch = delta_um*.001 if delta_um else .45 / max(support, float(frequency.max()))
    if float(frequency.max())*pitch > .5+1e-14:
        raise ValueError('Requested frequency exceeds image Nyquist. Reduce image pitch or the maximum frequency.')
    psf = np.zeros((image_samples, image_samples))
    warnings = []
    if pitch * support > .5:
        warnings.append('Optical support exceeds image Nyquist. Reduce image pitch and compare the curves.')
    devices = []
    for wave, (k, coeff, info) in zip(waves, data):
        intensity, used = wavelet_image(k, coeff, image_samples, pitch, device, check)
        devices.append(used)
        psf += weights[wave]/weights[waves].max() * intensity
        if info['negativeSegmentRays']:
            warnings.append('signed_comparison_only')
        if info['maxAngularStepLpMm'] * image_samples*pitch > 1:
            warnings.append('The image window may include pupil sampling replicas. Increase pupil sampling.')
    total = psf.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Image grid contains no finite Huygens energy.')
    psf /= total
    border = max(1, image_samples//16)
    outer = float(1 - psf[border:-border, border:-border].sum())
    if outer > .01:
        warnings.append('More than 1% of sampled energy is in the image border. Enlarge the image window and compare.')
    x = (np.arange(image_samples)-image_samples//2)*pitch
    cuts = np.abs(np.exp((-2j*np.pi)*frequency[:, None]*x) @ np.column_stack((psf.sum(0), psf.sum(1))))
    return {'method': 'scalar_huygens_image_plane', 'frequency_lpmm': frequency.tolist(),
            'pupil_samples_per_axis': samples, 'wave_indices': waves.tolist(),
            'sagittal': np.minimum(cuts[:, 0], 1).tolist(), 'tangential': np.minimum(cuts[:, 1], 1).tolist(),
            'axis_convention': 'field' if field[0] else 'fixed_xy', 'spectra': [s for _, _, s in data],
            'warnings': list(dict.fromkeys(warnings)), 'imageSamples': image_samples,
            'imageDeltaUm': pitch*1000, 'imageBorderEnergyFraction': outer,
            'propagationBackend': ', '.join(dict.fromkeys(devices))}
