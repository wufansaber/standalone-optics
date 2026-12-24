"""Fit one parent wavefront, then compute signed mode cross terms on clipped pupils."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import eval_jacobi


GROUPS = ("alignment", "defocus", "astigmatism", "coma", "trefoil", "spherical", "higher")


def _group(n, m):
    if n < 2:
        return 0
    return {(2, 0): 1, (2, 2): 2, (3, 1): 3, (3, 3): 4, (4, 0): 5}.get((n, abs(m)), 6)


def _real(x):
    if isinstance(x, (tuple, list)) and any(
            isinstance(v, (bool, np.bool_)) for v in np.asarray(x, dtype=object).flat):
        raise ValueError("Boolean in numeric data")
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected finite real data on the parent pupil")
    return a.astype(float, copy=False)


def _residual(angles, values):
    modes = np.column_stack((np.ones(len(angles)), angles))
    plane, _, rank, _ = np.linalg.lstsq(modes, values, rcond=None)
    if rank < 3 or len(angles) < 4:
        raise ValueError("Cannot separate piston and tilt on this footprint")
    return values - modes @ plane


def _basis(xy, nm):
    r = np.hypot(*xy.T)
    if np.any(r > 1 + 1e-12):
        raise ValueError("Normalize the parent pupil by its declared radius")
    phi = np.arctan2(xy[:, 1], xy[:, 0])
    basis = np.empty((len(xy), len(nm)), order="F")
    for i, (n, m) in enumerate(nm):
        j = abs(m)
        angular = np.sin(j*phi) if m < 0 else np.cos(j*phi)
        basis[:, i] = (np.sqrt((n+1)*(2 if m else 1))*r**j
                       * eval_jacobi((n-j)//2, 0, j, 2*r*r-1)*angular)
    return basis


def analyze(parent_xy, exit_uv, opd_nm, masks, order=18):
    """Equal-area samples of a common parent. No defocus removal or focus search."""
    xy, uv, opd = map(_real, (parent_xy, exit_uv, opd_nm))
    if (type(order) is not int or not 2 <= order <= 18 or xy.ndim != 2 or xy.shape[1] != 2
            or uv.shape != xy.shape or (np.sum(uv**2, axis=1) >= 1).any()
            or opd.shape != (len(xy),) or not isinstance(masks, dict) or not masks):
        raise ValueError("Check order, parent arrays, forward exit directions and masks")
    nm = [(n, m) for n in range(order+1) for m in range(-n, n+1, 2)]
    if len(xy) <= len(nm) or len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("Need more distinct parent points than modes, no duplicates")
    z = _basis(xy, nm)
    parent = _residual(uv, opd)
    coeff, _, rank, singular = np.linalg.lstsq(z, parent, rcond=None)
    if rank != len(nm):
        raise ValueError("Rank deficient parent sampling")
    by_mode = np.zeros((len(nm), len(GROUPS)))
    by_mode[np.arange(len(nm)), [_group(*pair) for pair in nm]] = coeff
    residual = parent - z @ coeff
    terms = np.column_stack((z @ by_mode, residual))
    result = dict(order=order, samples=len(opd), rank=int(rank), condition=singular[0]/singular[-1],
                  parent_fit_residual_nm=np.sqrt(np.mean(residual**2)),
                  coefficients=[dict(n=n, m=m, nm=c) for (n, m), c in zip(nm, coeff)],
                  groups=[*GROUPS, "residual"], channels={})
    for label, mask in masks.items():
        keep = np.asarray(mask)
        if (not isinstance(label, str) or not label.strip() or keep.dtype.kind != "b"
                or keep.shape != opd.shape or keep.sum() < 4):
            raise ValueError("Each channel needs a named, aligned boolean mask")
        w = opd[keep]
        components = _residual(uv[keep], terms[keep])
        actual = _residual(uv[keep], w)
        if not np.allclose(components.sum(axis=1), actual, rtol=1e-9, atol=1e-8):
            raise ValueError("Mode reconstruction does not match channel samples")
        cov = components.T @ components / len(w)
        result["channels"][label] = dict(
            samples=len(w), raw_rms_nm=np.sqrt(np.mean(w*w)), centered_rms_nm=np.std(w),
            diagnostic_rms_nm=np.sqrt(np.mean(actual**2)), gram_nm2=cov.tolist(),
            cross_nm2=cov.sum()-np.trace(cov), residual_rms_nm=np.sqrt(cov[-1, -1]),
            group_rms_nm=dict(zip(result["groups"], np.sqrt(np.diag(cov)))))
    return result


def read_samples(source, order):
    with np.load(source, allow_pickle=False) as data:
        required = {"parent_xy", "exit_uv", "opd_nm"}
        extra = {k for k in data.files if k not in required and not k.startswith("mask_")}
        if extra or len(set(data.files)) != len(data.files):
            raise ValueError(f"Unexpected or duplicate arrays: {sorted(extra)}. Equal-area input only")
        masks = {k[5:]: data[k] for k in data.files if k.startswith("mask_")}
        return analyze(data["parent_xy"], data["exit_uv"], data["opd_nm"], masks, order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ: parent_xy, exit_uv, opd_nm, mask_NAME...")
    parser.add_argument("--order", type=int, default=18)
    parser.add_argument("--out", type=Path, help="New JSON file, or stdout if omitted")
    args = parser.parse_args()
    try:
        result = read_samples(args.input, args.order)
        text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as stream:
                print(text, file=stream)
        else:
            print(text)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
