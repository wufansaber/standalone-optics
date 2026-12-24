"""Fixed-direction real-ray audit at a plane in a coaxial refractor."""
import argparse
import json
from pathlib import Path

import numpy as np

from ai_zemax.standalone import Surface, trace
from seidel_budget import _number, _prescription, _unique, stop_matrix


def _samples(values, name, ndim, minimum):
    if isinstance(values, (list, tuple)) and any(
            isinstance(x, (bool, np.bool_)) for x in np.asarray(values, dtype=object).flat):
        raise ValueError(f"Boolean value in {name}")
    a = np.asarray(values)
    if (a.ndim != ndim or a.dtype.kind not in "fiu" or len(a) < minimum
            or not np.isfinite(a).all() or len(np.unique(a, axis=0)) != len(a)):
        raise ValueError(f"Need >= {minimum} distinct finite samples in {name}, no duplicates")
    return a.astype(float)


def audit(config, fields_mm, directions_uv, stop_radius_mm):
    """Trace the same absolute object directions at each signed Y field."""
    n, z, surfaces = _prescription(config)
    wavelength = _number(config["wavelength_nm"], "wavelength_nm", True)
    radius = _number(stop_radius_mm, "stop_radius_mm", True)
    fields = _samples(fields_mm, "fields_mm", 1, 1)
    uv = _samples(directions_uv, "directions_uv", 2, 2)
    if uv.shape[1] != 2 or 0 not in fields or not (uv == 0).all(axis=1).any():
        raise ValueError("Supply Y=0 and (u,v)=(0,0) in a two-column direction table")
    q = np.sum(uv**2, axis=1)
    if np.any(q >= 1):
        raise ValueError("Directions must have a positive forward cosine")
    matrix = stop_matrix(config)
    b = matrix[0, 1]
    if not np.isfinite(matrix).all() or abs(b*n) < 1e-13*max(z, 1.):
        raise ValueError("Plane is singular for angle mapping")
    if any(s.vertex_mm == z for s in surfaces):
        raise ValueError("Specify a distinct physical plane in a homogeneous gap")
    front = [s for s in surfaces if s.vertex_mm < z]
    if any(not np.isfinite(s.aperture_radius_mm) for s in front):
        raise ValueError("Provide aperture_radius_mm on every upstream surface")
    labels = [str(s.get("id", j+1)) for j, s in enumerate(config["surfaces"][:len(front)])]
    front.append(Surface(z, front[-1].index_after if front else n))
    launch = np.column_stack((uv, np.sqrt(1-q)))
    ideal = b*n*uv
    xy = np.full((len(fields), len(uv), 2), np.nan)
    clear = np.zeros(xy.shape[:2], dtype=bool)
    field_stats, losses = [], []
    for i, y in enumerate(fields):
        rays = trace(front, (0., y, 0.), launch, n)
        hits = rays.points[:, :2]
        gap = radius - np.linalg.norm(hits, axis=1)
        ok = rays.valid & (gap >= 0)
        xy[i], clear[i] = hits, ok
        for j in np.flatnonzero(~ok):
            k = rays.failed_surface[j]
            losses.append(dict(field_mm=y, uv=uv[j].tolist(),
                               face=labels[k] if 0 <= k < len(labels) else "plane",
                               cause=str(rays.reason[j]) if k >= 0 else "stop_radius"))
        row = dict(field_mm=y, transmitted=int(ok.sum()), min_margin_um=None,
                   max_error_um=None, worst_uv=None, residual_xy_um=None)
        if rays.valid.any():
            row["min_margin_um"] = 1e3*gap[rays.valid].min()
        if ok.any():
            residual = (hits-ideal)*1e3
            error = np.linalg.norm(residual, axis=1)
            j = np.where(ok, error, -1).argmax()
            row.update(max_error_um=error[j], worst_uv=uv[j].tolist(),
                       residual_xy_um=residual[j].tolist())
        field_stats.append(row)
    common = clear.all(axis=0)
    spans = []
    for j in np.flatnonzero(common):
        hit = xy[:, j]
        dist = np.linalg.norm(hit[:, None] - hit[None, :], axis=2)
        np.fill_diagonal(dist, -1.)
        i, k = np.unravel_index(dist.argmax(), dist.shape)
        spans.append(dict(uv=uv[j].tolist(), separation_um=dist[i, k]*1e3 if i != k else None,
                          field_pair_mm=[fields[i], fields[k]] if i != k else None,
                          hit_xy_mm=hit.tolist()))
    return dict(wavelength_nm=wavelength, plane_z_mm=z, object_index=n,
                matrix_y_nu=matrix.tolist(), sine_scale_mm=b*n, stop_radius_mm=radius,
                coverage="complete" if not losses else "incomplete",
                directions_requested=len(uv), common_count=len(spans), losses=losses,
                fields=field_stats, axial=field_stats[list(fields).index(0.)],
                max_separation=(max(spans, key=lambda s:s["separation_um"], default=None)
                                if len(fields) > 1 else None),
                common=spans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prescription", type=Path)
    parser.add_argument("sampling", type=Path)
    parser.add_argument("--out", type=Path, help="New JSON file. Default is stdout.")
    args = parser.parse_args()
    try:
        rx, samples = (json.loads(p.read_text("utf-8-sig"), object_pairs_hook=_unique)
                       for p in (args.prescription, args.sampling))
        result = audit(rx, **samples)
        text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if args.out:
            with args.out.open("x", encoding="utf-8") as stream:
                print(text, file=stream)
        else:
            print(text)
        if result["losses"]:
            parser.exit(2, "Incomplete common support. See losses in output.\n")
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
