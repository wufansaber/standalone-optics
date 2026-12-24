"""Signed third-order surface sums for a finite, monochromatic refractor."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from ai_zemax.standalone import Surface, directions_from_slopes, paraxial_transfer, trace


S = ("SI", "SII", "SIII", "SIV", "SV")
W = ("W040", "W131", "W222", "W220", "W311")
LABELS = ("id", "lens", "group")


def _number(value, key, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (positive and value <= 0)):
        raise ValueError(f"Invalid {key}: {value!r}")
    return float(value)


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def _prescription(config):
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object")
    extras = set(config) - {"wavelength_nm", "object_index", "field_mm", "marginal_slope",
                            "stop_z_mm", "image_z_mm", "surfaces"}
    if extras:
        raise ValueError(f"Unsupported fields: {sorted(extras)}")
    n0 = _number(config["object_index"], "object_index", True)
    stop = _number(config["stop_z_mm"], "stop_z_mm", True)
    if not isinstance(config["surfaces"], list) or not config["surfaces"]:
        raise ValueError("Expected a nonempty list of refracting surfaces")
    surfaces = []
    ids = set()
    for row in config["surfaces"]:
        if not isinstance(row, dict):
            raise ValueError("Each surface must be an object")
        unknown = set(row) - set(LABELS) - {"z_mm", "index_after", "curvature_mm_inv",
                                          "conic", "a4_mm_inv3", "a6_plus", "aperture_radius_mm"}
        if unknown:
            raise ValueError(f"Unsupported surface fields: {sorted(unknown)}")
        label = row.get("id", str(len(surfaces)+1))
        if (not isinstance(label, str) or not label.strip() or label != label.strip()
                or label in ids):
            raise ValueError("Expected distinct, nonblank surface IDs without padding")
        ids.add(label)
        z = _number(row["z_mm"], "z_mm", True)
        if surfaces and z <= surfaces[-1].vertex_mm:
            raise ValueError("Vertices must increase strictly. Enter a shared surface once.")
        high = row.get("a6_plus", [])
        if not isinstance(high, list):
            raise ValueError("a6_plus must be an array starting with A6")
        even = (0., _number(row.get("a4_mm_inv3", 0), "a4_mm_inv3"),
                *(_number(x, "a6_plus") for x in high))
        aperture = (_number(row["aperture_radius_mm"], "aperture_radius_mm", True)
                    if "aperture_radius_mm" in row else np.inf)
        surfaces.append(Surface(z, _number(row["index_after"], "index_after", True),
                                _number(row["curvature_mm_inv"], "curvature_mm_inv"),
                                _number(row.get("conic", 0), "conic"), even, aperture))
    return n0, stop, surfaces


def _to_plane(surfaces, n0, z):
    before = [s for s in surfaces if s.vertex_mm <= z]
    before.append(Surface(z, before[-1].index_after if before else n0))
    return paraxial_transfer(before, 0., n0)


def stop_matrix(config):
    """[y, n*u] from object z=0 to stop, after refraction for a coincident vertex."""
    n0, stop, surfaces = _prescription(config)
    return _to_plane(surfaces, n0, stop)


def _table(vector, wavelength_mm):
    a, b, c, d, e = vector
    wave = (a/8, b/2, c/2, (c+d)/4, e/2)
    return {"S_mm": dict(zip(S, vector)), "W_mm": dict(zip(W, wave)),
            "W_waves": dict(zip(W, (x/wavelength_mm for x in wave)))}


def _sum(vectors):
    return np.array([math.fsum(col) for col in zip(*vectors)])


def _cubic(surfaces, n0, image, slope, field, chief, total, scale):
    """Extrapolate skew and meridional transverse ray residuals to third order."""
    scales = scale * np.linspace(.25, 1., 9)
    r, h = np.meshgrid([-1., -.5, 0., .5, 1.], [0., .5, 1.])
    r, h = r.ravel(), h.ravel()
    zero = np.zeros_like(h)
    # Meridional Y, sagittal X, sagittal Y, in this order.
    design = np.vstack([np.column_stack(cols) for cols in (
        (r**3, 3*h*r*r, 3*h*h*r, h*h*r, h**3),
        (r**3, zero, h*h*r, h*h*r, zero),
        (zero, h*r*r, zero, zero, h**3))])
    launch = np.vstack((np.column_stack((zero, r*slope+h*chief)),
                        np.column_stack((r*slope, h*chief))))
    origins = np.column_stack((zero, h*field, zero))
    origins = (scales[:, None, None] * np.tile(origins, (2, 1))).reshape(-1, 3)
    slopes = (scales[:, None, None] * launch).reshape(-1, 2)
    ni = surfaces[-1].index_after
    rays = trace([*surfaces, Surface(image, ni)], origins, directions_from_slopes(slopes), n0)
    if not rays.valid.all():
        i = np.flatnonzero(~rays.valid)[0]
        raise ValueError(f"Cubic fit lost a ray at row {rays.failed_surface[i]+1}: {rays.reason[i]}")
    m = _to_plane(surfaces, n0, image)
    dy = rays.points[:, :2] - (m[0, 0]*origins[:, :2] + m[0, 1]*n0*slopes)
    dp = ni*rays.directions[:, :2]/rays.directions[:, 2:] - (
        m[1, 0]*origins[:, :2] + m[1, 1]*n0*slopes)
    # Determinant with the paraxial axial ray. The fixed detector need not be Gaussian.
    residual = (2*n0*slope*(m[1, 1]*dy - m[0, 1]*dp)).reshape(len(scales), 2, -1, 2)
    rhs = np.hstack((residual[:, 0, :, 1], residual[:, 1, :, 0],
                     residual[:, 1, :, 1])) / scales[:, None]**3
    values = np.linalg.lstsq(design, rhs.T, rcond=None)[0].T
    x = (scales/scale)**2
    fit = np.polynomial.polynomial.polyfit(x, values, 3)[0]
    inner = np.polynomial.polynomial.polyfit(x[:-2], values[:-2], 3)[0]
    return {"S_mm": dict(zip(S, fit)), "delta_mm": dict(zip(S, fit-total)),
            "max_abs_delta_mm": max(abs(fit-total)), "max_window_change_mm": max(abs(fit-inner)),
            "max_fit_residual_by_scale_mm": np.max(abs(rhs-values @ design.T), axis=1).tolist(),
            "scales": scales.tolist(), "rays": len(slopes)}


def budget(config, *, check_cubic=False, scale=.06):
    """Calculate signed SI–SV and wave coefficients. No focus or pupil fitting."""
    n0, stop, surfaces = _prescription(config)
    wavelength = _number(config["wavelength_nm"], "wavelength_nm", True) * 1e-6
    image = _number(config["image_z_mm"], "image_z_mm", True)
    field = _number(config["field_mm"], "field_mm")
    slope = _number(config["marginal_slope"], "marginal_slope", True)
    if image <= max(stop, surfaces[-1].vertex_mm):
        raise ValueError("Fixed image must follow the last vertex and stop")
    matrix = _to_plane(surfaces, n0, stop)
    a, b = matrix[0]
    if abs(b*n0) < 1e-13*max(1., stop):
        raise ValueError("Singular stop conjugate: cannot define the chief ray")
    chief = -a*field/(b*n0)
    y, yb, u, ub, n, z = 0., field, slope, chief, n0, 0.
    invariant = -n0*field*slope
    rows, parts, lenses, groups, owners = {}, [], {}, {}, {}
    for row, face in zip(config["surfaces"], surfaces):
        if any(not isinstance(row[key], str) or not row[key].strip() for key in LABELS):
            raise ValueError("Each id, lens and group label must be a nonempty string")
        name, lens, group = (row[k].strip() for k in LABELS)
        if owners.setdefault(lens, group) != group:
            raise ValueError("Conflicting group for one lens")
        gap = face.vertex_mm-z
        y, yb = y+gap*u, yb+gap*ub
        c, nn = face.curvature_mm_inv, face.index_after
        A, B, H = n*(u+c*y), n*(ub+c*yb), n*(y*ub-yb*u)
        if not math.isclose(H, invariant, abs_tol=1e-11, rel_tol=1e-10):
            raise ValueError("Check Lagrange invariant and numerical conditioning")
        un, ubn = A/nn-c*y, B/nn-c*yb
        d, p = un/nn-u/n, c*(1/nn-1/n)
        # Polynomial expressions avoid singular B/A and ybar/y at conjugates.
        sphere = np.array([-A*A*y*d, -A*B*y*d, -B*B*y*d, -H*H*p,
                           -B*(B*B*y*(1/nn**2-1/n**2)-(H+B*y)*yb*p)])
        weight = (nn-n)*np.array([y**4, y**3*yb, y*y*yb*yb, 0., y*yb**3])
        conic = face.conic*c**3*weight
        quartic = 8*face.even_coefficients[1]*weight
        combined = sphere+conic+quartic
        parts.append(combined)
        lenses.setdefault(lens, []).append(combined)
        groups.setdefault(group, []).append(combined)
        rows[name] = {"lens": lens, "group": group, "z_mm": face.vertex_mm,
                      "y_mm": y, "chief_y_mm": yb, "u_in": u, "chief_u_in": ub,
                      "H_mm": H, "sphere_S_mm": dict(zip(S, sphere)),
                      "conic_S_mm": dict(zip(S, conic)), "A4_S_mm": dict(zip(S, quartic)),
                      **_table(combined, wavelength)}
        n, z, u, ub = nn, face.vertex_mm, un, ubn
    if abs(u) < 1e-13*slope:
        raise ValueError("Image conjugate is at infinity or numerically singular")
    total = _sum(parts)
    result = {
        "wavelength_nm": config["wavelength_nm"], "field_mm": field, "marginal_slope": slope,
        "chief_slope": chief, "stop_z_mm": stop, "stop_matrix_y_nu": matrix.tolist(),
        "stop_marginal_y_mm": b*n0*slope, "gaussian_z_mm": z-y/u, "image_z_mm": image,
        "fixed_marginal_y_mm": y+(image-z)*u, "fixed_chief_y_mm": yb+(image-z)*ub,
        "surfaces": rows, "total": _table(total, wavelength),
        "lenses": {k: _table(_sum(v), wavelength) for k, v in lenses.items()},
        "groups": {k: _table(_sum(v), wavelength) for k, v in groups.items()},
    }
    if check_cubic:
        result["cubic"] = _cubic(surfaces, n0, image, slope, field, chief, total,
                                 _number(scale, "scale", True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, help="Write to a new JSON file instead of stdout")
    parser.add_argument("--check-cubic", action="store_true")
    parser.add_argument("--scale", type=float, default=.06, help="Maximum small-ray scale")
    args = parser.parse_args()
    try:
        config = json.loads(args.input.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
        result = budget(config, check_cubic=args.check_cubic, scale=args.scale)
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as stream:
                print(text, file=stream)
        else:
            print(text)
    except (OSError, ValueError, ArithmeticError, KeyError, np.linalg.LinAlgError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
