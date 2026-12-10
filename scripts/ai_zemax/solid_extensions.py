"""Signed separation of facing lens profiles continued to a mounting radius.

Coordinates are (r,z) in mm. A positive gap at the smaller OD says nothing
about the annulus beyond it. Subtractive annular cuts are finite in radius.
"""
import math
import re

import numpy as np


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_extension_policy(entries):
    if not isinstance(entries, dict):
        raise ValueError("interface_extensions must be an object keyed by adjacent lens numbers, e.g. 3:4")
    for key, row in entries.items():
        if not isinstance(key, str) or not re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", key):
            raise ValueError("Invalid interface_extensions lens pair")
        left, right = map(int, key.split(":"))
        if right != left + 1 or not isinstance(row, dict):
            raise ValueError("Declare each extension between adjacent physical lenses")
        allowed = {"mount_radius_mm", "minimum_gap_mm", "gap_budget_mm", "left_land", "right_land"}
        if row.keys() - allowed or not _finite(row.get("mount_radius_mm")) or row["mount_radius_mm"] <= 0:
            raise ValueError("Declare a finite positive mount_radius_mm")
        for name in ("minimum_gap_mm", "gap_budget_mm"):
            if name in row and (not _finite(row[name]) or row[name] < 0):
                raise ValueError(f"Invalid {name} in interface_extensions")
        for name in ("left_land", "right_land"):
            if name not in row:
                continue
            land = row[name]
            fields = {"start_radius_mm", "end_radius_mm", "plane_z_mm"}
            if not isinstance(land, dict) or land.keys() != fields or not all(_finite(v) for v in land.values()):
                raise ValueError("Each annular cut needs its start/end radii and axial plane coordinate")
            if not 0 <= land["start_radius_mm"] < land["end_radius_mm"]:
                raise ValueError("An annular cut must have positive radial width")


def _second_bound(surface, end):
    c = surface.curvature_mm_inv
    domain = min(1., 1.-(1.+surface.conic)*(c*end)**2)
    if domain <= 0.:
        raise ValueError("The continued surface reaches a singular or undefined sag")
    bound = abs(c)/domain**1.5
    for i, a in enumerate(surface.even_coefficients, 1):
        bound += abs(a)*(2*i)*(2*i-1)*end**(2*i-2)
    if not math.isfinite(bound):
        raise ValueError("Unbounded surface curvature in the extension")
    return bound


def _profile_gap(left, right, lo, hi, cuts):
    """Return min bounds and first zero, including both sides of each step."""
    curv = [_second_bound(s, hi) for s in (left, right)]
    spherical = all(s.conic == 0 and not any(s.even_coefficients) for s in (left, right))
    boundaries = sorted({lo, hi, *(v[k] for v in cuts if v for k in ("start_radius_mm", "end_radius_mm")
                                   if lo < v[k] < hi)})
    lower = upper = math.inf
    location = crossing = None
    earlier_unresolved = False
    for start, end in zip(boundaries, boundaries[1:]):
        # Both closed limits matter at an abrupt land. The more protruding
        # profile includes its vertical transition wall at the step.
        planes = [v["plane_z_mm"] if v and v["start_radius_mm"] <= (start+end)/2 <= v["end_radius_mm"]
                  else None for v in cuts]

        def branches(r):
            raw = [s.vertex_mm + s.sag_and_gradient(r*r)[0] for s in (left, right)]
            back = [(raw[0],curv[0])]
            front = [(raw[1],curv[1])]
            if planes[0] is not None:
                back.append((np.full_like(r,planes[0]),0.))
            if planes[1] is not None:
                front.append((np.full_like(r,planes[1]),0.))
            # Finished glass is min(raw, plane) at a rear cut and max at a
            # front cut. This models the material actually available to grind.
            return [(fz-bz, fc+bc) for fz,fc in front for bz,bc in back]

        for count in (129, 513, 2049):
            r = np.linspace(start,end,count)
            candidates = branches(r)
            gap = np.maximum.reduce([v for v,_ in candidates])
            # Spherical pair differences (and sphere/plane differences) are
            # monotone on a finite branch. For general profiles bound the
            # straight-line interpolation error via sup|d²z/dr²| h²/8.
            h = (end-start)/(count-1)
            cell_lo = np.maximum.reduce([np.minimum(v[:-1],v[1:]) - (0. if spherical else k*h*h/8)
                                         for v,k in candidates])
            if not np.all(np.isfinite(gap)) or not np.all(np.isfinite(cell_lo)):
                raise ValueError("Invalid extended profile")
            if (float(gap.min()-cell_lo.min()) < 1e-7 and
                    not np.any((cell_lo <= 0) & (gap[:-1] > 0) & (gap[1:] > 0))):
                break
        lower = min(lower,float(cell_lo.min()))
        i = int(np.argmin(gap))
        if float(gap[i]) < upper:
            upper, location = float(gap[i]),float(r[i])
        if crossing is None:
            neg = np.flatnonzero(gap <= 0)
            stop = int(neg[0]) if len(neg) else len(gap)
            possible = (cell_lo <= 0) & (gap[:-1] > 0) & (gap[1:] > 0)
            earlier_unresolved |= bool(possible[:max(0,stop-1)].any())
            if len(neg):
                j = int(neg[0])
                if j == 0:
                    crossing = float(r[0])
                else:
                    a,b = float(r[j-1]),float(r[j])
                    for _ in range(52):
                        mid=(a+b)/2
                        if max(float(v) for v,_ in branches(np.asarray(mid))) > 0:
                            a=mid
                        else:
                            b=mid
                    crossing = b
    return dict(minimum_axial_gap_mm=upper, minimum_lower_bound_mm=lower,
                radius_at_min_mm=location, first_crossing_radius_mm=None if earlier_unresolved else crossing,
                first_observed_nonpositive_radius_mm=crossing)


def review_interface(left_rear, right_front, left_radius_mm, right_radius_mm, policy, left_lens, right_lens):
    entries = (policy or {}).get("interface_extensions", {})
    validate_extension_policy(entries)
    row = entries.get(f"{left_lens}:{right_lens}")
    small,large = sorted((left_radius_mm,right_radius_mm))
    outer = row["mount_radius_mm"] if row else large
    if outer <= small:
        return {"status":"not_applicable", "basis":"specified_mount_radius" if row else "equal_diameters",
                "inner_radius_mm":small, "outer_radius_mm":outer}
    basis = "specified_mount_radius" if row else "larger_mechanical_radius_screen"
    result = dict(basis=basis, inner_radius_mm=small, outer_radius_mm=outer, status="incomplete",
                  geometry_status="unknown", left_lens=left_lens, right_lens=right_lens)
    try:
        raw = _profile_gap(left_rear,right_front,small,outer,(None,None))
        result.update(raw)
        result["uncut"] = raw.copy()
        cuts = [(row or {}).get(key) for key in ("left_land","right_land")]
        if any(cuts):
            result.update(_profile_gap(left_rear,right_front,small,outer,cuts))
            result["profile"]="declared_subtractive_annular_cuts"
        else:
            result["profile"]="continued_parent_faces"
        result["uncut_interference"] = raw["minimum_axial_gap_mm"] < 0.
        target=(row or {}).get("minimum_gap_mm",0.)+(row or {}).get("gap_budget_mm",0.)
        result["required_gap_including_budget_mm"]=target
        if result["minimum_axial_gap_mm"] <= 0.:
            result["geometry_status"]="interference" if result["minimum_axial_gap_mm"] < 0 else "touching"
            result["status"]="failed" if row else "incomplete"
        elif result["minimum_axial_gap_mm"] < target:
            result.update(geometry_status="below_minimum",status="failed")
        elif result["minimum_lower_bound_mm"] > 0 and result["minimum_lower_bound_mm"] >= target:
            result["geometry_status"]="separated"
            if row:
                result["status"]="passed"
    except (ValueError, FloatingPointError, OverflowError) as err:
        result["reason"]=str(err)
    return result
