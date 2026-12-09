"""Thickness gate for coaxial spherical neutral prescriptions with explicit mechanical radii."""
import argparse
import hashlib
import json
import math
from pathlib import Path

NUMERICAL_LIMIT_TOL_MM = 1e-9


def real(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (positive and value <= 0)):
        raise ValueError(f"{name}: expected a finite {'positive ' if positive else ''}number")
    return float(value)


def sag(c, r):
    x = c*r
    if abs(x)>1.0:
        raise ValueError("spherical contour exceeds its domain")
    return c*r*r/(1+math.sqrt(1-x*x))


def check_nominal_thickness(model, policy):
    rows, z, names = (model[k] for k in ("surface_rows", "vertices_mm", "material_names"))
    types = model.get("surface_types", ["STANDARD"]*len(rows))
    if not len(rows)==len(z)==len(types) or len(names)!=len(rows)+1:
        raise ValueError("inconsistent neutral prescription surface/vertex/material arrays")
    if model.get("surface_model_data") or model.get("front_annuli"):
        raise ValueError("unsupported mechanical or optical profile data")
    limits = ("min_center_mm", "min_finished_mm", "min_blank_edge_mm")
    if set(policy)-{"scope", *limits, "blank_diameter_add_mm", "by_front_surface"}:
        raise ValueError("unknown thickness policy field")
    overrides = policy.get("by_front_surface", {})
    annulus = model.get("front_annulus")
    if annulus is not None:
        annulus_surface = annulus.get("surface_number",annulus.get("optical_surface"))
        if not isinstance(annulus_surface,int):
            raise ValueError("front annulus has no surface number")
    else:
        annulus_surface = None
    regions = [(key.removesuffix("_surface_range"), model[key])
               for key in ("objective_surface_range", "tube_surface_range") if key in model]
    if not regions:
        regions = [("lens", (1, len(rows)))]
    covered = {i for i, medium in enumerate(names[1:-1],1) if medium != "AIR"}
    if "cover_surface_range" in model:
        lo, hi = model["cover_surface_range"]
        covered.difference_update(range(lo,hi))
    visited = set()
    result = []
    for group,(lo,hi) in regions:
        if not 1<=lo<hi<=len(rows):
            raise ValueError(f"{group}: invalid surface range")
        for i in range(lo-1,hi-1):
            glass = names[i+1]
            if glass == "AIR" or i+1 not in covered:
                continue
            if i+1 in visited:
                raise ValueError("overlapping lens ranges")
            visited.add(i+1)
            entry = {"group":group, "front_surface":i+1,"back_surface":i+2,"glass":glass}
            problems, warnings = [], []
            result.append(entry | {"failures":problems, "warnings":warnings})
            local = overrides.get(str(i+1),{})
            if set(local)-{*limits,"glass"}:
                raise ValueError(f"S{i+1}: unknown thickness override field")
            if local.get("glass",glass)!=glass:
                raise ValueError(f"S{i+1}: material does not match the thickness override")
            spec = {k:real(local.get(k,policy[k]),k,positive=True)
                    if k in policy else real(local[k],k,positive=True)
                    for k in limits if k in policy or k in local}
            result[-1]["limits_mm"] = spec
            blank_floor = spec.get("min_blank_edge_mm")
            blank_add = real(policy.get("blank_diameter_add_mm",1.),
                             "blank_diameter_add_mm",positive=True)
            try:
                if any(kind not in ("STANDARD","SPHERE","PLANE") for kind in types[i:i+2]):
                    raise ValueError("unsupported surface type")
                rf,rb = [real(x.get("mechanical_radius_mm"),"mechanical radius",positive=True)
                         for x in rows[i:i+2]]
                cf,cb = [real(x.get("curvature_mm_inv",0.),"curvature") for x in rows[i:i+2]]
                ct = real(z[i+1],"back vertex")-real(z[i],"front vertex")
                cut = None
                if i+1==annulus_surface:
                    cut = real(annulus.get("cutoff_radius_mm",annulus.get("start_radius_mm")),
                               "front annulus start",positive=True)
                    radius = real(annulus.get("outer_radius_mm"),"front annulus OD/2",positive=True)
                    if not cut<radius<=rb+1e-8 or abs(rf-cut)>1e-8:
                        raise ValueError("front annulus and mechanical radii disagree")
                    plane = real(annulus.get("axial_plane_z_mm", z[i]+sag(cf,cut)), "annulus plane")
                    if abs(plane-z[i]-sag(cf,cut))>1e-7:
                        raise ValueError("front annulus profile is not continuous")
                else:
                    if abs(rf-rb)>1e-8:
                        raise ValueError("unequal face radii require a complete stepped contour")
                    radius = rf

                def thickness(r):
                    return ct+sag(cb,r)-sag(cf,min(r,cut) if cut is not None else r)

                # On each spherical/spherical or plane/spherical interval the
                # sign of t'(r) is constant, so its endpoints give the exact minimum.
                edge = thickness(radius)
                points = [(ct,0.),(edge,radius)]
                if cut is not None:
                    points.append((thickness(cut),cut))
                minimum,r_min = min(points)
                result[-1].update(center_mm=ct,finished_diameter_mm=2*radius,finished_edge_mm=edge,
                                  finished_min_mm=minimum,finished_min_radius_mm=r_min,
                                  trial_blank_diameter_mm=2*radius+blank_add)
                if minimum<=0:
                    problems.append("nonpositive_finished_thickness")
                if ct+NUMERICAL_LIMIT_TOL_MM<spec.get("min_center_mm",0.):
                    problems.append("center_below_limit")
                if minimum+NUMERICAL_LIMIT_TOL_MM<spec.get("min_finished_mm",0.):
                    problems.append("finished_min_below_limit")
                try:
                    # For the flat relief this assumes the annulus already
                    # exists at the trial blank stage; the actual route is separate.
                    blank = thickness(radius+blank_add/2)
                    result[-1]["trial_blank_edge_mm"] = blank
                    if blank_floor is not None and blank+NUMERICAL_LIMIT_TOL_MM<blank_floor:
                        problems.append("trial_blank_edge_below_limit")
                    elif blank_floor is None and blank<.70:
                        warnings.append("trial_blank_edge_below_0.70_mm_reference")
                except ValueError:
                    (problems if blank_floor is not None else warnings).append("trial_blank_outside_domain")
            except ValueError as error:
                problems.append(str(error))
    if not result or covered!=visited or set(overrides)-{str(i) for i in visited}:
        raise ValueError("lens ranges or thickness overrides do not match all glass intervals")
    return {"scope":policy.get("scope","rotational spherical lens geometry"),
            "numerical_limit_tolerance_mm":NUMERICAL_LIMIT_TOL_MM,
            "status":"fail" if any(x["failures"] for x in result) else "pass",
            "blank_profile_assumption":"finished profiles extended to trial blank OD; front flat relief, if present, retained",
            "elements":result}


def check(model, policy):
    """Conservative candidate gate, with nominal axial results kept separately."""
    from optical_process_screen import screen
    from optical_process_screen import strengthen_policy
    try:
        policy=strengthen_policy(model,policy)
    except (KeyError,TypeError,ValueError,OverflowError) as error:
        return {"status":"unverified","reason":str(error),"conservative_candidate_eligible":False,
                "manufacturing_release":False,"assembly_release":False}
    extended = {"min_face_separation_mm", "min_optical_edge_reserve_mm",
                "process_min_abs_radius_over_diameter", "diameter_scaled_thickness",
                "max_clear_to_mechanical_diameter_ratio", "process_profile_id", "process_profile_sha256"}
    axial_policy = {k:v for k,v in policy.items() if k not in extended}
    if "by_front_surface" in axial_policy:
        axial_policy["by_front_surface"] = {
            k:{a:b for a,b in v.items() if a not in {"min_face_separation_mm"}}
            for k,v in axial_policy["by_front_surface"].items()}
    result = check_nominal_thickness(model, axial_policy)
    result["nominal_thickness_status"] = result["status"]
    try:
        process = screen(model, policy)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        process = {"status":"unverified", "reason":str(error),
                   "manufacturing_screen_eligible":False}
    result["process_screen"] = process
    result["effective_policy"] = policy
    eligible = (result["nominal_thickness_status"]=="pass" and
                process["manufacturing_screen_eligible"])
    result.update(status="pass" if eligible else "fail", conservative_candidate_eligible=eligible,
                  manufacturing_release=False, assembly_release=False,
                  pass_scope="Conservative nominal lens geometry/process screen only; no supplier or assembly release")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--policy",type=Path)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    raw = args.model.read_bytes()
    model = json.loads(raw.decode("utf-8-sig"))
    policy = json.loads(args.policy.read_text(encoding="utf-8-sig")) if args.policy else {}
    try:
        result = check(model,policy)
    except (KeyError, TypeError, ValueError) as error:
        result = {"status":"unverified","reason":str(error)}
    result["model_sha256"] = hashlib.sha256(raw).hexdigest()
    data = json.dumps(result,indent=2,allow_nan=False,ensure_ascii=False)+"\n"
    if args.out:
        args.out.write_text(data,encoding="utf-8")
    else:
        print(data,end="")
    return 0 if result["status"]=="pass" else 2


if __name__=="__main__":
    raise SystemExit(main())
