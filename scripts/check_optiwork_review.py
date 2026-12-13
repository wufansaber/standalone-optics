"""Read-only consistency checks for Optiwork audit and tolerance JSON exports."""
import argparse
import json
import math
from pathlib import Path


def require(condition, error):
    if not condition:
        raise ValueError(error)


def number(v):
    require(type(v) in (int, float) and math.isfinite(v), "Expected a finite number")
    return v


def equal(a, b, label):
    require(math.isclose(number(a), number(b), rel_tol=1e-10, abs_tol=1e-9), label)


def reports(doc):
    if not isinstance(doc, dict):
        return
    if doc.get("kind") in ("manufacturing_audit", "tolerance_analysis"):
        yield doc
        return
    if doc.get("ok") is False:
        raise ValueError("Optiwork returned an error")
    for key in ("result", "data", "report"):
        if key in doc:
            yield from reports(doc[key])
    for item in doc.get("results", []):
        yield from reports(item)


def manufacturing(doc, expect_pieces=None, expect_bores=None):
    require(doc.get("strict_gate") is True and doc.get("status") == "passed"
            and doc.get("passed") is True and doc.get("eligible") is True,
            "Strict nominal gate did not pass")
    require(doc["missing"] == [] and doc["violations"] == [], "Open violations or missing evidence")
    require(doc["completion"]["nominalGeometry"] == "passed"
            and doc["completion"]["rayEnvelope"] == "passed_sampled_domain", "Incomplete coverage")
    lenses = doc["lenses"]
    n = len(lenses)
    require(n > 0 and (expect_pieces is None or n == expect_pieces), "Unexpected lens count")
    pairs = doc["solidClearance"]["gaps"]
    expected = {(a, b) for a in range(1, n+1) for b in range(a+1, n+1)}
    require(len(pairs) == len(expected) and {(p["left_lens"], p["right_lens"]) for p in pairs} == expected,
            "Missing or duplicate pair")
    require(doc["checks"] and all(c.get("passed") is True for c in doc["checks"]), "Failed nominal check")
    cut = 0
    for i, lens in enumerate(lenses, 1):
        require(lens["lens"] == i, "Incorrect piece sequence")
        if "finished_face_witness" in lens:
            cut += 1
            w = lens["finished_face_witness"]
            limits = lens["effective_limits"]
            threshold = number(limits["minimum_face_distance_mm"]) + number(limits["face_distance_budget_mm"])
            require(0 < number(w["lower_bound_mm"]) <= number(w["upper_bound_mm"])
                    and w["lower_bound_mm"] >= threshold, "Unproven finished wall")
    env = doc["rayEnvelope"]
    require(env["includes_exact_rim"] is True and env["failed_rays"] == 0 and env["rays"] > 0
            and sum(g["rays"] for g in env["groups"]) == env["rays"]
            and all(g["failed_rays"] == 0 for g in env["groups"]), "Incomplete or failed sampled rays")
    bores = doc.get("boreClearance", [])
    require(expect_bores is None or len(bores) == expect_bores, "Unexpected bore count")
    require(len({b["name"] for b in bores}) == len(bores)
            and all(number(b["clearance_mm"]) > 0 for b in bores), "Duplicate or blocked bore")
    return dict(kind=doc["kind"], pieces=n, pairs=len(pairs), finished_profiles=cut,
                bores=len(bores), sampled_rays=env["rays"], scope="nominal sampled checks only")


def tolerance(doc):
    require(doc["status"] == "complete", "Unfinished tolerance report")
    cfg, summary, trials = doc["settings"], doc["summary"], doc["trials"]
    replay = cfg.get("replayTrial")
    expected = ([replay] if replay is not None else list(range(1, cfg["trials"]+1))
                if cfg["mode"] in ("both", "monte_carlo") else [])
    require([r["index"] for r in trials] == expected, "Missing or duplicated Monte Carlo trials")
    require(all(type(t["valid"]) is bool for t in trials), "Invalid validity flag")
    passed = sum(t["status"] == "pass" for t in trials)
    valid = sum(t["valid"] for t in trials)
    violated = sum(t["valid"] and t["status"] == "fail" for t in trials)
    for key, val in (("totalTrials", len(expected)), ("passedTrials", passed), ("validTrials", valid),
                     ("failedTrials", len(expected)-valid), ("violatedTrials", violated)):
        require(summary[key] == val, "Inconsistent "+key)
    if expected and cfg["limits"]:
        equal(summary["yieldPercent"], 100*passed/len(expected), "Invalid denominator")
    else:
        require(summary["yieldPercent"] is None, "Undefined pass fraction must be null")
    endpoints = doc["sensitivities"]
    expected_rows = [row["row"] for row in doc["activeRows"]] if (
        replay is None and cfg["mode"] in ("sensitivity", "both")) else []
    require([e["row"] for e in endpoints] == expected_rows, "Missing sensitivity endpoints")
    cases = [doc["nominal"], *trials, *(e[k] for e in endpoints for k in ("min", "max"))]
    comp = cfg["compensator"]
    for t in cases:
        if t["valid"] is False:
            require(t["status"] == "fail" and t.get("reasons"), "Invalid sample silently accepted")
            continue
        require(t["valid"] is True and t["status"] in (("pass","fail") if cfg["limits"] else ("measured",)),
                "Unexpected trial status")
        if comp["mode"] == "lens_translation":
            c = t["compensation"]
            i = comp["surface"]
            require(c["mode"] == comp["mode"] and c["surface"] == i and c["rearSurface"] == i+2
                    and c["movedSurfaces"] == [i+1, i+2], "Wrong compensation surfaces")
            shift = number(c["shiftMm"])
            require(comp["min"] <= shift <= comp["max"] and c["spacingAfterMm"] > 0
                    and c["rearSpacingAfterMm"] > 0, "Travel or spacing violation")
            equal(c["spacingAfterMm"] - c["spacingBeforeMm"], shift, "Front gap does not follow shift")
            equal(c["rearSpacingBeforeMm"] - c["rearSpacingAfterMm"], shift, "Rear gap does not oppose shift")
            equal(c["downstreamShiftMm"], 0., "Compensator displaced downstream surfaces")
        for key, metric, group in (("maxChiefDriftUm", "worstChiefDriftUm", "groups"),
                                   ("maxCentroidDriftUm", "worstCentroidDriftUm", "fields")):
            if key not in cfg["limits"] and comp["mode"] != "lens_translation":
                continue
            peak = max(math.hypot(number(q["driftXum"]), number(q["driftYum"])) for q in t[group])
            equal(t["metrics"][metric], peak, "Drift norm mismatch")
            if key in cfg["limits"] and peak > cfg["limits"][key]:
                require(t["status"] == "fail", "Drift exceeded limit without failure")
    return dict(kind=doc["kind"], requested=len(expected), passed=passed, invalid=len(expected)-valid,
                over_limits=violated, replay=replay, sensitivity_rows=len(endpoints),
                nominal_status=doc["nominal"]["status"], scope="report consistency only")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("--pieces", type=int)
    ap.add_argument("--bores", type=int)
    args = ap.parse_args()
    try:
        docs = list(reports(json.loads(args.file.read_text(encoding="utf-8-sig"))))
        require(docs, "No supported Optiwork reports")
        if args.pieces is not None or args.bores is not None:
            require(any(d["kind"] == "manufacturing_audit" for d in docs), "Missing manufacturing audit")
        result = [manufacturing(d, args.pieces, args.bores) if d["kind"] == "manufacturing_audit"
                  else tolerance(d) for d in docs]
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError) as error:
        ap.exit(1, f"Review failed: {error}\n")


if __name__ == "__main__":
    main()
