"""Physical and interface checks for the signed Seidel budget."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from seidel_budget import S, budget, stop_matrix


def example():
    return {
        "wavelength_nm": 550, "object_index": 1, "field_mm": 3, "marginal_slope": .12,
        "stop_z_mm": 50, "image_z_mm": 140,
        "surfaces": [
            dict(id="A", lens="E", group="front", z_mm=60, curvature_mm_inv=.025,
                 index_after=1.5, conic=-.2, a4_mm_inv3=1e-6),
            dict(id="B", lens="E", group="front", z_mm=64, curvature_mm_inv=-.025,
                 index_after=1),
        ],
    }


def values(row, key="S_mm"):
    return np.array([row[key][name] for name in S])


class SeidelBudgetTest(unittest.TestCase):
    def test_known_sum_and_conversion(self):
        result = budget(example())
        np.testing.assert_allclose(values(result["total"]),
                                   [.10762467192, -.01457128386, .004696975755,
                                    .00216, -.00121002832125], atol=1e-14, rtol=0)
        s = values(result["total"])
        self.assertAlmostEqual(result["total"]["W_waves"]["W220"], (s[2]+s[3])/(4*.00055))
        a = result["surfaces"]["A"]
        inc = 8*.5*1e-6*(60*.12)**4
        self.assertAlmostEqual(a["A4_S_mm"]["SI"], inc)
        self.assertAlmostEqual(a["conic_S_mm"]["SI"], inc*(-.2)*.025**3/(8e-6))
        np.testing.assert_allclose(values(a), sum(values(a, key) for key in
                                   ["sphere_S_mm", "conic_S_mm", "A4_S_mm"]))

    def test_meridional_and_skew_cubic_in_immersion(self):
        c = example()
        c["object_index"] = 1.2
        c["surfaces"][-1]["index_after"] = 1.3
        c["surfaces"][0]["a6_plus"] = [1e-9, -1e-13]
        c["stop_z_mm"] = 62
        check = budget(c, check_cubic=True)
        self.assertLess(check["cubic"]["max_abs_delta_mm"], 2e-9)
        self.assertLess(check["cubic"]["max_window_change_mm"], 2e-9)
        self.assertEqual(check["image_z_mm"], c["image_z_mm"])
        other = budget(dict(c, image_z_mm=165), check_cubic=True)
        self.assertLess(other["cubic"]["max_abs_delta_mm"], 2e-9)
        np.testing.assert_array_equal(values(check["total"]), values(other["total"]))
        self.assertNotEqual(check["fixed_marginal_y_mm"], other["fixed_marginal_y_mm"])
        self.assertAlmostEqual(np.linalg.det(stop_matrix(c)), 1.)
        self.assertAlmostEqual(stop_matrix(c)[0] @ [c["field_mm"], 1.2*check["chief_slope"]], 0.)

    def test_explicit_partitions_and_homogeneity(self):
        c = example()
        c["surfaces"].append(dict(id="C", lens="coupler", group="back", z_mm=85,
                                  curvature_mm_inv=.01, index_after=1.3))
        result = budget(c)
        for section in ("surfaces", "lenses", "groups"):
            np.testing.assert_allclose(sum(map(values, result[section].values())),
                                       values(result["total"]), atol=1e-14)
        scaled = budget(dict(c, marginal_slope=.06, field_mm=-6))
        exponents = np.array([0, 1, 2, 2, 3])
        for name, row in result["surfaces"].items():
            np.testing.assert_allclose(values(scaled["surfaces"][name]),
                                       values(row)*.5**(4-exponents)*(-2)**exponents, atol=1e-14)

    def test_zero_incidence_and_zero_height(self):
        c = example()
        c["surfaces"][0].update(curvature_mm_inv=-1/60, conic=0., a4_mm_inv3=0.)
        result = budget(c, check_cubic=True)
        self.assertAlmostEqual(values(result["surfaces"]["A"])[0], 0.)
        self.assertLess(result["cubic"]["max_abs_delta_mm"], 2e-9)
        c["surfaces"][0].update(curvature_mm_inv=.1)
        c["surfaces"][1].update(z_mm=105, a4_mm_inv3=1e-7)
        result = budget(c, check_cubic=True)
        self.assertAlmostEqual(result["surfaces"]["B"]["y_mm"], 0.)
        self.assertLess(result["cubic"]["max_abs_delta_mm"], 2e-9)
        with self.assertRaisesRegex(ValueError, "Singular stop"):
            budget(dict(c, stop_z_mm=105))

    def test_validation_and_lost_ray(self):
        for change in ({"id": "A"}, {"z_mm": 30}, {"group": "back"}, {"index_after": -1},
                       {"a2": .001}, {"conic": float("nan")}, {"index_after": True}):
            c = example()
            c["surfaces"][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                budget(c)
        c = example()
        with self.assertRaises(ValueError):
            budget(dict(c, field_mm=float("inf")))
        with self.assertRaises(ValueError):
            budget(dict(c, image_z_mm=60))
        c["surfaces"][0]["aperture_radius_mm"] = .01
        with self.assertRaisesRegex(ValueError, "aperture"):
            budget(c, check_cubic=True)


if __name__ == "__main__":
    unittest.main()
