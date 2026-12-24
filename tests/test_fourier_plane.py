"""Real-ray Fourier diagnostics, including sign, coverage and common support."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fourier_plane import audit
from seidel_budget import budget


class FourierTest(unittest.TestCase):
    def setUp(self):
        # Uniform medium. A=D=1, nB=z. Height uses tan(theta) for these real rays.
        self.rx = dict(wavelength_nm=510, stop_z_mm=10, object_index=1.4,
                       surfaces=[dict(id="plate", z_mm=5, index_after=1.4,
                                      curvature_mm_inv=0, aperture_radius_mm=12)])
        self.directions = [[0., 0.], [0., -.6], [.36, .48]]

    def test_sine_is_not_tangent_or_relative_aiming(self):
        r = audit(self.rx, [-2., 0., 1.], self.directions, 12.)
        self.assertEqual(r["coverage"], "complete")
        self.assertAlmostEqual(r["sine_scale_mm"], 10.)
        self.assertAlmostEqual(r["axial"]["max_error_um"], 1500.)
        self.assertAlmostEqual(r["max_separation"]["separation_um"], 3000.)
        np.testing.assert_allclose(r["common"][1]["hit_xy_mm"], [[0,-9.5],[0,-7.5],[0,-6.5]])
        np.testing.assert_allclose(r["common"][2]["hit_xy_mm"][1], [4.5, 6.])

    def test_shared_front_group_prescription(self):
        refs = Path(__file__).resolve().parents[1] / "references"
        rx, sampling = (json.loads((refs/name).read_text(encoding="utf8")) for name in
                        ("front-relay.example.json", "front-sampling.example.json"))
        r = audit(rx, **sampling)
        s = budget(rx, check_cubic=True)
        np.testing.assert_allclose(r["matrix_y_nu"], s["stop_matrix_y_nu"])
        self.assertAlmostEqual(r["axial"]["max_error_um"], 41.4861323, places=5)
        self.assertAlmostEqual(r["max_separation"]["separation_um"], 96.3582927, places=5)
        self.assertLess(s["cubic"]["max_abs_delta_mm"], 1e-9)
        self.assertAlmostEqual(s["total"]["S_mm"]["SII"], 0.)

    def test_on_axis_only_is_not_evidence_of_angular_registration(self):
        r = audit(self.rx, [0.], self.directions, 12.)
        self.assertIsNone(r["max_separation"])
        self.assertIsNone(r["common"][1]["field_pair_mm"])

    def test_clipped_directions_are_not_filled_or_discarded(self):
        r = audit(self.rx, [0., -2.], self.directions, 8.)
        self.assertEqual((r["common_count"], r["coverage"]), (2, "incomplete"))
        self.assertEqual(r["losses"][0]["cause"], "stop_radius")
        self.assertAlmostEqual(r["fields"][1]["min_margin_um"], -1500.)
        self.rx["surfaces"][0]["aperture_radius_mm"] = .5
        r = audit(self.rx, [0., 2.], self.directions, 8.)
        self.assertEqual(r["common_count"], 0)
        self.assertIsNone(r["max_separation"])
        self.assertEqual(r["losses"][0]["face"], "plate")

    def test_invalid_samples(self):
        for fields, directions in (([0, 0], self.directions), ([1, 2], self.directions),
                                   ([False, 1.5], self.directions), ([0], [[0, 0], [False, .5]]),
                                   ([0], [[0, 0], [1, 0]]), ([0], [[0, 0], [np.nan, 0]])):
            with self.assertRaises(ValueError):
                audit(self.rx, fields, directions, 8.)
        del self.rx["surfaces"][0]["aperture_radius_mm"]
        with self.assertRaisesRegex(ValueError, "aperture"):
            audit(self.rx, [0.], self.directions, 8.)

    def test_unsupported_geometry_is_not_silently_ignored(self):
        for changes in (dict(stop_tilt_deg=20), dict(object_z_mm=2), dict(units="cm")):
            with self.assertRaisesRegex(ValueError, "Unsupported fields"):
                audit(dict(self.rx, **changes), [0.], self.directions, 8.)
        self.rx["surfaces"].append(dict(self.rx["surfaces"][0], z_mm=6))
        with self.assertRaisesRegex(ValueError, "surface IDs"):
            audit(self.rx, [0.], self.directions, 8.)
