"""Optical diagnostics on clipped, nonorthogonal real pupils."""
import io
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pupil_modes import analyze, read_samples


def sample():
    x, y = np.meshgrid(*[np.linspace(-1., 1., 33)]*2)
    disk = x*x + y*y <= 1
    xy = np.column_stack((x[disk], y[disk]))
    x, y = xy.T
    z20 = np.sqrt(3)*(2*(x*x+y*y)-1)
    z22 = np.sqrt(6)*(x*x-y*y)
    z31 = np.sqrt(8)*x*(3*(x*x+y*y)-2)
    return xy, .1*xy, 11 + 8*x - 3*y + z20*5 + z22*2 - 4*z31, {"right": x > -.1, "all": disk[disk]}


class ModesTest(unittest.TestCase):
    def test_parent_fit_and_mask_cross_terms(self):
        xy, d, w, masks = sample()
        original = w.copy()
        r = analyze(xy, d, w, masks)
        self.assertEqual(r["rank"], 190)
        coeff = {(c["n"], c["m"]): c["nm"] for c in r["coefficients"]}
        for mode, value in [((2, 0), 5.), ((2, 2), 2.), ((3, 1), -4.)]:
            self.assertAlmostEqual(coeff[mode], value)
        c = r["channels"]["right"]
        self.assertGreater(abs(c["cross_nm2"]), .1)
        self.assertAlmostEqual(np.sum(c["gram_nm2"]), c["diagnostic_rms_nm"]**2)
        self.assertAlmostEqual(c["raw_rms_nm"], np.sqrt(np.mean(w[masks["right"]]**2)))
        self.assertLess(c["residual_rms_nm"], 1e-9)
        np.testing.assert_array_equal(w, original)

    def test_defocus_and_unfitted_terms_are_retained(self):
        xy, d, w, masks = sample()
        c = analyze(xy, d, w, masks, 2)["channels"]["all"]
        self.assertGreater(c["residual_rms_nm"], 1.)
        self.assertGreater(c["group_rms_nm"]["defocus"], 4.)
        self.assertAlmostEqual(np.sum(c["gram_nm2"]), c["diagnostic_rms_nm"]**2)

    def test_weights_cannot_be_ignored(self):
        xy, d, w, masks = sample()
        f = io.BytesIO()
        np.savez(f, parent_xy=xy, exit_uv=d, opd_nm=w, mask_full=masks["all"], weights=w)
        f.seek(0)
        with self.assertRaisesRegex(ValueError, "weights"):
            read_samples(f, 4)

    def test_bad_sample_registration(self):
        xy, d, w, masks = sample()
        for mask in (masks["right"][:-1], masks["all"].astype(int), xy[:, 1]==0):
            with self.assertRaises(ValueError):
                analyze(xy, d, w, {"a": mask}, 3)
        with self.assertRaises(ValueError):
            analyze(xy*2, d, w, masks, 3)
        with self.assertRaises(ValueError):
            analyze(xy, np.zeros_like(d), w, masks, 3)
        w[0] = np.nan
        with self.assertRaises(ValueError):
            analyze(xy, d, w, masks)
