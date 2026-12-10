"""Regression for the installed acceptance and candidate entry points."""
from copy import deepcopy
import unittest

from scripts.ai_zemax.standalone_manufacturing import audit_manufacturing
from scripts.ai_zemax.standalone_parallel_screen import _manufacturing_preflight


def pair(radii=(43., 50.)):
    faces = zip((0., 1/80., 1/200., 0.),
                [radii[0]]*2+[radii[1]]*2)
    return dict(vertices_mm=[70., 82., 91., 122., 150.],
                indices_by_wave=[[1., 1.5, 1., 1.5, 1., 1.]],
                material_names=[None, 'glass', None, 'glass', None, None],
                surface_rows=[dict(curvature_mm_inv=c, mechanical_radius_mm=r,
                                   clear_radius_mm=r-2.) for c,r in faces]+[{}])


def policy():
    return dict(defaults=dict(minimum_center_thickness_mm=.1, minimum_radial_thickness_mm=.1,
                              minimum_clear_to_mechanical_radial_margin_mm=.1,
                              minimum_air_gap_mm=.1, minimum_rim_gap_mm=.1))


class ExtensionGate(unittest.TestCase):
    def check_paths(self, model, requirements, expected):
        report = audit_manufacturing(model,requirements)
        result = dict(reasons=[])
        selected = _manufacturing_preflight(model,{'manufacturing_policy':requirements},result)
        self.assertEqual(result['manufacturing'],report)
        self.assertEqual(selected,expected)
        return report

    def test_unknown_mount_blocks_candidate_and_acceptance(self):
        for rules in (None,policy()):
            report = self.check_paths(pair(),rules,False)
            self.assertFalse(report['eligible'])
            self.assertFalse(report['passed'])
            self.assertIn('interface_extension_unresolved',{v['code'] for v in report['missing']})
            gap = report['gaps'][0]
            self.assertGreater(gap['minimum_gap_mm'],0)
            self.assertGreater(gap['separate_rim_axial_gap_mm'],0)
            crossing = gap['extension']['first_crossing_radius_mm']
            self.assertGreater(crossing, 43.)
            self.assertLess(crossing, 50.)

    def test_allocated_extension_requires_effective_relief(self):
        rules = policy()
        mount = {'mount_radius_mm': 50., 'minimum_gap_mm': .1}
        rules['interface_extensions'] = {'1:2':mount}
        report = self.check_paths(pair(),rules,False)
        self.assertIn('interface_extension_failed',{v['code'] for v in report['violations']})
        # A machined front land on the larger downstream lens retracts its face.
        mount['right_land'] = dict(start_radius_mm=43.,end_radius_mm=50.,plane_z_mm=101.)
        report = self.check_paths(pair(),rules,True)
        self.assertTrue(report['gaps'][0]['extension']['uncut_interference'])
        self.assertEqual(report['gaps'][0]['extension']['status'],'passed')
        mount['right_land']['end_radius_mm'] = 48.
        report = self.check_paths(pair(),rules,False)
        self.assertEqual(report['gaps'][0]['extension']['status'],'failed')

    def test_clear_screens_keep_legacy_outcome(self):
        same = self.check_paths(pair((43.4,43.4)), policy(), True)
        self.assertEqual(same['gaps'][0]['extension']['status'],'not_applicable')
        safe = pair()
        safe['vertices_mm'][2] += 10
        report = self.check_paths(safe,policy(),True)
        self.assertTrue(report['passed'])
        self.assertEqual(report['gaps'][0]['extension']['geometry_status'],'separated')

    def test_missing_interface_and_actual_contact(self):
        rules = policy()
        rules['interface_extensions'] = {'2:3':{'mount_radius_mm':55.}}
        report = self.check_paths(pair((43.4,43.4)),rules,False)
        self.assertIn('interface_extension_not_reviewed',{v['code'] for v in report['missing']})
        plates = pair((43.4,43.4))
        for row in plates['surface_rows']:
            row['curvature_mm_inv'] = 0.
        plates['vertices_mm'][2] = plates['vertices_mm'][1]
        contact = self.check_paths(plates,None,False)
        self.assertIn('solid_contact',{v['code'] for v in contact['violations']})
        bad = deepcopy(rules)
        bad['interface_extensions'] = {'1:2':{'mount_radius_mm':-1.}}
        report = self.check_paths(plates,bad,False)
        self.assertEqual(report['status'],'invalid')


if __name__ == '__main__':
    unittest.main()
