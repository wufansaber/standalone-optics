"""Regression of the Optiwork shared-image grouping contract."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from check_optiwork_reference import check_common_opdx


def row(w, field, weight=1.):
    return dict(code='OPDX', parameters=[0,w,0.,field,0.,0.], weight=weight)


def project():
    return dict(wavelengths=[{'weight':1},{'weight':1},{'weight':0}],primaryWavelength=1,
                fields=[0.,.5],meritFunction={'operands':[row(w,f) for f in (0.,1.) for w in (1,0)]})


class TestCommonReference(unittest.TestCase):
    def test_joint_group_primary_alias_and_inactive_colour(self):
        self.assertEqual(check_common_opdx(project())['waveSlots'],[1,2])

    def test_split_visible_even_if_global_spectrum_complete(self):
        for sep in ['BLNK','REAY']:
            p=project()
            p['meritFunction']['operands'].insert(3,dict(code=sep))
            with self.assertRaisesRegex(ValueError,'Missing positive common'):
                check_common_opdx(p)

    def test_missing_field_and_zero_weight_do_not_pass(self):
        p=project()
        p['meritFunction']['operands'].pop()
        with self.assertRaises(ValueError):check_common_opdx(p)
        self.assertEqual(check_common_opdx(p,fields=[(0.,0.)])['mode'],'structure_checked')
        p=project()
        p['meritFunction']['operands'][-1]['weight']=0
        with self.assertRaises(ValueError):check_common_opdx(p)

    def test_mono_diagnostics_can_accompany_full_group(self):
        p=project()
        p['meritFunction']['operands'] += [dict(code='BLNK'),row(1,1.)]
        self.assertEqual(check_common_opdx(p)['mode'],'structure_checked')
        self.assertEqual(check_common_opdx(p,waves=[1])['mode'],'single_wavelength')

    def test_interleaved_colour_is_invalid(self):
        p=project()
        p['meritFunction']['operands'].append(row(1,1.))
        with self.assertRaisesRegex(ValueError,'Noncontiguous'):check_common_opdx(p)

    def test_native_wrong_reference_rejected(self):
        p=project()
        rows=[dict(r,status='evaluated',sampling={}) for r in p['meritFunction']['operands']]
        with self.assertRaisesRegex(ValueError,'Native OPDX metadata'):
            check_common_opdx(p,evaluation=dict(status='evaluated',rows=rows))


if __name__=='__main__':
    unittest.main()
