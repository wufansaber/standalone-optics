"""Synthetic records for report consistency checks."""
import unittest
from scripts.check_optiwork_review import manufacturing, tolerance, reports


def study():
    m = dict(worstChiefDriftUm=5., worstCentroidDriftUm=5.)
    g = [dict(driftXum=3.,driftYum=4.)]
    c = dict(mode='lens_translation',surface=1,rearSurface=3,movedSurfaces=[2,3],
             spacingBeforeMm=3.,spacingAfterMm=3.1,rearSpacingBeforeMm=4.,rearSpacingAfterMm=3.9,
             shiftMm=.1,downstreamShiftMm=0.)
    row = dict(valid=True,status='fail',metrics=m,compensation=c,groups=g,fields=g,index=1)
    return dict(kind='tolerance_analysis',status='complete',nominal=row,activeRows=[],sensitivities=[],
                settings=dict(mode='monte_carlo',trials=2,limits=dict(maxChiefDriftUm=4.),
                              compensator=dict(mode='lens_translation',surface=1,min=-1.,max=1.)),
                trials=[row,dict(valid=False,status='fail',index=2,reasons=['synthetic'])],
                summary=dict(totalTrials=2,passedTrials=0,validTrials=1,failedTrials=1,violatedTrials=1,yieldPercent=0.))


class Review(unittest.TestCase):
    def test_failures_in_denominator(self):
        doc = study()
        self.assertEqual(tolerance(doc)['invalid'],1)
        doc['trials'].pop()
        with self.assertRaises(ValueError):
            tolerance(doc)

    def test_rear_gap(self):
        doc = study()
        doc['nominal']['compensation']['rearSpacingAfterMm']=4.1
        with self.assertRaises(ValueError):
            tolerance(doc)

    def test_batch_and_drift(self):
        doc = study()
        self.assertEqual(list(reports({'ok':True,'result':{'results':[{'data':doc}]}})),[doc])
        doc['nominal']['metrics']['worstChiefDriftUm']=3.
        with self.assertRaises(ValueError):
            tolerance(doc)

    def test_pairs_and_wall(self):
        doc=dict(strict_gate=True,status='passed',passed=True,eligible=True,missing=[],violations=[],
                 kind='manufacturing_audit',completion=dict(nominalGeometry='passed',rayEnvelope='passed_sampled_domain'),
                 lenses=[dict(lens=1),dict(lens=2)],solidClearance=dict(gaps=[dict(left_lens=1,right_lens=2)]),
                 checks=[dict(passed=True)],rayEnvelope=dict(includes_exact_rim=True,failed_rays=0,
                 rays=64,groups=[dict(rays=64,failed_rays=0)]))
        self.assertEqual(manufacturing(doc,2,0)['pairs'],1)
        with self.assertRaises(ValueError):
            manufacturing(doc,2,1)
        doc['lenses'][0].update(finished_face_witness=dict(lower_bound_mm=1.,upper_bound_mm=1.2),
                                effective_limits=dict(minimum_face_distance_mm=1.,face_distance_budget_mm=.1))
        with self.assertRaises(ValueError):
            manufacturing(doc)
        doc['solidClearance']['gaps'].clear()
        with self.assertRaisesRegex(ValueError,'pair'):
            manufacturing(doc)
