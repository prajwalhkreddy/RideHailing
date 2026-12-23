"""Focused arithmetic checks; no learner, model inference or campaign replay."""
import unittest
import numpy as np
import pandas as pd
from scripts.consolidate_recording18_threehop import classification, paired_days, teacher_gap


class ConsolidationTests(unittest.TestCase):
    def test_fractional_teacher_confusion_not_argmax(self):
        q=np.zeros((2,9));q[0,:2]=[.5,.5];q[1,1:3]=[.25,.75]
        p=np.zeros((2,9));p[0,0]=1;p[1,2]=1
        r,cm=classification(q,p)
        self.assertEqual(r['accuracy'],.625)
        self.assertEqual(r['nonstay_recall'],.5)
        self.assertAlmostEqual(r['balanced_accuracy'],2/3)
        self.assertEqual(r['greedy_stay_fraction'],.5)
        np.testing.assert_array_equal(cm[:3,:3],[[.5,0,0],[.5,0,.25],[0,0,.75]])

    def test_invalid_distributions_rejected(self):
        for value in (-.1,np.nan,np.inf):
            with self.subTest(value=value):
                p=np.eye(9)[:1];q=p.copy();q[0,0]=value
                with self.assertRaises(ValueError):classification(q,p)

    def test_temporal_blocks_keep_equal_context_and_equal_day_distinct(self):
        times=['2026-02-17T03:00Z','2026-02-17T04:00Z','2026-02-17T05:00Z']
        s,d=paired_days([0,0,0],[1,3,8],times,[0,1,0])
        self.assertEqual(d.local_day.tolist(),['2026-02-16','2026-02-17'])
        self.assertEqual(d.contexts.tolist(),[2,1]);self.assertEqual(d.delta.tolist(),[2,8])
        self.assertEqual(s['equal_context_delta'],4);self.assertEqual(s['day_balanced_delta'],5)
        self.assertEqual(s['positive_days'],2);self.assertAlmostEqual(s['day_sd'],np.sqrt(18))

    def test_paired_delta_orientation_and_no_pseudoreplication(self):
        times=pd.date_range('2026-02-16T05:00Z',periods=142,freq='s')
        s,_=paired_days(np.ones(142),np.zeros(142),times,range(142))
        self.assertEqual(s['equal_context_delta'],-1);self.assertEqual(s['days'],1)
        self.assertIsNone(s['day_sd'])

    def test_duplicate_context_rejected(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            paired_days([1,1],[0,0],['2026-02-16T05:00Z']*2,[0,0])

    def test_invalid_pair_rejected(self):
        for after in ([np.nan,0],[np.inf,0],[0]):
            with self.subTest(after=after),self.assertRaises(ValueError):
                paired_days([1,1],after,['2026-02-16T05:00Z','2026-02-17T05:00Z'],[0,0])

    def test_teacher_gap_preserves_signed_opportunity_difference(self):
        np.testing.assert_allclose(teacher_gap([1,.6],[.8,.7]),[.2,-.1])

    def test_u1_scale_validation(self):
        with self.assertRaises(ValueError):teacher_gap([1.01],[.5])
