import unittest
import pandas as pd
import numpy as np
from types import SimpleNamespace
from scripts.validate_december_driver_routing import PriceOnlyView
from src.simulation.master_od_contract import ewma
from src.simulation.operational_state import SmoothingParameters

class IndependentRouting(unittest.TestCase):
 def test_u2_mask_is_not_observed_zero(self):
  source=pd.DataFrame({'F_hat':[2.], 'mu':[20.]})
  view=PriceOnlyView(SimpleNamespace(state_for=lambda t:source.copy()))
  self.assertEqual(view.state_for(None).F_hat.iloc[0],0.)
  self.assertEqual(source.F_hat.iloc[0],2.)
 def test_master_equations_independently(self):
  p=SmoothingParameters(.3,.3,.3,.3,1e-6)
  np.testing.assert_allclose(ewma([10,2,.4,5],[12,16],None,p),[11.2,2.6,.3*2/30+.7*.4,5])
  np.testing.assert_allclose(ewma([10,2,.4,5],[],None,p),[10,2,.28,5])
  self.assertAlmostEqual(ewma([10,2,.4,5],[],10,p)[3],6.5)

if __name__=='__main__':unittest.main()
