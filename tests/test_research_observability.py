import copy
import pickle
import random
import unittest
from types import SimpleNamespace as NS
import numpy as np
from src.fleet.state import VehicleStatus as S
from src.simulation.research_observability import supply_snapshot, verify_supply_flow, ewma_reference, bounded_keys
from src.simulation.master_od_contract import ewma
from src.simulation.operational_state import SmoothingParameters, charging_grid_observations

class ObservabilityTests(unittest.TestCase):
    def engine(self):
        return NS(fleet=NS(vehicles=[NS(vehicle_id=0,current_grid=0,trip_status=S.IDLE,current_action='idle',is_ev=True)]),fleet_size=1,charging=NS(vehicle_station={}),passengers={},missions={})
    def test_snapshot_read_only_rng_and_roundtrip(self):
        e=self.engine(); original=pickle.dumps(e); rng=pickle.dumps((random.getstate(),np.random.get_state()))
        a=supply_snapshot(e)
        self.assertEqual(original,pickle.dumps(e));self.assertEqual(rng,pickle.dumps((random.getstate(),np.random.get_state())))
        self.assertEqual(a,supply_snapshot(pickle.loads(original)))
    def test_exact_flow(self):
        e=self.engine();a=supply_snapshot(e);e.fleet.vehicles[0].current_grid=1;b=supply_snapshot(e)
        self.assertTrue(verify_supply_flow(a,b,[dict(from_grid=0,from_state='idle_available',to_grid=1,to_state='idle_available')]))
        with self.assertRaises(ValueError):verify_supply_flow(a,b,[])
    def test_fail_unknown_and_non_ev_charging(self):
        e=self.engine();v=e.fleet.vehicles[0];v.trip_status=S.BUSY
        with self.assertRaises(ValueError):supply_snapshot(e)
        v.trip_status=S.CHARGING;v.current_action='charging';v.is_ev=False;e.charging.vehicle_station[0]=1
        with self.assertRaises(ValueError):supply_snapshot(e)
    def test_recurrences(self):
        p=SmoothingParameters(.3,.3,.3,.3,1e-6)
        for fares in ([],[10,30],[20,20]):
            for wait in (None,0.,12.):
                np.testing.assert_allclose(ewma([20,3,.2,5],fares,wait,p),ewma_reference([20,3,.2,5],fares,wait,p),rtol=1e-14)
        np.testing.assert_allclose(ewma_reference([20,3,.2,5],[10,30],None,p),[20,5.1,.16,5])
    def test_wait_unavailable_vs_observed_zero(self):
        x=NS(stations={1:NS(grid_id=0,queue=[])})
        self.assertEqual(charging_grid_observations(x),{0:0.})
        self.assertNotIn(1,charging_grid_observations(x))
    def test_sampling_independent_of_rng(self):
        r=random.getstate();self.assertEqual(bounded_keys([(2,1),(1,2),(1,1)],2),[(1,1),(1,2)])
        self.assertEqual(r,random.getstate())
if __name__=='__main__':unittest.main()
