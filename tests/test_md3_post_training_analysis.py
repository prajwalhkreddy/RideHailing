"""Regression checks on the completed experiment's publication projections."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import unittest
from scripts.analyze_md3_fifty_episodes import reconcile,OUT,ROOT

def slots():return pd.read_csv(OUT/'tables/slot_summary.csv')
def test_complete_cumulative_denominators():reconcile(slots())
def test_duplicate_rejected():
 s=slots();s.loc[1,['episode','slot']]=s.loc[0,['episode','slot']]
 with unittest.TestCase().assertRaises(AssertionError):reconcile(s)
def test_revenue_corruption_rejected():
 s=slots();s.loc[0,'gross_revenue']+=1
 with unittest.TestCase().assertRaises(AssertionError):reconcile(s)
def test_passenger_partitions_and_archives():
 d=pd.read_csv(OUT/'tables/passenger_partition_index.csv')
 assert len(d)==800 and not d.path.str.contains('failed_attempt|dst_incident').any()
 assert d.rows.sum()==slots().eligible.sum()
 assert all((ROOT/p).is_file() for p in d.path)
 assert not d.duplicated(['episode','slot']).any()
def test_matched_identity_and_denominators():
 d=pd.read_csv(OUT/'tables/passenger_partition_index.csv').set_index(['episode','slot'])
 for e in range(1,16):
  for t in range(1,17):assert d.loc[e,t].ordered_source_sha256==d.loc[e+35,t].ordered_source_sha256
 p=pd.read_csv(OUT/'tables/matched_windows.csv');assert p.eligible_difference.eq(0).all() and p.source_rows_difference.eq(0).all()
def test_episode_aggregation():
 a=slots().groupby('episode')[['eligible','accepted','assigned','gross_revenue']].sum()
 b=pd.read_csv(OUT/'tables/episode_summary.csv').set_index('episode')[a.columns]
 assert np.allclose(a,b,rtol=0,atol=1e-6)
def test_figure_data():
 for n in ['01_episode_revenue','02_normalized_revenue','05_passenger_rates']:
  a=pd.read_csv(OUT/'tables'/f'{n}_data.csv');b=pd.read_csv(OUT/'tables/episode_summary.csv')
  assert np.allclose(a,b[a.columns],rtol=0,atol=1e-7)
 for n in ['03_loss','04_exploration','07_replay']:
  a=pd.read_csv(OUT/'tables'/f'{n}_data.csv');assert np.allclose(a,slots()[a.columns],rtol=0,atol=1e-7)
def test_protected_window():
 t=pd.to_datetime(slots().historical_start,utc=True)
 assert t.min()==pd.Timestamp('2026-03-01T05:00Z') and t.max()<pd.Timestamp('2026-03-13T00:00Z')
def test_distance_conservation():
 d=pd.read_csv(OUT/'tables/distance_summary.csv');cats=d[d.category.isin(list('0123456'))]
 assert cats.requests.sum()==slots().eligible.sum()
 assert abs(cats.revenue.sum()-slots().gross_revenue.sum())<1e-6
def test_floor_and_masks():
 d=pd.read_csv(OUT/'tables/floor_diagnostics.csv');assert d.acceptance_changes.eq(0).all()
 assert set(d.fallback)=={False,True}
 assert json.loads((OUT/'formula_validation.json').read_text())['invalid_selected_actions']==0

class AnalysisTests(unittest.TestCase):
    pass
for name, fn in list(globals().items()):
    if name.startswith("test_") and callable(fn):
        setattr(AnalysisTests,name,lambda self, f=fn:f())
