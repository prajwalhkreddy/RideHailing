"""Additional bounded request diagnostics using saved partitions only."""
from analyze_md3_fifty_episodes import *
def main():
 index=pd.read_csv(OUT/'tables/passenger_partition_index.csv'); rows=[];support=[];cross=[];floors=[]
 bounds=pd.read_csv(ROOT/'results_v2/publication/meeting_review_03/tables/fare_boundaries.csv');bounds=bounds[bounds.split=='calibration']
 maskcounts={};invalid=0
 for x in index.itertuples():
  p=ROOT/x.path;d=pd.read_csv(p) if p.suffix=='.csv' else pd.read_parquet(p)
  m=d.valid_action_mask.map(lambda a:np.asarray(ast.literal_eval(a) if isinstance(a,str) else a,dtype=bool))
  for cat,act,mask in zip(d.distance_category,d.selected_action,m):
   if pd.notna(act):
    assert 0<=int(act)<7 and mask[int(act)]
    maskcounts[int(cat)]=int(mask.sum())
  assert np.allclose(d.P_raw,d.P_base+(d.P_base/d.epsilon)*((d.L-d.L_base)/d.L_base),atol=1e-7,rtol=1e-12)
  expected=np.where(d.distance_category<6,np.maximum(d.P_raw,np.where(d.distance_category==5,2.9,.01)),d.P_raw)
  assert np.allclose(d.P_max,expected,rtol=0,atol=1e-8)
  for fallback,g in d.groupby('is_fallback'):
   floors.append(dict(episode=x.episode,slot=x.slot,fallback=fallback,requests=len(g),raised=int(g.ceiling_increased.sum()),acceptance_changes=int((g.P_offer.le(g.P_raw)!=g.P_offer.le(g.P_max)).sum())))
  for (c,condition,level),g in d.groupby(['distance_category','sensitivity_condition','fallback_level']):
   support.append(dict(episode=x.episode,category=c,condition=condition,fallback_level=level,n=len(g),epsilon_min=g.epsilon.min(),epsilon_max=g.epsilon.max(),epsilon_sum=g.epsilon.sum()))
  unmatched=d[d.dispatch_outcome.eq('ACCEPTED_BUT_UNMATCHED')].copy()
  unmatched['price_gate']=unmatched.driver_price_ineligible_count.gt(0);unmatched['ev_gate']=unmatched.ev_constraint_count.gt(0)
  for k,g in unmatched.groupby(['no_available_idle_vehicle','price_gate','ev_gate']):cross.append(dict(episode=x.episode,no_idle=k[0],price_gate=k[1],ev_gate=k[2],requests=len(g)))
  for c,g in d.groupby('distance_category'):
   rows.append(dict(episode=x.episode,slot=x.slot,category=c,requests=len(g),below_reference=int(g.L.lt(g.L_base).sum()),ceiling_below_lowest_supported_offer=int(g.P_max.lt(g.offer_lower).sum()),actual_offer_above_ceiling=int(g.P_offer.gt(g.P_max).sum()),offer_median=g.P_offer.median(),ceiling_median=g.P_max.median(),sensitivity_median=g.epsilon.median()))
 emit('floor_diagnostics',pd.DataFrame(floors));emit('conditional_sensitivity_draws',pd.DataFrame(support));emit('unmatched_gate_combinations',pd.DataFrame(cross));emit('distance_boundary_diagnostics',pd.DataFrame(rows))
 (OUT/'formula_validation.json').write_text(json.dumps(dict(status='PASS',action_mask_counts=maskcounts,invalid_selected_actions=invalid,raw_formula=True,bounded_formula=True,fallback_checked_separately=True),indent=2))
if __name__=='__main__':main()
