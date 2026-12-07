import os,sys,json,gzip,hashlib,shutil,zipfile,re
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path.cwd();run=R/'results_v2/pricing_dqn/corrected_md3_two_episode_review/unattended_run_001';s=run/'scientific';p=run/'packages/package_8d347e00973a';o=R/'results_v2/publication/corrected_md3_two_episode_meeting_review/v1'
for d in ['tables','figures','evidence/passengers']:(o/d).mkdir(parents=True,exist_ok=True)
def read(x):return json.loads(x.read_text())
def sha(x):
 h=hashlib.sha256()
 with x.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(name,df):df.to_csv(o/'tables'/name,index=False)
status=read(run/'run_status.json');assert status['state']=='REVIEW_READY' and status['committed_slots']==32
schema=read(p/'data/transition_schema.json');cols=schema['state_columns'];assert len(cols)==18
sources={};grids=[];ews=[];fleet=[];reps=[];acts=[];factors=[];masks=[];comps=[];passengers=[];total=0
states=['idle_available','passenger_busy','repositioning','charging_navigation','charging_queue','charging']
for n in range(1,33):
 q=s/'review'/f'{n:06d}';m=read(q/'manifest.json');ep,slot=m['episode'],m['slot'];assert (ep,slot)==((n-1)//16+1,(n-1)%16+1)
 for f,h in m['components'].items():assert sha(q/f)==h
 sources[str(q.relative_to(R))+'/manifest.json']=sha(q/'manifest.json')
 pub=read(s/'diagnostics'/f'{n:06d}'/'public.json');assert sha(s/'diagnostics'/f'{n:06d}'/'public.json')==m['diagnostic_public_hash']
 with gzip.open(q/'grids.json.gz','rt') as f:gs=json.load(f)
 assert len(gs)==142
 for g in gs:
  grids.append(dict(episode=ep,slot=slot,sequence=n,grid_id=g['grid'],idle_vehicle_count=g['start']['idle_available'],idle_end=g['end']['idle_available'],predicted_demand=g['predicted_demand'],source_pickups=g['source_pickups'],eligible_demand=g['eligible_request_demand'],inflow=g['inflow'],outflow=g['outflow'],assignments=g['dispatches'],imbalance=g['idle_minus_eligible']))
 for phase in ['start','end']:
  counts={k:sum(g[phase][k] for g in gs) for k in states};assert sum(counts.values())==5000
  fleet.append(dict(episode=ep,slot=slot,phase=phase,**counts,total=5000))
 expected={(r['grid'],k):r[k] for r in pub['supply_start'] for k in states}
 for z in pub['grid_flows']:
  expected[z['from_grid'],z['from_state']]-=z['count'];expected[z['to_grid'],z['to_state']]+=z['count']
 assert all(expected[r['grid'],k]==r[k] for r in pub['supply_end'] for k in states)
 for z in pub['ewma']:
  v=z['previous'] if z['observation'] is None else (1-z['coefficient'])*z['previous']+z['coefficient']*z['observation'];assert np.isclose(v,z['updated'],atol=1e-10)
  ews.append(dict(episode=ep,slot=slot,sequence=n,**z))
 with np.load(q/'transitions.npz') as a:
  N=len(a['action']);total+=N;assert a['state'].shape==(N,18) and a['next_state'].shape==(N,18)
  assert np.isfinite(a['state']).all() and np.isfinite(a['next_state']).all();assert a['mask'][np.arange(N),a['action']].all()
  assert np.allclose(a['state'][:,3:12].sum(1),1,atol=1e-6)
  assert np.allclose(a['offered_fare'],a['factor']*22.354198442390455)
  df=pd.DataFrame(a['state'],columns=cols);df=pd.concat([pd.DataFrame(dict(episode=ep,slot=slot,context_index=np.arange(N),origin_grid=a['od'][:,0],destination_grid=a['od'][:,1],distance_category=a['od'][:,2])),df],axis=1)
  for j in range(7):df[f'valid_action_{j}']=a['mask'][:,j];df[f'next_valid_action_{j}']=a['next_mask'][:,j]
  for k in ['action','factor','offered_fare','reward','terminal']:df[k]=a[k]
  df['selection_branch']='NOT_RECORDED';df['q_values']='NOT_RECORDED';df['epsilon_at_slot_start']=m['epsilon_at_slot_start']
  for j,k in enumerate(cols):df['next_'+k]=a['next_state'][:,j]
  df.to_csv(o/'tables/all_od_transitions.csv',mode='w' if n==1 else 'a',header=n==1,index=False)
  supply={g['grid']:g['start']['idle_available'] for g in gs};sup=df.origin_grid.map(supply)
  selections={'high_demand_relative_to_supply':int((df.origin_forecast_requests-sup).idxmax()),'low_demand_relative_to_supply':int((df.origin_forecast_requests-sup).idxmin())}
  for name,condition in [('zero_forecast',df.origin_forecast_requests==0),('positive_reward',df.reward>0),('zero_reward',df.reward==0)]+[(f'distance_{d}',df.distance_category==d) for d in range(6)]+[(f'action_{j}',df.action==j) for j in range(7)]:
   ix=df.index[condition];
   if len(ix):selections[name]=int(ix[0])
  for reason,i in selections.items():reps.append(dict(selection_reason=reason,supplemental_idle_supply=int(sup[i]),**df.loc[i].to_dict()))
  for j in range(7):acts.append(dict(sequence=n,episode=ep,slot=slot,action=j,count=int((a['action']==j).sum())))
  for d in range(6):
   ix=a['od'][:,2]==d
   for j in range(7):
    factors.append(dict(episode=ep,slot=slot,distance_category=d,action=j,factor=float(a['factor'][a['action']==j][0]) if (a['action']==j).any() else None,count=int((ix&(a['action']==j)).sum())))
    masks.append(dict(episode=ep,slot=slot,distance_category=d,action=j,available=int(a['mask'][ix,j].sum()),contexts=int(ix.sum())))
  comps.append(dict(sequence=n,zero=int((a['reward']==0).sum()),nonzero=int((a['reward']!=0).sum())))
  reward=float(a['reward'].sum())
 pf=pd.read_csv(p/'data'/f'{n:06d}'/'passengers.csv');assert len(pf)==m['eligible'];assert np.allclose(pf.P_offer,pf.factor*pf.P_base);assert ((pf.P_offer<=pf.P_max)==pf.accepted).all()
 assert np.isclose(pf.loc[~pf.is_fallback,'reward_contribution'].sum(),reward)
 pf['episode']=ep;pf['slot_number']=slot;passengers.append(pf[['episode','slot_number','distance_category','weather_code','T_group','epsilon','P_offer','P_raw','P_max','accepted','reward_contribution']])
 # Original passenger exports are hard-linked, not regenerated or copied on disk.
 dest=o/'evidence/passengers'/f'{n:06d}.csv'
 if not dest.exists():os.link(p/'data'/f'{n:06d}'/'passengers.csv',dest)
 sources[str((p/'data'/f'{n:06d}'/'passengers.csv').relative_to(R))]=sha(dest)
g=pd.DataFrame(grids);ew=pd.DataFrame(ews);save('grid_supply_demand_movement.csv',g);save('grid_statistics_all.csv',ew);save('fleet_reconciliation.csv',pd.DataFrame(fleet));save('representative_decisions.csv',pd.DataFrame(reps));save('action_counts.csv',pd.DataFrame(acts));save('factor_distance_counts.csv',pd.DataFrame(factors));save('mask_distance_counts.csv',pd.DataFrame(masks));save('reward_composition.csv',pd.DataFrame(comps))
save('slot_start_idle_supply_tidy.csv',g[['episode','slot','grid_id','idle_vehicle_count']]);g['idle_change_from_previous_slot']=g.groupby(['episode','grid_id']).idle_vehicle_count.diff();save('supply_changes.csv',g[['episode','slot','grid_id','idle_change_from_previous_slot']])
for ep in [1,2]:
 mat=g[g.episode==ep].pivot(index='slot',columns='grid_id',values='idle_vehicle_count').sort_index(axis=1);assert mat.shape==(16,142) and (mat.to_numpy()>=0).all();mat.to_csv(o/'tables'/f'episode_{ep:02d}_slot_start_idle_supply_matrix.csv',index=False)
for name in ['slots','episodes','losses','exclusions','events','utility']:shutil.copyfile(p/'tables'/f'{name}.csv',o/'tables'/f'{name}.csv')
pp=pd.concat(passengers);save('passenger_condition_summary.csv',pp.groupby(['distance_category','weather_code','T_group']).agg(requests=('epsilon','size'),epsilon_mean=('epsilon','mean'),epsilon_sd=('epsilon','std'),epsilon_min=('epsilon','min'),epsilon_max=('epsilon','max'),offer_mean_usd=('P_offer','mean'),raw_ceiling_mean_usd=('P_raw','mean'),bounded_ceiling_mean_usd=('P_max','mean'),accepted=('accepted','sum'),reward_usd=('reward_contribution','sum')).reset_index())
selection=g.groupby('grid_id').agg(demand=('eligible_demand','sum'),supply=('idle_vehicle_count','mean')).sort_index();chosen=[]
for reason,idx in [('highest demand',selection.demand.idxmax()),('lowest demand',selection.demand.idxmin()),('highest mean idle supply',selection.supply.idxmax()),('lowest mean idle supply',selection.supply.idxmin())]:
 if idx not in [x['grid_id'] for x in chosen]:chosen.append(dict(grid_id=int(idx),reason=reason))
for idx in selection.sort_values(['demand']).index:
 if len(chosen)>=5:break
 if idx not in [x['grid_id'] for x in chosen]:chosen.append(dict(grid_id=int(idx),reason='lowest-demand remaining grid; deterministic tie order'))
save('selected_grids.csv',pd.DataFrame(chosen));figures=[]
def fig(name,title,source,draw):
 plt.figure(figsize=(9,4.5));draw();plt.title(title);plt.tight_layout();plt.savefig(o/'figures'/f'{name}.png',dpi=150);plt.close();figures.append(dict(file=f'figures/{name}.png',caption=title,source='tables/'+source))
def heat(arr,x,y):plt.imshow(arr,aspect='auto',interpolation='nearest');plt.xlabel(x);plt.ylabel(y);plt.colorbar()
ac=pd.DataFrame(acts).pivot(index='sequence',columns='action',values='count')
fig('actions','Action counts by committed slot (1–16 Episode 1; 17–32 Episode 2)','action_counts.csv',lambda:heat(ac.T,'Committed slot index (0-based)','Action index'))
fc=pd.DataFrame(factors).groupby(['distance_category','factor'])['count'].sum().unstack(fill_value=0)
fig('factors','Selected factors by distance category (counts)','factor_distance_counts.csv',lambda:heat(fc,'Factor column; numeric mapping in CSV','Distance category 0–5'))
mm=pd.DataFrame(masks).groupby(['distance_category','action'])[['available','contexts']].sum();ma=(mm.available/mm.contexts).unstack()
fig('masks','Fraction of contexts permitting each action','mask_distance_counts.csv',lambda:heat(ma,'Action index','Distance category 0–5'))
sl=pd.read_csv(o/'tables/slots.csv');loss=pd.read_csv(o/'tables/losses.csv')
fig('reward','Successful-dispatch reward by slot (USD)','slots.csv',lambda:(plt.plot(sl.sequence,sl.replay_reward_usd,label='Replay'),plt.plot(sl.sequence,sl.revenue_usd,label='Total incl. fallback'),plt.xlabel('Committed slot'),plt.ylabel('USD'),plt.legend()))
fig('loss','Recorded pricing optimizer loss; no convergence claim','losses.csv',lambda:(plt.plot(np.arange(1,len(loss)+1),loss.loss),plt.xlabel('Optimizer update'),plt.ylabel('Recorded Bellman loss')))
fig('epsilon','Configured epsilon at slot start; branch outcomes unavailable','slots.csv',lambda:(plt.plot(sl.sequence,sl.epsilon),plt.xlabel('Committed slot'),plt.ylabel('Epsilon probability')))
co=pd.DataFrame(comps)
fig('reward_composition','Zero versus nonzero OD-context rewards','reward_composition.csv',lambda:(plt.stackplot(co.sequence,co.zero,co.nonzero,labels=['Zero','Nonzero']),plt.xlabel('Committed slot'),plt.ylabel('Contexts'),plt.legend()))
for field,unit in [('mu','USD'),('sigma','USD'),('F_hat','assignments/minute'),('H_hat','minutes')]:
 def draw(field=field,unit=unit):
  for c in chosen:
   z=ew[(ew.grid==c['grid_id'])&(ew.field==field)];plt.plot(z.sequence,z.previous,label=str(c['grid_id']))
  plt.axvline(16.5,color='gray',linestyle='--');plt.xlabel('Slot decision boundary (1–16 / 17–32)');plt.ylabel(unit);plt.legend(title='Grid')
 fig('grid_'+field,f'Routing input {field}: previous-slot estimates available to decisions','grid_statistics_all.csv',draw)
for ep in [1,2]:
 mat=pd.read_csv(o/'tables'/f'episode_{ep:02d}_slot_start_idle_supply_matrix.csv')
 fig(f'supply_ep{ep}',f'Episode {ep}: beginning-of-slot idle vehicle supply',f'episode_{ep:02d}_slot_start_idle_supply_matrix.csv',lambda mat=mat:heat(mat,'Grid ID 0–141','Slot row 0–15 (slots 1–16)'))
fig('imbalance','Idle supply minus eligible arrivals (descriptive, different times)','grid_supply_demand_movement.csv',lambda:heat(g.pivot(index='sequence',columns='grid_id',values='imbalance'),'Grid ID','Committed slot row'))
z=g.groupby('sequence')[['idle_vehicle_count','eligible_demand','predicted_demand','inflow','outflow']].sum()
fig('supply_demand','Start idle supply, forecast demand and later eligible arrivals','grid_supply_demand_movement.csv',lambda:(plt.plot(z.index,z.idle_vehicle_count,label='Start idle'),plt.plot(z.index,z.eligible_demand,label='Eligible arrivals'),plt.plot(z.index,z.predicted_demand,label='Forecast'),plt.xlabel('Committed slot'),plt.ylabel('Count'),plt.legend()))
fig('movement','Recorded grid inflows/outflows; not reconstructed trajectories','grid_supply_demand_movement.csv',lambda:(plt.plot(z.index,z.inflow,label='Inflow'),plt.plot(z.index,z.outflow,label='Outflow'),plt.xlabel('Committed slot'),plt.ylabel('Events'),plt.legend()))
(o/'state_schema.json').write_text(json.dumps(schema,indent=2));(o/'provenance.json').write_text(json.dumps(dict(run=str(run.relative_to(R)),status=status,source_hashes=sources,identity=read(s/'review_contract.json'),builder_sha256=sha(Path(__file__)),postprocessing_only=True),indent=2))
for f in figures:f['source_sha256']=sha(o/f['source'])
(o/'figure_sources.json').write_text(json.dumps(figures,indent=2))
notes='Per-context exploration branch and Q-values were not recorded. Epsilon is a probability, not an observed exploration rate. Two episodes do not establish convergence or superiority. Charging-cycle coverage remains limited to recorded events. Weather uses assumed 120-minute persistence. Idle supply is supplemental context, not an 18D pricing feature. No full individual vehicle trajectories are reconstructed.'
timing='Start supply is captured before slot processing. Requests arrive during the slot; assignments earn revenue at dispatch. Private routing uses operational.state_for(slot_start); route_idle precedes complete_slot. Thus previous EWMA estimates are available to current decisions; updated estimates are committed at slot end for subsequent decisions. In-transit vehicles remain attributed to their last occupied grid. Episode boundaries may reset physical state; supply differences are computed within episodes only.'
route='The frozen 169D routing schema contains nine one-hop positions (STAY,N,NE,E,SE,S,SW,W,NW), each with mu, sigma, F_hat (27 values), followed by H_hat for all 142 grids. Infeasible position triples are zero placeholders and a separate nine-action mask is enforced. Source: src/routing/final_state.py; src/simulation/distance_pricing_runtime.py:111; src/simulation/diagnostic_capture.py.'
formula='Eq.5 mu_new=(1-alpha)mu_previous+alpha mean(successful dispatch fares); Eq.6 sigma_new=(1-beta)sigma_previous+beta mean(abs(fare-mu_previous)); Eq.7 F_new=(1-delta)F_previous+delta n/30 minutes; Eq.8 H_new=(1-kappa)H_previous+kappa observed wait. Coefficients are recorded per row (0.3). No fares: hold mu/sigma; zero dispatch frequency is observed zero and decays F. Missing charging wait: hold H, not observed zero.'
questions=['Is a separately authorized longer campaign justified after this methodology review?','What independent evaluation/control and convergence criteria should be frozen before performance claims?','Should future instrumentation record per-context exploration branch and Q-values?','What observed charging coverage and weather-availability evidence are required for deployment claims?']
# Portable dictionary covers all column families and exact source schemas.
dicttext='# Data dictionary\n\n'+timing+'\n\n'+route+'\n\n'+formula+'\n\nAll source values are recorded, not regenerated. State order is in [state_schema.json](state_schema.json).\n\n'
dicttext+='all_od_transitions: episode/slot are 1-based; context_index preserves original NPZ order; origin_grid/destination_grid actual grid IDs; distance_category 0..5 corresponds to [0,2),[2,5),[5,10),[10,20),[20,45),[45,75] km. State and next_ columns follow the schema. Demand/incoming columns are counts; routing and destination probabilities are dimensionless; median distance km; hour/weekday fractions dimensionless; temperature Celsius; wind km/h. valid_action_j and next_valid_action_j are Boolean masks. action is index0..6; factor dimensionless; offered_fare and reward USD; terminal Boolean. selection_branch/q_values are NOT_RECORDED. epsilon_at_slot_start is DQN exploration probability.\n\nGrid statistics: previous/updated/observation use units column; coefficient dimensionless; observation_count counts dispatches (null when unavailable); observed_zero differs from null observation; timestamp is UTC completion boundary. Supply counts are vehicles; matrix rows slots1..16, columns actual grid IDs. Inflows/outflows are recorded events, demand and assignments counts; imbalance=start idle minus subsequent eligible demand. Representative selection is first source-order match except demand-supply extrema; supplemental supply is explicitly not model input. Passenger condition summary epsilon is elasticity, not DQN epsilon; prices USD. Original passenger columns retain the source exporter dictionary below.\n\n'
dicttext+=(p/'data/README.md').read_text();(o/'DATA_DICTIONARY.md').write_text(dicttext)
# remove original dictionary relative links which are not portable; preserve descriptions.
t=(o/'DATA_DICTIONARY.md').read_text();t=re.sub(r'\[([^\]]+)\]\((?!state_schema.json)[^)]+\)',r'\1',t);(o/'DATA_DICTIONARY.md').write_text(t)
sys.path.insert(0,str(R/'.runtime_dependencies/md3_review'));from docx import Document
from docx.shared import Inches,Pt,RGBColor
D=Document();sec=D.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11);sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
style=D.styles['Normal'];style.font.name='Calibri';style.font.size=Pt(11);style.paragraph_format.space_after=Pt(6)
for h,size in [('Heading 1',16),('Heading 2',13)]:D.styles[h].font.size=Pt(size);D.styles[h].font.color.rgb=RGBColor.from_string('2E74B5')
D.add_heading('Corrected MD3: two-episode meeting review',0);D.add_paragraph('DQN decisions • routing inputs • beginning-of-slot supply')
D.add_heading('Executive summary',1);episodes=pd.read_csv(o/'tables/episodes.csv');D.add_paragraph(f'REVIEW_READY: 2 episodes, 32 slots, {total:,} recorded OD transitions, 5,000 vehicles (500 EVs). Corrected V2 calibration and approved DST policy are preserved. This report is offline evidence analysis only.')
def table(headers,rows):
 t=D.add_table(rows=1,cols=len(headers));t.style='Light Shading Accent 1'
 for c,v in zip(t.rows[0].cells,headers):c.text=str(v)
 for row in rows:
  for c,v in zip(t.add_row().cells,row):c.text=str(v)
 for row in t.rows:
  for c in row.cells:
   for par in c.paragraphs:
    for runn in par.runs:runn.font.size=Pt(9)
table(['Episode','Eligible','Accepted','Assigned','Revenue USD'],[[int(r.episode),int(r.eligible),int(r.accepted),int(r.assigned),f'{r.revenue_usd:,.2f}'] for r in episodes.itertuples()])
D.add_heading('Contract and provenance',1);D.add_paragraph('CORRECTED_MD3_TWO_EPISODE_REVIEW_SEED42. Original partition hashes were verified before export. Complete identity and policy fingerprints are in provenance.json. No historical artifacts or models were changed.')
D.add_heading('18D DQN state',1);table(['Index','Recorded feature'],list(enumerate(cols)));D.add_paragraph('Nine routing probabilities occupy indices 3–11. Idle supply is not a model feature. Feasibility means the selected mask bit is true, not that the action is optimal.')
D.add_heading('Representative decisions',1);sample=pd.DataFrame(reps).drop_duplicates('selection_reason').head(11);table(['Selection','OD/category','Action','Offer USD','Reward USD'],[[r.selection_reason,f'{r.origin_grid}→{r.destination_grid}/{r.distance_category}',r.action,f'{r.offered_fare:.2f}',f'{r.reward:.2f}'] for r in sample.itertuples()]);D.add_paragraph('All named state values and additional examples are in tables/representative_decisions.csv. Full transition CSV preserves every original row.')
D.add_heading('Routing policy and Eq.5–8',1);D.add_paragraph(route);D.add_paragraph(formula);D.add_paragraph(timing);table(['Grid','Selection rationale'],[[c['grid_id'],c['reason']] for c in chosen])
for i,f in enumerate(figures,1):
 D.add_page_break();D.add_heading(f'Figure {i}. {f["caption"]}',2);D.add_picture(str(o/f['file']),width=Inches(6.4));D.add_paragraph('Source: '+f['source']);
 if 'supply_ep' in f['file']:D.add_paragraph('The companion matrix contains exactly 16 chronological rows × 142 grid columns. Idle vehicles only; fleet-status reconciliation is separate.')
D.add_heading('Scientific limitations and meeting decisions',1);D.add_paragraph(notes)
for q in questions:D.add_paragraph(q,style='List Bullet')
D.add_paragraph('Complete portable data dictionary, source fingerprints, validation, original passenger CSVs and all transition records accompany this report.')
D.save(o/'Master_Review_DQN_State_Routing_Grid_Supply.docx')
links=['[Word report](Master_Review_DQN_State_Routing_Grid_Supply.docx)','[Data dictionary](DATA_DICTIONARY.md)','[Provenance](provenance.json)','[Validation](validation.json)','[All OD transitions](tables/all_od_transitions.csv)','[Representative decisions](tables/representative_decisions.csv)']
links += [f'[{x.name}](tables/{x.name})' for x in sorted((o/'tables').glob('*.csv')) if x.name not in ['all_od_transitions.csv','representative_decisions.csv']]
links += [f'[Figure {i}: {f["caption"]}]({f["file"]})' for i,f in enumerate(figures,1)]
links += [f'[Original passenger partition {n:06d}](evidence/passengers/{n:06d}.csv)' for n in range(1,33)]
(o/'README.md').write_text('# Corrected MD3 two-episode meeting review — v1\n\n'+f'REVIEW_READY. 32 slots; {total:,} OD transitions; 142 valid grids. '+notes+'\n\n'+route+'\n\n'+timing+'\n\n## Files\n\n'+'\n'.join('- '+x for x in links)+'\n\n## Meeting decisions\n\n'+'\n'.join('- '+x for x in questions)+'\n\nWord visual QA is incomplete: LibreOffice/soffice is unavailable. Structural and embedded-media validation is performed.\n')
with zipfile.ZipFile(o/'Master_Review_DQN_State_Routing_Grid_Supply.docx') as z:media=[x for x in z.namelist() if x.startswith('word/media/')];assert len(media)==len(figures)
linkcount=0
for md in o.glob('*.md'):
 for target in re.findall(r'\]\(([^)]+)\)',md.read_text()):
  if target=='validation.json':continue
  assert (md.parent/target).exists(),target;linkcount+=1
validation=dict(source_status='REVIEW_READY',episodes=2,slots=32,transitions=total,grids=142,ewma_rows=len(ew),supply_matrices=[16,142],passenger_rows=len(pp),figures=len(figures),word_media=len(media),validated_links=linkcount+1,source_hashes_verified=True,mask_fare_acceptance_reward_checks='PASS',fleet_state_flow_reconciliation='PASS',ewma_equations='PASS',visual_qa='INCOMPLETE: renderer unavailable',missing=['Per-context exploration branch','Q-values','Full individual vehicle trajectories'])
(o/'validation.json').write_text(json.dumps(validation,indent=2));shutil.copyfile(__file__,o/'build_package.py')
manifest={str(x.relative_to(o)):sha(x) for x in o.rglob('*') if x.is_file()};(o/'output_hashes.json').write_text(json.dumps(manifest,indent=2))
archive=o.parent/'Corrected_MD3_Two_Episode_Meeting_Review_v1.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for x in o.rglob('*'):
  if x.is_file():z.write(x,'v1/'+str(x.relative_to(o)))
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for name,h in manifest.items():assert hashlib.sha256(z.read('v1/'+name)).hexdigest()==h
(o.parent/'zip_validation.json').write_text(json.dumps(dict(archive=archive.name,sha256=sha(archive),crc='PASS',all_member_hashes='PASS',portable_relative_paths=True),indent=2))
print(json.dumps(validation));print(archive)
