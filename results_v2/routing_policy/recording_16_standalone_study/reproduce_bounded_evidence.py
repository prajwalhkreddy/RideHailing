from pathlib import Path
import json,csv,hashlib,zipfile,xml.etree.ElementTree as E
import numpy as np,pandas as pd
from src.routing_study.core import *
P=Path('results_v2/routing_policy/recording_16_standalone_study');P.mkdir(parents=True,exist_ok=True)
DOC=Path('notebooks/plan/masterdocument/Recording_16_16_2_Implementation_Roadmap.docx')
BASE=Path('data/processed/spatial_3km_jan_mar_2026');top_path=BASE/'neighbour_map.parquet'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(n,x):(P/n).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csvout(n,rows):
 with (P/n).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Complete document text, including tables, in source paragraph order.
with zipfile.ZipFile(DOC) as z:
 ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'};root=E.fromstring(z.read('word/document.xml'));paras=[''.join(t.text or '' for t in p.findall('.//w:t',ns)) for p in root.findall('.//w:p',ns)]
 app=E.fromstring(z.read('docProps/app.xml'));pages=app.find('{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}Pages').text
(P/'source_roadmap_extracted.txt').write_text('\n'.join(f'{i}: {t}' for i,t in enumerate(paras) if t.strip()))
# Frozen topology is real data; candidate counts are graph-derived, not 18/27 examples.
top=Topology(pd.read_parquet(top_path));schemas={str(h):top.schema(h) for h in [1,2,3]};write('hop_state_schema.json',schemas)
# One bounded historical observation calculation, no simulation or training.
lo=pd.Timestamp('2026-01-05 00:00');hi=pd.Timestamp('2026-01-05 03:30');source=BASE/'trips_jan_mar_2026.parquet'
cols=['tpep_pickup_datetime','tpep_dropoff_datetime','PUGridID','fare_amount','source_file_month','source_prepared_row']
f=pd.read_parquet(source,columns=cols,filters=[('tpep_pickup_datetime','>=',lo),('tpep_pickup_datetime','<',hi)])
a=pd.to_datetime(f.tpep_pickup_datetime).dt.tz_localize('America/New_York',ambiguous='raise',nonexistent='raise').dt.tz_convert('UTC');b=pd.to_datetime(f.tpep_dropoff_datetime).dt.tz_localize('America/New_York',ambiguous='raise',nonexistent='raise').dt.tz_convert('UTC')
frame=pd.DataFrame(dict(pickup_utc=a,dropoff_utc=b,origin=f.PUGridID,fare=f.fare_amount,source_id=f.source_file_month.astype(str)+':'+f.source_prepared_row.astype(str)))
times=[pd.Timestamp('2026-01-05T08:00Z'),pd.Timestamp('2026-01-05T08:30Z')];snapshots=[];audits=[];statrows=[]
for t in times:
 x,n,audit=price_statistics(frame,t);snapshots.append(x);audits.append(audit)
 for g in range(142):statrows.append(dict(decision=str(t),grid=g,completed_trip_count=int(n[g]),mean=None if not n[g] else float(x[g,0]),population_sd=None if not n[g] else float(x[g,1]),availability='AVAILABLE' if n[g] else 'MISSING_NO_FABRICATED_FALLBACK'))
csvout('bounded_price_statistics.csv',statrows)
norm=Normalizer.fit(snapshots,times,'BOUNDED_FIXTURE_ONLY');coverage=[];examples=[]
for h in [1,2,3]:
 for g in range(142):
  try:
   d=decision(top,g,h,snapshots[0],22.354198442390455,norm);coverage.append(dict(hops=h,origin=g,status='PASS',reachable=len(top.paths(g,h)),observed=sum(x['available'] for x in d['candidates']),label=d['label']))
   if g<5:
    for x in d['candidates']:examples.append(dict(hops=h,origin=g,**x,selected=x['destination']==d['best_destination']))
  except ValueError as e:coverage.append(dict(hops=h,origin=g,status=str(e),reachable=len(top.paths(g,h)),observed=0,label=None))
csvout('bounded_hop_coverage.csv',coverage);csvout('bounded_candidate_examples.csv',examples)
write('price_statistics_provenance.json',dict(version=VERSION,source=str(source),source_sha256=sha(source),source_fields=cols,units='USD; origin PUGridID; aware UTC with NY civil conversion',bounded_input_rows=len(f),bounded_windows=audits,definition='Arithmetic mean and population SD (ddof=0) of valid nonnegative completed-trip fares for pickups in preceding 180 minutes and dropoff <= decision',distinction='Not EWMA MAD; completed-trip price proxy, not observed simulator dispatch price',window_status='Explicit proposed standalone setting, not asserted supervisor-specified',empty_grid='Missing; mask candidate. No supported reachable candidate fails closed.',train='Jan1-Feb15 inclusive; before 2026-02-16T05:00Z',evaluation='Feb16-Feb28 inclusive; before 2026-03-01T05:00Z',prior_exposure='All periods previously used in historical research; development-only frozen evaluation, not independent final test',availability='Immediate completed-record availability assumed; TLC publication latency not verified',full_population_prepared=False))
write('normalization_contract.json',dict(method='x / training maximum, separate mean and SD scales repeated over relative positions',version=VERSION,training_fit_end_exclusive=str(TRAIN_END),evaluation_refit=False,quantization=False,missing='zero-filled state with separate candidate-observation mask; mask is evidence, not appended input',zero_channel='scale 1 if all observed training values zero; wholly unobserved channel fails',heldout_exceedance='fail closed; no silent clipping/refit',full_training_bounds=None,bounded_fixture_bounds=norm.bounds.tolist(),bounded_bounds_not_for_training=True))
config=dict(version=VERSION,mode='NONPRIVATE',approval_status='PREPARATION_ONLY_NO_GO',open_launch_decisions=['Full training-only statistics and normalization bundle absent','Approve proposed 3-hour population-SD observation protocol and missing-support rule','Approve local 64-observation warm-up and 192-slot schedule'],ev_share=0,utilities=['U1'],hop=1,seed=42,fleet_count=1000,Pbase=22.354198442390455,slots_per_episode=16,round_limit=192,batch_size=64,topology=str(top_path),bundle='UNPREPARED_training_evaluation_statistics.npz',bundle_manifest='UNPREPARED_statistics_manifest.json',bundle_sha256=None,bundle_manifest_sha256=None,historical_source_hashes={str(source):sha(source)},minimum_free_bytes=2*1024**3,maximum_run_bytes=4*1024**3,source_hashes={},training_times=[str(pd.Timestamp(f'2026-01-{day:02d}T05:00Z')+pd.Timedelta(minutes=30*s)) for day in range(6,18) for s in range(16)])
for h in [1,2,3]:config['hop']=h;write(f'nonprivate_hop{h}.json',config)
write('fedavg_protocol.json',dict(version=VERSION,status='PROPOSED_CONFIG_IMPLEMENTED_NOT_LAUNCH_READY',objective='masked multiclass cross entropy; no Bellman reward',architecture='dimension(hop)->64 ReLU->32 ReLU->9 linear logits; masked softmax',optimizer='Adam lr .001; persistent per-driver moments; global weights copied before local step',batch_size=64,local_memory_capacity=1000,local_work='exactly one latest-64 minibatch step per eligible driver per slot',warmup='64 observations in EACH driver memory; fleet aggregate 64 does not satisfy local warm-up',aggregation='equal participating clients; no sample weighting',initialization='seed42; dimensions differ, exact shared weights across hops impossible; seed/initialization rule identical and hash each initialization',fleet='1000 non-EV; uniform grid seeded; default homogeneous Pbase; all produce one experience per slot',schedule='12 episodes of 16 slots =192 slot rounds; Jan6-Jan17 00:00-08:00 local, no repeats',expected_counts={'experiences':192000,'first_local_update_slot':64,'local_steps':129000,'federation_rounds':129},stopping='hard192slot limit or correctness/resource guard; no claim convergence; no test-based selection',test='Feb16-28 development-only frozen, no optimizer/FedAvg/replay writes',physical_labels='greedy U1; learned actions used in separate frozen evaluation',initialization_before_first_boundary='all models fresh; existing MD3 checkpoints rejected'))
# One row per nonempty source paragraph, preserving every table cell/instruction.
import re
section='0';trace=[]
for i,t in enumerate(paras):
 if not t.strip():continue
 m=re.match(r'^(\d+)\.\s',t)
 if m:section=m.group(1)
 if section=='0':continue
 classification='REQUIRED_NOW';symbol='src/routing_study/core.py';test='tests/test_recording16_routing_study.py';evidence='bounded_hop_coverage.csv';gate='bounded fixture PASS; full-data execution pending'
 low=t.lower()
 if 'quantiz' in low or '70%' in low:classification='OPTIONAL';gate='disabled; no demonstrated need / unspecified mix not run'
 elif section in ['10','11'] or ('integrat' in low and section=='9'):classification='LATER_INTEGRATION';symbol='baseline_ablation_matrix.csv';evidence='figure_table_inventory.csv';gate='not implemented in standalone study'
 elif any(x in low for x in ['privacy budget','80 days','80%','random initial waiting']):classification='UNRESOLVED_DECISION';symbol='dp_protocol_decisions.md / fedavg_protocol.json';evidence='README.md';gate='decision must be recorded before affected experiment'
 elif 'differential' in low or 'privacy-enabled' in low or 'private fedavg' in low:classification='REQUIRED_AFTER_FEDAVG';symbol='src/routing/privacy.py';evidence='dp_protocol_decisions.md';gate='DP numerical parameters and secure release policy unresolved; execution blocked'
 elif section=='8' or 'satisfaction' in low:classification='REQUIRED_AFTER_FEDAVG';symbol='src/routing_study/runner.py::evaluate';evidence='utility_evaluation_protocol.md';gate='frozen implementation tested; trained checkpoint absent'
 elif section in ['4','6','7'] or 'replay' in low or 'loss' in low: symbol='src/routing_study/learning.py::Learner.round';evidence='fedavg_protocol.json';gate='bounded genuine-gradient fixtures only; no convergence evidence'
 if 'compare' in low and 'privacy' in low:classification='REQUIRED_AFTER_DP'
 trace.append(dict(requirement_id=f'R16-P{i:03d}',section=section,source_paragraph=i,source_instruction=t,classification=classification,implementation_symbol=symbol,test=test,evidence=evidence,completion_gate=gate))
csvout('requirement_traceability.csv',trace)
experiments=[]
for mode in ['NONPRIVATE','DP']:
 for h in [1,2,3]:experiments.append(dict(id=f'{mode}_HOP{h}',mode=mode,hops=h,input_dimension=schemas[str(h)]['input_dimension'],actions=9,fleet=1000,seed=42,rounds=192,weighting='equal clients',status='PREPARED_NOT_LAUNCH_READY' if mode=='NONPRIVATE' else 'BLOCKED_PRIVACY_DECISIONS'))
csvout('experiment_matrix.csv',experiments)
figure_names=['FedAvg loss 1/2/3 hop','DP loss 1/2/3 hop','Mean U1 by preference and method','Model utility bands and percentages','Separate U1/U2/U3','Passenger acceptance and request totals','Fleet-size sensitivity','EV penetration sensitivity','Passenger elasticity +10/25/50%','Utility by grid/slot','Learned vs greedy action agreement','Experience replay optimizer counters','Normalization diagnostics','Source fallback statistics','Privacy budget versus utility','Homogeneous heterogeneous comparison']
figrows=[]
for i,n in enumerate(figure_names):
 later=i in [4,5,6,7,8]
 fields='run_id,mode,hop,seed,episode,slot,source_hash,policy_hash,'+(['mean_local_ce,optimizer_updates,federation_round','mean_local_ce,epsilon,delta,noise_multiplier','preference_group,initial_u1,achieved_first_hop_u1,maximum_reachable_u1','band_lower,band_upper,n,denominator,percent'][i] if i<4 else 'metric_name,value,units,population')
 figrows.append(dict(id=i+1,title=n,status='PENDING_LATER_INTEGRATION' if later else 'SCHEMA_ONLY_NO_TRAINED_RESULTS',source='restricted per-round partitions / frozen evaluation outputs',columns=fields,aggregation='declare denominator; group by method/hop/seed; no fabricated values',units='CE nats / U1 probability / counts / explicit metric units',gate='approved integrated experiment' if later else 'completed validated relevant experiment'))
csvout('figure_table_inventory.csv',figrows)
abl=[]
for case,change in [('Complete proposed method','routing+pricing+approved privacy'),('Without privacy','remove noise/accountant mechanism only'),('Greedy U1','replace learned routing action by maximum-U1 first hop'),('Pricing DQN without routing response','requires separately versioned feature intervention; no silent zero features'),('Baseline pricing with learned routing','replace pricing policy only'),('Pricing only','remove routing adaptation; fixed routing contract required'),('Routing only','no pricing/passengers/dispatch; U1 historical price study')]:abl.append(dict(case=case,changed=change,fixed='same source cutoffs, geography, seeds, fleets, horizon, reward definition where applicable',status='PLANNED_NOT_EXECUTED',gate='separate integration authorization except bounded standalone fixtures'))
csvout('baseline_ablation_matrix.csv',abl)
write('provenance.json',dict(document=str(DOC),document_sha256=sha(DOC),document_metadata_pages=int(pages),requested_page_count=10,page_count_note='Supplied DOCX cached page count is 8, not asserted 10; every paragraph/table cell in sections1-16 extracted and traced',sections=sorted(set(r['section'] for r in trace),key=int),paragraphs_traced=len(trace),topology_sha256=sha(top_path),master_sha256=sha('notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx'),protected_labels_accessed=False,real_observation_scope='Jan5 2026 00:00-03:30 local pickups only',no_extended_training=True))
print(json.dumps(dict(requirements=len(trace),dimensions={h:schemas[h]['input_dimension'] for h in schemas},bounded_rows=len(f),eligible=[a['eligible'] for a in audits],unsupported=sum(r['status']!='PASS' for r in coverage))))
