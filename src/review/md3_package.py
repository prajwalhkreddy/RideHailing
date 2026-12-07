"""Read-only committed-evidence exporter. Never constructs a scientific runtime."""
import csv,gzip,json,os,re,shutil,subprocess,sys,uuid,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.simulation.continuation_storage import file_hash,atomic_json,check_space,GIB
from src.review.md3_unattended import PACKAGE_BUDGET,ROOT,read,source_identity
LIMITATIONS=(
 'Two episodes are a methodology review, not evidence of policy convergence or superiority. '
 'Routing is NONPRIVATE equal-client FedAvg. Weather availability uses assumed 120-minute persistence. '
 'Observed minimum fares are empirical minima, not economically validated fares. '
 'Per-context exploration branch was not recorded; epsilon and action are recorded. '
 'Empirical calibration-versus-sample comparisons and matched policy controls are unavailable in these committed partitions. '
 'Private utility examples are bounded samples; public utility tables aggregate these samples and omit identifiers and preferences. '
 'Zero charging events do not establish charging-cycle coverage. Episode-boundary censoring is retained. '
 'No protected evaluation data are read by this exporter.')

def allocated(path):return sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in Path(path).rglob('*') if p.is_file())
def guard(path):
    import resource
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    if rss>16*GIB:raise RuntimeError('Exporter RSS exceeds 16 GiB')
    check_space(path,required=PACKAGE_BUDGET)
    if allocated(path)>PACKAGE_BUDGET:raise RuntimeError('Separate 2 GiB package budget exceeded; preserve attempts, do not delete evidence')

def csv_write(p,rows):
    rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r)) or ['availability']
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    return len(rows)

def validate_science(root,expected=32):
    # Validation reads only original immutable partitions, hashes and atomic receipts.
    from src.simulation.md3_review_evidence import validate,budget
    from src.simulation.diagnostic_capture import PartitionStore
    root=Path(root);roles=read(root/'roles.json')
    if roles['sequence']!=expected:raise ValueError('Export requires complete committed horizon')
    if {p.name for p in (root/'review').glob('[0-9]'*6)}!={f'{n:06d}' for n in range(1,expected+1)}:raise ValueError('Missing/ahead evidence partitions')
    identity=read(root/'review_contract.json');ds=PartitionStore(root/'diagnostics',read(root/'diagnostics/lineage.json'))
    manifests=[]
    for n in range(1,expected+1):
        p=root/'review'/f'{n:06d}';m=validate(p);receipt=read(p/'complete.json');dp=root/'diagnostics'/p.name
        ds.validate_committed(p.name)
        if (m['sequence'],m['episode'],m['slot'])!=(n,(n-1)//16+1,(n-1)%16+1):raise ValueError('Partition chronology mismatch')
        if m['identity']!=identity or receipt['review_manifest_sha256']!=file_hash(p/'manifest.json') or m['diagnostic_public_hash']!=file_hash(dp/'public.json') or receipt['checkpoint_manifest_sha256']!=read(dp/'binding.json')['checkpoint_manifest_sha256']:raise ValueError('Scientific receipt mismatch')
        manifests.append(m)
    from src.simulation.continuation_storage import verify
    verify(root/roles['latest']);budget(root)
    final=read(root/roles['latest']/'manifest.json')
    if final.get('review_manifest_sha256')!=file_hash(root/'review'/f'{expected:06d}'/'manifest.json') or final.get('review_contract')!=identity['contract']:raise ValueError('Final checkpoint/review mismatch')
    return manifests

def build_tables(root,out,manifests):
    tables=out/'tables';data=out/'data';tables.mkdir();data.mkdir()
    slots=[];grids=[];ewma=[];actions=[];utility=[];losses=[];events=[];sens=[];examples=[];exclusions=[];rows_manifest={};provenance={}
    for m in manifests:
        n=m['sequence'];key=f'{n:06d}';p=root/'review'/key;dp=root/'diagnostics'/key
        target=data/key;target.mkdir();pub=read(dp/'public.json');learn=read(p/'learning.json')
        source=pd.read_parquet(p/'source.parquet');source.to_csv(target/'source.csv',index=False)
        with gzip.open(p/'passengers.jsonl.gz','rt') as f:passengers=[json.loads(line) for line in f]
        rows_manifest[f'data/{key}/source.csv']=len(source)
        for reason,count in source.loc[~source.eligible,'exclusion_reason'].value_counts(dropna=False).items():
            exclusions.append(dict(sequence=n,exclusion_reason=str(reason),count=int(count)))
        rows_manifest[f'data/{key}/passengers.csv']=csv_write(target/'passengers.csv',passengers)
        # Original lossless tensors and original nonprivate receipts; no reconstructed transitions.
        for name in ['transitions.npz','manifest.json','complete.json','learning.json','grids.json.gz']:
            shutil.copyfile(p/name,target/name)
        shutil.copyfile(dp/'public.json',target/'diagnostics_public.json')
        provenance[key]=dict(review_manifest=file_hash(p/'manifest.json'),checkpoint_manifest=read(p/'complete.json')['checkpoint_manifest_sha256'],public_diagnostics=file_hash(dp/'public.json'),private_candidates=file_hash(dp/'private_candidates.json'))
        accepted=sum(bool(r['accepted']) for r in passengers);assigned=sum(r['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for r in passengers)
        revenue=sum(r['reward_contribution'] for r in passengers);fallback=sum(r['reward_contribution'] for r in passengers if r['is_fallback'])
        summary=pub['summary']
        with np.load(p/'transitions.npz',allow_pickle=False) as a:
            reward=float(a['reward'].sum())
            if not np.isclose(revenue,reward+fallback,rtol=1e-10,atol=1e-7):raise ValueError('Revenue/replay reward mismatch')
            if 'system_revenue' in summary and not np.isclose(revenue,summary['system_revenue']):raise ValueError('Public revenue mismatch')
            for action in range(7):
                actions.append(dict(sequence=n,action=action,contexts=int((a['action']==action).sum()),feasible_contexts=int(a['mask'][:,action].sum()),passengers=sum(r.get('selected_action')==action for r in passengers)))
            for i in range(min(3,len(a['action']))):examples.append(dict(sequence=n,od=a['od'][i].tolist(),state=a['state'][i].tolist(),action=int(a['action'][i]),factor=float(a['factor'][i]),offered_fare=float(a['offered_fare'][i]),reward=float(a['reward'][i]),mask=a['mask'][i].tolist(),next_state=a['next_state'][i].tolist(),terminal=bool(a['terminal'][i])))
        if len(source)!=m['source_rows'] or len(passengers)!=m['eligible']:raise ValueError('CSV population mismatch')
        energy=learn['ev_energy_accounting']
        row=dict(sequence=n,episode=m['episode'],slot=m['slot'],start_utc=m['start'],end_utc=m['end'],source=len(source),eligible=len(passengers),excluded=m['excluded'],accepted=accepted,rejected=len(passengers)-accepted,assigned=assigned,accepted_unmatched=accepted-assigned,revenue_usd=revenue,replay_reward_usd=reward,fallback_revenue_usd=fallback,contexts=m['contexts'],replay_size=learn['replay_size'],pricing_updates=learn['pricing_updates_total'],local_updates=summary.get('local_optimizer_updates'),federation_round=summary.get('round'),global_version=summary.get('global_version_after'),epsilon=m['epsilon_at_slot_start'],charging_added_kwh=energy.get('charging_added_kwh'),energy_consumed_kwh=energy.get('consumed_kwh'),energy_start_kwh=energy.get('start_kwh'),energy_end_kwh=energy.get('end_kwh'),charging_coverage=summary.get('charging_cycle_coverage','UNAVAILABLE'))
        slots.append(row)
        for i,u in enumerate(learn['updates']):losses.append(dict(sequence=n,update=i+1,loss=u['loss'],performed=u['performed'],**(u.get('diagnostics') or {})))
        for e in pub['ewma']:ewma.append(dict(sequence=n,**e))
        for e in pub['events']:events.append(dict(sequence=n,**e))
        with gzip.open(p/'grids.json.gz','rt') as f:gs=json.load(f)
        for g in gs:
            grids.append(dict(sequence=n,grid=g['grid'],idle_start=g['start']['idle_available'],idle_end=g['end']['idle_available'],fleet_start=g['start']['fleet_total'],fleet_end=g['end']['fleet_total'],demand=g['eligible_request_demand'],predicted_demand=g['predicted_demand'],imbalance=g['idle_minus_eligible'],inflow=g['inflow'],outflow=g['outflow'],dispatches=g['dispatches'],**{'action_'+str(i):v for i,v in enumerate(g['routing_actions9'])}))
        if sum(g['eligible_request_demand'] for g in gs)!=len(passengers):raise ValueError('Grid demand reconciliation')
        if sum(g['start']['fleet_total'] for g in gs)!=sum(g['end']['fleet_total'] for g in gs):raise ValueError('Fleet conservation')
        private=read(dp/'private_candidates.json')
        # Only anonymous aggregates are portable; original restricted rows stay at source.
        uf=pd.DataFrame(private)
        if len(uf):
            cols=[k for k in ['U1','U2','cost','total_utility','chosen','feasible'] if k in uf]
            for (grid,action),group in uf.groupby(['grid','action']):
                utility.append(dict(sequence=n,grid=int(grid),action=int(action),sample_candidates=len(group),**{k+'_mean':float(group[k].mean()) for k in cols}))
        for condition,group in pd.DataFrame(passengers).groupby('sensitivity_condition'):
            for accepted_flag,part in group.groupby('accepted'):
                vals=part['epsilon'].to_numpy(float)
                # Quantile statistics plus histogram exact counts, no new samples.
                counts,bins=np.histogram(vals,bins=[0,.1,.25,.5,1,2,5,10,100,np.inf])
                for i,count in enumerate(counts):sens.append(dict(sequence=n,condition=str(condition),accepted=bool(accepted_flag),lower=bins[i],upper=None if np.isinf(bins[i+1]) else bins[i+1],count=int(count)))
        guard(out.parent)
    datasets=dict(slots=slots,grids=grids,ewma=ewma,actions=actions,utility=utility,losses=losses,events=events,sensitivity=sens,state_examples=examples,exclusions=exclusions)
    sf=pd.DataFrame(slots)
    sums=['source','eligible','excluded','accepted','rejected','assigned','accepted_unmatched','revenue_usd','replay_reward_usd','fallback_revenue_usd','contexts']
    datasets['episodes']=sf.groupby('episode')[sums].sum().reset_index().to_dict('records')
    for name,rows in datasets.items():rows_manifest[f'tables/{name}.csv']=csv_write(tables/(name+'.csv'),rows)
    atomic_json(out/'provenance.json',dict(original_root=str(root),exporter_source_hashes=source_identity(),partitions=provenance,scientific_identity=read(root/'review_contract.json'),final_checkpoint_manifest=read(root/read(root/'roles.json')['latest']/'manifest.json'),read_only_export=True,raw_private_preferences_included=False))
    atomic_json(out/'row_counts.json',rows_manifest)
    return datasets,rows_manifest

def figures(out,d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figs=out/'figures';figs.mkdir();spec=[]
    def save(name,title,source,draw,ylabel):
        fig,ax=plt.subplots(figsize=(8,4));draw(ax);
        if ax.images:fig.colorbar(ax.images[0],ax=ax,label='Idle vehicles')
        ax.set_title(title);ax.set_ylabel(ylabel);fig.tight_layout();fig.savefig(figs/(name+'.png'),dpi=135);plt.close(fig)
        spec.append(dict(file='figures/'+name+'.png',title=title,source='tables/'+source+'.csv',ylabel=ylabel,source_sha256=file_hash(out/'tables'/(source+'.csv'))))
    s=pd.DataFrame(d['slots']);a=pd.DataFrame(d['actions']);g=pd.DataFrame(d['grids']);e=pd.DataFrame(d['ewma']);u=pd.DataFrame(d['utility']);h=pd.DataFrame(d['sensitivity']);l=pd.DataFrame(d['losses'])
    save('acceptance','Passenger outcomes by committed slot','slots',lambda ax:s.plot(x='sequence',y=['accepted','rejected','assigned'],ax=ax),'Requests')
    save('sensitivity','Recorded sensitivity draws (bounded histogram)','sensitivity',lambda ax:h.groupby('lower')['count'].sum().plot.bar(ax=ax),'Recorded draws')
    save('actions','Selected versus feasible OD actions','actions',lambda ax:a.groupby('action')[['contexts','feasible_contexts']].sum().plot.bar(ax=ax),'OD contexts')
    save('routing','Physical routing actions','grids',lambda ax:g[['action_'+str(i) for i in range(9)]].sum().plot.bar(ax=ax),'Decisions')
    save('utility','Mean sampled candidate utility by action','utility',lambda ax:((u.total_utility_mean*u.sample_candidates).groupby(u.action).sum()/u.groupby('action').sample_candidates.sum()).plot.bar(ax=ax) if len(u) else ax.text(.1,.5,'No candidate sample recorded'),'Utility (sample means)')
    save('supply','Beginning-of-slot idle supply','grids',lambda ax:ax.imshow(g.pivot(index='sequence',columns='grid',values='idle_start'),aspect='auto',interpolation='nearest'),'Committed slot index')
    save('imbalance','Beginning idle supply minus eligible requests','grids',lambda ax:g.groupby('sequence')[['idle_start','demand']].sum().plot(ax=ax),'Vehicles / requests per slot')
    for eq in range(5,9):
        q=e[e['equation']==eq]
        save('ewma_'+str(eq),'Equation '+str(eq)+': mean across valid grids','ewma',lambda ax,q=q:q.groupby('sequence')['updated'].mean().plot(ax=ax),'USD' if eq in [5,6] else 'assignments/min' if eq==7 else 'minutes')
    save('reward','Successful assignment revenue and replay reward','slots',lambda ax:s.plot(x='sequence',y=['revenue_usd','replay_reward_usd','fallback_revenue_usd'],ax=ax),'USD')
    save('loss','Recorded pricing minibatch loss','losses',lambda ax:l.groupby('sequence')['loss'].mean().plot(ax=ax) if len(l) else ax.text(.1,.5,'No optimizer loss recorded'),'Mean loss')
    save('replay','Replay population','slots',lambda ax:s.plot(x='sequence',y='replay_size',ax=ax),'Transitions')
    save('energy','EV movement and charging energy','slots',lambda ax:s.plot(x='sequence',y=['charging_added_kwh','energy_consumed_kwh'],ax=ax),'kWh')
    atomic_json(out/'figure_sources.json',spec)
    return spec

def document(out,d,spec,fixture):
    sys.path.insert(0,str(ROOT/'.runtime_dependencies/md3_review'))
    from docx import Document
    from docx.shared import Inches,Pt,RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    doc=Document();sec=doc.sections[0]
    sec.page_width=Inches(8.5);sec.page_height=Inches(11)
    sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
    sec.header_distance=sec.footer_distance=Inches(.492)
    for name,size,before,after,color in [('Normal',11,0,6,'222222'),('Title',24,0,12,'1F4D78'),('Heading 1',16,16,8,'2E74B5'),('Heading 2',13,12,6,'2E74B5'),('Heading 3',12,8,4,'1F4D78'),('Caption',9,4,4,'444444')]:
        st=doc.styles[name];st.font.name='Calibri';st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string(color)
        st.paragraph_format.space_before=Pt(before);st.paragraph_format.space_after=Pt(after);st.paragraph_format.line_spacing=1.10
    sec.header.paragraphs[0].text='CORRECTED MD3 | METHODOLOGY REVIEW'
    footer=sec.footer.paragraphs[0];footer.alignment=2
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    doc.add_heading('Two-episode research review',0)
    doc.add_paragraph('BOUNDED EXPORT FIXTURE — NOT A COMPLETED EXPERIMENT' if fixture else 'CORRECTED_MD3_TWO_EPISODE_REVIEW_SEED42')
    doc.add_paragraph('Source: immutable committed request, transition and diagnostic partitions. No simulation, model inference or resampling was performed for this report.')
    doc.add_heading('Methodology and scope',1)
    doc.add_paragraph('Corrected 105-pool V2 sensitivity; audited invalid-civil-timestamp exclusion; UTC elapsed time and New York calendar features; 18-dimensional pricing state, seven distance-masked actions; successful-dispatch reward; private one-hop utility and NONPRIVATE equal-client FedAvg. The production contract specifies 5,000 vehicles including 500 EVs, fixed seeds 42/43 and exactly 2 × 16 slots. Fixture evidence does not establish full-fleet performance.')
    doc.add_paragraph('Recorded passenger ceilings preserve raw and bounded values: P_bounded = max(P_raw, observed valid minimum). Offered fare = factor × P_base. Assignment revenue includes supported and fallback dispatches; replay reward covers supported OD contexts. The complete original next-state, mask and terminal flags are in the lossless transition files.')
    doc.add_heading('Population and accounting',1)
    totals=pd.DataFrame(d['episodes']).sum(numeric_only=True)
    doc.add_paragraph(f"Across {len(d['slots'])} committed slots: {int(totals['source']):,} source rows; {int(totals['eligible']):,} eligible; {int(totals['excluded']):,} excluded; {int(totals['accepted']):,} accepted; {int(totals['assigned']):,} assigned. Successful-assignment revenue is ${totals['revenue_usd']:,.2f}. These are exposure counts, not unique passengers across episodes.")
    table=doc.add_table(rows=1,cols=4);table.style='Table Grid';table.autofit=False
    for cell,label in zip(table.rows[0].cells,['Episode','Eligible','Assigned','Revenue (USD)']):cell.text=label
    for r in d['episodes']:
        cells=table.add_row().cells
        for c,v in zip(cells,[r['episode'],r['eligible'],r['assigned'],f"{r['revenue_usd']:.2f}"]):c.text=str(v)
    pr=table._tbl.tblPr
    for tag,attrs in [('tblW',{'w':'9360','type':'dxa'}),('tblInd',{'w':'120','type':'dxa'})]:
        old=pr.find(qn('w:'+tag))
        if old is not None:pr.remove(old)
        x=OxmlElement('w:'+tag)
        for k,v in attrs.items():x.set(qn('w:'+k),v)
        pr.append(x)
    margins=OxmlElement('w:tblCellMar')
    for side,v in [('top',80),('bottom',80),('start',120),('end',120)]:
        x=OxmlElement('w:'+side);x.set(qn('w:w'),str(v));x.set(qn('w:type'),'dxa');margins.append(x)
    pr.append(margins)
    for col in table.columns:col.width=Inches(1.625)
    for row in table.rows:
        for cell in row.cells:cell.width=Inches(1.625)
    repeat=OxmlElement('w:tblHeader');table.rows[0]._tr.get_or_add_trPr().append(repeat)
    for cell in table.rows[0].cells:
        fill=OxmlElement('w:shd');fill.set(qn('w:fill'),'F2F4F7');cell._tc.get_or_add_tcPr().append(fill)
    doc.add_paragraph('Source: tables/episodes.csv; complete exclusions and outcomes: tables/slots.csv and data/<sequence>/*.csv.',style='Caption')
    doc.add_heading('Evidence navigation and interpretation',1)
    doc.add_paragraph('See README.md for relative links to all original source/request CSVs, complete passenger diagnostics and original transitions. Tables/state_examples.csv provides sampled OD state/action/reward records. Tables/utility.csv contains anonymous candidate aggregates; restricted original preferences remain outside the portable package. Equations 5–8 retain each actual per-grid observation, previous value, coefficient, unit and updated value in tables/ewma.csv. Original learning files retain reset and censoring evidence.')
    doc.add_heading('Limitations and pending decisions',1);doc.add_paragraph(LIMITATIONS)
    for i,f in enumerate(spec,1):
        doc.add_page_break();doc.add_heading(f['title'],1);doc.add_picture(str(out/f['file']),width=Inches(6.4))
        doc.add_paragraph(f"Figure {i}. {f['title']}. Units: {f['ylabel']}. Source: {f['source']}; exact source SHA-256 is recorded in figure_sources.json.",style='Caption')
        if f['file'].endswith('supply.png'):doc.add_paragraph('Columns are valid grid IDs in stored order; rows are committed slots in order. These are actual beginning-of-slot snapshots, not inferred end-state supply.')
    doc.save(out/'meeting_report.docx')
    # Rendering availability is explicit. The automated worker cannot claim human visual inspection.
    executable=shutil.which('soffice')
    if not executable and Path('/Applications/LibreOffice.app/Contents/MacOS/soffice').exists():executable='/Applications/LibreOffice.app/Contents/MacOS/soffice'
    if not executable:return 'INCOMPLETE_RENDERER_UNAVAILABLE'
    rendered=out/'rendered';rendered.mkdir()
    subprocess.run([executable,'-env:UserInstallation=file:///private/tmp/md3-docx-'+uuid.uuid4().hex,'--headless','--convert-to','pdf','--outdir',str(rendered),str(out/'meeting_report.docx')],check=True,timeout=90,capture_output=True)
    if not (rendered/'meeting_report.pdf').is_file():raise ValueError('Renderer did not create PDF')
    return 'PDF_RENDERED_HUMAN_VISUAL_INSPECTION_PENDING'

def validate_package(out,archive=None):
    out=Path(out);manifest=read(out/'package_manifest.json');links=0
    for rel,h in manifest['files'].items():
        p=(out/rel).resolve()
        if not p.is_relative_to(out.resolve()) or not p.is_file() or file_hash(p)!=h:raise ValueError('Package hash/path mismatch: '+rel)
    for p in out.rglob('*.md'):
        for dest in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            target=(p.parent/dest).resolve()
            if not target.is_relative_to(out.resolve()) or not target.is_file():raise ValueError('Broken/escaping link: '+dest)
            links+=1
    for rel,n in read(out/'row_counts.json').items():
        with (out/rel).open(newline='') as f:actual=sum(1 for _ in csv.DictReader(f))
        if actual!=n:raise ValueError('CSV row count mismatch')
    spec=read(out/'figure_sources.json')
    for f in spec:
        if file_hash(out/f['source'])!=f['source_sha256']:raise ValueError('Figure source changed')
    with zipfile.ZipFile(out/'meeting_report.docx') as z:
        media=[x for x in z.namelist() if x.startswith('word/media/')]
        if len(media)!=len(spec):raise ValueError('Word embedded figure mismatch')
        if z.testzip():raise ValueError('Corrupt DOCX')
        import xml.etree.ElementTree as ET,posixpath
        ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        tree=ET.fromstring(z.read('word/document.xml'))
        text=' '.join(x.text or '' for x in tree.findall('.//w:t',ns))
        for i in range(1,len(spec)+1):
            if f'Figure {i}.' not in text:raise ValueError('Missing Word caption')
        episode_rows=pd.read_csv(out/'tables/episodes.csv').to_dict('records')
        for row in episode_rows:
            if f"{row['revenue_usd']:.2f}" not in text:raise ValueError('Word table/source mismatch')
        for relfile in [n for n in z.namelist() if n.endswith('.rels')]:
            for rel in ET.fromstring(z.read(relfile)):
                if rel.get('TargetMode')=='External':raise ValueError('Unexpected external Word link')
                base=posixpath.dirname(posixpath.dirname(relfile))
                target=posixpath.normpath(posixpath.join(base,rel.get('Target')))
                if target.startswith('/'):target=target[1:]
                if target not in z.namelist():raise ValueError('Broken Word relationship: '+target)
    if archive:
        with zipfile.ZipFile(archive) as z:
            expected={p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}
            if set(z.namelist())!=expected or z.testzip():raise ValueError('ZIP membership/CRC failure')
            for name in z.namelist():
                if name.startswith('/') or '..' in Path(name).parts:raise ValueError('Unsafe extraction path')
                if __import__('hashlib').sha256(z.read(name)).hexdigest()!=file_hash(out/name):raise ValueError('ZIP/extracted identity mismatch')
    return dict(validated_relative_links=links,word_tables=1,word_relationships_valid=True,embedded_figures=len(spec),csv_files=len(read(out/'row_counts.json')),archive_integrity=bool(archive))

def _export_package(root,destination,*,fixture_slots=None,fault=lambda _:None):
    root=Path(root).resolve();destination=Path(destination).resolve()
    if destination==root or destination.is_relative_to(root):raise ValueError('Exporter must not write scientific evidence')
    expected=32 if fixture_slots is None else fixture_slots
    if fixture_slots is not None and not 1<=fixture_slots<=32:raise ValueError('Invalid fixture horizon')
    manifests=validate_science(root,expected)
    if fixture_slots is None:
        from src.review.md3_unattended import IDENTITY
        binding=read(root/'review_contract.json')
        if binding['campaign_identity']['experiment_id']!=IDENTITY or binding['contract']['fleet_size']!=5000 or binding['contract']['ev_count']!=500:raise ValueError('Not the authorized production review identity')
    destination.mkdir(parents=True,exist_ok=True)
    from src.simulation.continuation_storage import lock
    guard(destination)
    attempt=uuid.uuid4().hex[:12];stage=destination/('.stage_'+attempt);stage.mkdir()
    d,counts=build_tables(root,stage,manifests);fault('tables')
    spec=figures(stage,d);qa=document(stage,d,spec,fixture_slots is not None)
    restricted=destination/('restricted_original_diagnostics_'+attempt+'.zip')
    with zipfile.ZipFile(restricted,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for m in manifests:
            key=f"{m['sequence']:06d}"
            for name in ['private_candidates.json','public.json','stage.json','binding.json','complete.json']:
                src=root/'diagnostics'/key/name
                z.write(src,key+'/'+name)
    os.chmod(restricted,0o600)
    with zipfile.ZipFile(restricted) as z:
        if z.testzip() or len(z.namelist())!=5*expected:raise ValueError('Restricted evidence archive integrity')
    atomic_json(stage/'restricted_companion.json',dict(filename=restricted.name,sha256=file_hash(restricted),partitions=expected,access='RESTRICTED: original private driver samples; intentionally distributed separately from public meeting ZIP'))
    # Explicit per-column inventory. Units and inherited fields remain source-bound.
    dictionary=['# Data dictionary','', 'Source CSVs retain original TLC units (trip_distance: miles; distance_km: km; fare_amount: USD). Naive source civil timestamps use America/New_York; manifest slot intervals and diagnostic event clocks use UTC. Nested cells use JSON. No null is replaced by an invented observation.','', 'Passenger P_* and reward_contribution: USD; epsilon/factor: dimensionless; L/L_base: km. Source IDs and order columns are stable within each slot. The same source IDs may legitimately recur in a different exposure; use (sequence, source_trip_id).','', 'State/next_state: original float32 18D; action: integer 0–6; masks: seven booleans; reward: USD; od: origin/destination/distance category. Terminal marks each episode end. No tensor values are regenerated.','', 'EWMA rows include units and previous/observation/updated values. Supply counts are vehicles, demand is requests, movement is actual decisions/flows; energy is kWh. Utility means are anonymous bounded sample aggregates, not a fleet census.','']
    for rel in counts:
        with (stage/rel).open(newline='') as f:columns=next(csv.reader(f))
        dictionary+=['## '+rel,'',', '.join('`'+c+'`' for c in columns),'']
    (stage/'data/README.md').write_text('\n'.join(dictionary))
    links=['# Corrected MD3 two-episode meeting review','', '**FIXTURE VALIDATION ONLY**' if fixture_slots is not None else '**32 committed slots; two-episode methodology review.**','',LIMITATIONS,'',f'Visual QA: {qa}. Structural/media/link checks are mandatory; this label is not a claim of visual inspection.','', '[Word report](meeting_report.docx) · [Data dictionary](data/README.md) · [Provenance](provenance.json) · [Figure sources](figure_sources.json)','', 'Restricted original diagnostic evidence (including private preference samples) is preserved in the separate lossless archive named and hashed in restricted_companion.json. This companion is NOT in the public meeting ZIP; grant access only to authorized researchers.','', '## Complete evidence and tables','']
    for rel in counts:links.append(f'- [{rel}]({rel})')
    for p in sorted((stage/'data').glob('*/transitions.npz')):
        rel=p.relative_to(stage).as_posix();links.append(f'- [{rel}]({rel})')
    links+=['','## Figures','']+[f"- [{f['title']}]({f['file']})" for f in spec]
    (stage/'README.md').write_text('\n'.join(links)+'\n')
    schema=['origin_forecast_requests','origin_dispatch_estimate_requests','incoming_vehicles']+[f'routing_probability_{i}' for i in range(9)]+['local_destination_probability','january_category_median_km','local_hour_fraction','local_weekday_fraction','persisted_temperature_celsius','persisted_wind_kmh']
    atomic_json(stage/'data/transition_schema.json',dict(state_columns=schema,action_indices=list(range(7)),od_columns=['origin_grid','destination_grid','distance_category'],reward_units='USD',origin='Original immutable transitions.npz; schema from source-bound src/pricing/distance_pricing.py'))
    files={p.relative_to(stage).as_posix():file_hash(p) for p in sorted(stage.rglob('*')) if p.is_file()}
    atomic_json(stage/'package_manifest.json',dict(version='MD3_PORTABLE_REVIEW_V1',fixture=fixture_slots is not None,files=files,visual_qa=qa))
    validate_package(stage);fault('document');guard(destination)
    archive=destination/(attempt+'.zip.partial')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(stage.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    fault('archive');validation=validate_package(stage,archive);guard(destination)
    final=destination/('package_'+attempt);os.rename(stage,final)
    zipfinal=destination/('package_'+attempt+'.zip');os.rename(archive,zipfinal)
    result=dict(TRAINING_COMPLETE=fixture_slots is None,REVIEW_EVIDENCE_COMPLETE=True,REVIEW_READY=fixture_slots is None,fixture_only=fixture_slots is not None,committed_slots=expected,package=str(final),archive=str(zipfinal),archive_sha256=file_hash(zipfinal),package_manifest_sha256=file_hash(final/'package_manifest.json'),restricted_archive=str(restricted),restricted_archive_sha256=file_hash(restricted),visual_qa=qa,package_total_allocated_bytes=allocated(destination),package_budget_bytes=PACKAGE_BUDGET,**validation)
    atomic_json(destination/'latest.json',result);return result


def export_package(root,destination,*,fixture_slots=None,fault=lambda _:None):
    root=Path(root).resolve();destination=Path(destination).resolve()
    if destination==root or destination.is_relative_to(root):raise ValueError('Exporter must not write scientific evidence')
    destination.mkdir(parents=True,exist_ok=True)
    from src.simulation.continuation_storage import lock
    with lock(destination/'export.lock'):
        return _export_package(root,destination,fixture_slots=fixture_slots,fault=fault)
