from pathlib import Path
exec((Path(__file__).parent/'build_package.py').read_text().split('status=read')[0])
sys.path.insert(0,str(R/'.runtime_dependencies/md3_review'))
from docx import Document
from docx.shared import Inches,Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
identity=read(s/'review_contract.json');civil=identity['campaign_identity']['civil_time_contract'];assert civil['version']=='AUDITED_INVALID_CIVIL_TIMESTAMP_EXCLUSION_V1';assert sha(R/civil['approval_manifest'])==civil['approval_manifest_sha256']
print(identity['campaign_identity']['sensitivity'])
for n in range(1,33):
 q=s/'review'/f'{n:06d}';m=read(q/'manifest.json');receipt=read(q/'complete.json');binding=read(s/'diagnostics'/f'{n:06d}'/'binding.json')
 assert m['identity']==identity and receipt['review_manifest_sha256']==sha(q/'manifest.json') and receipt['checkpoint_manifest_sha256']==binding['checkpoint_manifest_sha256']
last=read(s/'exposure_0032/manifest.json');assert last['review_contract']==identity['contract'];assert last['review_manifest_sha256']==sha(s/'review/000032/manifest.json')
# Read back every exported transition in its exact original partition order.
cols=read(o/'state_schema.json')['state_columns'];rows=0
for n,df in enumerate(pd.read_csv(o/'tables/all_od_transitions.csv',chunksize=23818),1):
 with np.load(s/'review'/f'{n:06d}'/'transitions.npz') as a:
  assert np.array_equal(df[cols].to_numpy(dtype=np.float32),a['state']);assert np.array_equal(df[['next_'+k for k in cols]].to_numpy(dtype=np.float32),a['next_state'])
  for k in ['action','terminal']:assert np.array_equal(df[k],a[k])
  for k in ['factor','offered_fare','reward']:assert np.allclose(df[k],a[k],rtol=1e-14,atol=1e-12)
  assert np.array_equal(df[[f'valid_action_{j}' for j in range(7)]],a['mask']);assert np.array_equal(df[[f'next_valid_action_{j}' for j in range(7)]],a['next_mask'])
 rows+=len(df)
assert rows==762176
# Explicit missing versus zero evidence for selected grids and each equation.
ew=pd.read_csv(o/'tables/grid_statistics_all.csv');selected=pd.read_csv(o/'tables/selected_grids.csv').grid_id.tolist()
obs=ew.assign(missing=ew.observation.isna(),zero=ew.observation.eq(0)).groupby(['episode','grid','field']).agg(missing_observations=('missing','sum'),zero_observations=('zero','sum'),updates=('updated','count')).reset_index();save('observation_availability.csv',obs)
# Numerically labelled factor plot.
f=pd.read_csv(o/'tables/factor_distance_counts.csv');pivot=f.groupby(['distance_category','factor'])['count'].sum().unstack(fill_value=0)
plt.figure(figsize=(9,4.5));plt.imshow(pivot,aspect='auto');plt.xticks(range(len(pivot.columns)),[f'{v:.3f}' for v in pivot.columns]);plt.yticks(range(6),['[0,2)','[2,5)','[5,10)','[10,20)','[20,45)','[45,75]']);plt.xlabel('Selected pricing factor');plt.ylabel('Distance category (km)');plt.title('Selected factors by distance category (counts)');plt.colorbar(label='OD contexts');plt.tight_layout();plt.savefig(o/'figures/factors.png',dpi=150);plt.close()
# Compact dictionary; omit irrelevant source CSV paths not included in this package.
dp=o/'DATA_DICTIONARY.md';text=dp.read_text().split('\n# Data dictionary\n')[0]
text+='\n\n## Original passenger exports\n\nFiles evidence/passengers/000001.csv through 000032.csv are byte-identical original exports. Sequence maps to episode=(sequence-1)//16+1 and slot=(sequence-1)%16+1. P_base/P_raw/P_max/P_offer and reward_contribution are USD; L/L_base are km; original_distance_miles is miles; epsilon is sampled elasticity. accepted is Boolean; dispatch_outcome records assigned versus accepted-unmatched versus rejected. Source timestamps are New York civil time; slot timestamps UTC. IDs are original recorded identities. Weather/time/category and fallback fields describe original sampler selection; no resampling was performed. Numeric diagnostic counts are candidate/request counts. Unavailable values remain null.\n\n## Table column inventory\n\n'
for x in sorted((o/'tables').glob('*.csv')):
 if 'supply_matrix' in x.name:continue
 text+='- '+x.name+': '+', '.join(pd.read_csv(x,nrows=0).columns)+'\n'
dp.write_text(text)
D=Document(o/'Master_Review_DQN_State_Routing_Grid_Supply.docx');sec=D.sections[0];sec.header_distance=sec.footer_distance=Inches(.492)
normal=D.styles['Normal'].paragraph_format;normal.space_before=Pt(0);normal.space_after=Pt(6);normal.line_spacing=1.10
for name,before,after in [('Heading 1',16,8),('Heading 2',12,6),('Heading 3',8,4)]:
 pf=D.styles[name].paragraph_format;pf.space_before=Pt(before);pf.space_after=Pt(after);pf.line_spacing=1.10
D.styles['Title'].font.size=Pt(24);D.styles['Title'].paragraph_format.space_after=Pt(12)
# Use prose for decision questions instead of unconfigured inherited list definitions.
for par in D.paragraphs:
 if par.style.name=='List Bullet':par.style=D.styles['Normal']
sec.header.paragraphs[0].text='CORRECTED MD3  |  TWO-EPISODE METHODOLOGY REVIEW'
footer=sec.footer.paragraphs[0];footer.alignment=2;fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
for t in D.tables:
 t.autofit=False;pr=t._tbl.tblPr
 for tag,attrs in [('tblW',{'w':'9360','type':'dxa'}),('tblInd',{'w':'120','type':'dxa'})]:
  el=pr.find(qn('w:'+tag))
  if el is None:el=OxmlElement('w:'+tag);pr.append(el)
  for k,v in attrs.items():el.set(qn('w:'+k),v)
 margins=OxmlElement('w:tblCellMar')
 for k,v in [('top',80),('bottom',80),('start',120),('end',120)]:el=OxmlElement('w:'+k);el.set(qn('w:w'),str(v));el.set(qn('w:type'),'dxa');margins.append(el)
 pr.append(margins);width=9360//len(t.columns)
 for el in t._tbl.tblGrid:el.set(qn('w:w'),str(width))
 for row in t.rows:
  for c in row.cells:c._tc.get_or_add_tcPr().find(qn('w:tcW')).set(qn('w:w'),str(width))
 head=t.rows[0];repeat=OxmlElement('w:tblHeader');head._tr.get_or_add_trPr().append(repeat)
 for c in head.cells:sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'F2F4F7');c._tc.get_or_add_tcPr().append(sh)
# Replace embedded factor image, preserving its relationship and dimensions.
for rel in D.part.rels.values():
 if 'image' in rel.reltype:
  if rel.target_part.blob== (o/'figures/factors.png').read_bytes():pass
# Figure 2 is factors: image2 in insertion order.
for rel in D.part.rels.values():
 if 'image' in rel.reltype and str(rel.target_part.partname).endswith('/image2.png'):rel.target_part._blob=(o/'figures/factors.png').read_bytes()
D.add_page_break();D.add_heading('Observation availability and reconciled totals',1)
D.add_paragraph(f'Across all grids: {int(ew.observation.isna().sum()):,} missing-observation equation rows and {int(ew.observation.eq(0).sum()):,} observed-zero rows. See observation_availability.csv for per-grid/episode counts. Missing charging waits do not establish zero waiting.')
ep=pd.read_csv(o/'tables/episodes.csv');D.add_paragraph(f"Combined: {int(ep.source.sum()):,} source requests; {int(ep.excluded.sum()):,} excluded; {int(ep.accepted.sum()):,} accepted; {int(ep.rejected.sum()):,} rejected; {int(ep.assigned.sum()):,} assigned; {int(ep.accepted_unmatched.sum()):,} accepted-unmatched. Revenue ${ep.revenue_usd.sum():,.2f} equals supported replay reward plus fallback revenue.")
D.add_paragraph('Page-rendered visual QA is incomplete because LibreOffice is unavailable. Embedded images and document structure were checked; figures were inspected separately. No claim of complete rendered-page QA is made.')
D.save(o/'Master_Review_DQN_State_Routing_Grid_Supply.docx')
# Figure contact sheet for direct inspection (not included as a scientific figure).
from PIL import Image,ImageOps,ImageDraw
images=sorted((o/'figures').glob('*.png'));sheet=Image.new('RGB',(1200,300*((len(images)+2)//3)),'white')
for i,x in enumerate(images):im=Image.open(x);im.thumbnail((400,270));sheet.paste(im,((i%3)*400,(i//3)*300));ImageDraw.Draw(sheet).text(((i%3)*400+5,(i//3)*300+275),x.stem,fill='black')
sheet.save('/private/tmp/md3_figures_contact.png')
rd=o/'README.md';rd.write_text(rd.read_text()+'\n- [Observation availability](tables/observation_availability.csv)\n\nThe portable ZIP is in the parent version collection; its hash and CRC validation are recorded in zip_validation.json beside it.\n')
v=read(o/'validation.json');v.update(transition_csv_roundtrip='PASS: every state/next-state, mask, action, factor, price, reward and terminal',receipt_checkpoint_binding='PASS: 32 partitions',dst_approval_hash='PASS',figure_visual_review='Contact sheet inspection',document_preset='standard_business_brief; 9pt table text and 24pt title overrides')
links=[]
for md in o.glob('*.md'):
 for target in re.findall(r'\]\(([^)]+)\)',md.read_text()):assert (md.parent/target).exists();links.append(target)
v['validated_links']=len(links);(o/'validation.json').write_text(json.dumps(v,indent=2));shutil.copyfile(__file__,o/'finalize_package.py')
manifest={str(x.relative_to(o)):sha(x) for x in o.rglob('*') if x.is_file() and x.name!='output_hashes.json'};(o/'output_hashes.json').write_text(json.dumps(manifest,indent=2))
archive=o.parent/'Corrected_MD3_Two_Episode_Meeting_Review_v1.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for x in o.rglob('*'):
  if x.is_file():z.write(x,'v1/'+str(x.relative_to(o)))
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for name,h in manifest.items():assert hashlib.sha256(z.read('v1/'+name)).hexdigest()==h
 for target in links:assert 'v1/'+target in z.namelist()
(o.parent/'zip_validation.json').write_text(json.dumps(dict(archive=archive.name,sha256=sha(archive),crc='PASS',all_member_hashes='PASS',portable_relative_links=len(links),extraction_validation='Every member decompressed and SHA256 checked; paths checked against archive namespace'),indent=2))
print(json.dumps(v));print(ep.sum(numeric_only=True).to_dict())
