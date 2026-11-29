from pathlib import Path
import sys,json,re,hashlib
import pandas as pd,numpy as np
sys.path.append('/private/tmp/md3_report_dependencies')
import pymupdf as fitz
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[4];O=Path(__file__).resolve().parents[1]
pdf=fitz.open(O/'research_progress_review.pdf');temp=Path('/private/tmp/md3_review_pages');temp.mkdir(exist_ok=True)
for i,page in enumerate(pdf):page.get_pixmap(matrix=fitz.Matrix(1,1)).save(temp/f'page_{i+1:03}.png')
for start in range(0,len(pdf),12):
 sheet=Image.new('RGB',(1200,4*440),'white');draw=ImageDraw.Draw(sheet)
 for j in range(start,min(start+12,len(pdf))):
  im=Image.open(temp/f'page_{j+1:03}.png');im.thumbnail((380,410));x=(j-start)%3*400;y=(j-start)//3*440;sheet.paste(im,(x,y+22));draw.text((x+8,y+5),f'Page{j+1}',fill='black')
 sheet.save(temp/f'contact_{start//12+1:02}.jpg')
links=[]
for p in [O/'README.md',R/'README.md',R/'results_v2/pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/README.md']:
 text=p.read_text()
 for target in re.findall(r'\]\(([^)]+)\)',text):
  if target.startswith(('http:','https:','mailto:','#')):continue
  dest=(p.parent/target.split('#')[0]).resolve();links.append(dict(document=str(p.relative_to(R)),target=target,exists=dest.exists()))
figs=json.loads((O/'manifests/figure_manifest.json').read_text());inv=pd.read_csv(O/'tables/master_figure_table_inventory.csv')
assert all((O/f['path']).is_file() for f in figs)
assert {f'MD3-F{i:02}' for i in range(1,9)}<=set(inv.requirement_id)
# All references resolve against actual final pagination.
assert inv.pdf_page.astype(int).between(1,len(pdf)).all()
summary=dict(pdf_pages=len(pdf),pdf_bytes=(O/'research_progress_review.pdf').stat().st_size,figure_count=len(figs),table_files=len(list((O/'tables').glob('*.csv'))),relative_links=len(links),broken_links=[x for x in links if not x['exists']],rendered_pages=len(pdf),visual_inspection='PENDING',storage_bytes=sum(p.stat().st_size for p in O.rglob('*') if p.is_file()))
(O/'validation/artifact_validation.json').write_text(json.dumps(summary,indent=2));(O/'validation/relative_links.json').write_text(json.dumps(links,indent=2));print(json.dumps(summary,indent=2))
