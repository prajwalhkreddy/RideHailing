"""Editable academic report; standard_business_brief preset, explicit print geometry."""
from pathlib import Path
import json
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from PIL import Image
OUT=Path(__file__).resolve().parents[1]
d=json.loads((OUT/'report_content.json').read_text())
doc=Document();sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
sec.header_distance=sec.footer_distance=Inches(.45)
styles=doc.styles
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
 styles[name].font.name='Calibri'
n=styles['Normal'];n.font.size=Pt(11);n.font.color.rgb=RGBColor.from_string('172531');n.paragraph_format.space_after=Pt(6);n.paragraph_format.line_spacing=1.10
for name,size,col,bef,aft in [('Heading 1',16,'2E74B5',16,8),('Heading 2',13,'2E74B5',12,6),('Heading 3',12,'1F4D78',8,4)]:
 s=styles[name];s.font.size=Pt(size);s.font.color.rgb=RGBColor.from_string(col);s.font.bold=True;s.paragraph_format.space_before=Pt(bef);s.paragraph_format.space_after=Pt(aft);s.paragraph_format.keep_with_next=True
styles['Title'].font.size=Pt(28);styles['Title'].font.bold=True;styles['Title'].font.color.rgb=RGBColor.from_string('172531');styles['Title'].paragraph_format.space_after=Pt(14)
styles['Caption'].font.size=Pt(9);styles['Caption'].font.italic=False;styles['Caption'].font.color.rgb=RGBColor.from_string('526270');styles['Caption'].paragraph_format.space_before=Pt(4);styles['Caption'].paragraph_format.space_after=Pt(4);styles['Caption'].paragraph_format.line_spacing=1.0
for st in styles:
 for border in list(st.element.findall('.//' + qn('w:pBdr'))):border.getparent().remove(border)
# Header and footer are editorial metadata, not a cover border.
h=sec.header.paragraphs[0];h.text='NYC ROUTING RESEARCH  |  RECORDINGS 17–18';h.style='Caption'
f=sec.footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.RIGHT
r=f.add_run('23 December 2026  •  Academic review v1  |  ');r.font.size=Pt(8)
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');f._p.append(fld)

def table(t):
 widths=t['widths'];assert sum(widths)==9360
 tb=doc.add_table(rows=1,cols=len(widths));tb.alignment=WD_TABLE_ALIGNMENT.LEFT;tb.autofit=False
 pr=tb._tbl.tblPr
 for tag,attrs in [('tblW',{'w':'9360','type':'dxa'}),('tblInd',{'w':'120','type':'dxa'}),('tblLayout',{'type':'fixed'})]:
  el=pr.find(qn('w:'+tag))
  if el is None:el=OxmlElement('w:'+tag);pr.append(el)
  for k,v in attrs.items():el.set(qn('w:'+k),v)
 margin=OxmlElement('w:tblCellMar')
 for k,val in [('top',80),('bottom',80),('start',120),('end',120)]:
  el=OxmlElement('w:'+k);el.set(qn('w:w'),str(val));el.set(qn('w:type'),'dxa');margin.append(el)
 pr.append(margin)
 grid=tb._tbl.tblGrid
 for e in list(grid):grid.remove(e)
 for w in widths:e=OxmlElement('w:gridCol');e.set(qn('w:w'),str(w));grid.append(e)
 for i,row in enumerate([t['headers']]+t['rows']):
  cells=tb.rows[0].cells if i==0 else tb.add_row().cells
  for j,val in enumerate(row):
   cell=cells[j];cell.width=Inches(widths[j]/1440);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   cell.text=str(val)
   tcw=cell._tc.get_or_add_tcPr().find(qn('w:tcW'));tcw.set(qn('w:w'),str(widths[j]));tcw.set(qn('w:type'),'dxa')
   if i==0:
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'F2F4F7');cell._tc.get_or_add_tcPr().append(sh)
   for p in cell.paragraphs:
    p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(2);p.paragraph_format.line_spacing=1.0
    for r in p.runs:r.font.size=Pt(9 if len(widths)>=7 else 10);r.font.bold=i==0
  props=tb.rows[i]._tr.get_or_add_trPr();ns=OxmlElement('w:cantSplit');props.append(ns)
  if i==0:props.append(OxmlElement('w:tblHeader'))
 doc.add_paragraph(t['caption'],style='Caption')
 return tb
for i,page in enumerate(d['pages']):
 if i:doc.add_page_break()
 title=doc.add_paragraph(page['title'],style='Title' if i==0 else 'Heading 1');title.paragraph_format.space_before=Pt(0)
 for text in page['paragraphs']:
  p=doc.add_paragraph(text)
  if text.startswith(('Routing-only Equation','Equation (21):','Private price preference')):
   p.paragraph_format.space_before=Pt(3)
 for t in page['tables']:table(t)
 for fig in page['figures']:
  image_path=OUT/fig['file'];iw,ih=Image.open(image_path).size
  maxh=5.9 if page['title'].startswith(('All 36','All preference')) else 3.45
  w=min(6.5,maxh*iw/ih)
  p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(0);p.paragraph_format.keep_with_next=True
  p.add_run().add_picture(str(image_path),width=Inches(w))
  doc.add_paragraph(fig['caption'],style='Caption')
# Relative hyperlinks to the companion evidence; no absolute machine paths.
p=doc.add_paragraph();p.paragraph_format.space_before=Pt(6)
for label,target in [('Review index','README.md'),('Requirements','requirement_completion_matrix.csv'),('Full-precision tables','tables/'),('Provenance','evidence_provenance.json')]:
 if label!='Review index':p.add_run('  |  ')
 rel=p.part.relate_to(target,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True)
 hl=OxmlElement('w:hyperlink');hl.set(qn('r:id'),rel);r=OxmlElement('w:r');pr=OxmlElement('w:rPr');co=OxmlElement('w:color');co.set(qn('w:val'),'225EA8');pr.append(co);r.append(pr);t=OxmlElement('w:t');t.text=label;r.append(t);hl.append(r);p._p.append(hl)
doc.core_properties.title='NYC Routing-Policy Research Review — Recordings 17–18'
doc.core_properties.subject='Frozen NONPRIVATE evidence and source-required research gaps'
doc.core_properties.author='NYC Ride-Hailing Research';doc.core_properties.keywords='Recording 17; Recording 18; FedAvg; routing-only Equation (19)'
doc.save(OUT/'routing_research_review.docx')
(OUT/'document_design.json').write_text(json.dumps({'preset':'standard_business_brief','page':'Letter, 1-inch margins','body':'Calibri 11pt, 1.10 lines, after 6pt','table_width_dxa':9360,'table_indent_dxa':120,'named_overrides':{'academic_title':'28pt bold','numeric_table':'10pt; 9pt seven-column raw-memory table','caption':'9pt neutral','full_page_matrix_max_height_inches':5.9},'planned_pages':len(d['pages']),'editable_tables':len(doc.tables),'embedded_figures':len(doc.inline_shapes)},indent=2)+'\n')
print('DOCX built',len(d['pages']),'planned pages',len(doc.tables),'tables',len(doc.inline_shapes),'figures')
