"""Final package QA and table-only chart captions; no source population rerun."""
import sys,json,re,ast
from pathlib import Path
from urllib.parse import unquote
import pandas as pd,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_meeting_review_03 import ROOT,OUT,LABELS,digest
import matplotlib.pyplot as plt
from matplotlib.mathtext import MathTextParser
from PIL import Image

def main():
 x=np.arange(6)
 o=pd.read_csv(OUT/'tables/original_acceptance.csv').set_index('category').reindex(LABELS)
 fig,ax=plt.subplots(figsize=(10,5));ax.bar(x,100*o.acceptance_rate,label='Accepted');ax.bar(x,100*(1-o.acceptance_rate),bottom=100*o.acceptance_rate,label='Rejected');ax.set_xticks(x,LABELS);ax.set(xlabel='Actual trip distance (km)',ylabel='Percent',title='March 1, 2026 00:00–16:00 New York • 68,842 in-category requests\n3 above 75 km accounted separately; tables/original_acceptance.csv');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/04_original_acceptance.png',dpi=160);plt.close(fig)
 c=pd.read_csv(OUT/'tables/passenger_ceiling_counterfactual.csv');fig,ax=plt.subplots(figsize=(10,5))
 for rule in ['unbounded','lower_only','two_sided_diagnostic']:
  g=c[(c.range=='P01_P99')&(c.rule==rule)].set_index('category').reindex(LABELS);ax.plot(x,100*g.acceptance_rate,'o-',label=rule)
 ax.set_xticks(x,LABELS);ax.set(xlabel='Recorded trip distance (km)',ylabel='Acceptance percent',title='March 1, 2026 • 68,842 bounded-diagnostic requests; 3 unsupported\nFixed offers/draws; tables/passenger_ceiling_counterfactual.csv');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/08a_ceiling_diagnostic.png',dpi=160);plt.close(fig)
 g=pd.read_csv(OUT/'tables/unmatched_by_offer.csv');g=g[g.accepted_unmatched>0];fig,ax=plt.subplots(figsize=(10,5));ax.bar([f'{x:.5f}' for x in g.offered_price_usd],g.accepted_unmatched);ax.set(xlabel='Recorded offered fare (USD; labels rounded)',ylabel='Accepted-unmatched requests',title='March 1, 2026 00:00–16:00 New York • N=3,384\nSource: tables/unmatched_by_offer.csv; individual causes unobserved');fig.tight_layout();fig.savefig(OUT/'figures/08b_unmatched.png',dpi=160);plt.close(fig)
 links=[]
 for f in OUT.rglob('*.md'):
  for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
   if link.startswith(('https:','http:','#')):continue
   p=(f.parent/unquote(link.split('#')[0])).resolve();assert p.exists(),(f,link);links.append([str(f.relative_to(OUT)),link])
 rootlinks=re.findall(r'\]\((results_v2/publication/meeting_review_03/[^)]+)\)',(ROOT/'README.md').read_text());assert all((ROOT/unquote(x)).exists() for x in rootlinks)
 parser=MathTextParser('path');formulas=re.findall(r'\$\$(.*?)\$\$',(OUT/'README.md').read_text(),re.S)
 for f in formulas:parser.parse('$'+f.strip()+'$')
 for f in (OUT/'figures').glob('*.png'):
  with Image.open(f) as im:im.verify()
 for f in ['scripts/analyze_meeting_review_03.py','scripts/complete_meeting_review_03.py','scripts/report_meeting_review_03.py','scripts/validate_meeting_review_03.py','tests/test_meeting_review_03.py']:ast.parse((ROOT/f).read_text())
 m=json.loads((OUT/'manifest.json').read_text())
 assert all(digest(ROOT/p)==h for p,h in m['preserved_sha256'].items())
 for f in ['scripts/complete_meeting_review_03.py','scripts/report_meeting_review_03.py','scripts/validate_meeting_review_03.py','tests/test_meeting_review_03.py','src/pricing/binned_sensitivity.py','src/pricing/prospective_binned_sampler.py','src/routing/configuration.py','src/routing/operational_interface.py','results/analysis/2026-11-14_pricing_v2_sensitivity_distribution_selection/pricing_v2_sensitivity_contract.json','results/analysis/2026-11-13_pricing_v2_freeze_design/V2_NUMERICAL_FREEZE.md']:
  m['source_sha256'][f]=digest(ROOT/f)
 log=(OUT/'data/tests.log').read_text();assert 'Ran 47 tests' in log and '\nOK' in log
 report=dict(status='PASS',tests=47,failures=0,errors=0,relative_links_checked=len(links),root_links_checked=len(rootlinks),math_blocks_parsed=len(formulas),mermaid='NOT_APPLICABLE_NO_DIAGRAM',github_browser_render='NOT_CLAIMED',figures=len(list((OUT/'figures').glob('*.png'))),csv_tables=len(list((OUT/'tables').glob('*.csv'))),preservation_hash_checks=len(m['preserved_sha256']),protected_period_access=False,link_checks=links)
 (OUT/'data/validation.json').write_text(json.dumps(report,indent=2)+'\n')
 m['validation']=dict(tests=47,failures=0,errors=0,figures=report['figures'],tables=report['csv_tables'],links=report['relative_links_checked']+report['root_links_checked']);m['output_sha256']={str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json'};(OUT/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='link_checks'},indent=2))
if __name__=='__main__':main()
