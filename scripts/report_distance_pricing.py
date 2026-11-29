"""Compact presentation of saved revised-validation outputs; no analysis refit."""
import sys,json,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pricing.distance_pricing import OUT,LABELS,sha
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 a=pd.read_csv(OUT/'action_masks.csv');p=a.pivot(index='category',columns='action',values='valid').reindex(LABELS)
 fig,ax=plt.subplots(figsize=(8,4));ax.imshow(p.to_numpy().astype(float),cmap='Blues',vmin=0,vmax=1,aspect='auto');ax.set(xticks=range(7),yticks=range(6),yticklabels=LABELS,xlabel='Existing action index',ylabel='Distance category (km)',title='Revised P1–P99 offer feasibility — January–February calibration')
 for i in range(6):
  for j in range(7):ax.text(j,i,'valid' if p.iloc[i,j] else 'masked',ha='center',va='center',color='white' if p.iloc[i,j] else 'black',fontsize=8)
 fig.tight_layout();fig.savefig(OUT/'action_mask_comparison.png',dpi=150);plt.close(fig)
 if (OUT/'slot_summary.csv').exists():
  d=pd.read_csv(OUT/'slot_summary.csv');fig,axs=plt.subplots(1,2,figsize=(10,4));x=d.slot
  axs[0].plot(x,d.requests,'o-',label='eligible');axs[0].plot(x,d.accepted,'o-',label='accepted');axs[0].plot(x,d.assigned,'o-',label='assigned');axs[0].set(xlabel='Slot',ylabel='Requests');axs[0].legend()
  axs[1].bar(x,d.revenue);axs[1].set(xlabel='Slot',ylabel='Gross dispatch fare (USD)');fig.suptitle('Four-slot untrained development acceptance — not policy effectiveness');fig.tight_layout();fig.savefig(OUT/'acceptance_outcomes.png',dpi=150);plt.close(fig)
 links=[];missing=[]
 for path in [OUT/'README.md',Path('README.md')]:
  for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
   if target.startswith(('http','#','mailto:')):continue
   f=(path.parent/target.split('#')[0]);links.append(str(f))
   if not f.exists():missing.append(str(f))
 (OUT/'documentation_validation.json').write_text(json.dumps(dict(relative_links_checked=len(links),missing=missing,rendered_figures=[p.name for p in OUT.glob('*.png')]),indent=2)+'\n')
 print(json.dumps(dict(links=len(links),missing=len(missing))))
if __name__=='__main__':main()
