# Source-backed static plot; no model execution.
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parents[1]
geo=json.loads((OUT/'tables/geometry_membership.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
colors=['#1f77b4','#ff7f0e','#9467bd']
for i,(ax,key) in enumerate(zip(axs,['1','2','3'])):
 arr=np.array(geo['ordered_offsets'][key]);ids=geo['ordered_reference_ids'][key]
 ax.scatter(arr[:,1],arr[:,0],s=550,marker='s',c=colors[i],alpha=.18,edgecolor=colors[i])
 for (r,c),rid in zip(arr,ids):ax.text(c,r,rid,ha='center',va='center',fontsize=9)
 ax.scatter([0],[0],s=650,marker='s',facecolor='none',edgecolor='black',linewidth=1.7)
 ax.set(xlim=(-3.6,3.6),ylim=(3.6,-3.6),xticks=range(-3,4),yticks=range(-3,4),xlabel='Relative column (cells)',ylabel='Relative row (cells)',title=f'{int(key)*18}D: {len(arr)} positions')
 ax.set_aspect('equal');ax.grid(alpha=.2)
fig.savefig(OUT/'figures/geometry.png',dpi=200,bbox_inches='tight',pad_inches=.15);plt.close(fig)
