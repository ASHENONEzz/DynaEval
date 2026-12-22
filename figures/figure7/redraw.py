"""Rebuild publication panels from numeric data; preserve original artifacts."""
from pathlib import Path
import csv,json,hashlib
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
D=OUT/'inputs/analysis_rows.csv'
P=OUT/'inputs/summary_v2.json'
T=OUT/'inputs/summary.json'
rows=list(csv.DictReader(D.open())); partial=json.load(P.open()); temporal=json.load(T.open())
plt.rcParams.update({'font.family':['DejaVu Serif'],'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,'axes.linewidth':.65,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
COL={'fh':'#566573','ost':'#3478B8','update':'#B77819','inherited':'#8064A2','full':'#20866A','once':'#C36A32'}
# Resampling uses the full index array, including duplicates, not unique indices.
sids=sorted({r['seq'] for r in rows},key=int)
draws=np.random.default_rng(20260917).integers(len(sids),size=(2000,len(sids)))
stats={}
for model in sorted({r['model'] for r in rows}):
 stats[model]={}
 for group in (1,2,3):
  chosen=[r for r in rows if r['model']==model and min(int(r['source_count']),3)==group]
  stats[model][group]={'n_sequences':len({r['seq'] for r in chosen})}
  for name in ('fh_correct','ost_correct','gap_pp'):
   by=defaultdict(list)
   for r in chosen:by[r['seq']].append(float(r[name]))
   a=np.array([np.mean(by[s]) if s in by else np.nan for s in sids])
   scale=1 if name=='gap_pp' else 100
   boot=np.nanmean(a[draws],axis=1)*scale
   stats[model][group][name]={'mean':float(np.nanmean(a)*scale),'ci95':np.percentile(boot,[2.5,97.5]).tolist()}

def base(ax,title,subtitle,ylabel='Accuracy (%)'):
 ax.set_title(title,loc='left',fontweight='bold',pad=7)
 ax.set_ylim(0,100);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel(ylabel)
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',color='#E6E9EB',linewidth=.55);ax.set_axisbelow(True)
 ax.tick_params(width=.65,length=3)

def dispersion(ax,model,label):
 name='Qwen3-8B' if model=='qwen3-8b' else 'Claude Haiku 4.5'
 base(ax,f'{label} {name}'.strip(), '')
 ax.set_ylim(20,100); ax.set_yticks([20,40,60,80,100])
 ax.title.set_fontweight('normal')
 for field,col,marker,linestyle,offset,lab in [('fh_correct',COL['fh'],'o','-',-.035,'FH'),('ost_correct',COL['ost'],'s','--',.035,'OST')]:
  v=[stats[model][g][field]['mean'] for g in (1,2,3)];ci=np.array([stats[model][g][field]['ci95'] for g in (1,2,3)])
  ax.errorbar(np.arange(3)+offset,v,yerr=[np.array(v)-ci[:,0],ci[:,1]-v],color=col,marker=marker,ms=3.5,lw=1.25,ls=linestyle,capsize=2,label=lab)
 ax.set_xlim(-.28,2.28);ax.set_xticks(range(3),['1','2','≥3']);ax.set_xlabel('Distinct source turns')
 ax.legend(loc='lower left',frameon=False,ncol=2)

def component(ax,label):
 base(ax,label,'Qwen3-8B · Database · 121 sequences')
 vals=[partial['accuracy_percent_by_condition'][c] for c in 'ABCD']; ci=np.array([partial['condition_accuracy_ci'][c] for c in 'ABCD'])
 colors=[COL[k] for k in ['fh','update','inherited','full']]
 bars=ax.bar(range(4),vals,width=.58,color=colors,alpha=.88,edgecolor=colors,linewidth=.8)
 for bar,h in zip(bars,['','///','...','']):bar.set_hatch(h)
 ax.errorbar(range(4),vals,yerr=[np.array(vals)-ci[:,0],ci[:,1]-vals],fmt='none',ecolor='#283138',lw=.9,capsize=2.5)
 for i,v in enumerate(vals):ax.text(i,ci[i,1]+3,f'{v:.1f}',ha='center',fontsize=7.5)
 ax.set_xticks(range(4),['FH','Update\nresults','Inherited\nconditions','Both'])
 ax.set_xlabel('Appended state information')

def persistence(ax,label):
 base(ax,label,'Qwen3-8B · Three domains · 530 sequences','Domain-macro accuracy (%)')
 x=np.arange(6,12)
 for b,col,marker,style,lab in [('A',COL['fh'],'o','-','FH'),('B',COL['once'],'^','--','Single injection'),('C',COL['full'],'s','-','Repeated injection')]:
  v=[temporal['accuracy_by_turn_macro'][b][str(t)] for t in x]; ci=np.array([temporal['accuracy_by_turn_macro_ci95'][b][str(t)] for t in x])
  ax.fill_between(x,ci[:,0],ci[:,1],color=col,alpha=.11,lw=0)
  ax.plot(x,v,color=col,marker=marker,ms=3,lw=1.3,ls=style,label=lab)
 ax.axvline(6,color='#9B9B9B',lw=.8,ls=':',zorder=0)
 ax.set_xticks(x);ax.set_xlim(5.8,11.2);ax.set_xlabel('Conversation turn (injection at turn 6)')
 ax.legend(loc='lower left',bbox_to_anchor=(0,-.035),frameon=False,fontsize=6.8,labelspacing=.35)

def save(fig,name):
 for ext in ('pdf','svg','png'):fig.savefig(OUT/f'{name}.{ext}',facecolor='white')
 plt.close(fig)
def top_pair(fig,grid):
 axa=fig.add_subplot(grid[0]); axb=fig.add_subplot(grid[1],sharey=axa)
 dispersion(axa,'qwen3-8b','')
 dispersion(axb,'claude-haiku-4-5','')
 axb.set_ylabel(''); axb.tick_params(axis='y',left=True,labelleft=True)
 axb.spines['left'].set_visible(True)
 return axa,axb

fig=plt.figure(figsize=(6.75,3.8))
outer=fig.add_gridspec(2,1,left=.08,right=.985,bottom=.14,top=.86,hspace=.72)
top=outer[0].subgridspec(1,2,wspace=.15)
bottom=outer[1].subgridspec(1,2,wspace=.32)
top_pair(fig,top)
fig.text(.53,.965,'(a) State-source dispersion',ha='center',va='top',fontsize=10,fontweight='bold')
component(fig.add_subplot(bottom[0]),'(b) Which state information matters?')
persistence(fig.add_subplot(bottom[1]),'(c) How long do benefits persist?')
save(fig,'experiments_combined')
fig=plt.figure(figsize=(6.75,1.95))
grid=fig.add_gridspec(1,2,left=.08,right=.985,bottom=.24,top=.71,wspace=.15)
top_pair(fig,grid)
fig.text(.53,.96,'(a) State-source dispersion',ha='center',va='top',fontsize=10,fontweight='bold')
save(fig,'section5_3_redrawn')
for fun,name,title in [(component,'section5_4_redrawn','Which state information matters?'),(persistence,'section5_5_redrawn','How long do benefits persist?')]:
 fig,ax=plt.subplots(figsize=(3.3,1.95));fig.subplots_adjust(left=.17,right=.97,bottom=.28,top=.83);fun(ax,title);save(fig,name)
json.dump(stats,(OUT/'section5_3_corrected_statistics.json').open('w'),indent=2)
json.dump({'inputs':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (D,P,T)},'dispersion_bootstrap':{'seed':20260917,'replicates':2000,'fix':'Preserve every repeated sequence draw'},'combined_size_inches':[6.75,3.8],'font':'DejaVu Serif','original_artifacts_modified':False},(OUT/'manifest.json').open('w'),indent=2)
print('Saved combined and standalone PDF/SVG/PNG figures and corrected 5.3 statistics.')
