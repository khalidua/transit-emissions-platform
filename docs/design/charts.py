from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['svg.fonttype']='none'
root=Path(__file__).resolve().parent
navy='#173751';teal='#006D69'
for i in [0,1]:
 f,ax=plt.subplots(figsize=(8,3.1 if not i else 2.4))
 ax.spines[:].set_visible(False);ax.tick_params(length=0,colors=navy,labelsize=10)
 if not i:
  a=[85.7,64,58.2,56.7,56.5]
  ax.barh(range(5),a,color=[navy,'#527790','#527790','#527790',teal],height=.6)
  ax.set_yticks(range(5),['Timetable','Fixed median','28-day mean','28-day median','LightGBM'])
  ax.set_xlim(0,96);ax.invert_yaxis();ax.set_xticks([])
  for j,v in enumerate(a):ax.text(v+1,j,f'{v:.1f} s',va='center',color=navy)
  ax.set_title('Fresh observations   /   mean absolute error',loc='left',color=navy,fontsize=12)
 else:
  for values,col,style,label in [([56.7,57.7,60.3,66,71.3],navy,'o-','28-day median'),([64]*5,'#995323','--','Fixed median'),([56.5,57.3,58.8,60.8,61.1],teal,'s-','AI 1')]:
   ax.plot(range(5),values,style,color=col,label=label)
  ax.set_xticks(range(5),['Fresh','7 days','30 days','90 days','180 days']);ax.legend(ncol=3,frameon=False,loc='lower left',bbox_to_anchor=(0,1));ax.set_ylabel('Error (seconds)');ax.set_yticks([55,60,65,70]);ax.grid(axis='y',alpha=.25)
 f.tight_layout()
 for ext in ['svg','png']:f.savefig(root/f'6{"ab"[i]}.{ext}',dpi=220)
