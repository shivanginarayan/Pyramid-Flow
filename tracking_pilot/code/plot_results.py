"""Standalone descriptive figure for the pilot's fixed-seed tracker results."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parents[1]
def main():
    out=HERE/'results/standard/tracker_training';d=pd.read_csv(out/'per_seed.csv')
    order=[a for a in ['real_only','real_augmented','pf_all','pf_random_subset','pf_filtered'] if a in set(d.arm)]
    labels={'real_only':'Real only','real_augmented':'Real + ordinary\naugmentation','pf_all':'Real + all PF','pf_random_subset':'Real + random\nPF subset','pf_filtered':'Real + filtered\nPF subset'}
    fig,ax=plt.subplots(figsize=(8.5,4.4))
    for i,arm in enumerate(order):
        g=d[d.arm==arm].sort_values('seed');mean=g.mean_iou.mean()
        ax.bar(i,mean,width=.62,color='#446c9e' if arm!='pf_filtered' else '#2c846a',alpha=.75)
        ax.scatter(i+np.linspace(-.12,.12,len(g)),g.mean_iou,color='black',s=24,zorder=3)
        ax.text(i,max(mean,float(g.mean_iou.max()))+.02,f'{mean:.3f}',ha='center',fontsize=10)
    ax.set_xticks(range(len(order)));ax.set_xticklabels([labels[a] for a in order]);ax.set_ylim(0,1)
    ax.set_ylabel('Mean box IoU on eight real development sequences')
    ax.set_title('PF tracking pilot: three training seeds per arm')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.text(.5,.015,'Dots share the same eight sequences; they are not independent dataset replications. Fixed-scale tracker.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(out/'comparison.png',dpi=180);fig.savefig(out/'comparison.svg');plt.close(fig)
if __name__=='__main__':main()
