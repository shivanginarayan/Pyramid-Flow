"""Apply the protocol's fixed exploratory direction gate to complete results."""
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
d=pd.read_csv(HERE/'results/analysis/per_machine.csv')
expected={'bearing','gearbox','slider','ToyCar'}
if set(d.machine)!=expected or len(d)!=56:
    raise ValueError('Expected four machines, seven methods, and two detectors')
rows=[]
for detector,g in d.groupby('detector'):
    keyed=g.set_index(['machine','method'])
    for method in sorted(g.method.unique()):
        if method=='noisy': continue
        wins=0;failures=0; details=[]
        for machine in sorted(expected):
            x=keyed.loc[(machine,method)];base=keyed.loc[(machine,'noisy')]
            wins+=int(x.source_auc>base.source_auc and x.target_auc>base.target_auc)
            failures+=int(x.pauc<base.pauc-.02)
            details.append(f'{machine}: Δsource={x.source_auc-base.source_auc:+.4f}, Δtarget={x.target_auc-base.target_auc:+.4f}, ΔpAUC={x.pauc-base.pauc:+.4f}')
        gate=wins>=3 and failures==0
        # A dual-view method also needs the same gate against its enhanced-only parent.
        parent_gate=None
        if method.startswith('average_noisy_'):
            parent=method[len('average_noisy_'):]
            parent_wins=0; parent_fail=0
            for machine in sorted(expected):
                x=keyed.loc[(machine,method)];b=keyed.loc[(machine,parent)]
                parent_wins+=int(x.source_auc>b.source_auc and x.target_auc>b.target_auc)
                parent_fail+=int(x.pauc<b.pauc-.02)
            parent_gate=parent_wins>=3 and parent_fail==0
            gate=gate and parent_gate
        rows.append(dict(detector=detector,method=method,both_domain_wins_vs_noisy=wins,pauc_failures_vs_noisy=failures,
                         parent_gate=parent_gate,passes_gate=gate,details='; '.join(details)))
out=HERE/'results/analysis/gate.csv';pd.DataFrame(rows).to_csv(out,index=False)
print(pd.DataFrame(rows).drop(columns=['details']).to_string(index=False))
