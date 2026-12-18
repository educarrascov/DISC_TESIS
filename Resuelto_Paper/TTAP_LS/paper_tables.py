"""Reproducible LaTeX rows, without mixing the matched and full cohorts."""
from pathlib import Path
import numpy as np,pandas as pd
from study import INIT,BUDGETS

def row(*cells):return ' & '.join(str(c) for c in cells)+r' \\'
def mean_sd(y,p):return ('$%.*f '%(p,y.mean())+r'\pm '+'%.*f$'%(p,y.std(ddof=1)))
def quality(d,e):
    lines=[]
    for letter,k,label in zip('ABCDE',['C','GB','GD','GBLS','GDLS'],
       ['HiGHS certified optimum','Greedy Benefit','Greedy Density','Greedy Benefit + local search','Greedy Density + local search']):
        lines.extend([r'\midrule',row(r'\multicolumn{5}{@{}l}{\textit{Panel '+letter+'. '+label+'}}')])
        p=d['paired']
        for n,u in p[(p.exp==e)&p.cert].groupby('n'):
            lines.append(row(n,mean_sd(u[k],4),mean_sd(u[k+'N'],2),
                f'{len(u)}/30' if k=='C' else '--','--' if k=='C' else f'{100*(1-u[k].mean()/u.C.mean()):.1f}'))
    return lines
def runtime(d,e):
    f=d['paired'];cols=['Cold_sec','GBStart_sec','GDStart_sec','GB_ms','GD_ms','variables','rows']
    return [row(n,*[format(u[k].mean(),p) for k,p in zip(cols,[',.2f']*3+['.3f']*2+[',.0f']*2)]) for n,u in f[f.exp==e].groupby('n')]
def status(d):
    lines=[]
    for (e,t),g in d['checkpoints'].groupby(['exp','seconds']):
        if e=='B' and t==1:lines.append(r'\midrule')
        v=g.set_index('method').loc[INIT]
        lines.append(row(e,t,f'{v.positive.iloc[0]*100/150:.1f}',
         *[f'{a.certified}/{a.U}/{a.N}' for a in v.itertuples()],
         *[f'{x:.4f}' if pd.notna(x) else '--' for x in v.obs_mean],*[f'{x:.2f}' for x in v.loss_pct]))
    return lines
def fleet(d):
    g=d['case_summary'].iloc[:5]
    info=[('Z','Benefit','.5f'),('loss',r'Loss (\%)','.2f'),('N','Requests','d'),('effective',r'By $t_i^{\rm eff}$','d'),
      ('medical','Medical','d'),('personnel','Personnel','d'),('flight','Flight (min)','.2f'),
      ('last','Last task','d'),('end','Base ready','d')]
    return [row(name,*[str(int(x)) if fmt=='d' else format(x,fmt) for x in g[k]]) for k,name,fmt in info]
def coverage(d):
    v=d['case_summary']
    return [row(name,int(v.loc[k,'N']),*[f'{v.loc[k,i]:.5f}' for i in ['omitted','delay','Z']],f"{v.loc[k,'loss']:.3f}")
            for k,name in zip(v.index[4:],['Free',r'$N\geq29$',r'$N=30$',r'$N=30^*$'])]
def bounds(d):
    return [row(z.exp,z.n,*[f'{x:.4f}' for x in [z.meanG_all,z.meanJ_all,z.lower,z.upper]],f'{z.Cold_gt_J}/{z.count}')
       for z in d['quality'].itertuples() if z.exp=='B' or z.n=='All']
def starts(d):
    return [row(z.exp,z.n,z.cert,z.reversals,f'{z.extra:.5f}',*[f'{x:.2f}' for x in
             [z.G_gap,z.GBLS_gap,z.GDLS_gap,z.oneLS_gap,z.J_gap]]) for z in d['quality'].itertuples()]
def extended(d):
    return [row(k,int(z.N),int(z.medical),int(z.personnel),f'{z.Z:.6f}',f'{z.z30:.4f}',f'{z.z45:.4f}',f'{z.flight:.2f}',
                 int(z.service),int(z.recovery),int(z.end)) for k,z in d['case_summary'].iterrows()]
def aircraft(d):
    lines=[]
    fleets=[f for f in list(d['routes'].values())[:5]]
    for j,cols in enumerate([['Tasks','Benefit'],['Flight (min)','Base ready (min)']]):
        if j:lines.append(r'\midrule')
        lines.extend([row('',*(r'\multicolumn{5}{c}{'+h+'}' for h in cols)),r'\cmidrule(lr){2-6}\cmidrule(l){7-11}',
              row('Helo',*(['GB','GD','GB+LS','GD+LS','Opt.']*2)),r'\midrule'])
        for i in range(1,7):
            rr=[u[u['Helo ID']==i] for u in fleets]
            if j==0:lines.append(row('H'+str(i),*[sum(v.Status=='Task Executed') for v in rr],*[f'{v.Benefit.sum():.4f}' for v in rr]))
            else:lines.append(row('H'+str(i),*[format(v['Flight Time'].sum(),'.2f') for v in rr],*[int(v['Completion Time'].max()) for v in rr]))
    return lines
def pilot(d):
    lines=[]
    for k,g in d['pilot'].groupby('method',sort=False):
        z=g.iloc[-1]
        lines.append(row(k.replace('LS','+LS'),f'{z.seed:.5f}' if z.seed>0 else '--',
                   *[f'{x:.5f}' for x in g.available],('Yes' if z.certified else 'No')))
    return lines
def export(d,directory='build/tex'):
    out=Path(directory);out.mkdir(exist_ok=True,parents=True)
    values={fn.__name__:fn(d) for fn in (status,fleet,coverage,bounds,starts,extended,aircraft)}
    if 'pilot' in d:values['pilot']=pilot(d)
    for e in 'AB':
        values['quality'+e]=quality(d,e);values['runtime'+e]=runtime(d,e)
    for name,v in values.items():(out/(name+'.tex')).write_text('\n'.join(v)+'\n',encoding='utf-8')
    return sorted(values)
