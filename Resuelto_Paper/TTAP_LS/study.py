"""Rebuild the TTAP study from saved observations. No solver, network or notebook execution."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
TOL=1e-6
BUDGETS={'A':[1,5,15,60,600],'B':[1,5,15,60,600,1800]}
HIST={'A_metrics':'97fcea06a3296b398b69912eb62316ea5a9ac134','B_metrics':'ae017e243cb5f9742a02c464d509c992a224e221',
 'A_trace':'00af63c26d3fcd28a3dbd3676322c58cffc53f73','B_trace':'992ca1737205895523a64b79c6e168b14686d444'}
INIT=['Cold','GBStart','GDStart']
CASES={'GB':'prueba/ruta_GB.csv','GD':'prueba/ruta_GD.csv','GB+LS':'prueba/ruta_GB_LS.csv',
 'GD+LS':'prueba/ruta_GD_LS.csv','TTAP':'prueba/ruta_min_0.csv','N29':'prueba/ruta_min_29.csv',
 'N30':'prueba/ruta_cobertura.csv','N30-122':'matched122/ruta_min_30.csv'}

def check(test,msg):
    if not test: raise ValueError(msg)

def archived(root,tag):
    p=root/'archive'/(tag+'.csv')
    b=p.read_bytes().replace(b'\r\n',b'\n')
    check(hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==HIST[tag],
          'Unexpected archive hash: '+str(p))
    return pd.read_csv(p)

def load_ls(root):
    rows=[]
    for ln in (root/'ls.jsonl').read_text(encoding='utf-8').splitlines():
        r=json.loads(ln);e,n,s,rule=r['task'];z=r['last']
        check(r['reason']=='finished' and z['stop']=='local_optimum' and z['receipt_s']<=r['cap_s'],'Incomplete LS')
        jobs=[i for path in z['paths'].values() for i in path if i is not None]
        check(len(set(jobs))==len(jobs)==z['N'] and all(1<=i<=n for i in jobs),'Invalid LS service set')
        check(all(not seq or seq[-1] is None for seq in z['paths'].values()),'Missing recovery')
        check(z['Z']>=z['greedy']-1.e-10 and z['Z']<=1,'LS value')
        rows.append(dict(exp=e,n=n,seed=s,rule={'benefit':'GB','density_operational':'GD'}[rule],
             original=z['greedy'],Z=z['Z'],N=z['N'],steps=z['iterations'],seconds=z['receipt_s']))
    d=pd.DataFrame(rows)
    check(len(d)==600 and not d.duplicated(['exp','n','seed','rule']).any(),'Expected 600 unique LS runs')
    return d
def benchmarks(root):
    ls=load_ls(root); paired=[];checkpoints=[];runtimes=[];certs=[]
    for e,grid in BUDGETS.items():
        m=archived(root,e+'_metrics');tr=archived(root,e+'_trace')
        check(m['Objective Mode'].eq('primary').all(),'Different objective')
        r=m[m['Time Limit sec'].notna()].copy()
        check(len(r)==450*len(grid) and not r.duplicated(['Seed','Tasks','Start Method','Time Limit sec']).any(),'Run grid')
        check(r.groupby(['Seed','Tasks'])['Scenario SHA256'].nunique().eq(1).all(),'Scenario mismatch')
        check(r.groupby(['Seed','Tasks'])['Model SHA256'].nunique().eq(1).all(),'Formulation mismatch')
        for (n,t,g),b in r.groupby(['Tasks','Time Limit sec','Start Method']):
            check(len(b)==30 and t in grid and g in INIT,'Missing cohort')
            certs.append(dict(exp=e,n=n,seconds=t,method=g,certified=int(b['Optimal Certified'].sum()),
                       in_time=int((b['Optimal Certified']&(b['Solver Time sec']<=t)).sum()),
                       late=int((b['Solver Time sec']>t).sum()),late_by_more_than_1=int((b['Solver Time sec']>t+1).sum())))
        longest=r[r['Time Limit sec']==grid[-1]].set_index(['Tasks','Seed','Start Method'])
        greedy=m[m['Time Limit sec'].isna()].set_index(['Tasks','Seed','Start Method'])
        imp=ls[ls.exp==e].set_index(['n','seed','rule'])
        trace={key:g.sort_values('Elapsed solve wall sec') for key,g in
               tr[tr['Budget sec']==grid[-1]].groupby(['Tasks','Seed','Start Method'])}
        check(len(trace)==450 and len(greedy)==300,'Trace coverage')
        for n in [20,30,40,50,60]:
            for seed in range(1,31):
                cold=longest.loc[n,seed,'Cold'];ref=cold['Normalized Mission Value']
                p=dict(exp=e,n=n,seed=seed,cert=bool(cold['Optimal Certified']),C=0. if pd.isna(ref) else float(ref),
                       CN=cold['Physical Completed Tasks'],has=bool(cold['Solver Has Incumbent']),
                       upper=min(1.,cold['Dual Bound']) if np.isfinite(cold['Dual Bound']) else 1.,
                       variables=cold.Variables,rows=cold.Constraints,solve=cold['Solver Time sec'])
                for lab in ['GB','GD']:
                    a=greedy.loc[n,seed,lab+'Start'];j=imp.loc[n,seed,lab]
                    p[lab]=float(a['Normalized Mission Value']);p[lab+'N']=int(a['Physical Completed Tasks'])
                    p[lab+'LS']=j.Z;p[lab+'LSN']=int(j.N);p[lab+'LS_s']=j.seconds
                    check(abs(p[lab]-j.original)<1e-9,'Greedy and LS instances do not match')
                    check(p[lab+'LS']<=p['upper']+TOL and (not p['cert'] or p[lab+'LS']<=p['C']+TOL),'Reference violated')
                    p[lab+'_ms']=1000*a['End-to-end sec']
                p['G']=max(p['GB'],p['GD']);p['J']=max(p['GBLS'],p['GDLS'])
                p['reversal']=int((p['GB']-p['GD'])*(p['GBLS']-p['GDLS'])<0 and abs(p['GB']-p['GD'])>TOL and abs(p['GBLS']-p['GDLS'])>TOL)
                p['oneLS']=p['GBLS'] if p['GB']>=p['GD']-TOL else p['GDLS']
                p['lower']=max(p['C'],p['J']);p['upper']=max(p['upper'],p['lower'])
                for g in INIT:
                    a=longest.loc[n,seed,g];p[g+'_sec']=float(a['End-to-end sec'])
                    p[g+'_final']=a['Normalized Mission Value']
                    p[g+'_incumbent']=a['Solver Incumbent Value']
                    p[g+'_reported']=a['Solver Has Incumbent']
                    p[g+'_cert']=a['Optimal Certified']
                    p[g+'_solve_s']=a['Solver Time sec']
                    p[g+'_tasks']=a['Physical Completed Tasks']
                    q=trace[n,seed,g]
                    check((q.Event=='Solve finished').sum()==1,'Missing final observation')
                    elapsed=q['Elapsed solve wall sec'].to_numpy()
                    vals=q['Solver Incumbent Value'].to_numpy()
                    base=0 if g=='Cold' else p[g[:2]]
                    if g!='Cold':
                        check(bool(a['Warm Start Submitted']) and abs(a['Warm Start Value']-base)<1e-8,'Wrong submitted plan')
                    for t in grid:
                        sel=vals[(elapsed<=t)&np.isfinite(vals)]
                        obs=float(max(sel)) if len(sel) else np.nan
                        available=max(base,0 if not len(sel) else obs)
                        check(abs(available-q['Available Value'].to_numpy()[elapsed<=t].max())<1e-7,'Inconsistent solver trace')
                        status='C' if a['Optimal Certified'] and a['Solver Time sec']<=t else ('U' if len(sel) else 'N')
                        checkpoints.append(dict(exp=e,n=n,seed=seed,seconds=t,method=g,observed=obs,
                            status=status,available=available,ref=p['C'] if p['cert'] else np.nan,
                            beats_J=available>p['J']+TOL,beats_G=available>p['G']+TOL,fallback=base))
                paired.append(p)
    d=pd.DataFrame(paired);q=pd.DataFrame(checkpoints)
    check(d.groupby('exp').cert.sum().to_dict()=={'A':150,'B':116},'Reference cohort differs')
    keys=['exp','n','seed','seconds']
    q=q.merge(q.loc[q.method=='Cold',keys+['available']].rename(columns={'available':'cold'}),on=keys,validate='many_to_one')
    q['paired_delta']=q.available-np.maximum(q.cold,q.fallback)
    q['loss_pct']=100*(1-q.available/q.ref).clip(lower=0)
    sums=[]
    for (e,t,g),u in q.groupby(['exp','seconds','method']):
        sums.append(dict(exp=e,seconds=t,method=g,available=u.available.mean(),obs_mean=u.observed.mean(),
         positive=int((u.available>1e-10).sum()),certified=int((u.status=='C').sum()),U=int((u.status=='U').sum()),
         N=int((u.status=='N').sum()),loss_pct=u.loss_pct.mean(),beats_J=int(u.beats_J.sum()),beats_G=int(u.beats_G.sum()),
         wins=int((u.paired_delta>TOL).sum()),ties=int((u.paired_delta.abs()<=TOL).sum()),losses=int((u.paired_delta< -TOL).sum())))
    return d,q,pd.DataFrame(sums),pd.DataFrame(certs)
def compare(df):
    R=[]
    for e,r in df.groupby('exp'):
        for n,u in [*r.groupby('n'),('All',r)]:
            z=u[u.cert];ref=z.C.mean()
            row=dict(exp=e,n=n,count=len(u),cert=len(z),Z=ref,meanC_tasks=z.CN.mean(),
                     reversals=u.reversal.sum(),greedy_ties=int(((u.GB-u.GD).abs()<=TOL).sum()),
                     LS_ties=int(((u.GBLS-u.GDLS).abs()<=TOL).sum()),both_better=int(((u.J-u.oneLS)>TOL).sum()),
                     extra=(u.J-u.oneLS).mean(),meanJ_all=u.J.mean(),meanG_all=u.G.mean(),
                     lower=u.lower.mean(),upper=u.upper.mean(),low_pct=100*(1-u.J.mean()/u.lower.mean()),
                     high_pct=100*(1-u.J.mean()/u.upper.mean()),C_ties=int(((z.C-z.J).abs()<=TOL).sum()),
                     Cold_gt_J=int((u.C-u.J>TOL).sum()),J_gt_Cold=int((u.J-u.C>TOL).sum()))
            for code in ['GB','GD','GBLS','GDLS','G','oneLS','J']:
                row[code]=z[code].mean();row[code+'_gap']=100*(1-row[code]/ref)
            R.append(row)
    return pd.DataFrame(R)

def case(root):
    tasks=pd.read_csv(root/'prueba/por_tarea.csv',index_col='Task ID').iloc[:,:7]
    check(len(tasks)==30,'Wrong GPS requests')
    tasks['potential']=np.select([tasks.med>0,tasks.pers>0],[2*tasks.med/3,1.5*tasks.pers/3],default=tasks.load/500)
    tasks['potential']/=tasks.potential.sum()
    out=[];routes={};moments=[];items=[]
    target=json.loads((root/'prueba/min_0.json').read_text())['Z']
    for key,name in CASES.items():
        f=pd.read_csv(root/name);routes[key]=f
        jobs=f[f.Status=='Task Executed'].copy(); jobs['Task ID']=jobs['Task ID'].astype(int)
        jobs=jobs.set_index('Task ID')
        check(jobs.index.is_unique and set(jobs.index)<=set(tasks.index),'Request duplication')
        for h,events in f.groupby('Helo ID'):
            r=events.sort_values('Completion Time')
            check(r.iloc[-1].Node=='Base' and r.iloc[-1]['Completion Time']<=(122 if key=='N30-122' else 200),'Missing final recovery')
            check(np.allclose(r['Start Time'],np.r_[0,r['Completion Time'].values[:-1]]),'Mission clock')
            check(np.allclose(np.ceil(r['Flight Time']+r['Service Time']-1e-9),r['Completion Time']-r['Start Time']),'Bad grid')
        selected=tasks.loc[jobs.index]
        z=float(jobs.Benefit.sum());Q=selected.potential.sum()
        check(np.allclose(selected.potential*jobs['Temporal Satisfaction'],jobs.Benefit,atol=1e-9,rtol=0),'Incorrect priority credit')
        check(z<=Q+1e-9 and Q<=1+1e-9 and z<=target+TOL,'Loss decomposition failed')
        byminute=jobs.groupby('Completion Time').Benefit.sum().reindex(range(127),fill_value=0.).cumsum()
        moments.append(byminute.rename(key))
        t=jobs['Completion Time']; m=selected.med.sum();pers=selected.loc[selected.med.eq(0),'pers'].sum()
        out.append(dict(plan=key,N=len(jobs),medical=m,personnel=pers,Q=Q,Z=z,loss=max(0,100*(1-z/target)),
           omitted=max(0,1-Q),delay=Q-z,z30=byminute.loc[30],z45=byminute.loc[45],effective=int((t<=selected.t_eff).sum()),
           flight=f['Flight Time'].sum(),recovery=f.loc[f.Status!='Task Executed','Service Time'].sum(),
           service=jobs['Service Time'].sum(),last=t.max(),end=f['Completion Time'].max(),
           unserved=','.join(str(i) for i in sorted(set(tasks.index)-set(jobs.index)))))
        a=tasks.copy()
        a['plan']=key;a['helicopter']=jobs['Helo ID'];a['finish']=t;a['benefit']=jobs.Benefit.reindex(tasks.index).fillna(0.)
        items.append(a.reset_index())
    result=pd.DataFrame(out).set_index('plan')
    for k,p in [('TTAP','prueba/min_0.json'),('N29','prueba/min_29.json'),('N30','prueba/resultado.json'),('N30-122','matched122/min_30.json')]:
        cert=json.loads((root/p).read_text())
        check(cert['code']==0 and cert['mip_gap']<=1e-8 and abs(cert['Z']-result.loc[k,'Z'])<1e-9,'Certificate mismatch')
    curve=pd.concat(moments,axis=1);curve.index.name='minute'
    inc=pd.concat(items,ignore_index=True)
    ref=inc[inc.plan=='TTAP'].set_index('Task ID')
    inc['change']=inc.benefit-inc['Task ID'].map(ref.benefit)
    alt=pd.read_csv(root/'talcahuano_base.csv')
    alt=alt[(alt.Method=='Exact-HiGHS')&(alt.Status=='Task Executed')].copy()
    alt['Task ID']=alt['Task ID'].astype(int)
    alt=alt.set_index('Task ID')
    check(abs(alt.Benefit.sum()-target)<1e-9 and set(alt.index)==set(ref.dropna(subset=['finish']).index),'Different December solution value')
    cmp=ref[['finish','benefit']].join(alt[['Completion Time','Benefit']].rename(columns={'Completion Time':'dec_finish','Benefit':'dec_benefit'}))
    cmp['changed']=(cmp.finish.fillna(-1)!=cmp.dec_finish.fillna(-1))
    return result,curve,inc,routes,cmp

def pilot(root,case,raw=None):
    """Parent receipt times, not timestamps inside a queued callback."""
    runs=[];signature=set();names=['Cold','GB','GD','GBLS','GDLS']
    raw=Path(raw) if raw is not None else root/'pilot60'
    for key in names:
        u=json.loads((raw/(key+'.json')).read_text())
        events=u['events'];begin=events[0];deadline=u['budget']
        check(u['method']==key and begin['event']=='ready' and deadline==60,'Pilot setup')
        check(all(0<=v['received']<=deadline for v in events),'Late report')
        signature.add(begin['signature'])
        p=key.replace('LS','+LS')
        initial=0 if key=='Cold' else begin['initial']['score']
        if key!='Cold':
            check(abs(initial-case.loc[p,'Z'])<1e-9,'Wrong pilot seed')
            log=(raw/(key+'.log')).read_text(encoding='utf8')
            check('MIP start solution is feasible' in log,'Start not confirmed')
        for t in [1,5,15,60]:
            items=[v for v in events if v['received']<=t and v['event']=='incumbent']
            final=[v for v in events if v['received']<=t and v['event']=='finish']
            obs=max((v['score'] for v in items),default=np.nan)
            score=max(initial,obs) if items else initial
            cert=bool(final and final[-1]['optimal'])
            check(score<=case.loc['TTAP','Z']+TOL and (not cert or abs(score-case.loc['TTAP','Z'])<TOL),'Pilot score')
            returned=final[-1] if final else {}
            runs.append(dict(method=key,seconds=t,seed=initial,observed=obs,available=score,
                loss=100*max(0,1-score/case.loc['TTAP','Z']),certified=cert,returned=bool(final),
                upper=returned.get('bound'),solver_s=returned.get('elapsed'),received=returned.get('received'),
                wall_including_cleanup=u['wall_including_cleanup'] if t==60 else None))
    check(len(signature)==1,'Inconsistent pilot matrices')
    x=pd.DataFrame(runs)
    x['retain_only']=np.maximum(x.seed,x.seconds.map(x[x.method=='Cold'].set_index('seconds').available))
    x['increment']=x.available-x.retain_only
    return x

def load(root=ROOT/'data'):
    root=Path(root)
    p,q,h,c=benchmarks(root)
    tc,cur,acts,routes,alt=case(root)
    return dict(paired=p,checkpoint_pairs=q,checkpoints=h,certification=c,quality=compare(p),
                pilot=pilot(root,tc),case_summary=tc,case_curve=cur,case_tasks=acts,routes=routes,alternative=alt)

def export_csv(d,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for name,x in d.items():
        if isinstance(x,pd.DataFrame):x.to_csv(out/(name+'.csv'),index=bool(x.index.name))
