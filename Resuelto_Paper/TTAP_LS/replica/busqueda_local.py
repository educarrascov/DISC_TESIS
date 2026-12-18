"""Comparador piloto para el mismo TTAP. No recibe ni consulta la solución de HiGHS."""
import argparse, time, json
from functools import lru_cache
from pathlib import Path
import pandas as pd
import contraste_cobertura as tt
from reglas_originales import solve_greedy_ttap,validate_route_schedule

H=tuple(tt.helicopters)
NUM=tuple(sorted(tt.tasks))
tol=1.e-10
cap=lambda h: tuple(tt.helicopters[h][k] for k in ('load','med','pers'))

@lru_cache(None)
def dur(h,u,v):
    flight=tt.travel_time_minutes(h,u,v)
    service=tt.RECOVERY_TIME if v=='Base' else tt.SERVICE_TIME
    return tt.ceil_steps(flight+service,tt.TIME_UNIT)

def advance(h,state,i):
    u,k,q,m,p=state
    if i is None:
        if u=='Base': return None
        v='Base'
        rem=cap(h)
    else:
        if not tt.can_execute_task_by_resources(h,i,q,m,p): return None
        r=tt.tasks[i]; v=tt.task_to_node[i]
        rem=q-r['load'],m-r['med'],p-r['pers']
    j=k+dur(h,u,v)
    if j>round(tt.TMAX/tt.TIME_UNIT): return None
    z=0.0 if i is None else tt.task_benefit(i,j*tt.TIME_UNIT)
    if i is not None and z<=tt.ZERO_BENEFIT_TOL: return None
    return (v,j,*rem),z

@lru_cache(None)
def partial(h,seq):
    # Para un mismo prefijo, conservar la mayor recompensa de cada estado exacto.
    if not seq: return {tt.start_state(h):(0.0,())}
    i=seq[-1]; states={}
    for st,(val,path) in partial(h,seq[:-1]).items():
        for back in (False,True):
            prev=st; route=path
            if back:
                ret=advance(h,st,None)
                if ret is None: continue
                prev=ret[0];route=path+(None,)
            move=advance(h,prev,i)
            if move is None:continue
            state,z=move
            if val+z>states.get(state,(-1.,()))[0]:
                states[state]=(val+z,route+(i,))
    return states

@lru_cache(None)
def best_route(h,seq):
    if not seq:return 0.,()
    best=(-1.,())
    for st,(val,path) in partial(h,seq).items():
        if val>best[0] and advance(h,st,None) is not None:
            best=val,path+(None,)
    return best

def moves(routes):
    occupied=[(h,i) for h,r in enumerate(routes) for i in range(len(r))]
    absent=sorted(set(NUM)-{i for r in routes for i in r})
    for h,r in enumerate(routes):
        for t in absent:
            for j in range(len(r)+1):
                yield 'insert',{h:r[:j]+(t,)+r[j:]}
        for i,t in enumerate(r):
            short=r[:i]+r[i+1:]
            yield 'drop',{h:short}
            for u in absent: yield 'replace',{h:r[:i]+(u,)+r[i+1:]}
            for g,r2 in enumerate(routes):
                target=short if g==h else r2
                for j in range(len(target)+1):
                    if g==h and i==j: continue
                    upd={h:short};upd[g]=target[:j]+(t,)+target[j:]
                    yield 'relocate',upd
    for pos,(h,i) in enumerate(occupied):
        for g,j in occupied[pos+1:]:
            upd={h:list(routes[h]),g:list(routes[g])}
            upd[h][i],upd[g][j]=upd[g][j],upd[h][i]
            yield 'swap',{k:tuple(v) for k,v in upd.items()}

def score(routes):
    vals=[best_route(h,r)[0] for h,r in zip(H,routes)]
    assert min(vals)>=0
    return sum(vals)

def decode(routes,label):
    events=[]
    for h,r in zip(H,routes):
        st=tt.start_state(h)
        for i in best_route(h,r)[1]:
            new,z=advance(h,st,i)
            events.append({'Method':label,'Helo ID':tt.helo_to_int(h),'Task ID':'Idle' if i is None else i,
                'Node':new[0],'Start Node':st[0],'Start Time':st[1]*tt.TIME_UNIT,
                'Completion Time':new[1]*tt.TIME_UNIT,'Flight Time':tt.travel_time_minutes(h,st[0],new[0]),
                'Service Time':tt.RECOVERY_TIME if i is None else tt.SERVICE_TIME,'Benefit':z,
                'Remaining Load':new[2],'Remaining Medical':new[3],'Remaining Personnel':new[4],
                'Status':'Idle' if i is None else 'Task Executed',
                'Priority Class':'' if i is None else tt.tasks[i]['priority_class'],
                'Temporal Satisfaction':None if i is None else tt.satisfaction(new[1]*tt.TIME_UNIT,tt.tasks[i])})
            st=new
        assert st[0]=='Base'
    df=pd.DataFrame(events).sort_values(['Completion Time','Helo ID'],kind='stable').reset_index(drop=True)
    validate_route_schedule(df,label)
    assert abs(df['Benefit'].sum()-score(routes))<1.e-9
    return df

def improve(label,rule,dest):
    dur.cache_clear();best_route.cache_clear();partial.cache_clear()
    t0=time.perf_counter()
    df,summary,*_=solve_greedy_ttap(rule=rule,verbose=False)
    jobs=df[df.Status=='Task Executed'].sort_values('Completion Time',kind='stable')
    routes=tuple(tuple(jobs.loc[jobs['Helo ID']==tt.helo_to_int(h),'Task ID'].astype(int)) for h in H)
    initial=score(routes)
    assert initial+tol>=summary['benefit']
    hist=[{'step':0,'move':'reoptimize_base_returns','Z':initial,'N':sum(map(len,routes))}]
    tested=0
    while True:
        old=[best_route(h,r)[0] for h,r in zip(H,routes)]
        vmax=sum(old); newroutes=None; action=''
        for op,change in moves(routes):
            tested+=1; v=sum(old)
            for k,seq in change.items():
                value=best_route(H[k],seq)[0]
                if value<0: break
                v+=value-old[k]
            else:
                if v>vmax+tol:
                    vmax=v;action=op;newroutes=tuple(change.get(i,r) for i,r in enumerate(routes))
        if newroutes is None:break
        routes=newroutes
        hist.append({'step':len(hist),'move':action,'Z':score(routes),'N':sum(map(len,routes))})
    elapsed=time.perf_counter()-t0
    result=decode(routes,label+'+LS')
    result.to_csv(dest/f'ruta_{label}_LS.csv',index=False);df.to_csv(dest/f'ruta_{label}.csv',index=False)
    info={'rule':rule,'initial_Z':summary['benefit'],'initial_N':len(jobs),'Z':score(routes),
        'tasks':sum(map(len,routes)),'omitted':sorted(set(NUM)-{i for r in routes for i in r}),
        'iterations':len(hist)-1,'candidates_tested_including_infeasible':tested,
        'seconds_constructor_and_improvement':elapsed,'history':hist}
    (dest/f'{label}_LS.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(label,info)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=Path('resultado_contraste'))
    dest=p.parse_args().dest; dest.mkdir(exist_ok=True,parents=True)
    for name,rule in [('GB','benefit'),('GD','density_operational')]: improve(name,rule,dest)
