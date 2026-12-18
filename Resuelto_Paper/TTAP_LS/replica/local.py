"""Búsqueda de mejora por escenario; misma vecindad en el caso y en A/B.
No lee óptimos. Las devoluciones a base se reoptimizan para cada secuencia.
Cada corrida tiene su propio espacio de caché y su propio límite."""
from types import SimpleNamespace
from functools import lru_cache
from time import monotonic as clock

def context(kernel, sc):
    from functools import partial
    funcs=('start_state','task_benefit','travel_time_minutes','can_execute_task_by_resources')
    return SimpleNamespace(helicopters=sc['helicopters'],tasks=sc['tasks'],task_to_node=sc['task_to_node'],
        ZERO_BENEFIT_TOL=0.,ceil_steps=kernel['ceil_steps'],helo_to_int=kernel['helo_to_int'],
        **{f:partial(kernel[f],sc) for f in funcs},
        **{f:sc['params'][f] for f in ('TMAX','TIME_UNIT','RECOVERY_TIME','SERVICE_TIME')})

def improve(tt,frame,deadline,save):
    H=tuple(tt.helicopters)
    NUM=tuple(sorted(tt.tasks))
    tol=1.e-10
    cap=lambda h: tuple(tt.helicopters[h][k] for k in ('load','med','pers'))
    
    @lru_cache(maxsize=80000)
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
    
    @lru_cache(maxsize=80000)
    def partial(h,seq):
        if clock() >= deadline: raise TimeoutError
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
    
    @lru_cache(maxsize=80000)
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
    
    
    jobs=frame.loc[frame.Status=='Task Executed'].sort_values('Completion Time',kind='stable')
    routes=tuple(tuple(jobs.loc[jobs['Helo ID']==tt.helo_to_int(h),'Task ID'].astype(int)) for h in H)
    initial=float(jobs.Benefit.sum())
    checked=steps=0
    v=score(routes)
    if v+tol<initial: raise ValueError('Lost a feasible greedy sequence')
    def snapshot(reason):
        # Verify the full paths independently of the cached DP before emitting.
        seen=set(); value=0.; paths={}
        for h,seq in zip(H,routes):
            path=best_route(h,seq)[1];paths[h]=path
            state=tt.start_state(h)
            for i in path:
                if i is not None:
                    if i in seen: raise ValueError('Repeated service')
                    seen.add(i)
                state,z=advance(h,state,i); value+=z
            if state[0]!='Base': raise ValueError('Missing final recovery')
        if abs(value-v)>1e-9 or len(seen)!=sum(map(len,routes)): raise ValueError('Inconsistent plan')
        save(dict(greedy=initial,Z=v,N=len(seen),paths=paths,iterations=steps,checked=checked,stop=reason))
    snapshot('initial_returns')
    while clock()<deadline:
        old=[best_route(h,r)[0] for h,r in zip(H,routes)]
        vmax=sum(old); newroutes=None
        for op,change in moves(routes):
            if clock()>=deadline: return
            checked+=1; cand=sum(old)
            for k,seq in change.items():
                value=best_route(H[k],seq)[0]
                if value<0: break
                cand+=value-old[k]
            else:
                if cand>vmax+tol:
                    vmax=cand;newroutes=tuple(change.get(i,r) for i,r in enumerate(routes))
        if newroutes is None:
            snapshot('local_optimum')
            break
        if clock()>=deadline: break
        routes=newroutes; v=score(routes);steps+=1
        snapshot('improvement')
