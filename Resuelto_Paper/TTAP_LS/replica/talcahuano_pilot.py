"""Optional fresh sensitivity for the single synthetic Talcahuano instance.
Python 3.12, SciPy 1.17.0 with its private HiGHS 1.8.0 bindings. Never called from the notebook.
Only run from the CLI. Wall budget is for the solve, excluding graph/load/seed preparation.
"""
from pathlib import Path
import argparse,os,sys,json,time,subprocess,hashlib
from time import monotonic as clock
ROOT=Path(__file__).resolve().parents[1]
SEEDS={'Cold':None,'GB':'GB','GD':'GD','GBLS':'GB_LS','GDLS':'GD_LS'}
def worker(k,d,b):
    import numpy as np,pandas as pd
    from scipy.optimize._highspy import _core as lib
    import contraste_cobertura as tt
    def emit(**r):
        print('@'+json.dumps(r,allow_nan=False),flush=True)
    def ok(st):
        if st!=lib.HighsStatus.kOk:raise ValueError(str(st))
    prep=clock()
    states,groups,arcs=tt.build_full_exact_graph(tt.TIME_UNIT)
    c,integ,bounds,cons,m=tt.build_exact_milp_matrices(states,groups,arcs)
    m=m.tocsc();m.sort_indices();n=len(c)
    sig=hashlib.sha256()
    for a in [c,m.data,m.indices,m.indptr,cons.lb,cons.ub]:
        sig.update(np.ascontiguousarray(a).tobytes())
    def validate(x):
        x=np.asarray(x)
        if x.shape!=(n,) or not np.isfinite(x).all():return None
        y=np.rint(x)
        if np.max(np.abs(y-x))>1e-5 or y.min()<0 or y.max()>1:return None
        u=m@y
        if not (np.all(u>=cons.lb-1e-7) and np.all(u<=cons.ub+1e-7)):return None
        return dict(score=float(-c@y),selected=np.flatnonzero(y).tolist())
    model=lib.HighsLp()
    model.num_col_=n;model.num_row_=m.shape[0]
    model.col_cost_=c;model.col_lower_=bounds.lb;model.col_upper_=bounds.ub
    model.row_lower_=cons.lb;model.row_upper_=cons.ub
    model.a_matrix_.format_=lib.MatrixFormat.kColwise
    model.a_matrix_.start_=m.indptr;model.a_matrix_.index_=m.indices;model.a_matrix_.value_=m.data
    model.integrality_=[lib.HighsVarType.kInteger]*n
    h=lib._Highs()
    for name,v in [('output_flag',True),('threads',1),('random_seed',0),('mip_rel_gap',1e-8),('time_limit',b-.5)]:
        ok(h.setOptionValue(name,v))
    ok(h.passModel(model))
    seed=None
    if SEEDS[k]:
        r=pd.read_csv(ROOT/'data'/'prueba'/('ruta_'+SEEDS[k]+'.csv'))
        ind={(a['h'],a['from'],a['kind'],a['task']):j for j,a in enumerate(arcs)}
        x=np.zeros(n)
        for helo in tt.helicopters:
            now=tt.start_state(helo)
            for _,event in r[r['Helo ID']==tt.helo_to_int(helo)].sort_values('Start Time').iterrows():
                job=event.Status=='Task Executed'
                j=ind[helo,now,'task' if job else 'return',int(event['Task ID']) if job else None]
                x[j]=1;now=arcs[j]['to']
                if now[1]!=event['Completion Time']:raise ValueError('Clock')
            x[ind[helo,now,'end',None]]=1
        seed=validate(x)
        if not seed or abs(seed['score']-r.Benefit.sum())>1e-9:raise ValueError('Incorrect start')
        sol=lib.HighsSolution();sol.col_value=x;sol.value_valid=True
        ok(h.setSolution(sol))
        if not np.array_equal(h.getSolution().col_value,x):raise ValueError('Read-back failed')
    def cb(typ,msg,out,inp,user):
        item=validate(out.mip_solution)
        if item is not None:
            emit(event='incumbent',source='callback',sec=clock()-start,**item)
        elif np.isfinite(out.mip_primal_bound):
            emit(event='incumbent',source='callback_bound',sec=clock()-start,score=-float(out.mip_primal_bound))
    ok(h.setCallback(cb,None));ok(h.startCallback(lib.cb.kCallbackMipImprovingSolution))
    emit(event='ready',version=h.version(),rows=m.shape[0],columns=n,signature=sig.hexdigest(),initial=seed,prepare=clock()-prep)
    if sys.stdin.readline().strip()!='go':return
    start=clock()
    status=h.run();elapsed=clock()-start
    got=h.getSolution();item=validate(got.col_value) if got.value_valid else None
    if item is not None:emit(event='incumbent',source='return',sec=clock()-start,**item)
    emit(event='finish',sec=clock()-start,elapsed=elapsed,status=str(h.getModelStatus()),run=str(status),
         nodes=h.getInfo().mip_node_count,bound=(-h.getInfo().mip_dual_bound if np.isfinite(h.getInfo().mip_dual_bound) else None),optimal=h.getModelStatus()==lib.HighsModelStatus.kOptimal)
def once(k,d,b):
    import threading,queue
    q=queue.Queue()
    p=subprocess.Popen([sys.executable,'-u',__file__,'--worker',k,'--seconds',str(b)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
         text=True,stdin=subprocess.PIPE,env=dict(os.environ,PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    def read():
        for line in p.stdout:q.put((clock(),line))
        q.put((clock(),None))
    threading.Thread(target=read,daemon=True).start()
    events=[];start=None;end=clock()+90;stop='watchdog'
    try:
        with (d/(k+'.log')).open('w',encoding='utf-8') as log:
            while True:
                wait=end-clock()
                if wait<=0:break
                try:at,line=q.get(timeout=wait)
                except queue.Empty:break
                if at>end:break
                if line is None:raise RuntimeError('Worker exited; inspect '+str(d/(k+'.log')))
                log.write(line);log.flush()
                if not line.startswith('@'):continue
                r=json.loads(line[1:])
                if r['event']=='ready':
                    start=clock();end=start+b-.1
                    p.stdin.write('go\n');p.stdin.flush()
                r['received']=max(0.,at-start)
                events.append(r)
                if r['event']=='finish':stop='returned';break
    finally:
        if p.poll() is None:p.kill()
        p.wait(timeout=3)
    if start is None:raise TimeoutError('Preparation did not finish')
    result=dict(method=k,budget=b,stop=stop,wall_including_cleanup=clock()-start,events=events)
    (d/(k+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(k,stop,len(events),events[-1].get('status'),result['wall_including_cleanup'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--worker',choices=list(SEEDS));a.add_argument('--seconds',type=float,default=60)
    a.add_argument('--dest',type=Path,default=ROOT/'build'/'new_pilot')
    a.add_argument('--methods',nargs='+',default=list(SEEDS),choices=list(SEEDS))
    p=a.parse_args()
    if not 1<=p.seconds<=1800:a.error('Choose a budget between 1 and 1800 seconds.')
    if p.worker:worker(p.worker,p.dest,p.seconds)
    else:
        if p.dest.resolve().is_relative_to((ROOT/'data').resolve()):a.error('Save outside data/')
        p.dest.mkdir(parents=True,exist_ok=True)
        for method in p.methods:
            if (p.dest/(method+'.json')).exists():raise FileExistsError('Use a fresh output directory.')
            once(method,p.dest,p.seconds)
            if json.loads((p.dest/(method+'.json')).read_text())['wall_including_cleanup']>p.seconds:raise RuntimeError('Late cleanup; stopping batch.')
