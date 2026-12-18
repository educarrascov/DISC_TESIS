"""Independent replay of 8 schedules and 5 pilot returns on the same constraint matrix. No solve."""
import json,hashlib,sys,os,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__' and os.getenv('PYTHONHASHSEED')!='0':
    sys.exit(subprocess.call([sys.executable,__file__],env=dict(os.environ,PYTHONHASHSEED='0')))
sys.path.insert(0,str(ROOT))
import study
import contraste_cobertura as tt

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    d=study.load()
    nodes,g,arcs=tt.build_full_exact_graph(tt.TIME_UNIT)
    c,i,bd,cons,M=tt.build_exact_milp_matrices(nodes,g,arcs);M=M.tocsc();M.sort_indices()
    sig=hashlib.sha256()
    for a in [c,M.data,M.indices,M.indptr,cons.lb,cons.ub]:sig.update(np.ascontiguousarray(a).tobytes())
    ix={(a['h'],a['from'],a['kind'],a['task']):j for j,a in enumerate(arcs)}
    assert len(ix)==len(arcs)
    def validate(x,z):
        u=M@x
        assert np.all(u>=cons.lb-1.e-8) and np.all(u<=cons.ub+1.e-8) and abs(-c@x-z)<1e-8
    vectors={}
    for name,f in d['routes'].items():
        x=np.zeros(len(c))
        for h in tt.helicopters:
            now=tt.start_state(h)
            for _,row in f[f['Helo ID']==tt.helo_to_int(h)].sort_values('Completion Time').iterrows():
                job=row.Status=='Task Executed'
                idx=ix[h,now,'task' if job else 'return',int(row['Task ID']) if job else None]
                assert abs(arcs[idx]['benefit']-row.Benefit)<1e-9
                assert arcs[idx]['finish_time']==row['Completion Time']
                now=arcs[idx]['to'];x[idx]=1
            x[ix[h,now,'end',None]]=1
        validate(x,d['case_summary'].loc[name,'Z'])
        if name=='N30-122':assert f['Completion Time'].max()<=122 and d['case_summary'].loc[name,'N']==30
        vectors[name]=x
    path=ROOT/'build'/'pilot_routes';path.mkdir(parents=True,exist_ok=True)
    for k in d['pilot'].method.unique():
        v=json.loads((ROOT/'data'/'pilot60'/(k+'.json')).read_text())
        info=v['events'][0]
        if info['signature']!=sig.hexdigest():
            # Row ordering of sets can vary across Python builds. Columns in this generator
            # follow arc traversal, then end arcs. Fail closed if the signature differs.
            raise ValueError('Use CPython 3.12 with PYTHONHASHSEED=0 for the saved arc indices.')
        seed=info['initial']
        if seed:
            assert np.array_equal(np.flatnonzero(vectors[k.replace('LS','+LS')]),seed['selected'])
        for e in v['events']:
            if e.get('source')!='return':continue
            x=np.zeros(len(c));x[e['selected']]=1
            validate(x,e['score'])
            df=tt.decode_exact_solution(SimpleNamespace(x=x),arcs)
            assert abs(df.Benefit.sum()-e['score'])<1e-9
            df['Method']=k
            df.to_csv(path/(k+'.csv'),index=False)
            print(k,round(e['score'],6),sum(df.Status=='Task Executed'),df['Completion Time'].max())
    print('Passed: 8 case plans, 4 submitted starts, 5 returned pilot vectors.')
if __name__=='__main__':main()
