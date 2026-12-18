"""Control LS A/B sin resolver MILP. Ninguna lectura de resultados previos de HiGHS."""
from pathlib import Path
import argparse,sys,os,json
from itertools import product
from guard import one
from local import context, improve
KERNELS={}
def load(exp):
    if exp not in KERNELS:
        from runtime.kernel import load_kernel
        KERNELS[exp]=load_kernel(exp)
    return KERNELS[exp]

def run(task,end,save):
    ex,n,seed,rule=task
    k=load(ex)
    sc=k['create_scenario'](n,seed)
    frame,info=k['solve_greedy_ttap'](sc,rule=rule)
    k['validate_solution_consistency'](sc,frame,info['Method'])
    improve(context(k,sc),frame,end,save)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp',choices=['A','B'],required=True)
    p.add_argument('--sizes',nargs='+',type=int,default=[20])
    p.add_argument('--seeds',type=int,nargs='+',default=[1])
    p.add_argument('--limit',type=float,default=15.)
    p.add_argument('--out',type=Path,default=Path('new_ls'))
    p.add_argument('--fork',action='store_true',help='Only Linux CLI, preloaded kernel; no HiGHS calls.')
    a=p.parse_args()
    if a.fork:
        if sys.platform!='linux' or 'ipykernel' in sys.modules: p.error('Use separate Linux CLI')
        load(a.exp)
    if a.out.resolve().is_relative_to((Path(__file__).resolve().parents[1]/'data').resolve()): p.error('Use build or a new folder')
    if any(a.out.resolve().is_relative_to((Path(__file__).parent/r).resolve()) for r in ('evidence','case','runtime','results_ls')): p.error('Protected archive')
    a.out.mkdir(exist_ok=True,parents=True)
    for n,s,r in product(a.sizes,a.seeds,('benefit','density_operational')):
        task=[a.exp,n,s,r]
        file=a.out/f'{a.exp}_{n}_{s}_{r}_{a.limit:g}.json'
        if file.exists():
            previous=json.loads(file.read_text())
            if previous['task']==task and previous['reason']=='finished' and previous['cap_s']==a.limit: continue
            raise FileExistsError(f'Inspect existing file or use a new --out: {file}')
        result=one(run,task,a.limit,file,'fork' if a.fork else 'spawn', reserve=min(.20,.12*a.limit))
        if result['overrun_s']>0: raise RuntimeError('OS cleanup exceeded envelope; stopping batch')
        print(task,result['reason'],(result['last'] or {}).get('Z'),flush=True)
