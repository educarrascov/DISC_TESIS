from pathlib import Path
import json
from runtime.kernel import load_kernel
from local import context
def verify(tt, msg):
    # Replay paths without the dynamic program or its cache, including every return.
    done=set();score=0
    assert set(msg['paths'])==set(tt.helicopters)
    for h,path in msg['paths'].items():
        u,k,*cap=tt.start_state(h)
        for i in path:
            if i is None:
                assert u!='Base'
                node='Base';duration=tt.RECOVERY_TIME; cap=list(tt.start_state(h)[2:])
            else:
                assert i not in done and tt.can_execute_task_by_resources(h,i,*cap)
                done.add(i)
                node=tt.task_to_node[i];duration=tt.SERVICE_TIME
                cap=[v-tt.tasks[i][dim] for v,dim in zip(cap,['load','med','pers'])]
                assert min(cap)>=0
            k+=tt.ceil_steps(tt.travel_time_minutes(h,u,node)+duration,tt.TIME_UNIT)
            u=node
            assert k*tt.TIME_UNIT<=tt.TMAX
            if i is not None:
                gain=tt.task_benefit(i,k*tt.TIME_UNIT)
                assert gain>0
                score+=gain
        assert u=='Base'
    assert abs(score-msg['Z'])<1e-9 and len(done)==msg['N']
    return score


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Please run without -O')
    path=Path(__file__).resolve().parents[1]/'data'
    kernels={k:load_kernel(k) for k in 'AB'}
    seen=set()
    for s in (path/'ls.jsonl').read_text().splitlines():
        r=json.loads(s)
        e,n,seed,g=r['task']
        assert tuple(r['task']) not in seen
        seen.add(tuple(r['task']))
        k=kernels[e];sc=k['create_scenario'](n,seed)
        verify(context(k,sc),r['last'])
    assert len(seen)==600
    print('Verified 600 LS paths, mission resources, times and scores.')
