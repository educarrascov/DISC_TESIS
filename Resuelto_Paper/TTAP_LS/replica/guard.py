"""Supervisor portable, independiente del GIL y del reloj interno de HiGHS."""
import multiprocessing as mp
from pathlib import Path
import json, time, os, math, traceback, sys
from threading import Timer
clock=time.monotonic

def atomic(path,obj):
    path=Path(path)
    temp=path.with_suffix('.part')
    temp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf-8')
    os.replace(temp,path)

def _child(worker,task,start,end,pipe):
    def save(obj):
        if clock()>=end: raise TimeoutError
        pipe.send(obj)
    try:
        worker(task,end,save)
    except TimeoutError:
        pass
    except Exception:
        try: save({'error':traceback.format_exc()})
        except (TimeoutError,BrokenPipeError): pass
    finally:
        pipe.close()

def one(worker,task,seconds,output,backend="spawn",reserve=0.):
    """Deadline starts before process creation. Only complete messages received in time count."""
    if not math.isfinite(seconds) or seconds<=0: raise ValueError("Positive finite seconds required")
    ctx=mp.get_context(backend)
    rx,tx=ctx.Pipe(duplex=False)
    if not math.isfinite(reserve) or not 0<=reserve<seconds: raise ValueError("Invalid cleanup reserve")
    start=clock();end=start+seconds-reserve
    proc=ctx.Process(target=_child,args=(worker,task,start,end,tx))
    proc.start();tx.close()
    # Emergency brake even if a message transfer blocks. Only the parent reaps the child.
    def stop_worker():
        try: proc.kill()
        except (ProcessLookupError,ValueError,AttributeError): pass
    timer=Timer(max(0.,end-clock()),stop_worker); timer.daemon=True; timer.start()
    result={'task':task,'cap_s':seconds,'reserved_s':reserve,'scope':'total','backend':backend,'last':None}
    reason='timeout'
    try:
        while True:
            left=end-clock()
            if left<=0 or not rx.poll(left): break
            try: obj=rx.recv()
            except (EOFError,OSError): break
            stamp=clock()
            if stamp>end: break
            if 'error' in obj:
                result.update(obj); reason='error'; break
            obj['receipt_s']=stamp-start
            result['last']=obj
            if obj.get('stop') in ('local_optimum','solver_return','complete'):
                reason='finished';break
        if reason=='timeout' and clock()<end-1.e-4 and proc.exitcode not in (None,0):
            reason='crash'
    finally:
        timer.cancel();timer.join()
        if reason=='finished': proc.join(min(.12,max(0.,end-clock())))
        if proc.is_alive(): stop_worker()
        proc.join(2)
        rx.close()
        if proc.is_alive(): raise RuntimeError('Worker did not stop; aborting batch')
    result.update(reason=reason,exitcode=proc.exitcode,elapsed_s=clock()-start)
    result['overrun_s']=max(0.,result['elapsed_s']-seconds)
    if result['last'] is not None and result['last']['receipt_s']>seconds-reserve:
        raise RuntimeError('Late data rejected')
    atomic(output,result)
    if reason in ('error','crash'):raise RuntimeError(result.get('error',str(result)))
    return result
