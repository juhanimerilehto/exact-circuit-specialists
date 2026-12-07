"""Finite CPU-only complete-source equivalence check; no active-fit changes."""
import ctypes
from ctypes import wintypes
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import traceback

from model.scratch_text_loader import load_texts
from model.run_io import save

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('F:/quantum-circuit-model-artifacts')
RUN=BASE/'runs/qc-20261115-scratch14-text-loader-qualification-001'
LIVE=BASE/'runs/qc-20261115-scratch-iteration-014'
PROBE=BASE/'runs/qc-20261115-scratch14-gc-probe-001'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def ledger(event):
    with (ROOT/'ITERATIONS.jsonl').open('a',encoding='utf8') as stream:
        stream.write(json.dumps(event,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())


def self_identity():
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);kernel.GetCurrentProcess.restype=wintypes.HANDLE
    kernel.GetCommandLineW.restype=wintypes.LPWSTR
    created,ended,cpu_kernel,cpu_user=(wintypes.FILETIME() for _ in range(4))
    kernel.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
    if not kernel.GetProcessTimes(kernel.GetCurrentProcess(),ctypes.byref(created),ctypes.byref(ended),ctypes.byref(cpu_kernel),ctypes.byref(cpu_user)):raise ctypes.WinError(ctypes.get_last_error())
    return dict(pid=os.getpid(),parent_pid=os.getppid(),creation_filetime_100ns=(created.dwHighDateTime<<32)|created.dwLowDateTime,command_line=kernel.GetCommandLineW())


def execute():
    if RUN.exists():raise FileExistsError('Never overwrite or retry qualification')
    if shutil.disk_usage(BASE).free<20*(1<<30)+(1<<20):raise OSError('20GiBfloor plus artifact headroom')
    parent=json.loads((LIVE/'plan.json').read_text(encoding='utf8'));probe=json.loads((PROBE/'result.json').read_text(encoding='utf8'))
    if not probe['propose_future_metadata_light_loader_qualification']:raise ValueError('Measured justification required')
    RUN.mkdir();start=time.time()
    files=[Path(__file__),ROOT/'model/scratch_text_loader.py',ROOT/'model/run_io.py',ROOT/'tests/test_scratch_text_loader.py',ROOT/'scratch14-text-loader-tests.txt',LIVE/'plan.json',PROBE/'plan.json',PROBE/'result.json']
    plan=dict(id=RUN.name,created=start,deadline=start+600,max_seconds=600,artifact_bytes=1<<20,
        model_calls=0,optimizer_updates=0,gpu_computations=0,source=parent['train'],source_sha256=parent['train_sha256'],expected_rows=281398,
        files={str(path):sha(path) for path in files},source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,'-B','-m','model.scratch_text_loader_qual'],runtime=dict(executable=sys.executable,version=sys.version),
        decision='Every281398source ID,order,prompt and complete reference must match exactly; source/code hashes unchanged,strict duplicate/missing/count/hash controls pass. Measure host-only GC,without changing frozen14or claiming NN throughput/accuracy.')
    save(RUN/'plan.json',plan,new=True);save(RUN/'process-identity.json',self_identity(),new=True)
    ledger(dict(event='planned',kind='cpu-loader-qualification',status='prepared',recorded_at=start,**plan))
    ledger(dict(event='running',id=RUN.name,kind='cpu-loader-qualification',status='running',recorded_at=time.time(),pid=os.getpid(),process_identity=str(RUN/'process-identity.json'),model_calls=0,optimizer_updates=0))
    def check():
        if time.time()>=plan['deadline']:raise TimeoutError('Original600second qualification deadline')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise InterruptedError('STOP')
        if sum(path.stat().st_size for path in RUN.iterdir() if path.is_file())>plan['artifact_bytes']:raise OSError('1MiBqualification ceiling')
    terminal='failed'
    try:
        values=load_texts(plan['source'],expected_rows=281398,expected_sha256=plan['source_sha256'],check=check)
        order=iter(values);matched=0;identity_digest=hashlib.sha256()
        with open(plan['source'],'rb') as stream:
            for line in stream:
                if matched%1000==0:check()
                row=json.loads(line);ident=next(order)
                if ident!=row['id'] or values[ident]!=dict(prompt=row['prompt'],reference=row['reference']):raise ValueError('Model-consumed field/order changed')
                identity_digest.update((json.dumps(ident)+'\n').encode());matched+=1
        if next(order,None) is not None or matched!=281398:raise ValueError('Complete-source coverage differs')
        del row,order
        for _ in range(3):gc.collect();check()
        tracked=len(gc.get_objects());seconds=[]
        for _ in range(9):
            began=time.perf_counter();gc.collect();seconds.append(time.perf_counter()-began);check()
        if sha(plan['source'])!=plan['source_sha256'] or any(sha(path)!=h for path,h in plan['files'].items()):raise ValueError('Frozen qualification source changed')
        result=dict(status='completed',id=RUN.name,finished=time.time(),elapsed=time.time()-start,rows=matched,complete_id_order_sha256=identity_digest.hexdigest(),all_model_input_target_fields_exact=True,all_source_hashes_unchanged=True,
            tracked_objects=tracked,gc_seconds=seconds,gc_median_seconds=statistics.median(seconds),model_calls=0,optimizer_updates=0,gpu_computations=0,
            qualification='Exact training-text/ID/order equivalence and input integrity controls; ready for a later explicitly frozen fit. Preserve existinggc/cache cleanup; actual NN runtime/memory canary still required in that later fit. No changes to current14.')
        save(RUN/'result.json',result,new=True);terminal='completed';print(json.dumps(result),flush=True)
    except BaseException:
        (RUN/'failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:ledger(dict(event='closed',id=RUN.name,kind='cpu-loader-qualification',status=terminal,recorded_at=time.time(),model_calls=0,optimizer_updates=0,result_sha256=sha(RUN/'result.json') if (RUN/'result.json').exists() else None))


if __name__=='__main__':execute()
