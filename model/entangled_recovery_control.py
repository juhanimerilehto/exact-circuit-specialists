"""One detached, deadline-bounded controller. No retries or model logic."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

from model.baseline import create_job,join_job
from model.run_io import save

ROOT=Path(__file__).resolve().parents[1]
RUN=Path('F:/quantum-circuit-model-artifacts/runs/qc-20261122-entangled-specialist-recovery-001')


def write(path,value,new=False):
    if not save(path,value,new=new):raise OSError('Finite controller publication failed')


def identity():
    return dict(pid=os.getpid(),parent_pid=os.getppid(),command=sys.argv,recorded_at=time.time())


class Accounting(ctypes.Structure):
    _fields_=[(n,ctypes.c_longlong) for n in ('user','kernel','period_user','period_kernel')]+[(n,wintypes.DWORD) for n in ('faults','total','active','terminated')]


def job_active(kernel,handle):
    kernel.QueryInformationJobObject.argtypes=[wintypes.HANDLE,ctypes.c_int,wintypes.LPVOID,wintypes.DWORD,wintypes.LPVOID]
    kernel.QueryInformationJobObject.restype=wintypes.BOOL
    value=Accounting()
    if not kernel.QueryInformationJobObject(handle,1,ctypes.byref(value),ctypes.sizeof(value),None):raise ctypes.WinError(ctypes.get_last_error())
    return value.active


def launch_detached(command,stdout,stderr,*,cwd=ROOT,env=None):
    # Break away explicitly from the caller's terminal job; no visible console.
    flags=subprocess.CREATE_BREAKAWAY_FROM_JOB|subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP
    with Path(stdout).open('x',encoding='utf8') as out,Path(stderr).open('x',encoding='utf8') as err:
        process=subprocess.Popen(command,cwd=cwd,stdin=subprocess.DEVNULL,stdout=out,stderr=err,env=env,creationflags=flags)
    return process.pid


def wait_for_pid(pid,seconds):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x100000,False,pid)
    if not handle:
        if ctypes.get_last_error()==87:return True
        raise ctypes.WinError(ctypes.get_last_error())
    try:return kernel.WaitForSingleObject(handle,int(seconds*1000))==0
    finally:kernel.CloseHandle(handle)


def supervise_one(command,directory,deadline,*,marker,grace=60.,cwd=ROOT):
    directory=Path(directory);directory.mkdir(exist_ok=True)
    name='Local\\qcm-entangled-'+uuid.uuid4().hex;kernel,handle=create_job(name)
    env=os.environ.copy();env['QCM_ENTANGLED_JOB']=name
    env['PYTORCH_CUDA_ALLOC_CONF']='roundup_power2_divisions:2'
    forced=False;stop_requested=False;process=None;began=time.time()
    try:
        with (directory/'stdout.txt').open('x',encoding='utf8') as out,(directory/'stderr.txt').open('x',encoding='utf8') as err:
            process=subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
        write(directory/'supervisor-launch.json',dict(launcher_pid=process.pid,supervisor_pid=os.getpid(),job=name,command=command,started=began,deadline=deadline),new=True)
        while process.poll() is None:
            now=time.time()
            if now>=deadline-grace and not stop_requested:
                write(directory/'STOP',dict(reason='Prospective wall deadline',deadline=deadline),new=True);stop_requested=True
            if now>=deadline:
                if not kernel.TerminateJobObject(handle,124):raise ctypes.WinError(ctypes.get_last_error())
                forced=True
                process.wait(timeout=30)
                break
            write(directory/'controller-heartbeat.json',dict(status='running',launcher_pid=process.pid,job_active_processes=job_active(kernel,handle),updated_at=now,deadline=deadline))
            time.sleep(min(5.,max(.05,deadline-now)))
        # A registered worker joins the job before any model load or forward.
        active=job_active(kernel,handle)
        for _ in range(20):
            if not active:break
            time.sleep(.05);active=job_active(kernel,handle)
        result=dict(status='completed' if process.returncode==0 and not forced else 'failed',exit_code=process.returncode,forced_deadline_termination=forced,launcher_pid=process.pid,job_active_processes=active,registered_worker=Path(marker).is_file(),both_exited=active==0 and Path(marker).is_file(),supervised_process_handle_waited=True,seconds=time.time()-began,deadline=deadline,completed_at=time.time())
        write(directory/'process-exit.json',result,new=True)
        return result
    finally:
        # Closing the sole owner handle kills any surviving registered child.
        kernel.CloseHandle(handle)
        if process is not None and process.poll() is None:process.kill();process.wait(timeout=30)


def launch():
    p=json.loads((RUN/'plan.json').read_text())
    if p['id']!=RUN.name or time.time()>=p['absolute_deadline']:raise ValueError('Current finite recovery plan required')
    write(RUN/'launch-claim.json',identity(),new=True)
    pid=launch_detached([p['runtime'],'-B','-m','model.entangled_recovery_control','supervise'],RUN/'controller-stdout.txt',RUN/'controller-stderr.txt')
    write(RUN/'launch.json',dict(supervisor_launcher_pid=pid,command=[p['runtime'],'-B','-m','model.entangled_recovery_control','supervise'],detached=True,breakaway=True,deadline=p['absolute_deadline'],recorded_at=time.time()),new=True)
    print(json.dumps(dict(status='launched',supervisor_launcher_pid=pid,run=str(RUN))),flush=True)


def supervise():
    p=json.loads((RUN/'plan.json').read_text());write(RUN/'supervisor-identity.json',identity(),new=True)
    try:
        worker=supervise_one([p['runtime'],'-B','-m','model.entangled_specialist_recovery','execute'],RUN,p['absolute_deadline']-1800,marker=RUN/'process-identity.json')
        if worker['exit_code']!=0 or not worker['both_exited']:raise RuntimeError('Recovery worker did not complete with verified exit')
        audit_dir=RUN/'post-exit-audit'
        audit=supervise_one([p['runtime'],'-B','-m','model.entangled_specialist_recovery_verify'],audit_dir,min(time.time()+1800,p['absolute_deadline']),marker=audit_dir/'process-identity.json')
        if audit['exit_code']!=0 or not audit['both_exited']:raise RuntimeError('Post-exit audit did not complete with verified exit')
        from model.entangled_specialist_recovery import close_verified
        close_verified()
        write(RUN/'supervisor-result.json',dict(status='completed-and-verified',worker_exit=worker,audit_exit=audit,finished=time.time()),new=True)
    except BaseException as exc:
        write(RUN/'supervisor-failure.json',dict(status='failed',error=repr(exc),traceback=traceback.format_exc(),finished=time.time()),new=True)
        raise


def fixture(directory,mode):
    # CPU-only transport fixture: no learned model, inference or optimizer work.
    join_job(os.environ['QCM_ENTANGLED_JOB']);directory=Path(directory)
    write(directory/'fixture-identity.json',identity(),new=True)
    if mode=='short':time.sleep(.2)
    else:time.sleep(30)


if __name__=='__main__':
    if sys.argv[1:]==['launch']:launch()
    elif sys.argv[1:]==['supervise']:supervise()
    elif sys.argv[1:2]==['fixture']:fixture(sys.argv[2],sys.argv[3])
    elif sys.argv[1:2]==['fixture-supervise']:
        directory=Path(sys.argv[2]);mode=sys.argv[3]
        result=supervise_one([sys.executable,'-B','-m','model.entangled_recovery_control','fixture',str(directory),mode],directory,time.time()+(5 if mode=='short' else 3),marker=directory/'fixture-identity.json',grace=.3)
        write(directory/'fixture-result.json',result,new=True)
    else:raise SystemExit('launch, supervise or CPU fixture')
