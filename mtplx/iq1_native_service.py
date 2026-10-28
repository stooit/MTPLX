"""Guarded local service for the cached, tool-capable IQ1 experimental profile."""
import argparse,threading,fcntl,hashlib,importlib.util,json,os,re,signal,socket,subprocess,sys,time,uuid
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--host',default='127.0.0.1');ap.add_argument('--port',type=int,default=8011);ap.add_argument('--worker',action='store_true');args=ap.parse_args()
    cfg=json.loads(args.manifest.read_text());assert args.host=='127.0.0.1' and type(cfg['context'])is int and 1024<=cfg['context']<=131072
    binary=Path(cfg['binary']);assert hashlib.sha256(binary.read_bytes()).hexdigest()==cfg['binary_sha256']
    root=Path(cfg['ownership_dir']);root.mkdir(parents=True,exist_ok=True)
    if args.worker:
        os.environ.update(cfg['environment']);os.environ['MAYA_IQ1_CONTEXT']=str(cfg['context']);os.environ['MTPLX_IQ1_MODEL_PATH']=cfg['model_path'];os.environ['_GPU_IQ1_WORKER_PROTOCOL_LOCKED']='1';os.environ['_GPU_WINDOW_LOCKED']='1'
        from transformers import AutoTokenizer
        from mtplx.iq1_native_http import NativeWorker,serve
        spec=importlib.util.spec_from_file_location('deepseek_official_encoding',cfg['encoding']);encoding=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoding)
        tokenizer=AutoTokenizer.from_pretrained(cfg['tokenizer'],local_files_only=True)
        with Path(cfg['worker_log']).open('ab')as log:
            worker=NativeWorker(binary,tokenizer,log,root/'iq1-fast-worker.json')
            def watch():
                while worker.process.poll()is None:time.sleep(1)
                os._exit(1)
            threading.Thread(target=watch,daemon=True).start()
            try:serve(worker,args.port,encoding).serve_forever()
            finally:worker.close()
        return 0
    with (root/'gpu-owner.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reservation=root/'gpu-reservation.json';prior=json.loads(reservation.read_text())if reservation.exists()else{}
        assert not prior.get('GPU_active')and not prior.get('compiler_active'),prior
        with socket.socket()as s:assert s.connect_ex((args.host,args.port))!=0,'Port occupied'
        def mem():
            swap=float(re.search(r'used = ([0-9.]+)M',subprocess.check_output(['sysctl','-n','vm.swapusage'],text=True))[1]);free=int(re.search(r'System-wide memory free percentage: (\d+)%',subprocess.check_output(['memory_pressure'],text=True))[1]);return swap,free
        def save(v):
            t=reservation.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');os.replace(t,reservation)
        baseline,free=mem();assert free>85,'Unload other models before launching this profile'
        receipt=root/'iq1-fast-worker.json';receipt.unlink(missing_ok=True)
        launch=os.environ.get('MTPLX_APP_LAUNCH_ID')or str(uuid.uuid4());started=time.time();stopping=False;error=None;child=None
        def stop(*_):
            nonlocal stopping
            stopping=True
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        try:
            clean={k:v for k,v in os.environ.items()if not k.startswith(('MAYA_','DSV41_','DYLD_','MLX_SERVE_DSV4'))}
            child=subprocess.Popen([sys.executable,'-m','mtplx.iq1_native_service','--manifest',str(args.manifest),'--host',args.host,'--port',str(args.port),'--worker'],env=clean,cwd=cfg['repository'],start_new_session=True)
            while child.poll()is None and not stopping:
                swap,free=mem();gpu=json.loads(receipt.read_text())['pid']if receipt.exists()else child.pid
                save(dict(owner=cfg['service_owner'],GPU_active=True,compiler_active=False,pid=os.getpid(),gpu_pid=gpu,port=args.port,launch_id=launch,started_at=started,model_path=cfg['model_path'],model_id=cfg['model_id'],binary_sha256=cfg['binary_sha256'],updated_unix=time.time(),swap_mib=swap,free_pct=free))
                if swap>baseline+512 or free<3:raise RuntimeError('Memory guard stopped model; manual restart required')
                time.sleep(2)
            if not stopping and child.returncode!=0:raise RuntimeError('Worker exited '+str(child.returncode))
        except BaseException as exc:error=repr(exc);print(error,flush=True)
        finally:
            if child:
                try:os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            save(dict(owner='idle',GPU_active=False,compiler_active=False,last_job=cfg['service_owner'],error=error,updated_unix=time.time()))
        return 1 if error else 0

if __name__=='__main__':raise SystemExit(main())
