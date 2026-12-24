"""Exclusive offline v2 stage runner with durable PID/log metadata."""
import argparse,fcntl,json,os,subprocess,sys,time
from .common import ROOT,PRIVATE,PUBLIC,DERIVED,read_jsonl,sha,write_json
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','predict-dev','pipeline-dev','verify']);a=p.parse_args();PRIVATE.mkdir(parents=True,exist_ok=True)
    with (PRIVATE/'execution.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);config=json.loads((PUBLIC/'experiment_config.json').read_text())
        for s in ('train','dev'):
            if sha(DERIVED/f'{s}.jsonl')!=config['hashes'][f'derived_{s}']:raise RuntimeError('derived hash mismatch')
        module='src.models.aspect_extraction_v2.train' if a.stage=='train' else 'src.models.aspect_extraction_v2.predict' if a.stage in ('predict-dev','pipeline-dev') else 'src.models.aspect_extraction_v2.verify';cmd=[sys.executable,'-B','-m',module]+(['train'] if a.stage=='train' else [a.stage] if a.stage!='verify' else [])
        log=PRIVATE/f'{a.stage}.log';state={'stage':a.stage,'status':'running','runner_pid':os.getpid(),'command':cmd,'log':str(log.relative_to(ROOT)),'config_fingerprint':config['fingerprint'],'gpu_uuid':os.environ.get('CUDA_VISIBLE_DEVICES'),'started_at':time.time(),'next_command':f'.venv/bin/python -B -m src.models.aspect_extraction_v2.run {a.stage}'}
        with log.open('a',buffering=1) as out:
            child=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT);state['child_pid']=child.pid;write_json(PUBLIC/'execution_status.json',state);code=child.wait()
        state.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=time.time());write_json(PUBLIC/'execution_status.json',state);print(json.dumps(state));raise SystemExit(code)
if __name__=='__main__':main()
