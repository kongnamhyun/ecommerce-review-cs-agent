"""Exclusive, offline stage runner with durable execution metadata."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from .common import ROOT, PRIVATE, PUBLIC, write_json, sha256_file

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train","predict-dev","pipeline-dev","verify"])
    args=parser.parse_args()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / "execution.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=json.loads((PUBLIC / "experiment_config.json").read_text())
        from .common import DERIVED
        for split in ("train","dev"):
            assert sha256_file(DERIVED / f"{split}.jsonl")==config["data_hashes"][f"derived_{split}"]
        command=[sys.executable,"-B","-m"]
        if args.stage=="train": command += ["src.models.aspect_extraction.train","train"]
        elif args.stage=="verify": command += ["src.models.aspect_extraction.verify"]
        else: command += ["src.models.aspect_extraction.predict",args.stage]
        log=PRIVATE / f"{args.stage}.log"
        state={"stage":args.stage,"status":"running","runner_pid":os.getpid(),
               "command":command,"log":str(log.relative_to(ROOT)),"config_fingerprint":config["fingerprint"],
               "gpu_uuid":os.environ.get("CUDA_VISIBLE_DEVICES"),"started_at":time.time(),
               "checkpoint":"models/aspect_extraction/last.pt",
               "next_command":".venv/bin/python -B -m src.models.aspect_extraction.run " + args.stage}
        with log.open("a",buffering=1) as output:
            child=subprocess.Popen(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            state["child_pid"]=child.pid
            write_json(PUBLIC / "execution_status.json",state)
            code=child.wait()
        state.update(status="completed" if code==0 else "failed",exit_code=code,finished_at=time.time())
        write_json(PUBLIC / "execution_status.json",state)
        print(json.dumps(state),flush=True)
        raise SystemExit(code)

if __name__=="__main__": main()
