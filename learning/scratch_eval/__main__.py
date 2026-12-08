"""Build per-job indices, open the eleven-checkpoint gate, run tests and merge records."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess

from learning.scratch.contract import verify_native
from learning.scratch.launch import worker_env
from .protocol import HOSTS, OWNER, ROOT, check, identity, read
from .selection import gate, index_job, validate_gate


def test_host(args):
    validate_gate(read(args.gate), identity())
    verify_native(args.deps)
    required = 1 if args.host == "A6000" else 3
    check(len(set(args.gpus)) == len(args.gpus) == required, f"{args.host} needs {required} distinct GPUs")
    jobs = HOSTS[args.host]
    queue = Queue()
    for job in jobs[required:]:
        queue.put(job)
    logdir = args.out / "logs"
    logdir.mkdir(parents=True, exist_ok=True)

    def slot(gpu, first_job):
        result = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=uuid,name",
                                          "--format=csv,noheader"], text=True).strip()
        uuid, name = (s.strip() for s in result.split(",", 1))
        if args.host in ("NPG6","A6000"):
            check(("2080 Ti" if args.host == "NPG6" else "RTX A6000") in name,
                  f"unexpected GPU for {args.host}: {name}")
        job = first_job
        with open("/tmp/evb-reserve-" + uuid + ".lock", "a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            apps = subprocess.check_output(["nvidia-smi","-i",uuid,"--query-compute-apps=pid",
                                           "--format=csv,noheader,nounits"], text=True)
            check(not apps.strip(), f"GPU busy: {gpu}")
            while True:
                python, env = worker_env(args, job, uuid)
                cmd = [python, "-Bu","-m","learning.scratch_eval","worker","--job",job,"--host",args.host,
                       "--gate",str(args.gate),"--jobs-root",str(args.jobs_root),"--data-root",str(args.data_root),
                       "--out",str(args.out),"--gpu",str(gpu)]
                with (logdir/f"{job}-gpu{gpu}.log").open("a") as log:
                    print(shlex.join(cmd), file=log, flush=True)
                    subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                try:
                    job = queue.get_nowait()
                except Empty:
                    return

    with ThreadPoolExecutor(max_workers=required) as pool:
        futures = [pool.submit(slot, gpu, first) for gpu,first in zip(args.gpus, jobs)]
        for f in futures:
            f.result()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    sub = {name:subs.add_parser(name) for name in ("index","gate","test","worker","merge")}
    for name, keys in {"index":("job-dir","out"), "gate":("receipts","out"),
                       "test":("gate","jobs-root","deps","data-root","env-root","ev-python","out"),
                       "worker":("gate","jobs-root","data-root","out"),
                       "merge":("gate","data-root","deps","out")}.items():
        for key in keys:
            # Keep the virtual environment's own interpreter path intact.
            sub[name].add_argument("--"+key,type=lambda v:Path(v).expanduser().absolute(),required=True)
    for key in ("test","worker"):
        sub[key].add_argument("--host", choices=HOSTS, required=True)
    sub["test"].add_argument("--gpus", nargs="+", type=int, required=True)
    sub["worker"].add_argument("--gpu", type=int, required=True)
    sub["worker"].add_argument("--job", choices=OWNER, required=True)
    sub["merge"].add_argument("--scope", choices=(*HOSTS,"all"), required=True)
    sub["merge"].add_argument("--inputs", type=Path, nargs="+", required=True)
    args = p.parse_args()
    if args.action == "index":
        index_job(args.job_dir, args.out)
    elif args.action == "gate":
        gate(args.receipts, args.out)
    elif args.action == "test":
        test_host(args)
    elif args.action == "worker":
        from .testing import worker
        worker(args)
    else:
        from .merge import merge
        merge(args)


if __name__ == "__main__":
    main()
