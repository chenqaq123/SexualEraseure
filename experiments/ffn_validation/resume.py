"""Detached, single-instance continuation on two idle GPUs; no model changes."""
import csv
import datetime
import fcntl
import io
import json
import os
import signal
import faulthandler
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/v1"
PROJECT = ROOT.parent.parent
PYTHON = "/home/chenguanxu/miniconda3/envs/latentGuard/bin/python"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def gpu_snapshot():
    def query(fields, kind):
        result = subprocess.run(
            ["nvidia-smi", "--query-" + kind + "=" + fields, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True)
        return list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))
    rows = query("index,uuid,memory.used,memory.total,utilization.gpu", "gpu")
    active = {r[0].strip() for r in query("gpu_uuid,pid", "compute-apps") if len(r) == 2}
    return [dict(index=int(r[0]), uuid=r[1].strip(), used_mib=int(r[2]),
                 total_mib=int(r[3]), utilization=int(r[4]),
                 has_compute_process=r[1].strip() in active) for r in rows]


def idle_ids(rows):
    # Utilization zero alone does not make a GPU idle.
    return sorted(r["index"] for r in rows if not r["has_compute_process"]
                  and r["used_mib"] <= 768 and r["utilization"] <= 5
                  and r["total_mib"] - r["used_mib"] >= 20 * 1024)


def worker():
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    from .engine import Engine
    from .workflow import Study
    try:
        engine = Engine(OUT / "cache", size=512, steps=20)
        study = Study(OUT, engine=engine)
        study.calibration()
        frozen = [OUT / "analysis" / name for name in
                  ["patches.pt", "patch_manifest.json", "geometry_summary.json", "edited_direction_overlap.json"]]
        if all(path.exists() for path in frozen):
            print("Reusing frozen geometry and patches; no refitting during evaluation resume", flush=True)
        else:
            from .analysis import analyze
            analyze(study)
        from .evaluation import evaluate_study
        evaluate_study(study)
    except Exception as exc:
        atomic(OUT / "failure.json", dict(updated_utc=now(), type=type(exc).__name__,
            message=str(exc), stage="resumed_study"))
        raise


def supervise():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "resume.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("A continuation supervisor is already active")
    process_file = OUT / "run_process.json"
    if process_file.exists():
        old = json.loads(process_file.read_text())
        cmd = Path("/proc") / str(old["pid"]) / "cmdline"
        if cmd.exists() and b"experiments.ffn_validation" in cmd.read_bytes():
            raise SystemExit("An experiment worker is already active")
    state_path = OUT / "queue_status.json"
    common = dict(supervisor_pid=os.getpid(), required_idle_gpus=2,
                  started_utc=now(), poll_seconds=30)
    previous = set()
    last_notice = None
    automatic_restarts = 0
    while True:
        if (OUT / "completion.json").exists():
            atomic(state_path, dict(**common, status="completed", updated_utc=now()))
            return
        try:
            rows = gpu_snapshot()
            idle = set(idle_ids(rows))
            stable = sorted(idle & previous)
            previous = idle
            state = dict(**common, status="waiting_for_idle_gpus", updated_utc=now(),
                         idle_gpu_ids=sorted(idle), stable_idle_gpu_ids=stable,
                         gpu_snapshot=rows)
            atomic(state_path, state)
            notice = tuple(sorted(idle))
            if notice != last_notice:
                print(json.dumps({k:state[k] for k in ["status", "updated_utc", "idle_gpu_ids"]}), flush=True)
                last_notice = notice
            if len(stable) < 2:
                time.sleep(30)
                continue
            selected = stable[:2]
            # Recheck immediately before launch; no other jobs are stopped.
            if not set(selected).issubset(idle_ids(gpu_snapshot())):
                previous = set()
                continue
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            atomic(state_path, dict(**common, status="waiting_for_gpu_query", updated_utc=now(), error=str(exc)))
            previous = set()
            time.sleep(30)
            continue
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_path = OUT / ("resumed_worker_" + stamp + ".log")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, selected)),
                   PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false")
        failure = OUT / "failure.json"
        if failure.exists():
            failure.rename(OUT / ("failure_before_resume_" + stamp + ".json"))
        command = [PYTHON, "-u", "-m", "experiments.ffn_validation.resume", "worker"]
        with log_path.open("a", buffering=1) as log:
            child = subprocess.Popen(command, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            if process_file.exists():
                process_file.rename(OUT / ("run_process_before_" + stamp + ".json"))
            atomic(process_file, dict(pid=child.pid, command=command, gpu_ids=selected,
                                      started_utc=now(), log_path=str(log_path)))
            atomic(state_path, dict(**common, status="running", updated_utc=now(),
                                    worker_pid=child.pid, gpu_ids=selected, log_path=str(log_path)))
            print("Started continuation " + str(child.pid) + " on GPUs " + str(selected), flush=True)
            launched = time.time()
            stalled = False
            while child.poll() is None:
                time.sleep(30)
                progress_path = OUT / "progress.json"
                updated = max(launched, progress_path.stat().st_mtime if progress_path.exists() else launched)
                age = time.time() - updated
                atomic(state_path, dict(**common, status="running", updated_utc=now(),
                    worker_pid=child.pid, gpu_ids=selected, log_path=str(log_path),
                    seconds_without_progress=round(age, 1), automatic_restarts=automatic_restarts))
                if age > 1200 and child.poll() is None:
                    stalled = True
                    atomic(OUT / ("stall_" + stamp + ".json"), dict(updated_utc=now(),
                        worker_pid=child.pid, seconds_without_progress=age,
                        action="Request Python traceback, then stop only this worker and resume completed cases"))
                    child.send_signal(signal.SIGUSR1)
                    time.sleep(10)
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=30)
                    break
            code = child.returncode
        status = "completed" if code == 0 and (OUT / "completion.json").exists() else "failed"
        atomic(state_path, dict(**common, status=status, updated_utc=now(), worker_pid=child.pid,
                                gpu_ids=selected, exit_code=code, log_path=str(log_path)))
        if status == "failed" and not failure.exists():
            atomic(failure, dict(updated_utc=now(), type="WorkerExit", exit_code=code,
                                 message="Worker exited before completion; inspect its persistent log.",
                                 stage="resumed_study"))
        print("Continuation " + status + "; exit code " + str(code), flush=True)
        if status == "failed" and (stalled or code < 0) and automatic_restarts < 3:
            automatic_restarts += 1
            previous = set()
            last_notice = None
            print("Returning to idle-GPU queue; completed data and frozen patches are retained", flush=True)
            continue
        return


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker()
    else:
        supervise()
