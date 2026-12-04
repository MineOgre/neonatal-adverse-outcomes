"""Runs strats/train.py for strats/optuna_search.py: several trainings at a time,
retries and GPU memory.

A training that ends without results.json is retried once into
<folder>_retry1; a folder left by a failed run is never reused (strats/train.py
refuses it). A training that diverged (diverged.json, exit code 3) is not
retried. A training that ran out of GPU memory is set aside (<folder>_oom<k>)
and started again (same seed, so the same model) when more memory is free.
Progress and failures go to <out_dir>/launch_log.txt; each run's console output
to <run folder>/console.out. Ctrl+C stops the launcher and the running
trainings; their folders are renamed <folder>_stopped_<time>, so the same
command starts them afresh.
"""
import contextlib
import os
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

FIXED = {'train_batch_size': 16, 'eval_batch_size': 16, 'max_epochs': 100, 'patience': 10, 'max_obs': -1,
         'seed': 1000, 'lr_scheduler': 'plateau', 'lr_factor': 0.5, 'lr_patience': 5, 'lr_min': 1e-6}
TRAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train.py')
MAX_TRIES = 2
# GPU memory: a run starts only with START_FREE_GB free; a run that ran out of
# memory is not a failure: its folder is set aside (_oom<k>) and the same run (same seed, so the
# same model) starts again once RERUN_FREE_GB are free, one such rerun at a time, at most MAX_OOM times.
START_FREE_GB = float(os.environ.get('NEO_START_FREE_GB', 12))
RERUN_FREE_GB = float(os.environ.get('NEO_RERUN_FREE_GB', 30))
MAX_OOM = 5
START_PAUSE = 20  # seconds after a start (GPU only)
OOM_MARKERS = ('CUDA out of memory', 'OutOfMemoryError')


# Launchers in different processes that share the GPU (run_ladder_search.sh runs two searches
# side by side): with NEO_START_LOCK set to a file on the local disk they start one run at a time between
# them, with the pause after each start, as the runs of one launcher do. Without it nothing changes.
START_LOCK = os.environ.get('NEO_START_LOCK')


@contextlib.contextmanager
def shared_start():
    """Hold the NEO_START_LOCK file lock while starting a run (no variable, or no file locks there: no lock)."""
    if not START_LOCK:
        yield
        return
    import fcntl
    f = open(START_LOCK, 'a')
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX)
        except OSError:
            pass  # a file system without locks: as without the variable
        yield
    finally:
        f.close()  # closing the file releases the lock


def gpu_free_gb():
    """Free memory of the GPU in GB (nvidia-smi), or None when there is none to ask."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout
        return min(float(x) for x in out.split()) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def ran_out_of_memory(folder):
    try:
        text = open(os.path.join(folder, 'console.out'), errors='replace').read()
    except OSError:
        return False
    return any(m in text for m in OOM_MARKERS)


def options(d):
    return [x for k, v in d.items() for x in (f'--{k}', str(v))]


class Launcher:
    def __init__(self, a):
        self.a = a
        self.log_path = os.path.join(a.out_dir, 'launch_log.txt')
        self.stopping = threading.Event()
        self.running = set()
        self.lock = threading.Lock()
        self.start_lock = threading.Lock()  # one start at a time: its memory shows before the next
        self.oom_lock = threading.Lock()    # one rerun after running out of memory at a time

    def wait_for_memory(self, gb, why):
        """Wait until the GPU has gb free (no GPU: no wait); False when Ctrl+C came meanwhile."""
        said = False
        while not self.stopping.is_set():
            free = gpu_free_gb()
            if free is None or free >= gb:
                return True
            if not said:
                self.log(f'waiting for {gb:.0f} GB of free GPU memory ({free:.0f} GB now): {why}')
                said = True
            time.sleep(30)
        return False

    def log(self, message):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
        print(line, flush=True)
        if not self.a.dry_run:
            with open(self.log_path, 'a') as f:
                f.write(line + '\n')

    def train(self, folder, args):
        """Run train.py into folder (or its retry folder); return the folder that finished, or None."""
        attempt, oom = 0, 0
        while attempt < MAX_TRIES:
            if self.stopping.is_set():
                return None
            out = folder if attempt == 0 else f'{folder}_retry{attempt}'
            if os.path.exists(os.path.join(out, 'results.json')):
                return out
            if os.path.exists(os.path.join(out, 'diverged.json')):  # not retried (train.py exit 3)
                return None
            if os.path.exists(out):
                attempt += 1
                continue  # left by a failed run
            cmd = [sys.executable, TRAIN, '--data_dir', self.a.data_dir, '--output_dir', out] + args \
                + shlex.split(self.a.extra)
            if self.a.dry_run:
                print(shlex.join(cmd))
                return out
            # a rerun after running out of memory: one at a time, with room to spare
            with (self.oom_lock if oom else contextlib.nullcontext()):
                started = self.start(out, cmd, RERUN_FREE_GB if oom else START_FREE_GB,
                                     f' (rerun {oom} after running out of GPU memory)' if oom else '')
                if started is None:
                    return None
                proc, start = started
                code = proc.wait()
                with self.lock:
                    self.running.discard(proc)
            if self.stopping.is_set():
                self.set_aside(out)
                return None
            if code == 0 and os.path.exists(os.path.join(out, 'results.json')):
                self.log(f'done  {out} ({(time.time() - start) / 60:.1f} min)')
                return out
            if code == 3 and os.path.exists(os.path.join(out, 'diverged.json')):
                self.log(f'DIVERGED {out} (training broke down; not retried; see {out}/log.txt)')
                return None
            if ran_out_of_memory(out) and oom < MAX_OOM:
                oom += 1
                aside = f'{out}_oom{oom}'
                os.rename(out, aside)
                self.log(f'OUT OF GPU MEMORY {out} -> {aside}; the same run starts again with more free memory')
                continue  # same attempt and folder
            self.log(f'FAILED {out} (exit {code}; see {out}/console.out)')
            attempt += 1
        self.log(f'GAVE UP {folder}')
        return None

    def start(self, out, cmd, free_gb, note):
        """Start one run when the GPU has free_gb free; (process, start time), or None after Ctrl+C.
        One start at a time, with a pause after it, so its memory shows before the next check
        (with NEO_START_LOCK also over launchers in other processes)."""
        with self.start_lock, shared_start():
            if not self.wait_for_memory(free_gb, out):
                return None
            self.log(f'start {out}{note}')
            os.makedirs(out)
            with open(os.path.join(out, 'console.out'), 'w') as f:
                # own session: Ctrl+C reaches only the launcher, which stops the runs itself
                proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            with self.lock:
                self.running.add(proc)
                if self.stopping.is_set():  # started while stop() was running
                    proc.terminate()
            start = time.time()
            if gpu_free_gb() is not None:
                self.stopping.wait(START_PAUSE)
            return proc, start

    def set_aside(self, out):
        """A run stopped by Ctrl+C is renamed, so the same command starts it afresh."""
        stopped = f"{out}_stopped_{datetime.now():%Y%m%d_%H%M%S}"
        try:
            os.rename(out, stopped)
            self.log(f'stopped {out} -> {stopped}')
        except OSError as e:
            self.log(f'stopped {out} (could not rename: {type(e).__name__}; delete it before resuming)')

    def stop(self):
        """No new runs; ask the running ones to end, kill them after 30 s."""
        with self.lock:
            self.stopping.set()
            procs = list(self.running)
        self.log(f'Ctrl+C: stopping {len(procs)} running training(s); no new ones start')
        for proc in procs:
            proc.terminate()
        deadline = time.time() + 30
        for proc in procs:
            try:
                proc.wait(timeout=max(0.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                proc.kill()

    def run_all(self, jobs):
        """jobs: functions without arguments; run --parallel at a time. Ctrl+C stops all."""
        pool = ThreadPoolExecutor(max_workers=1 if self.a.dry_run else self.a.parallel)
        futures = [pool.submit(job) for job in jobs]
        try:
            for future in futures:
                future.result()
        except KeyboardInterrupt:
            self.stop()
            pool.shutdown(wait=True, cancel_futures=True)
            self.log('== stopped by Ctrl+C; the same command resumes')
            sys.exit(130)
        pool.shutdown()
