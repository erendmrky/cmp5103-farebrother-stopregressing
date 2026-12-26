"""Extension: rare reward spikes of +K or -K. 2 games x 2 spike sizes x 3 seeds x 2 losses = 24 runs.

Finished runs are skipped, so the script can be stopped and started again.
The runs without spikes (K = 0) come from the main experiment (run_all.py).
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

GAMES = ["breakout", "space_invaders"]
SEEDS = [0, 1, 2]
LOSSES = ["mse", "hlgauss"]
SPIKE_SIZES = [10, 100]
SPIKE_PROB = 0.01
NUM_FRAMES = 1000000
MAX_WORKERS = 6
OUT_DIR = os.path.join("results", "runs_spikes")
LOG_DIR = os.path.join("results", "logs_spikes")


def run_one(name, command):
    """Run a single training run, write its output to a log file."""
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{name}.log")
    start = time.time()
    with open(log_path, "w") as f:
        result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
    minutes = (time.time() - start) / 60
    return name, result.returncode, minutes


# 1) List all runs
runs = []
for seed in SEEDS:
    for spike in SPIKE_SIZES:
        for game in GAMES:
            for loss in LOSSES:
                name = f"{game}_{loss}_spike{spike}_seed{seed}"
                command = [sys.executable, "-u", "train.py", "--game", game, "--seed", str(seed),
                           "--loss", loss, "--num-frames", str(NUM_FRAMES),
                           "--spike-prob", str(SPIKE_PROB), "--spike-size", str(spike),
                           "--out-dir", OUT_DIR]
                runs.append((name, command))

# 2) Skip the runs that already have a results file
todo = []
for name, command in runs:
    if os.path.exists(os.path.join(OUT_DIR, f"{name}.json")):
        continue
    todo.append((name, command))
print(f"{len(runs) - len(todo)} done, {len(todo)} to run")

# 3) Run the rest; the threads only start train.py processes and wait for them
with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
    futures = [pool.submit(run_one, name, command) for name, command in todo]
    for i, future in enumerate(as_completed(futures), start=1):
        name, code, minutes = future.result()
        status = "done" if code == 0 else f"FAILED (code {code})"
        print(f"[{i}/{len(todo)}] {status}: {name} ({minutes:.1f} min)", flush=True)
