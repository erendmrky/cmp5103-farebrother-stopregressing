"""Main experiment: 5 games x 3 seeds x 2 losses = 30 runs of train.py, 6 at a time.

Finished runs are skipped, so the script can be stopped and started again.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

GAMES = ["breakout", "asterix", "freeway", "seaquest", "space_invaders"]
SEEDS = [0, 1, 2]
LOSSES = ["mse", "hlgauss"]
NUM_FRAMES = 1000000
MAX_WORKERS = 6


def run_one(name, command):
    """Run a single training run, write its output to a log file."""
    os.makedirs(os.path.join("results", "logs"), exist_ok=True)
    log_path = os.path.join("results", "logs", f"{name}.log")
    start = time.time()
    with open(log_path, "w") as f:
        result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
    minutes = (time.time() - start) / 60
    return name, result.returncode, minutes


# 1) List all runs
runs = []
for seed in SEEDS:
    for game in GAMES:
        for loss in LOSSES:
            name = f"{game}_{loss}_seed{seed}"
            command = [sys.executable, "-u", "train.py", "--game", game, "--seed", str(seed),
                       "--loss", loss, "--num-frames", str(NUM_FRAMES)]
            runs.append((name, command))


# 2) Skip the runs that already have a results file
todo = []
for name, command in runs:
    json_path = os.path.join("results", "runs", f"{name}.json")
    if os.path.exists(json_path):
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
