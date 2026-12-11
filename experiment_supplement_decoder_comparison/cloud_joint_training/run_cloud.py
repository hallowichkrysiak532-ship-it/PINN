"""Run one independent training process per GPU and resume from each seed's checkpoint."""

import argparse
from collections import deque
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
VARIANTS = ("Sun_Tran", "Sun_Plate", "Sun_Both")
SEEDS = (11, 22, 33, 44, 55)


def jobs(mode):
    return [(variant, seed) for seed in ((11,) if mode == "smoke" else SEEDS) for variant in VARIANTS]


def statuses(output, mode, show=True):
    result = []
    for variant, seed in jobs(mode):
        folder = output / mode / variant / f"seed_{seed}"
        path = folder / "status.json"
        row = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        complete = row.get("complete") and all((folder / f).is_file() for f in ("best.pt", "last.pt"))
        result.append(bool(complete))
        if show:
            state = "complete" if complete else "checkpointed" if row else "pending"
            print(f"{mode:6} {variant:10} seed={seed:2} {state:12} step={row.get('step', 0)} best={row.get('best_step')}")
    return result


def verify_bundle():
    manifest = ROOT / "SHA256SUMS"
    entries = manifest.read_text(encoding="utf-8").splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        digest = hashlib.sha256()
        with (ROOT / name).open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Transfer checksum mismatch: {name}")
    print(f"Verified {len(entries)} files.", flush=True)


def gpu_tokens(requested):
    # A short-lived probe releases CUDA resources before the two training workers start.
    probe = (
        "import json, torch\n"
        "print(json.dumps([(torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).total_memory) "
        "for i in range(torch.cuda.device_count())]))"
    )
    cards = json.loads(subprocess.check_output([sys.executable, "-c", probe], text=True))
    available = len(cards)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    tokens = [v.strip() for v in visible.split(",")] if visible is not None else list(map(str, range(available)))
    ids = [int(x) for x in requested.split(",")]
    if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= available or i >= len(tokens) for i in ids):
        raise ValueError(f"Requested logical GPUs {requested} with {available} visible. Check nvidia-smi and PyTorch.")
    for i in ids:
        name, memory = cards[i]
        print(f"logical GPU {i}: {name}, {memory / 2**30:.1f} GiB", flush=True)
    return [tokens[i] for i in ids]


def run_phase(output, mode, devices):
    pending = deque(jobs(mode))
    active = {}
    try:
        while pending or active:
            for gpu in devices:
                if gpu in active:
                    proc, stream, label = active[gpu]
                    status = proc.poll()
                    if status is None:
                        continue
                    stream.close()
                    del active[gpu]
                    if status:
                        raise RuntimeError(f"{label} exited with code {status}. See its console.log and rerun to resume.")
                if not pending:
                    continue
                variant, seed = pending.popleft()
                folder = output / mode / variant / f"seed_{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
                cmd = [sys.executable, "-u", str(ROOT / "train_joint.py"), "--mode", mode, "--variant", variant,
                       "--seed", str(seed), "--output", str(output), "--device", "cuda:0"]
                stream = (folder / "console.log").open("a", encoding="utf-8")
                label = f"{mode}/{variant}/seed_{seed}"
                try:
                    proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                except BaseException:
                    stream.close()
                    raise
                active[gpu] = proc, stream, label
                print(f"GPU {gpu} -> {label} (pid {proc.pid})", flush=True)
            if active:
                time.sleep(1)
    finally:
        for proc, _, _ in active.values():
            if proc.poll() is None:
                proc.terminate()
        for proc, stream, _ in active.values():
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            stream.close()
    if not all(statuses(output, mode)):
        raise RuntimeError(f"Incomplete {mode} results")
    records = []
    for variant, seed in jobs(mode):
        folder = output / mode / variant / f"seed_{seed}"
        status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        with (folder / "history.csv").open(encoding="utf-8", newline="") as stream:
            best = next(row for row in csv.DictReader(stream) if int(row["step"]) == status["best_step"])
        records.append(dict(variant=variant, seed=seed, updates=status["step"], best_step=status["best_step"],
                            validation_score=best["validation_score"], mixed_mse=best["mixed_mse"],
                            replacement_mse=best["replacement_mse"], ratio_w=best["ratio_w"], micro=status["micro"],
                            checkpoint=f"{variant}/seed_{seed}/best.pt"))
    summary = output / mode / "summary.csv"
    tmp = summary.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, summary)
    print(f"{mode} complete: {len(jobs(mode))}/{len(jobs(mode))}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify", "status", "smoke", "formal", "all"))
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    p.add_argument("--gpus", default="0,1", help="comma-separated logical GPU indices in the current allocation")
    args = p.parse_args()
    output = args.output.resolve()
    if args.action == "verify":
        verify_bundle()
        return
    if args.action == "status":
        for mode in ("smoke", "formal"):
            flags = statuses(output, mode)
            print(f"{mode}: {sum(flags)}/{len(flags)} complete")
        return
    from filelock import FileLock
    devices = gpu_tokens(args.gpus)
    output.mkdir(parents=True, exist_ok=True)

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with FileLock(str(output / "queue.lock"), timeout=0):
        for mode in (("smoke", "formal") if args.action == "all" else (args.action,)):
            run_phase(output, mode, devices)


if __name__ == "__main__":
    main()
