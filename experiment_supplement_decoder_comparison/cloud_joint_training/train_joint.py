"""Train or resume one joint encoder/decoder pair. See AGENTS.md for the cloud queue."""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import time

from filelock import FileLock
import pandas as pd
import torch

from joint import BATCHES, CYCLE_WEIGHT, DECODER_LR, ENCODER_LR, LOSS_NAMES, MODELS, ROOT, SEEDS, STEPS, JointModel, SourceData
from retrain_peng_5b_aligned_encoder import EXPECTED_SPLIT_SHA256, atomic_torch_save

SCHEMA = "sun_joint_5b_v1"


def write_text(path, content):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def initial_snapshot(model):
    cnn = next(p for name, p in model.decoder.named_parameters() if "weight" in name)
    return [p.detach().clone() for p in (model.encoder.final_layer[0].weight, cnn, model.decoder.ratio_w)]


def signature(args):
    digest = hashlib.sha256()
    package = ROOT / "experiment_supplement_decoder_comparison"
    files = [ROOT / f for f in ("joint.py", "train_joint.py", "pinn_paper_encoder_baseline.py",
                                "retrain_peng_5b_aligned_encoder.py", "reference_5b_protocol.json")]
    for path in files + sorted(package.rglob("*.py")):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return dict(schema=SCHEMA, variant=args.variant, seed=args.seed, mode=args.mode,
                precision="cuda_fp16_networks_fp32_physics" if args.device.startswith("cuda") else "cpu_fp32",
                code_sha256=digest.hexdigest(), source_split_sha256=EXPECTED_SPLIT_SHA256,
                max_updates=STEPS[args.mode], batches=list(BATCHES), encoder_lr=ENCODER_LR,
                decoder_lr=DECODER_LR, cycle_weight=CYCLE_WEIGHT,
                model_selection="macro MSE of normalized Cab, Car, Cw over available source/trait pairs",
                anchor_policy="complete five-B physical states from source train only",
                weight_decay=1e-4, gradient_clip=1.0, ratio_bounds=[0, 1])


def benchmark(args, data, schedule, device, destination):
    props = torch.cuda.get_device_properties(device)
    hardware = dict(name=props.name, memory=props.total_memory, capability=[props.major, props.minor],
                    card=str(getattr(props, "uuid", None) or os.environ.get("CUDA_VISIBLE_DEVICES", device)),
                    torch=str(torch.__version__), cuda=torch.version.cuda, variant=args.variant,
                    code=signature(args)["code_sha256"])
    key = hashlib.sha256(json.dumps(hardware, sort_keys=True).encode()).hexdigest()[:16]
    folder = destination / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{args.variant}_{key}.json"
    indices = [batch[0] for batch in schedule]
    with FileLock(str(path) + ".lock"):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["selected_micro"]
        results = []
        for micro in (2, 8, 16, 32):
            gc.collect()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(device)
            budget = min(total * .87, free + torch.cuda.memory_reserved(device) - 512 * 2**20)
            torch.cuda.reset_peak_memory_stats(device)
            probe = None
            try:
                probe = JointModel(args.variant, args.seed, device)
                probe.update(data, indices, micro)
                torch.cuda.synchronize(device)
                # Discard transient cuDNN algorithm-search workspace before measuring steady-state usage.
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                timings = []
                for _ in range(3):
                    start = time.perf_counter()
                    probe.update(data, indices, micro)
                    torch.cuda.synchronize(device)
                    timings.append(time.perf_counter() - start)
                peak = torch.cuda.max_memory_reserved(device)
                result = dict(micro=micro, seconds_per_update=median(timings), peak_reserved_bytes=peak,
                              fits=peak <= budget)
            except torch.OutOfMemoryError:
                result = dict(micro=micro, fits=False, error="CUDA out of memory")
            finally:
                del probe
            results.append(result)
            print("benchmark", result, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        candidates = [row for row in results if row["fits"]]
        if not candidates:
            raise RuntimeError(f"No profile had enough free VRAM: {results}")
        selected = min(candidates, key=lambda row: row["seconds_per_update"])["micro"]
        write_json(path, dict(hardware=hardware, candidates=results, selected_micro=selected))
        return selected


def restore_outputs(folder, state, *, best):
    if state["best"] is not None and (best or not (folder / "best.pt").exists()):
        atomic_torch_save(state["best"], folder / "best.pt")
        write_text(folder / "best_validation.csv", pd.DataFrame(state["best"]["metrics"]).to_csv(index=False))
    if state["history"]:
        write_text(folder / "history.csv", pd.DataFrame(state["history"]).to_csv(index=False))
    write_json(folder / "status.json", dict(
        mode=state["protocol"]["mode"], variant=state["protocol"]["variant"], seed=state["protocol"]["seed"],
        step=state["step"], complete=state["complete"], best_step=state["best"]["step"] if state["best"] else None,
        validation_score=state["best"]["validation_score"] if state["best"] else None,
        micro=state["micro"], device=state["device"], update_check=state["update_check"]))


def train(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        torch.cuda.set_device(device.index or 0)
        torch.backends.cudnn.benchmark = True
    elif args.mode != "smoke":
        raise ValueError("Formal cloud runs require CUDA")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1, int(os.environ.get("OMP_NUM_THREADS", "4")))))
    destination = args.output.resolve()
    folder = destination / args.mode / args.variant / f"seed_{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "training.lock"), timeout=0):
        protocol = signature(args)
        manifest = folder / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"Run protocol changed. Select a separate output root for this experiment: {folder}")
        write_json(manifest, protocol)
        last = folder / "last.pt"
        state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
        if state is not None:
            if state["protocol"] != protocol:
                raise ValueError("Checkpoint protocol differs from this run")
            if state["complete"] or (args.stop_after and state["step"] >= args.stop_after):
                restore_outputs(folder, state, best=True)
                print("Already reached requested step", folder, state["step"], flush=True)
                return
        data = SourceData(device)
        steps = STEPS[args.mode]
        schedule = data.schedule(args.seed, steps)
        if args.micro is not None:
            micro = args.micro
        elif state is not None:
            micro = state["micro"]
        else:
            micro = benchmark(args, data, schedule, device, destination) if device.type == "cuda" else 8
        args.active_micro = micro
        model = JointModel(args.variant, args.seed, device)
        history, best, stale, start, update_check = [], None, 0, 0, {}
        if state is not None:
            model.load_models(state)
            model.optimizer.load_state_dict(state["optimizer_state_dict"])
            model.scaler.load_state_dict(state["scaler_state_dict"])
            torch.set_rng_state(state["torch_rng"])
            if device.type == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"], device)
            history, best, stale, start = state["history"], state["best"], state["stale"], state["step"]
            update_check = state["update_check"]
            restore_outputs(folder, state, best=True)
            del state
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        limit = min(args.stop_after or steps, steps)
        print(f"{args.mode} {args.variant} seed={args.seed} device={device} micro={micro} steps={start + 1}..{limit}", flush=True)
        every_val, every_save = (1, 1) if args.mode == "smoke" else (500, 250)
        window = time.perf_counter()
        window_step = start
        for step in range(start + 1, limit + 1):
            before = initial_snapshot(model) if step == 1 else None
            losses = model.update(data, [batch[step - 1] for batch in schedule], micro)
            if before is not None:
                after = initial_snapshot(model)
                update_check = {name: float((new - old).abs().max()) for name, new, old in
                                zip(("encoder", "decoder_cnn", "ratio_w"), after, before)}
                if not all(math.isfinite(v) and v > 0 for v in update_check.values()):
                    raise RuntimeError(f"First optimizer update did not change every branch: {update_check}")
                print("measured first-update parameter changes", update_check, flush=True)
            if step % 50 == 0 or args.mode == "smoke":
                elapsed = time.perf_counter() - window
                ratio = model.decoder.ratio_w.item()
                print(f"step={step} updates/s={(step-window_step)/max(elapsed,1e-9):.3f} ratio_w={ratio:.5f}", flush=True)
                window_step, window = step, time.perf_counter()
            improved = False
            if step % every_val == 0 or step == steps:
                score, mixed, replacement, metrics = model.evaluate(data, micro, smoke=args.mode == "smoke")
                improved = best is None or score < best["validation_score"]
                stale = 0 if improved else stale + 1
                entry = dict(step=step, validation_score=score, mixed_mse=mixed, replacement_mse=replacement,
                             ratio_w=model.decoder.ratio_w.item(), **dict(zip(LOSS_NAMES, losses.tolist())))
                history.append(entry)
                if improved:
                    best = {key: {name: t.detach().to("cpu", copy=True) for name, t in weights.items()}
                            for key, weights in model.model_state().items()}
                    best.update(protocol=protocol, step=step, validation_score=score, metrics=metrics)
                print(f"validation step={step} score={score:.7g} mixed={mixed:.7g} replacement={replacement:.7g}", flush=True)
            done = step == steps or (args.mode == "formal" and step >= 5000 and stale >= 10)
            if done or step == limit or step % every_save == 0:
                snapshot = dict(protocol=protocol, step=step, complete=done, best=best, stale=stale, history=history,
                                **model.model_state(), optimizer_state_dict=model.optimizer.state_dict(),
                                scaler_state_dict=model.scaler.state_dict(), torch_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                                micro=micro, device=str(device), update_check=update_check)
                # last.pt is the commit point. The best weights and tables can be regenerated after interruption.
                atomic_torch_save(snapshot, last)
                restore_outputs(folder, snapshot, best=improved)
                del snapshot
            if done:
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=MODELS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, default=11)
    p.add_argument("--mode", choices=STEPS, default="formal")
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    p.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    p.add_argument("--micro", type=int, choices=(2, 4, 8, 16, 32), help="override the measured CUDA microbatch")
    p.add_argument("--stop-after", type=int, help="checkpoint and return after this absolute update")
    args = p.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        p.error("--stop-after must be positive")
    while True:
        args.active_micro = None
        try:
            train(args)
            return
        except torch.OutOfMemoryError:
            current = getattr(args, "active_micro", None)
            if not args.device.startswith("cuda") or current is None or current <= 2:
                raise
            args.micro = max(size for size in (2, 4, 8, 16) if size < current)
        # Recreate both models from the committed step; a failed optimizer step may be partial.
        gc.collect()
        torch.cuda.empty_cache()
        print(f"CUDA OOM at micro={current}; resuming from the checkpoint with micro={args.micro}", flush=True)


if __name__ == "__main__":
    main()
