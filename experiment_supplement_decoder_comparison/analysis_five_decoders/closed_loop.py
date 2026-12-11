"""Paired closed-loop check using the same spectra and probes as the fixed-state comparison."""

import numpy as np
import pandas as pd
import torch

from fixed_geometry import (CFG, FIVE, MODELS, NAMES, OUT, PHYSICAL, PRO, SEEDS,
                           basis, control, inputs, native_jac, setup, shared6_jacobian, sun)
from experiment_supplement_decoder_comparison.utils import Peng2025PROAdaptedEncoder


def six_coordinates(state):
    t = np.asarray(state, dtype=np.float64)
    cm = (0.005*t[:, 6] + 0.05*t[:, 7]) / 0.055
    return np.column_stack((t[:, [0, 1, 2, 4, 5]], cm))


def candidate_inputs(observed, theta, probes):
    spectra, payload = [], []
    x = observed[:, :2000].astype(np.float64)
    for (family, gen), template in probes.items():
        if family == "reference_residual":
            continue
        proposed = x + template
        candidate = observed.copy()
        candidate[:, :2000] = np.clip(proposed, 0, 1).astype(np.float32)
        actual_delta = candidate[:, :2000].astype(np.float64) - x
        target = None
        if family.startswith("state_"):
            index = sun.TRAITS.index(family.removeprefix("state_"))
            changed = control.shared_target(theta, index, CFG.state_probe_dose)
            target = six_coordinates(changed) - six_coordinates(theta)
        payload.append((family, gen, actual_delta, target, np.count_nonzero((proposed < 0) | (proposed > 1), axis=1)))
        spectra.append(candidate)
    return np.concatenate(spectra), payload


def load_system(rt, model, seed):
    if model in PHYSICAL:
        family = "PengPRO" if model == PRO else "Peng5B"
        encoder, decoder, info = control.exp35.load_model(family, seed, rt.device)
        return encoder, decoder, dict(model=model, seed=seed, file_sha256=info["checkpoint_sha256"],
                                      schema=info["schema"], best_step=info["best_iteration"])
    decoder, info = sun.load_sun(model, seed)
    state = torch.load(sun.RUNS / model / f"seed_{seed}" / "best.pt", weights_only=True,
                       map_location="cpu", mmap=True)
    encoder = Peng2025PROAdaptedEncoder().eval()
    encoder.load_state_dict(state["encoder_state_dict"], strict=True)
    return encoder, decoder, info


def safe_ratio(value, denominator):
    return np.divide(value, denominator, out=np.full_like(denominator, np.nan, dtype=np.float64),
                     where=denominator > control.EPS)


def audit_system(rt, model, seed, encoder, decoder, observed, theta, reg, candidates, probes, pure_anchor_q):
    raw = observed[:, :2000].astype(np.float64)
    baseline = rt.base(encoder, decoder, torch.from_numpy(observed[:, None, :]))
    estimated = baseline["state"]
    rho0 = baseline["reconstructed"][:, :2000].astype(np.float64)
    changed = np.clip(rt.encode(encoder, torch.from_numpy(candidates[:, None, :])), 0.0, 1.0)
    rho1 = rt.decode(decoder, changed)[:, :2000].astype(np.float64)
    n = len(reg)
    changed = changed.reshape(-1, n, 8)
    rho1 = rho1.reshape(-1, n, 2000)
    x1 = candidates[:, :2000].reshape(-1, n, 2000).astype(np.float64)
    j = native_jac(rt, decoder, estimated)
    # The named directions are taken at each actual encoder estimate. In
    # particular PRO's predicted Anth remains at its operating value.
    q_local, rank = basis(shared6_jacobian(j, estimated))
    q_native = basis(j)[0] if model == PRO else q_local
    q_anchor = pure_anchor_q[model] if model in PHYSICAL else sun.local_geometry(rt, decoder, theta, CFG.jacobian_step)[1]
    rows = []
    for i, (family, generator, dx, target, clipped) in enumerate(probes):
        df = rho1[i] - rho0
        dr = dx - df
        np.testing.assert_allclose(dr, (x1[i] - rho1[i]) - (raw - rho0), rtol=0, atol=1e-12)
        norm_x = np.linalg.norm(dx, axis=1)
        norm_f = np.linalg.norm(df, axis=1)
        dtheta = six_coordinates(changed[i]) - six_coordinates(estimated)
        err = np.nan if target is None else safe_ratio(np.linalg.norm(dtheta-target, axis=1),
                                                       np.linalg.norm(target, axis=1))
        local = sun.project(q_local, dr)
        normal_native = sun.project(q_native, dr)["normal_fraction"] if model == PRO else local["normal_fraction"]
        rows.append(reg.assign(
            model=model, seed=seed, probe=family, generator=generator, n_clipped_bands=clipped,
            response_gain=safe_ratio(norm_f, norm_x),
            alignment=safe_ratio(np.sum(dx * df, axis=1), norm_x * norm_f),
            residual_over_input=safe_ratio(np.linalg.norm(dr, axis=1), norm_x),
            normal_at_matched6=sun.project(q_anchor, dr)["normal_fraction"],
            normal_at_local6=local["normal_fraction"], normal_at_local_native=normal_native,
            local6_rank=rank, delta_state6_norm=np.linalg.norm(dtheta, axis=1), state6_relative_error=err))
    return rows


def summarize(rows):
    key = ["role", "probe", "generator", "model"]
    cols = ["response_gain", "alignment", "residual_over_input", "normal_at_matched6",
            "normal_at_local6", "normal_at_local_native", "delta_state6_norm", "state6_relative_error"]
    leaf = pd.concat(rows, ignore_index=True)
    if leaf.duplicated(["anchor_id", "model", "probe", "generator", "seed"]).any():
        raise ValueError("Duplicate closed-loop observation")
    if not np.isfinite(leaf[[c for c in cols if c != "state6_relative_error"]]).all().all():
        raise ValueError("Undefined closed-loop metrics")
    leaf.to_csv(OUT / "loop_by_leaf.csv.gz", index=False)
    per_seed = sun.by_split(leaf).groupby([*key, "seed"]).agg(
        n=("anchor_id", "size"), clipped_bands=("n_clipped_bands", "sum"),
        **{c: (c, "mean") for c in cols}).reset_index()
    per_seed.to_csv(OUT / "loop_by_seed.csv", index=False)
    summary = per_seed.groupby(key).agg(
        n_seeds=("seed", "count"), gain_min=("response_gain", "min"), gain_max=("response_gain", "max"),
        **{c: (c, "mean") for c in cols}).reset_index()
    summary.to_csv(OUT / "loop_summary.csv", index=False)
    return summary, len(leaf)


def compare_archive(summary):
    old = pd.read_csv(control.OUTPUT / "closed_loop_summary.csv")
    old["model"] = old.model_family.map(NAMES)
    old["generator"] = old.generator.replace(NAMES)
    new = summary.query("role == 'all'")
    pairs = old.merge(new, left_on=["family", "generator", "model"], right_on=["probe", "generator", "model"],
                      suffixes=("_archived", ""), validate="one_to_one")
    if len(pairs) != len(old):
        raise ValueError("Missing Exp36B closed-loop comparison")
    pairs["gain_change"] = pairs.response_gain - pairs.response_gain_archived
    pairs["normal_change_pp"] = 100 * (pairs.normal_at_local_native - pairs.residual_change_normal_fraction)
    pairs[["model", "probe", "generator", "response_gain", "response_gain_archived", "gain_change",
           "normal_at_local_native", "residual_change_normal_fraction", "normal_change_pp"]].to_csv(
        OUT / "loop_precision_check.csv", index=False)
    return float(pairs.gain_change.abs().max()), float(pairs.normal_change_pp.abs().max())


def main():
    rt = setup()
    observed, theta, reg, references, rho, probes, _ = inputs(rt)
    candidate, payload = candidate_inputs(observed, theta, probes)
    q0 = {name: sun.local_geometry(rt, references[name], theta, CFG.jacobian_step)[1] for name in PHYSICAL}
    rows, checkpoints = [], []
    for seed in SEEDS:
        for name in MODELS:
            encoder, decoder, info = load_system(rt, name, seed)
            if name in PHYSICAL:
                np.testing.assert_allclose(rt.decode(decoder, theta)[:, :2000], rho[name], atol=1e-7, rtol=0)
            rows.extend(audit_system(rt, name, seed, encoder, decoder, observed, theta, reg, candidate, payload, q0))
            checkpoints.append(info)
        print(f"Closed-loop responses complete for five systems, seed {seed}", flush=True)
    summary, n = summarize(rows)
    gain_delta, normal_delta = compare_archive(summary)
    control.write_json(OUT / "loop_manifest.json", dict(
        device="cpu", inference_dtype="float32", inputs_per_system=len(candidate), n_leaf_rows=n,
        checkpoints=checkpoints, largest_historical_gain_delta=gain_delta,
        largest_historical_normal_delta_pp=normal_delta, source="matched Exp36B spectra and archived operators"))
    print(f"Saved {n} closed-loop observations.", flush=True)


if __name__ == "__main__":
    main()
