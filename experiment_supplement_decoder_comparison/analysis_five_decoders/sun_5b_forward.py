"""Decompose each trained Sun forward correction in a single explicit 5B tangent space."""

import json

import numpy as np
import pandas as pd
import torch

from closed_loop import load_system
from fixed_geometry import CFG, FIVE, OUT, SEEDS, control, sun
from retrain_peng_5b_aligned_encoder import Decoder
from sun_5b_real_residuals import DEST


def compare_fixed_states():
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    rt = control.exp35.FrozenRuntime(torch.device("cpu"), control.exp35.Config(use_amp=False, decoder_batch_size=32))
    obs, theta, reg, _ = sun.load_anchors()
    observations = obs[:, :2000].astype(np.float64)
    physics = Decoder().eval()
    rho5 = rt.decode(physics, theta)[:, :2000].astype(np.float64)
    basis = sun.local_geometry(rt, physics, theta, CFG.jacobian_step)[1]
    old = sun.project(basis, observations-rho5)
    target = {trait: control.shared_target(theta, i, CFG.state_probe_dose) for i, trait in enumerate(sun.TRAITS)}
    ref_delta = {trait: rt.decode(physics, states)[:, :2000].astype(np.float64)-rho5 for trait, states in target.items()}
    prior = json.loads((OUT / "loop_manifest.json").read_text(encoding="utf-8"))
    weights = {(x["model"], x["seed"]): x["file_sha256"] for x in prior["checkpoints"]}
    perturb = pd.read_csv(OUT / "fixed_by_leaf.csv.gz")
    perturb = perturb[perturb.chart.eq("shared6") & perturb.generator.eq(FIVE) & perturb.probe.str.startswith("state_")]
    forward = perturb.set_index(["model", "seed", "probe", "anchor_id"]).tangent_fraction.sort_index()
    corrections, directions = [], []
    for seed in SEEDS:
        for name in sun.VARIANTS:
            model, entry = sun.load_sun(name, seed)
            if entry["file_sha256"] != weights[name, seed]:
                raise ValueError(f"Checkpoint mismatch for {name} seed {seed}")
            rho = rt.decode(model, theta)[:, :2000].astype(np.float64)
            change = sun.project(basis, rho-rho5)
            new = sun.project(basis, observations-rho)
            row = reg.assign(model=name, seed=seed, correction_rms=change["total_rms"],
                             correction_tangent_fraction=change["tangent_fraction"])
            for kind, metric in (("total","total_rms"), ("tangent","tangent_rms"), ("normal","normal_rms")):
                row[f"baseline_{kind}_mse"] = old[metric]**2
                row[f"sun_{kind}_mse"] = new[metric]**2
                row[f"{kind}_mse_reduction"] = old[metric]**2 - new[metric]**2
            np.testing.assert_allclose(row.total_mse_reduction, row.tangent_mse_reduction+row.normal_mse_reduction,
                                       rtol=1e-8, atol=1e-15)
            corrections.append(row)
            for trait, states in target.items():
                dx = rt.decode(model, states)[:, :2000].astype(np.float64) - rho
                ref = ref_delta[trait]
                norm, ref_norm = np.linalg.norm(dx, axis=1), np.linalg.norm(ref, axis=1)
                if np.any(np.minimum(norm, ref_norm) <= 1e-12):
                    raise ValueError(f"Undefined perturbation in {name} {trait}")
                baseline_in_sun = forward.loc[(name, seed, "state_"+trait)].reindex(reg.anchor_id)
                if baseline_in_sun.isna().any():
                    raise ValueError("Unmatched forward probe")
                directions.append(reg.assign(
                    model=name, seed=seed, trait=trait,
                    sun_probe_in_5b=sun.project(basis, dx)["tangent_fraction"],
                    fiveb_probe_in_sun=baseline_in_sun.to_numpy(),
                    signed_cosine=np.sum(dx*ref, axis=1)/(norm*ref_norm), amplitude_ratio=norm/ref_norm))
        print(f"Decomposed forward corrections for seed {seed}", flush=True)
    leaf = pd.concat(corrections, ignore_index=True)
    leaf.to_csv(DEST / "forward_correction_by_leaf.csv.gz", index=False)
    cols = ["correction_rms","correction_tangent_fraction","baseline_total_mse","sun_total_mse",
            "total_mse_reduction","tangent_mse_reduction","normal_mse_reduction"]
    by_seed = sun.by_split(leaf).groupby(["role","model","seed"])[cols].mean().reset_index()
    for kind in ("total","tangent","normal"):
        by_seed[f"{kind}_reduction_pp"] = 100*by_seed[f"{kind}_mse_reduction"]/by_seed.baseline_total_mse
    by_seed.to_csv(DEST / "forward_correction_by_seed.csv", index=False)
    by_seed.groupby(["role","model"]).agg(
        correction_rms=("correction_rms","mean"), correction_tangent_fraction=("correction_tangent_fraction","mean"),
        baseline_mse=("baseline_total_mse","mean"), sun_mse=("sun_total_mse","mean"),
        total_reduction_pct=("total_reduction_pp","mean"), tangent_contribution_pp=("tangent_reduction_pp","mean"),
        normal_contribution_pp=("normal_reduction_pp","mean"), improved_seeds=("total_reduction_pp",lambda x:(x>0).sum())
    ).reset_index().to_csv(DEST / "forward_correction_summary.csv", index=False)
    direction = pd.concat(directions, ignore_index=True)
    direction.to_csv(DEST / "trait_response_by_leaf.csv.gz", index=False)
    summary = sun.by_split(direction).groupby(["role","model","trait","seed"]).agg(
        sun_probe_in_5b=("sun_probe_in_5b","mean"), fiveb_probe_in_sun=("fiveb_probe_in_sun","mean"),
        signed_cosine_median=("signed_cosine","median"), amplitude_ratio_median=("amplitude_ratio","median"))
    summary.to_csv(DEST / "trait_response_by_seed.csv")
    summary.groupby(level=["role","model","trait"]).mean().to_csv(DEST / "trait_response_summary.csv")


def compare_fitted_states():
    """Cross encoders and decoders without refitting, using the same CABO leaves as the forward test."""
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rt = control.exp35.FrozenRuntime(torch.device("cpu"), control.exp35.Config(
        use_amp=False,encoder_batch_size=32,decoder_batch_size=32))
    observed, theta, reg, _ = sun.load_anchors()
    measured = observed[:,:2000].astype(np.float64)
    spectra = torch.from_numpy(observed[:,None,:])
    prior = json.loads((OUT/"loop_manifest.json").read_text(encoding="utf-8"))
    weights = {(x["model"],x["seed"]): x["file_sha256"] for x in prior["checkpoints"]}

    def loss(decoder,states):
        prediction = rt.decode(decoder,states)[:,:2000].astype(np.float64)
        return np.mean((measured-prediction)**2,axis=1)

    rows = []
    for seed in SEEDS:
        enc5, dec5, ck5 = load_system(rt,FIVE,seed)
        if ck5["file_sha256"] != weights[FIVE,seed]:
            raise ValueError(f"Unexpected 5B weights for seed {seed}")
        state5 = np.clip(rt.encode(enc5,spectra),0,1)
        baseline = loss(dec5,state5)
        fixed5 = loss(dec5,theta)
        for name in sun.VARIANTS:
            encoder, decoder, entry = load_system(rt,name,seed)
            if entry["file_sha256"] != weights[name,seed]:
                raise ValueError(f"Unexpected {name} weights for seed {seed}")
            state = np.clip(rt.encode(encoder,spectra),0,1)
            rows.append(reg.assign(model=name,seed=seed,registered_5b=fixed5,registered_sun=loss(decoder,theta),
                                   encoder5_decoder5=baseline,encoder5_decoder_sun=loss(decoder,state5),
                                   encoder_sun_decoder5=loss(dec5,state),encoder_sun_decoder_sun=loss(decoder,state)))
    data = pd.concat(rows,ignore_index=True)
    check = pd.read_csv(DEST/"forward_correction_by_leaf.csv.gz")
    keys = ["model","seed","anchor_id"]
    ordered = data.set_index(keys).loc[check.set_index(keys).index]
    np.testing.assert_allclose(ordered.registered_5b,check.baseline_total_mse,rtol=2e-4,atol=1e-8)
    np.testing.assert_allclose(ordered.registered_sun,check.sun_total_mse,rtol=2e-4,atol=1e-8)
    data.to_csv(DEST/"encoder_swap_by_leaf.csv.gz",index=False)
    cols = ["registered_5b","registered_sun","encoder5_decoder5","encoder5_decoder_sun",
            "encoder_sun_decoder5","encoder_sun_decoder_sun"]
    summary = sun.by_split(data).groupby(["role","model","seed"])[cols].mean()
    base, swap_f, swap_e, both = [summary[col] for col in cols[2:]]
    summary["registered_gain_pct"] = 100*(summary.registered_5b-summary.registered_sun)/summary.registered_5b
    summary["fitted_gain_pct"] = 100*(base-both)/base
    summary["decoder_contribution_pp"] = 50*((base-swap_f)+(swap_e-both))/base
    summary["encoder_contribution_pp"] = 50*((base-swap_e)+(swap_f-both))/base
    np.testing.assert_allclose(summary.fitted_gain_pct,summary.decoder_contribution_pp+summary.encoder_contribution_pp,
                               rtol=1e-10,atol=1e-10)
    summary.to_csv(DEST/"encoder_swap_by_seed.csv")
    summary.groupby(level=["role","model"]).mean().to_csv(DEST/"encoder_swap_summary.csv")


if __name__ == "__main__":
    compare_fixed_states()
    compare_fitted_states()
