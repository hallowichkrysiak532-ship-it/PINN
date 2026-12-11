"""Five-decoder comparison at identical archived CABO states and spectral probes."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))

import exp36b_cross_decoder_geometry_control as control
from exp36c_shared_geometry_real_residual_audit import shared6_jacobian
from experiment_supplement_decoder_comparison.analysis_shared_geometry import compare as sun


PRO, FIVE = "PROSPECT-PRO", "PROSPECT-5B"
NAMES = {"PengPRO": PRO, "Peng5B": FIVE, "Pure5B": FIVE}
PHYSICAL = (PRO, FIVE)
MODELS = (*PHYSICAL, *sun.VARIANTS)
CFG = sun.CFG
SEEDS = sun.SEEDS
OUT = HERE / "results"


def setup():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    config = control.exp35.Config(use_amp=False, encoder_batch_size=32, decoder_batch_size=32,
                                  jacobian_step=CFG.jacobian_step, svd_relative_cutoff=CFG.rank_cutoff)
    return control.exp35.FrozenRuntime(torch.device("cpu"), config)


def inputs(rt):
    observed, theta, registry, hashes = sun.load_anchors()
    original = control.instantiate_decoders(torch.device("cpu"))
    raw, measured, rho5 = sun.common_vectors(rt, original, observed, theta)
    spectra = {FIVE: rho5, PRO: rt.decode(original["PengPRO"], theta)[:, :2000].astype(np.float64)}
    probes = {(family, NAMES.get(gen, gen)): value for (family, gen), value in raw.items()
              if family != "reference_residual"}
    probes["reference_residual", "physical_midpoint"] = measured - (spectra[PRO] + rho5) / 2
    refs = {NAMES[key]: val for key, val in original.items()}
    return observed, theta, registry, refs, spectra, probes, hashes


def basis(jac):
    u, s, _ = np.linalg.svd(jac, full_matrices=False)
    keep = s > CFG.rank_cutoff * np.maximum(s[:, :1], control.EPS)
    return u * keep[:, None, :], keep.sum(axis=1)


def native_jac(rt, model, theta):
    jac = rt.jacobian(model, theta)[:, :2000].astype(np.float64)
    if not np.isfinite(jac).all():
        raise ValueError("Nonfinite native derivative")
    return jac


def projected(reg, audit, seed, chart, probe, generator, q, rank, v):
    return reg.assign(model=audit, seed=seed, chart=chart, probe=probe, generator=generator,
                      rank=rank, **sun.project(q, v))


def chart_controls(rt, refs, theta, reg, probes, named):
    native = native_jac(rt, refs[PRO], theta)
    six = shared6_jacobian(native, theta)
    anth = native[:, :, 3:4]
    # Change protein and CBC by equal and opposite dry mass, keeping total Cm fixed.
    composition = native[:, :, 6:7] - (0.005 / 0.05) * native[:, :, 7:8]
    q8, rank8 = basis(native)
    charts = {
        "named_direct": named[PRO][1], "named_nested": basis(six)[0],
        "plus_anth": basis(np.concatenate((six, anth), axis=2))[0],
        "plus_composition": basis(np.concatenate((six, composition), axis=2))[0],
        "full8": q8, "top6": q8[:, :, :6],
    }
    for key, q in charts.items():
        expected = 8 if key == "full8" else 7 if key.startswith("plus") else 6
        if not np.all(np.count_nonzero(np.sum(q*q, axis=1) > 0.5, axis=1) == expected):
            raise ValueError(f"Unexpected PRO rank in {key}")
    rows = []
    for (family, gen), v in probes.items():
        fractions = {key: sun.project(q, v)["tangent_fraction"] for key, q in charts.items()}
        z, a, c, full = (fractions[k] for k in ("named_nested", "plus_anth", "plus_composition", "full8"))
        anth_pp = 50 * ((a-z) + (full-c))
        composition_pp = 50 * ((c-z) + (full-a))
        np.testing.assert_allclose(anth_pp + composition_pp, 100*(full-z), atol=1e-11)
        if np.min([a-z, c-z, full-a, full-c]) < -1e-9:
            raise ValueError("Nested PRO projector lost energy when adding a direction")
        rows.append(reg.assign(probe=family, generator=gen, **fractions,
                               anth_pp=anth_pp, composition_pp=composition_pp))
    rows = pd.concat(rows, ignore_index=True)
    rows.to_csv(OUT / "pro_directions_by_leaf.csv.gz", index=False)
    summary = sun.by_split(rows).groupby(["role", "probe", "generator"])[
        [*charts, "anth_pp", "composition_pp"]].mean().reset_index()
    summary.to_csv(OUT / "pro_directions.csv", index=False)
    return q8, rank8


def summarize_fixed(rows, pairs):
    group = ["role", "model", "chart", "probe", "generator"]
    leaf = pd.concat(rows, ignore_index=True)
    leaf.to_csv(OUT / "fixed_by_leaf.csv.gz", index=False)
    if leaf.duplicated(["anchor_id", *group[1:], "seed"]).any():
        raise ValueError("Duplicate leaf for a fixed projector and vector")
    per_seed = sun.by_split(leaf).groupby([*group, "seed"]).agg(
        n=("anchor_id", "size"), rank_min=("rank", "min"), rank_max=("rank", "max"),
        **{col: (col, "mean") for col in sun.ENERGY_COLUMNS}).reset_index()
    per_seed.to_csv(OUT / "fixed_by_seed.csv", index=False)
    summary = per_seed.groupby(group).agg(
        n_repeats=("seed", "count"), leaves_per_repeat=("n", "first"),
        rank_min=("rank_min", "min"), rank_max=("rank_max", "max"),
        min_seed_fraction=("tangent_fraction", "min"), max_seed_fraction=("tangent_fraction", "max"),
        **{col: (col, "mean") for col in sun.ENERGY_COLUMNS}).reset_index()
    summary.to_csv(OUT / "fixed_summary.csv", index=False)
    p = pd.concat(pairs, ignore_index=True)
    p.to_csv(OUT / "pairs_by_leaf.csv.gz", index=False)
    metrics = ["max_angle_deg", "median_angle_deg", "projector_distance", *[f"cos_{t}" for t in sun.TRAITS]]
    by_seed = sun.by_split(p).groupby(["role", "first", "second", "seed"])[metrics].median().reset_index()
    by_seed.to_csv(OUT / "pairs_by_seed.csv", index=False)
    by_seed.groupby(["role", "first", "second"]).agg(
        n_repeats=("seed", "count"), min_seed_angle=("max_angle_deg", "min"),
        max_seed_angle=("max_angle_deg", "max"), **{k: (k, "median") for k in metrics}
    ).reset_index().to_csv(OUT / "pair_summary.csv", index=False)
    return summary, len(leaf), len(p)


def reproduce(summary):
    old = pd.read_csv(control.OUTPUT / "fixed_j_summary.csv")
    old["model"] = old.audit_model.map(NAMES)
    old["generator"] = old.generator.replace(NAMES)
    new = summary[summary.role.eq("all")]
    rows = []
    for chart, col in (("shared6", "shared_tangent_fraction"), ("native8", "native_tangent_fraction")):
        previous = old if chart == "shared6" else old[old.model.eq(PRO)]
        check = previous.merge(new[new.chart.eq(chart)], left_on=["model", "family", "generator"],
                               right_on=["model", "probe", "generator"], validate="one_to_one")
        if len(check) != len(previous):
            raise ValueError("Missing historical Exp36B probe")
        rows.append(check.assign(delta_pp=100*(check.tangent_fraction - check[col]))[
            ["model", "chart", "probe", "generator", "delta_pp"]])
    previous = pd.read_csv(sun.RESULTS / "projection_summary.csv").query("role == 'all'")
    previous = previous[previous.model.isin(sun.VARIANTS) & previous.probe.str.startswith(("acq_", "state_", "measured_"))]
    previous["generator"] = previous.generator.replace(NAMES)
    check = previous.merge(new[new.chart.eq("shared6")], on=["model", "probe", "generator"],
                           suffixes=("_old", ""), validate="one_to_one")
    if len(check) != len(previous):
        raise ValueError("Missing three-Sun control probe")
    rows.append(check.assign(delta_pp=100*(check.tangent_fraction - check.tangent_fraction_old))[
        ["model", "chart", "probe", "generator", "delta_pp"]])
    verification = pd.concat(rows, ignore_index=True)
    verification.to_csv(OUT / "fixed_reproduction.csv", index=False)
    maximum = float(verification.delta_pp.abs().max())
    if maximum > 0.1:
        raise ValueError(f"Reference projection drift of {maximum:.4f} percentage points")
    return maximum


def main():
    rt = setup()
    observed, theta, reg, refs, reference_spectra, probes, hashes = inputs(rt)
    measured = observed[:, :2000].astype(np.float64)
    pure = {k: sun.local_geometry(rt, refs[k], theta, CFG.jacobian_step) for k in PHYSICAL}
    pro8, rank8 = chart_controls(rt, refs, theta, reg, probes, pure)
    rows, pairs, weights = [], [], []
    for seed in SEEDS:
        geo, spectra = dict(pure), dict(reference_spectra)
        for name in sun.VARIANTS:
            model, entry = sun.load_sun(name, seed)
            weights.append(entry)
            spectra[name] = rt.decode(model, theta)[:, :2000].astype(np.float64)
            geo[name] = sun.local_geometry(rt, model, theta, CFG.jacobian_step)
        for first, second in combinations(MODELS, 2):
            deterministic = first in PHYSICAL and second in PHYSICAL
            if not deterministic or seed == SEEDS[0]:
                pairs.append(reg.assign(first=first, second=second, seed=0 if deterministic else seed,
                                        **sun.compare_jacobians(geo[first], geo[second])))
        for name in MODELS:
            charts = {"shared6": (geo[name][1], geo[name][2])}
            if name == PRO:
                charts["native8"] = (pro8, rank8)
            for chart, (q, rank) in charts.items():
                if name not in PHYSICAL or seed == SEEDS[0]:
                    for (family, gen), v in probes.items():
                        rows.append(projected(reg, name, 0 if name in PHYSICAL else seed,
                                              chart, family, gen, q, rank, v))
                for gen, rho in spectra.items():
                    deterministic = name in PHYSICAL and gen in PHYSICAL
                    if not deterministic or seed == SEEDS[0]:
                        rows.append(projected(reg, name, 0 if deterministic else seed,
                                              chart, "leaf_residual", gen, q, rank, measured-rho))
        print(f"Fixed-state projections complete for seed {seed}", flush=True)
    summary, n, n_pairs = summarize_fixed(rows, pairs)
    max_diff = reproduce(summary)
    control.write_json(OUT / "fixed_manifest.json", dict(
        models=list(MODELS), seeds=list(SEEDS), deterministic_seed_marker=0, sample_counts=reg.role.value_counts().to_dict(),
        raw_wavelength_nm=[400,2399], wavelength_interval_nm=1, step=CFG.jacobian_step, svd_cutoff=CFG.rank_cutoff,
        charts=list(sun.TRAITS), state_dose=CFG.state_probe_dose, archive_hashes=hashes, sun_weights=weights,
        cpu_threads=torch.get_num_threads(), torch=str(torch.__version__), numpy=np.__version__,
        n_leaf_projections=n, n_leaf_pairs=n_pairs, reproduction_max_abs_pp=max_diff))
    print(f"Saved {n} projections, {n_pairs} pairs. Reference max change {max_diff:.6f} pp.", flush=True)


if __name__ == "__main__":
    main()
