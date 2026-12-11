"""Compare trained Sun decoders on the frozen Exp36B CABO states and probes."""

import argparse
import json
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
from experiment_supplement_decoder_comparison import SunBothDecoder, SunPlateDecoder, SunTranDecoder
from experiment_supplement_decoder_comparison.utils.data import load_comparison_data
from retrain_peng_5b_aligned_encoder import EXPECTED_SPLIT_SHA256


VARIANTS = {"Sun_Tran": SunTranDecoder, "Sun_Plate": SunPlateDecoder, "Sun_Both": SunBothDecoder}
REFERENCE = "Pure5B"
RUNS = HERE.parent / "cloud_joint_training" / "runs" / "formal"
RESULTS = HERE / "results"
TRAITS = control.SHARED_NAMES
CFG = control.Config()
SEEDS = control.SEEDS
ENERGY_COLUMNS = ["total_rms", "tangent_rms", "normal_rms", "tangent_fraction", "normal_fraction"]


class MixedReflectance(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, states):
        return self.decoder(states, mixed_only=True)


def load_anchors():
    old = control.OUTPUT
    manifest = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    files = ("common_anchor_payload.npz", "common_anchor_registry.csv", "fixed_j_summary.csv")
    for name in files:
        if control.sha256(old / name) != manifest["files"][name]:
            raise ValueError(f"Archived Exp36B input changed: {name}")
    registry = pd.read_csv(old / "common_anchor_registry.csv")
    with np.load(old / "common_anchor_payload.npz") as payload:
        observed, states = payload["observed"], payload["normalized_state"]
    if observed.shape != (96, 2001) or states.shape != (96, 8) or not registry.anchor_id.is_unique:
        raise ValueError("Unexpected Exp36B anchor payload")
    # Row indices refer to each CABO split separately. Verify spectra and traits
    # against the source split actually used to train the Sun checkpoints.
    train, validation, _, current_registry = load_comparison_data()
    for role, source in (("train", train), ("validation", validation)):
        mask = registry.role.eq(role)
        indices = registry.loc[mask, "source_row_index"].to_numpy()
        x, y = source["CABO"]
        np.testing.assert_array_equal(x[indices, 0].numpy(), observed[mask])
        current = y[indices].numpy().copy()
        current[:, 3] = 0
        np.testing.assert_array_equal(current, states[mask])
        ids = current_registry.query("domain == 'CABO' and role == @role").sample_id
        registry.loc[mask, "sample_id"] = ids.iloc[indices].to_numpy()
    return observed, states, registry, {name: manifest["files"][name] for name in files}


def load_sun(name, seed):
    path = RUNS / name / f"seed_{seed}" / "best.pt"
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    protocol = weights["protocol"]
    if (protocol["variant"], protocol["seed"], protocol["mode"], protocol["source_split_sha256"]) != (
        name, seed, "formal", EXPECTED_SPLIT_SHA256
    ):
        raise ValueError(f"Unexpected checkpoint protocol: {path}")
    decoder = VARIANTS[name]().eval()
    decoder.load_state_dict(weights["decoder_state_dict"], strict=True)
    record = dict(model=name, seed=seed, best_step=int(weights["step"]),
                  physics_weight=decoder.ratio_w.item(), code_sha256=protocol["code_sha256"],
                  path=path.relative_to(HERE.parent).as_posix(), file_sha256=control.sha256(path))
    return MixedReflectance(decoder).eval(), record


def common_vectors(runtime, references, observed, states):
    decoded = {name: runtime.decode(model, states).astype(np.float64) for name, model in references.items()}
    # Reuse the original generators, including both physical models' six positive controls.
    inputs = control.build_probes(runtime, references, states, decoded, CFG.state_probe_dose)
    fixed = {}
    for row in inputs:
        key = (row["family"], row["generator"])
        if key not in fixed:
            fixed[key] = np.empty((len(states), 2000), dtype=np.float64)
        fixed[key][row["anchor"]] = row["dx"]
    measured = observed[:, :2000].astype(np.float64)
    fixed["measured_shift_1nm", "observed"] = np.column_stack((measured[:, 0], measured[:, :-1])) - measured
    rho_5b = decoded["Peng5B"][:, :2000]
    fixed["reference_residual", REFERENCE] = measured - rho_5b
    return fixed, measured, rho_5b


def local_geometry(runtime, model, states, step):
    jac = control.shared_jacobian(runtime, model, states, step)
    if not np.isfinite(jac).all():
        raise ValueError("Non-finite Jacobian in the shared coordinates")
    left, singular, _ = np.linalg.svd(jac, full_matrices=False)
    retained = singular > CFG.rank_cutoff * np.maximum(singular[:, :1], control.EPS)
    return jac, left * retained[:, None, :], retained.sum(axis=1), singular


def project(basis, vector):
    coeff = np.einsum("awc,aw->ac", basis, vector)
    tangent = np.einsum("awc,ac->aw", basis, coeff)
    normal = vector - tangent
    energy = np.sum(vector**2, axis=1)
    tan_energy = np.sum(tangent**2, axis=1)
    normal_energy = np.sum(normal**2, axis=1)
    np.testing.assert_allclose(tan_energy + normal_energy, energy, rtol=1e-9, atol=1e-15)
    def fraction(part):
        return np.divide(part, energy, out=np.full_like(energy, np.nan), where=energy > control.EPS)
    bands = vector.shape[1]
    return dict(total_rms=np.sqrt(energy / bands), tangent_rms=np.sqrt(tan_energy / bands),
                normal_rms=np.sqrt(normal_energy / bands), tangent_fraction=fraction(tan_energy),
                normal_fraction=fraction(normal_energy))


def compare_jacobians(left, right):
    j1, q1, r1, _ = left
    j2, q2, r2, _ = right
    overlap = np.einsum("awi,awj->aij", q1, q2)
    median, largest, distance = [], [], []
    for cross, k1, k2 in zip(overlap, r1, r2):
        cosines = np.clip(np.linalg.svd(cross[:k1, :k2], compute_uv=False), 0, 1)
        angles = np.rad2deg(np.arccos(cosines))
        median.append(np.median(angles) if angles.size else np.nan)
        largest.append(np.max(angles) if angles.size else np.nan)
        distance.append(np.sqrt(max(0, 1 - 2 * np.sum(cosines**2) / max(k1 + k2, 1))))
    norm_product = np.linalg.norm(j1, axis=1) * np.linalg.norm(j2, axis=1)
    cosine = np.divide(np.sum(j1 * j2, axis=1), norm_product,
                       out=np.full_like(norm_product, np.nan), where=norm_product > control.EPS)
    return dict(median_angle_deg=median, max_angle_deg=largest, projector_distance=distance,
                **{f"cos_{name}": np.clip(cosine[:, i], -1, 1) for i, name in enumerate(TRAITS)})


def by_split(table):
    return pd.concat([table, table.assign(role="all")], ignore_index=True)


def residual_contributions(per_seed):
    crossed = per_seed.query("probe == 'sun_residual'").pivot(
        index=["role", "seed"], columns=["model", "generator"], values="tangent_fraction")
    own = per_seed.query("probe == 'own_residual'").pivot(
        index=["role", "seed"], columns="model", values="tangent_fraction")
    rows = []
    for name in VARIANTS:
        np.testing.assert_allclose(crossed[name, name], own.loc[crossed.index, name], atol=1e-12)
    for first, second in combinations(VARIANTS, 2):
        aa, ba = crossed[first, first], crossed[second, first]
        ab, bb = crossed[first, second], crossed[second, second]
        # Average the two orders of changing the projector and residual vector.
        geometry = 50 * ((aa - ba) + (ab - bb))
        residual = 50 * ((aa - ab) + (ba - bb))
        total = 100 * (aa - bb)
        np.testing.assert_allclose(geometry + residual, total, atol=1e-12)
        rows.append(pd.DataFrame(dict(geometry_pp=geometry, residual_vector_pp=residual,
                                      total_pp=total)).reset_index().assign(first=first, second=second))
    return pd.concat(rows, ignore_index=True)


def collect_model(name, seed, model, rho, geometry, runtime, states, registry,
                  measured, fixed, allocations, jacobians, sensitivity):
    jac, basis, rank, singular = geometry
    slopes = np.sqrt(np.mean(jac**2, axis=1))
    jacobians.append(registry.assign(model=name, seed=seed, rank=rank, s1=singular[:, 0],
                                     s6=singular[:, -1],
                                     **{f"jac_rms_{t}": slopes[:, i] for i, t in enumerate(TRAITS)}))
    vectors = {**fixed, ("own_residual", "self"): measured - rho}
    focus = {
        ("acq_shift_1nm", "common"), ("measured_shift_1nm", "observed"),
        ("reference_residual", REFERENCE), ("own_residual", "self")
    }
    half_basis = local_geometry(runtime, model, states, CFG.jacobian_step / 2)[1]
    for (probe, generator), vector in vectors.items():
        result = project(basis, vector)
        info = dict(model=name, seed=seed, probe=probe, generator=generator)
        allocations.append(registry.assign(**info, **result))
        if (probe, generator) in focus:
            half = project(half_basis, vector)["tangent_fraction"]
            sensitivity.append(registry.assign(**info, main=result["tangent_fraction"], half=half))


def summarize(allocations, pairs, sensitivity, output):
    keys = ["role", "probe", "generator"]
    rows = by_split(pd.concat(allocations, ignore_index=True))
    per_seed = (rows.groupby([*keys, "model", "seed"], sort=False)
                .agg(n_anchors=("anchor_id", "size"), n_defined=("tangent_fraction", "count"),
                     **{k: (k, "mean") for k in ENERGY_COLUMNS}).reset_index())
    per_seed.to_csv(output / "projection_by_seed.csv", index=False)
    residual_contributions(per_seed).to_csv(output / "residual_contributions_by_seed.csv", index=False)
    summary = (per_seed.groupby([*keys, "model"], sort=False)
               .agg(n_seeds=("seed", "size"), anchors_per_seed=("n_anchors", "first"),
                    tangent_seed_min=("tangent_fraction", "min"), tangent_seed_max=("tangent_fraction", "max"),
                    **{k: (k, "mean") for k in ENERGY_COLUMNS}).reset_index())
    summary.to_csv(output / "projection_summary.csv", index=False)
    wide = per_seed[per_seed.model.isin(VARIANTS)].pivot(
        index=[*keys, "seed"], columns="model", values="tangent_fraction")
    contrasts = []
    for first, second in combinations(VARIANTS, 2):
        gap = ((wide[first] - wide[second]) * 100).rename("gap").reset_index()
        group = gap.groupby(keys, sort=False).gap
        contrasts.append(group.agg(mean_pp="mean", min_pp="min", max_pp="max", n_seeds="count",
                                   n_positive=lambda v: (v > 0).sum()).reset_index()
                         .assign(first=first, second=second))
    pd.concat(contrasts).to_csv(output / "paired_contrasts.csv", index=False)

    # Each angle summarizes two subspaces at one leaf. Then take medians across
    # leaves within each seed; preserve the seed as the repeat for comparisons.
    metrics = ["median_angle_deg", "max_angle_deg", "projector_distance", *[f"cos_{t}" for t in TRAITS]]
    angles = (by_split(pairs).groupby(["role", "first", "second", "seed"], sort=False)[metrics]
              .median().reset_index())
    angles.to_csv(output / "jacobian_pairs_by_seed.csv", index=False)
    s = by_split(pd.concat(sensitivity, ignore_index=True))
    s["abs_delta_pp"] = 100 * (s.half - s.main).abs()
    checks = (s.groupby([*keys, "model", "seed"], sort=False)
              .agg(main_fraction=("main", "mean"), half_fraction=("half", "mean"),
                   mean_abs_leaf_change_pp=("abs_delta_pp", "mean")).reset_index())
    checks["mean_change_pp"] = 100 * (checks.half_fraction - checks.main_fraction)
    checks.to_csv(output / "step_sensitivity_by_seed.csv", index=False)
    return summary


def main(output, threads):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    runtime = control.exp35.FrozenRuntime(torch.device("cpu"), control.exp35.Config(
        use_amp=False, decoder_batch_size=32))
    observed, states, registry, archive_hashes = load_anchors()
    reference_models = control.instantiate_decoders(torch.device("cpu"))
    fixed, measured, rho_5b = common_vectors(runtime, reference_models, observed, states)
    model_5b = reference_models["Peng5B"]
    geometry_5b = local_geometry(runtime, model_5b, states, CFG.jacobian_step)
    allocations, jacobians, pairs, sensitivity, checkpoints = [], [], [], [], []
    collect_model(REFERENCE, 0, model_5b, rho_5b, geometry_5b, runtime, states, registry,
                  measured, fixed, allocations, jacobians, sensitivity)
    for seed in SEEDS:
        geometries = {REFERENCE: geometry_5b}
        residuals = {}
        for name in VARIANTS:
            model, entry = load_sun(name, seed)
            checkpoints.append(entry)
            geometry = local_geometry(runtime, model, states, CFG.jacobian_step)
            rho = runtime.decode(model, states)[:, :2000].astype(np.float64)
            collect_model(name, seed, model, rho, geometry, runtime, states, registry,
                          measured, fixed, allocations, jacobians, sensitivity)
            geometries[name] = geometry
            residuals[name] = measured - rho
            print(f"{name} seed {seed}: {len(states)} anchors", flush=True)
        for auditor in VARIANTS:
            for generator, vector in residuals.items():
                metrics = project(geometries[auditor][1], vector)
                allocations.append(registry.assign(model=auditor, seed=seed, probe="sun_residual",
                                                   generator=generator, **metrics))
        for first, second in combinations(geometries, 2):
            values = compare_jacobians(geometries[first], geometries[second])
            pairs.append(registry.assign(first=first, second=second, seed=seed, **values))
    if len({entry["code_sha256"] for entry in checkpoints}) != 1:
        raise ValueError("Checkpoint training source differs between runs")
    pairs = pd.concat(pairs, ignore_index=True)
    detail = pd.concat(allocations, ignore_index=True)
    detail.to_csv(output / "projection_by_anchor.csv.gz", index=False)
    pairs.to_csv(output / "jacobian_pairs_by_anchor.csv.gz", index=False)
    pd.concat(jacobians).to_csv(output / "jacobian_by_anchor.csv.gz", index=False)
    summary = summarize(allocations, pairs, sensitivity, output)
    old = pd.read_csv(control.OUTPUT / "fixed_j_summary.csv").query("audit_model == 'Peng5B'")
    new = summary.query("model == @REFERENCE and role == 'all'")
    match = old.merge(new, left_on=["family", "generator"], right_on=["probe", "generator"],
                      validate="one_to_one")
    if len(match) != len(old):
        raise ValueError("Missing archived reference probes")
    match["delta_pp"] = 100 * (match.tangent_fraction - match.shared_tangent_fraction)
    match[["probe", "generator", "shared_tangent_fraction", "tangent_fraction", "delta_pp"]].to_csv(
        output / "reference_reproduction.csv", index=False)
    np.testing.assert_allclose(match.tangent_fraction, match.shared_tangent_fraction, atol=0.002, rtol=0)
    control.write_json(output / "manifest.json", dict(
        anchors=len(states), role_counts=registry.role.value_counts().to_dict(), seeds=list(SEEDS),
        traits=list(TRAITS), wavelength_nm=[400, 2399], sample_spacing_nm=1,
        jacobian_step=CFG.jacobian_step, check_step=CFG.jacobian_step / 2,
        state_probe_dose=CFG.state_probe_dose, relative_svd_cutoff=CFG.rank_cutoff,
        source_split_sha256=EXPECTED_SPLIT_SHA256, exp36b_files=archive_hashes,
        checkpoints=checkpoints, projection_rows=len(detail), geometry_pairs=len(pairs),
        reference_max_abs_change_pp=float(match.delta_pp.abs().max()),
        runtime=dict(device="cpu", threads=threads, forward="float32", svd="float64",
                     python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__)))
    print(f"Saved {len(detail)} projections and {len(pairs)} Jacobian pairs to {output.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    main(args.output, args.threads)
