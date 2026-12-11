"""Run the frozen Exp36C residual audit on four six-trait decoder systems."""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from closed_loop import load_system
from fixed_geometry import FIVE, OUT, SEEDS, sun
import exp36c_shared_geometry_real_residual_audit as audit


MODELS = (FIVE, *sun.VARIANTS)
DEST = OUT / "sun_vs_5b"
CFG = audit.Config(use_amp=False, encoder_batch_size=128, decoder_batch_size=32)
PRED_TRAITS = ("Cab", "Car", "Cw")
SCHEMA = "sun_5b_frozen_shared6_v1"


def datasets():
    train, validation, _, _ = sun.load_comparison_data()
    source, targets = audit.load_exp31_registries()
    for name in validation:
        if not torch.equal(validation[name][0], source[name][0]):
            raise ValueError(f"Different validation spectra for {name}")
    calibration, cr = audit.exp35.select_balanced_calibration(train, CFG.calibration_per_source, CFG.calibration_seed)
    evaluation, er = audit.select_evaluation(source, targets, CFG.evaluation_per_domain)
    archived = json.loads((audit.OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    for file, registry in (("calibration_registry.csv", cr), ("evaluation_registry.csv", er)):
        path = audit.OUTPUT / file
        if audit.sha256(path) != archived["files"][file]:
            raise ValueError(f"Archived registry changed: {file}")
        expected = pd.read_csv(path, dtype={"sample_id": str})
        pd.testing.assert_frame_equal(registry.reset_index(drop=True), expected, check_dtype=False)
    if len(cr) != 640 or er.role.value_counts().to_dict() != {"external_test": 896, "source_validation": 503}:
        raise ValueError("Unexpected calibration or evaluation cohort size")
    return calibration, evaluation, er


def components(rt, decoder, base, scale, raw_diagnostics):
    # Keep only a small Jacobian batch resident. Both projections use the same actual forward differences.
    items = {k: [] for k in (*audit.COMPONENTS, "rank")}
    raw = {k: [] for k in ("reflectance_rms", "reflectance_normal_rms", "reflectance_normal_fraction")}
    for start in range(0, len(base["state"]), 128):
        part = slice(start, start + 128)
        theta = base["state"][part]
        native = rt.jacobian(decoder, theta)[:, :2000]
        jac = audit.shared6_jacobian(native, theta)
        residual = np.asarray(base["residual"][part, :2000], dtype=np.float64)
        rw = residual / scale
        tangent, normal, rank = audit.project_components(jac / scale[None, :, None], rw, CFG.svd_relative_cutoff)
        np.testing.assert_allclose(np.sum(tangent**2 + normal**2, axis=1), np.sum(rw**2, axis=1), rtol=1e-9)
        for key, val in (("residual", rw), ("tangent", tangent), ("normal", normal), ("rank", rank)):
            items[key].append(val)
        if raw_diagnostics:
            _, unscaled_normal, _ = audit.project_components(jac, residual, CFG.svd_relative_cutoff)
            power = np.mean(residual**2, axis=1)
            normal_power = np.mean(unscaled_normal**2, axis=1)
            raw["reflectance_rms"].append(np.sqrt(power))
            raw["reflectance_normal_rms"].append(np.sqrt(normal_power))
            raw["reflectance_normal_fraction"].append(normal_power / np.maximum(power, audit.EPS))
    result = {key: np.concatenate(parts) for key, parts in items.items()}
    return result, {key: np.concatenate(parts) for key, parts in raw.items() if parts}


def component_indices(scores, ref):
    point = np.column_stack([scores[k] for k in audit.POINT_FEATURES])
    dist = np.column_stack([scores[k] for k in audit.DIST_FEATURES])
    point_z = (point-ref["point_center"]) / ref["point_scale"]
    dist_z = (dist-ref["dist_center"]) / ref["dist_scale"]
    conditional = dist_z - ref["model"].predict(point_z)
    return {f"{key}_conditional_index": np.sqrt(np.mean(conditional[:, 3*i:3*i+3]**2, axis=1))
            for i, key in enumerate(audit.COMPONENTS)}


def score_seed(rt, name, seed, calibration, evaluation, registry, expected_hash):
    folder = DEST / "seeds" / name / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    rows_path, ref_path, record = folder / "audit.csv.gz", folder / "reference.npz", folder / "complete.json"
    if record.exists():
        meta = json.loads(record.read_text(encoding="utf-8"))
        if (meta["schema"] == SCHEMA and meta["checkpoint_sha256"] == expected_hash
                and meta["rows_sha256"] == audit.sha256(rows_path) and meta["reference_sha256"] == audit.sha256(ref_path)):
            return
        raise ValueError(f"Cache metadata mismatch for {name} {seed}")

    encoder, decoder, checkpoint = load_system(rt, name, seed)
    if checkpoint["file_sha256"] != expected_hash:
        raise ValueError(f"Different model weights for {name} {seed}")
    base = rt.base(encoder, decoder, calibration)
    scale = audit.exp35.robust_wavelength_scale(base["residual"])
    cal, _ = components(rt, decoder, base, scale, raw_diagnostics=False)
    dist = audit.exp35.fit_distribution(cal)
    ref = audit.fit_conditional_reference(audit.flatten_scores(cal, dist), CFG.conditional_alpha)
    audit.save_reference(ref_path, scale, dist, ref)
    del cal, base

    base = rt.base(encoder, decoder, evaluation)
    comp, raw = components(rt, decoder, base, scale, raw_diagnostics=True)
    scores = audit.flatten_scores(comp, dist)
    ix = audit.audit_indices(scores, ref)
    channels = component_indices(scores, ref)
    np.testing.assert_allclose(np.mean(np.stack(list(channels.values()))**2, axis=0),
                               ix["conditional_distribution_index"]**2, rtol=1e-9)
    predictions = {f"pred_{t}": base["state"][:, i] for t, i in zip(PRED_TRAITS, (1, 2, 5))}
    df = registry.assign(model_family=name, seed=seed, geometry="shared6", **scores, **ix, **channels, **raw, **predictions)
    if not np.isfinite(df.select_dtypes(include="number")).all().all():
        raise ValueError(f"Nonfinite audit field in {name} {seed}")
    df.to_csv(rows_path, index=False)
    audit.write_json(record, dict(schema=SCHEMA, model=name, seed=int(seed), rows=len(df),
                                  checkpoint_sha256=expected_hash, rows_sha256=audit.sha256(rows_path),
                                  reference_sha256=audit.sha256(ref_path), calibration_rows=len(calibration)))
    print(f"Completed {name} seed {seed} on {len(df)} spectra", flush=True)


def main(names, threads, seeds):
    torch.set_num_threads(threads)
    rt = audit.exp35.FrozenRuntime(torch.device("cpu"), audit.exp35.Config(
        use_amp=False, encoder_batch_size=CFG.encoder_batch_size, decoder_batch_size=CFG.decoder_batch_size,
        jacobian_step=CFG.jacobian_step, svd_relative_cutoff=CFG.svd_relative_cutoff))
    cal, ev, reg = datasets()
    manifest = json.loads((OUT / "loop_manifest.json").read_text(encoding="utf-8"))
    hashes = {(entry["model"], entry["seed"]): entry["file_sha256"] for entry in manifest["checkpoints"]}
    for seed in seeds:
        for name in names:
            score_seed(rt, name, seed, cal, ev, reg, hashes[name, seed])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    main(args.models, args.threads, args.seeds)
