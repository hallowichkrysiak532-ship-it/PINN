"""Evaluate the 25 frozen spectral encoders against available leaf-trait labels."""

import json

import numpy as np
import pandas as pd
import torch

from closed_loop import load_system
from fixed_geometry import MODELS, OUT, PHYSICAL, PRO, SEEDS, control, sun
from experiment_supplement_decoder_comparison.utils import load_comparison_data
from retrain_peng_5b_aligned_encoder import TRAITS, X_MAX, X_MIN, spectrum_keys
from source_encoder_physical_fidelity_stage2 import load_exp31_registries
from source_encoder_scorecard_error_linkage import load_target_labels


RESULTS = OUT / "trait_accuracy"
PRIMARY = ("Cab", "Car", "Cw")
SCALE = X_MAX - X_MIN


def evaluation_data():
    train, validation, _, _ = load_comparison_data()
    prior_validation, external = load_exp31_registries()
    truth = load_target_labels()
    cohorts = {}
    for name, (x, y) in validation.items():
        np.testing.assert_array_equal(prior_validation[name][0].numpy(), x.numpy())
        np.testing.assert_array_equal(prior_validation[name][1].numpy(), y.numpy())
        cohorts["source_validation", name] = (x, y.numpy())
    seen = set()
    for x, _ in list(train.values()) + list(validation.values()):
        seen.update(spectrum_keys(x[:, 0].numpy()))
    overlap = {}
    for name, (x, ids) in external.items():
        labels, label_ids = truth[name]
        ix = pd.Index(label_ids)
        if not ix.is_unique or not pd.Index(ids).is_unique or set(ids) != set(label_ids):
            raise ValueError(f"External sample IDs do not match in {name}")
        order = ix.get_indexer(ids)
        keep = np.array([k not in seen for k in spectrum_keys(x[:, 0].numpy())])
        overlap[name] = int((~keep).sum())
        cohorts["external", name] = (x[keep], labels.numpy()[order][keep])
    old = pd.read_csv(control.OUTPUT / "common_anchor_registry.csv").query("role == 'validation'")
    indices = old.source_row_index.to_numpy()
    with np.load(control.OUTPUT / "common_anchor_payload.npz") as anchors:
        np.testing.assert_array_equal(validation["CABO"][0][indices, 0].numpy(),
                                      anchors["observed"][old.index.to_numpy()])
    return cohorts, overlap, indices


def domain_metrics(model, seed, role, domain, truth, pred):
    rows = []
    for i, trait in enumerate(TRAITS):
        valid = np.isfinite(truth[:, i])
        y = truth[valid, i].astype(np.float64)
        if not y.size:
            continue
        error = pred[valid, i].astype(np.float64) - y
        mse = np.mean(np.square(error))
        variance = np.var(y)
        rows.append(dict(role=role, domain=domain, model=model, seed=seed, trait=trait, n=len(y),
                         unique_labels=len(np.unique(y)), mse=mse, rmse_physical=np.sqrt(mse)*SCALE[i],
                         mae_physical=np.mean(np.abs(error))*SCALE[i], r2=1-mse/variance if variance>0 else np.nan))
    return rows


def validation_reference():
    rows = []
    for name in MODELS:
        for seed in SEEDS:
            if name in PHYSICAL:
                root = control.exp35.PENG_ROOT if name == PRO else control.exp35.FIVEB_ROOT
                path = root / f"seed_{seed}/best_validation_metrics.csv"
            else:
                path = sun.RUNS / name / f"seed_{seed}/best_validation.csv"
            table = pd.read_csv(path).rename(columns={"mse_normalized": "mse"})
            rows.append(table.assign(model=name, seed=seed)[["model", "seed", "domain", "trait", "n", "mse"]])
    return pd.concat(rows, ignore_index=True)


def summarize(detail):
    keys = ["model", "seed", "domain", "trait", "n"]
    reference = validation_reference()
    source = detail.query("role == 'source_validation'")
    check = source.merge(reference, on=keys, validate="one_to_one", suffixes=("", "_archived"))
    if len(check) != len(source) or len(check) != len(reference):
        raise ValueError("Mismatch with archived validation domain/trait samples")
    check = check[check.trait.isin(PRIMARY)].groupby(["model", "seed"])[["mse", "mse_archived"]].mean()
    check["difference"] = check.mse - check.mse_archived
    check.to_csv(RESULTS / "source_reproduction.csv")
    primary = detail[detail.trait.isin(PRIMARY)]
    per_seed = primary.groupby(["role", "model", "seed"]).agg(
        domain_trait_pairs=("trait", "size"), macro_mse=("mse", "mean"))
    trait_seeds = detail.groupby(["role", "model", "seed", "trait"]).agg(
        labels=("n", "sum"), domains=("domain", "size"), mse=("mse", "mean"),
        mean_mae_physical=("mae_physical", "mean")).reset_index()
    tm = trait_seeds[trait_seeds.trait.isin(PRIMARY)]
    per_seed["equal_trait_mse"] = tm.groupby(["role", "model", "seed"]).mse.mean()
    all_traits = trait_seeds.groupby(["role", "model", "seed"])
    per_seed["equal_all_available_traits_mse"] = all_traits.mse.mean()
    per_seed["available_outputs"] = all_traits.trait.size()
    per_seed.to_csv(RESULTS / "scores_by_seed.csv")
    by_model = per_seed.groupby(["role", "model"]).agg(
        macro_mse=("macro_mse", "mean"), seed_sd=("macro_mse", "std"),
        min_seed=("macro_mse", "min"), max_seed=("macro_mse", "max"),
        equal_trait_mse=("equal_trait_mse", "mean"),
        equal_all_available_traits_mse=("equal_all_available_traits_mse", "mean"),
        available_outputs=("available_outputs", "first")).reset_index()
    by_model["rank"] = by_model.groupby("role").macro_mse.rank()
    by_model.to_csv(RESULTS / "scores_by_model.csv", index=False)
    by_trait = trait_seeds.groupby(["role", "trait", "model"]).agg(
        labels=("labels", "first"), domains=("domains", "first"), mse=("mse", "mean"),
        mae_physical=("mean_mae_physical", "mean")).reset_index()
    by_trait["rmse_physical"] = np.sqrt(by_trait.mse)*by_trait.trait.map(dict(zip(TRAITS, SCALE)))
    by_trait["rank"] = by_trait.groupby(["role", "trait"]).mse.rank()
    by_trait.to_csv(RESULTS / "scores_by_trait.csv", index=False)
    detail.to_csv(RESULTS / "scores_by_domain_and_seed.csv", index=False)
    return check.difference.abs().max()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rt = control.exp35.FrozenRuntime(torch.device("cpu"), control.exp35.Config(
        use_amp=False, encoder_batch_size=128))
    datasets, overlap, anchors = evaluation_data()
    sizes = [len(x) for x, _ in datasets.values()]
    joined = torch.cat([x for x, _ in datasets.values()])
    boundaries = np.cumsum(sizes)[:-1]
    # Reuse exactly the checkpoint versions from the five-system geometry experiment.
    previous = json.loads((OUT / "loop_manifest.json").read_text(encoding="utf-8"))
    expected = {(r["model"], r["seed"]): r["file_sha256"] for r in previous["checkpoints"]}
    records = []
    for seed in SEEDS:
        for name in MODELS:
            encoder, _, metadata = load_system(rt, name, seed)
            if metadata["file_sha256"] != expected[name, seed]:
                raise ValueError(f"Checkpoint changed for {name} seed {seed}")
            prediction = rt.encode(encoder, joined)
            if prediction.shape != (len(joined), len(TRAITS)) or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid predictions from {name} seed {seed}")
            for ((role, domain), (_, truth)), pred in zip(datasets.items(), np.split(prediction, boundaries)):
                records.extend(domain_metrics(name, seed, role, domain, truth, pred))
                if (role, domain) == ("source_validation", "CABO"):
                    records.extend(domain_metrics(name, seed, "CABO_48_val_anchors", domain, truth[anchors], pred[anchors]))
        print(f"Scored five encoders for seed {seed}", flush=True)
    detail = pd.DataFrame(records)
    drift = summarize(detail)
    control.write_json(RESULTS / "protocol.json", dict(
        models=list(MODELS), seeds=list(SEEDS), primary_traits=list(PRIMARY), normalized_traits=list(TRAITS),
        primary_aggregation="mean normalized MSE over available domain-trait pairs, then equal mean over seeds",
        secondary_aggregation="equal weight to each primary trait after averaging its available domains",
        wavelengths_nm=[400, 2400], precision="CPU FP32 inference, FP64 metrics", source_split_sha256=sun.EXPECTED_SPLIT_SHA256,
        counts={role:{d:len(x) for (r,d),(x,y) in datasets.items() if r==role} for role in ("source_validation","external")},
        external_rows_matching_source_removed=overlap, validation_anchors=len(anchors),
        max_abs_archived_score_difference=float(drift), checkpoint_hashes=previous["checkpoints"]))
    print(f"Saved accuracy metrics for {len(joined)} spectra per encoder.", flush=True)


if __name__ == "__main__":
    main()
