"""Exp36C: native versus shared-coordinate residual audit on real spectra.

Training spectra fit all wavelength scales, ECDFs, copulas, and conditional
reference models.  Frozen references are then evaluated on deterministic,
domain-balanced source-validation and external spectra.  The experiment asks
how much of the PengPRO/Peng5B residual point/distribution contrast remains
after both decoders are restricted to [N, Cab, Car, Brown, Cw, Cm].
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

import exp35a_cross_decoder_five_seed as exp35
import retrain_peng_pro_adapted_encoder as peng_training
from source_encoder_physical_fidelity_stage2 import (
    DEVELOPMENT_DOMAINS,
    EXTERNAL_DOMAINS,
    build_sample_registry,
    load_exp31_registries,
    project_components,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output_source_signed_residual_distribution/exp36c_shared_geometry_real_residual_audit_v1"
SCHEMA = "exp36c_shared_geometry_real_residual_audit_v1"
MODELS = exp35.MODEL_FAMILIES
SEEDS = exp35.SEEDS
GEOMETRIES = ("native", "shared6")
COMPONENTS = exp35.COMPONENTS
POINT_FEATURES = ("log_total_rms", "log_tangent_rms", "log_normal_rms", "normal_fraction")
DIST_FEATURES = tuple(
    f"{component}_{score}"
    for component in COMPONENTS
    for score in ("marginal", "copula", "low_mode")
)
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    calibration_per_source: int = 128
    evaluation_per_domain: int = 128
    calibration_seed: int = 20260909
    encoder_batch_size: int = 32
    decoder_batch_size: int = 128
    jacobian_step: float = 0.01
    svd_relative_cutoff: float = 1e-4
    use_amp: bool = True
    amp_dtype: str = "float16"
    conditional_alpha: float = 10.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def shared6_jacobian(native_j: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Map the eight-head normalized Jacobian to common physical directions."""
    matrix = np.asarray(native_j, dtype=np.float64)
    theta = np.asarray(state, dtype=np.float64)
    columns = [matrix[:, :, index] for index in (0, 1, 2, 4, 5)]
    prot = theta[:, 6] * 0.005
    cbc = theta[:, 7] * 0.05
    total = prot + cbc
    fraction = np.divide(prot, total, out=np.full_like(total, 0.5), where=total > EPS)
    # derivative with respect to a fraction of the common Cm range (0.055 g cm-2)
    cm = matrix[:, :, 6] * (fraction * 0.055 / 0.005)[:, None]
    cm += matrix[:, :, 7] * ((1.0 - fraction) * 0.055 / 0.05)[:, None]
    columns.append(cm)
    return np.stack(columns, axis=2)


def components_from_base(runtime, decoder, base, scale):
    native_j = runtime.jacobian(decoder, base["state"])[:, :2000].astype(np.float64)
    residual = base["residual"][:, :2000].astype(np.float64) / scale
    output = {}
    for geometry, jacobian in (
        ("native", native_j),
        ("shared6", shared6_jacobian(native_j, base["state"])),
    ):
        jacobian_w = jacobian / scale[None, :, None]
        tangent, normal, rank = project_components(
            jacobian_w, residual, cutoff=runtime.config.svd_relative_cutoff
        )
        output[geometry] = {
            "residual": residual,
            "tangent": tangent,
            "normal": normal,
            "rank": rank,
        }
    return output


def flatten_scores(components, distribution_models):
    point = exp35.point_scores(components)
    distribution = exp35.score_distribution(components, distribution_models)
    output = {
        "log_total_rms": np.log(point["total_rms"] + EPS),
        "log_tangent_rms": np.log(point["tangent_rms"] + EPS),
        "log_normal_rms": np.log(point["normal_rms"] + EPS),
        "normal_fraction": point["normal_fraction"],
        "effective_rank": components["rank"].astype(float),
    }
    for component in COMPONENTS:
        for score in ("marginal", "copula", "low_mode"):
            output[f"{component}_{score}"] = distribution[component][score]
    return output


def robust_center_scale(matrix: np.ndarray):
    center = np.median(matrix, axis=0)
    scale = 1.4826 * np.median(np.abs(matrix - center), axis=0)
    positive = scale[scale > 1e-8]
    floor = max(1e-6, 0.05 * float(np.median(positive)) if len(positive) else 1e-6)
    return center, np.maximum(scale, floor)


def fit_conditional_reference(calibration_scores, alpha: float):
    point = np.column_stack([calibration_scores[name] for name in POINT_FEATURES])
    distribution = np.column_stack([calibration_scores[name] for name in DIST_FEATURES])
    pc, ps = robust_center_scale(point)
    dc, ds = robust_center_scale(distribution)
    point_z, distribution_z = (point - pc) / ps, (distribution - dc) / ds
    model = Ridge(alpha=alpha).fit(point_z, distribution_z)
    return {"point_center": pc, "point_scale": ps, "dist_center": dc, "dist_scale": ds, "model": model}


def audit_indices(scores, reference):
    point = np.column_stack([scores[name] for name in POINT_FEATURES])
    distribution = np.column_stack([scores[name] for name in DIST_FEATURES])
    point_z = (point - reference["point_center"]) / reference["point_scale"]
    distribution_z = (distribution - reference["dist_center"]) / reference["dist_scale"]
    conditional = distribution_z - reference["model"].predict(point_z)
    return {
        "point_index": np.sqrt(np.mean(point_z**2, axis=1)),
        "distribution_index": np.sqrt(np.mean(distribution_z**2, axis=1)),
        "conditional_distribution_index": np.sqrt(np.mean(conditional**2, axis=1)),
    }


def save_reference(path: Path, scale, models, conditional):
    payload = {
        "wavelength_scale": np.asarray(scale, dtype=np.float32),
        "point_center": conditional["point_center"].astype(np.float32),
        "point_scale": conditional["point_scale"].astype(np.float32),
        "dist_center": conditional["dist_center"].astype(np.float32),
        "dist_scale": conditional["dist_scale"].astype(np.float32),
        "ridge_coef": conditional["model"].coef_.astype(np.float32),
        "ridge_intercept": conditional["model"].intercept_.astype(np.float32),
    }
    for component in COMPONENTS:
        payload[f"{component}_ecdf"] = models[component]["ecdf"].astype(np.float32)
        payload[f"{component}_correlation"] = models[component]["correlation"].astype(np.float32)
    np.savez_compressed(path, **payload)


def select_evaluation(source_validation, targets, per_domain: int):
    parent = SimpleNamespace(source_validation=source_validation, targets=targets)
    spectra, registry = build_sample_registry(parent, per_domain)
    registry["role"] = registry.role.replace({"development": "source_validation", "external_test": "external_test"})
    return spectra, registry


def run_model_seed(model_family, seed, runtime, calibration_spectra, evaluation_spectra, registry, output, config):
    cache = output / "seed_cache" / f"{model_family}_{seed}"
    cache.mkdir(parents=True, exist_ok=True)
    rows_path = cache / "audit_rows.csv.gz"
    complete_path = cache / "complete.json"
    if complete_path.is_file():
        record = json.loads(complete_path.read_text(encoding="utf-8"))
        if rows_path.is_file() and sha256(rows_path) == record["audit_rows_sha256"]:
            return pd.read_csv(rows_path)
        raise RuntimeError(f"Modified Exp36C cache: {cache}")

    started = time.time()
    encoder, decoder, checkpoint = exp35.load_model(model_family, int(seed), runtime.device)
    calibration_base = runtime.base(encoder, decoder, calibration_spectra)
    wavelength_scale = exp35.robust_wavelength_scale(calibration_base["residual"])
    calibration_components = components_from_base(runtime, decoder, calibration_base, wavelength_scale)

    references = {}
    for geometry in GEOMETRIES:
        models = exp35.fit_distribution(calibration_components[geometry])
        scores = flatten_scores(calibration_components[geometry], models)
        conditional = fit_conditional_reference(scores, config.conditional_alpha)
        references[geometry] = (models, conditional)
        save_reference(cache / f"reference_{geometry}.npz", wavelength_scale, models, conditional)

    evaluation_base = runtime.base(encoder, decoder, evaluation_spectra)
    evaluation_components = components_from_base(runtime, decoder, evaluation_base, wavelength_scale)
    rows = []
    for geometry in GEOMETRIES:
        models, conditional = references[geometry]
        scores = flatten_scores(evaluation_components[geometry], models)
        indices = audit_indices(scores, conditional)
        for index, item in registry.iterrows():
            row = {
                "model_family": model_family,
                "seed": int(seed),
                "geometry": geometry,
                "checkpoint_iteration": checkpoint["best_iteration"],
                **item.to_dict(),
            }
            row.update({name: float(value[index]) for name, value in scores.items()})
            row.update({name: float(value[index]) for name, value in indices.items()})
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(rows_path, index=False, compression="gzip")
    complete = {
        "schema": SCHEMA,
        "model_family": model_family,
        "seed": int(seed),
        "checkpoint": checkpoint,
        "rows": len(frame),
        "audit_rows_sha256": sha256(rows_path),
        "reference_hashes": {f"reference_{g}.npz": sha256(cache / f"reference_{g}.npz") for g in GEOMETRIES},
        "elapsed_seconds": time.time() - started,
    }
    write_json(complete_path, complete)
    del encoder, decoder, calibration_base, calibration_components, evaluation_base, evaluation_components
    gc.collect()
    if runtime.device.type == "cuda":
        torch.cuda.empty_cache()
    return frame


def cross_decoder_contrasts(rows: pd.DataFrame):
    features = (*POINT_FEATURES, *DIST_FEATURES, "point_index", "distribution_index", "conditional_distribution_index")
    key = ["seed", "geometry", "role", "dataset", "source_row_index", "sample_id"]
    paired = rows.pivot(index=key, columns="model_family", values=list(features))
    output = []
    for geometry in GEOMETRIES:
        for role in ("source_validation", "external_test"):
            part = paired.xs((geometry, role), level=("geometry", "role"))
            for feature in features:
                pro, five = part[(feature, "PengPRO")], part[(feature, "Peng5B")]
                difference = pro - five
                pooled = math_sqrt_half(pro.var(ddof=1) + five.var(ddof=1))
                output.append({
                    "geometry": geometry,
                    "role": role,
                    "feature": feature,
                    "feature_class": "point" if feature in POINT_FEATURES or feature == "point_index" else "distribution",
                    "mean_PRO": float(pro.mean()),
                    "mean_5B": float(five.mean()),
                    "mean_PRO_minus_5B": float(difference.mean()),
                    "median_PRO_minus_5B": float(difference.median()),
                    "paired_effect": float(difference.mean() / max(pooled, EPS)),
                    "spearman_PRO_5B": float(scipy.stats.spearmanr(pro, five).statistic),
                })
    result = pd.DataFrame(output)
    native = result[result.geometry == "native"][["role", "feature", "paired_effect"]].rename(columns={"paired_effect": "native_effect"})
    shared = result[result.geometry == "shared6"][["role", "feature", "paired_effect"]].rename(columns={"paired_effect": "shared_effect"})
    retention = native.merge(shared, on=["role", "feature"])
    retention["absolute_effect_retention"] = retention.shared_effect.abs() / np.maximum(retention.native_effect.abs(), 1e-6)
    result = result.merge(retention[["role", "feature", "native_effect", "shared_effect", "absolute_effect_retention"]], on=["role", "feature"], how="left")
    return result


def math_sqrt_half(value):
    return float(np.sqrt(max(0.5 * float(value), 0.0)))


def role_auc(rows: pd.DataFrame):
    metrics = ("point_index", "distribution_index", "conditional_distribution_index")
    output = []
    for (model, seed, geometry), part in rows.groupby(["model_family", "seed", "geometry"], sort=False):
        truth = (part.role == "external_test").astype(int)
        for metric in metrics:
            output.append({
                "model_family": model,
                "seed": int(seed),
                "geometry": geometry,
                "metric": metric,
                "external_vs_validation_auc": float(roc_auc_score(truth, part[metric])),
            })
    return pd.DataFrame(output)


def geometry_change(rows: pd.DataFrame):
    features = ("normal_fraction", *DIST_FEATURES, "distribution_index", "conditional_distribution_index")
    key = ["model_family", "seed", "role", "dataset", "source_row_index", "sample_id"]
    paired = rows.pivot(index=key, columns="geometry", values=list(features))
    output = []
    for (model, role), part in paired.groupby(level=("model_family", "role")):
        for feature in features:
            change = part[(feature, "shared6")] - part[(feature, "native")]
            output.append({
                "model_family": model,
                "role": role,
                "feature": feature,
                "mean_shared_minus_native": float(change.mean()),
                "median_abs_change": float(change.abs().median()),
                "spearman_native_shared": float(scipy.stats.spearmanr(part[(feature, "native")], part[(feature, "shared6")]).statistic),
            })
    return pd.DataFrame(output)


def plot_results(rows, contrasts, auc, output):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    rank = rows.groupby(["model_family", "geometry", "role"]).effective_rank.mean().unstack(["model_family", "geometry"])
    rank.plot(kind="bar", ax=axes[0, 0], rot=0)
    axes[0, 0].set_ylabel("mean effective rank"); axes[0, 0].set_title("A. Real-spectrum Jacobian rank"); axes[0, 0].set_xlabel("")

    selected = contrasts[contrasts.feature.isin(["normal_fraction", "distribution_index", "conditional_distribution_index"])]
    effect = selected.groupby(["feature", "geometry"]).paired_effect.mean().unstack()
    effect.plot(kind="bar", ax=axes[0, 1], rot=15)
    axes[0, 1].axhline(0, color="black", lw=.7); axes[0, 1].set_ylabel("paired PRO-5B effect")
    axes[0, 1].set_title("B. Cross-decoder contrast after shared control"); axes[0, 1].set_xlabel("")

    auc_mean = auc.groupby(["metric", "model_family", "geometry"]).external_vs_validation_auc.mean()
    labels, values = [], []
    for metric in ("point_index", "distribution_index", "conditional_distribution_index"):
        for model in MODELS:
            labels.append(f"{metric.replace('_index','')}\n{model.replace('Peng','')}")
            values.append([auc_mean.loc[(metric, model, g)] for g in GEOMETRIES])
    values = np.asarray(values)
    xx = np.arange(len(labels))
    axes[1, 0].bar(xx-.18, values[:, 0], .36, label="native")
    axes[1, 0].bar(xx+.18, values[:, 1], .36, label="shared6")
    axes[1, 0].axhline(.5, color="black", lw=.7, ls="--")
    axes[1, 0].set_xticks(xx, labels, rotation=25, ha="right"); axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_ylabel("external vs validation AUC"); axes[1, 0].set_title("C. Frozen-reference domain-shift sensitivity"); axes[1, 0].legend()

    residual = contrasts[contrasts.feature.str.startswith("residual_")]
    agree = residual.groupby(["feature", "geometry"]).spearman_PRO_5B.mean().unstack()
    agree.plot(kind="bar", ax=axes[1, 1], rot=15)
    axes[1, 1].set_ylim(-.1, 1); axes[1, 1].set_ylabel("PRO/5B Spearman")
    axes[1, 1].set_title("D. Raw-residual distribution agreement"); axes[1, 1].set_xlabel("")
    fig.tight_layout()
    fig.savefig(output / "exp36c_shared_geometry_real_residual_audit.png", dpi=220)
    plt.close(fig)


def run(config: Config = Config(), output: Path = OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "seed_cache").mkdir(exist_ok=True)
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime_config = exp35.Config(
        seeds=SEEDS,
        calibration_per_source=config.calibration_per_source,
        anchors_per_domain=config.evaluation_per_domain,
        encoder_batch_size=config.encoder_batch_size,
        decoder_batch_size=config.decoder_batch_size,
        jacobian_step=config.jacobian_step,
        svd_relative_cutoff=config.svd_relative_cutoff,
        use_amp=config.use_amp,
        amp_dtype=config.amp_dtype,
        calibration_seed=config.calibration_seed,
    )
    runtime = exp35.FrozenRuntime(device, runtime_config)
    train, validation, _, split_registry = peng_training.load_source_domains()
    split_check = peng_training.verify_reference_split(split_registry)
    source_validation, targets = load_exp31_registries()
    for domain in validation:
        if not torch.equal(validation[domain][0], source_validation[domain][0]):
            raise RuntimeError(f"Source-validation spectra differ: {domain}")
    calibration_spectra, calibration_registry = exp35.select_balanced_calibration(
        train, config.calibration_per_source, config.calibration_seed
    )
    evaluation_spectra, evaluation_registry = select_evaluation(
        source_validation, targets, config.evaluation_per_domain
    )
    calibration_registry.to_csv(output / "calibration_registry.csv", index=False)
    evaluation_registry.to_csv(output / "evaluation_registry.csv", index=False)

    frames = []
    for model in MODELS:
        for seed in SEEDS:
            print(f"[Exp36C] {model} seed {seed}", flush=True)
            frames.append(run_model_seed(
                model, int(seed), runtime, calibration_spectra, evaluation_spectra,
                evaluation_registry, output, config,
            ))
    rows = pd.concat(frames, ignore_index=True)
    rows.to_csv(output / "real_spectrum_audit_rows.csv.gz", index=False, compression="gzip")
    contrasts = cross_decoder_contrasts(rows)
    contrasts.to_csv(output / "cross_decoder_feature_contrasts.csv", index=False)
    auc = role_auc(rows)
    auc.to_csv(output / "role_shift_auc_by_seed.csv", index=False)
    changes = geometry_change(rows)
    changes.to_csv(output / "shared_geometry_changes.csv", index=False)
    plot_results(rows, contrasts, auc, output)

    dist_core = contrasts[contrasts.feature.isin(["distribution_index", "conditional_distribution_index"])]
    headline = {
        "rank_mean": rows.groupby(["model_family", "geometry"]).effective_rank.mean().unstack().to_dict(orient="index"),
        "paired_effects": {
            f"{row.role}/{row.feature}": {"native": float(row.native_effect), "shared6": float(row.shared_effect), "retention": float(row.absolute_effect_retention)}
            for row in dist_core.drop_duplicates(["role", "feature"]).itertuples()
        },
        "auc_mean": auc.groupby(["model_family", "geometry", "metric"]).external_vs_validation_auc.mean().to_dict(),
        "raw_residual_geometry_invariance_max_abs": float(
            changes[changes.feature.str.startswith("residual_")].median_abs_change.max()
        ),
    }
    # JSON cannot serialize tuple keys.
    headline["auc_mean"] = {
        "/".join(key): float(value)
        for key, value in headline["auc_mean"].items()
    }
    write_json(output / "headline_results.json", headline)
    manifest = {
        "schema": SCHEMA,
        "config": asdict(config),
        "device": str(device),
        "counts": {
            "calibration": len(calibration_registry),
            "evaluation": len(evaluation_registry),
            "source_validation": int((evaluation_registry.role == "source_validation").sum()),
            "external_test": int((evaluation_registry.role == "external_test").sum()),
            "audit_rows": len(rows),
        },
        "source_split_sha256": split_check["registry_sha256"],
        "external_labels_read": False,
        "network_training": False,
        "selection_on_external": False,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "elapsed_seconds": time.time() - started,
        "files": {},
    }
    for path in output.iterdir():
        if path.is_file() and path.name != "manifest.json":
            manifest["files"][path.name] = sha256(path)
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"manifest": manifest, "headline": headline}, ensure_ascii=False, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(output=args.output)
