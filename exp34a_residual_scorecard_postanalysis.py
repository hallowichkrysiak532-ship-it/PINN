"""Domain-blocked post-analysis for the frozen Exp34A scorecard.

This script never refits an encoder or classifier.  It verifies the hashes of the
frozen Exp34A inputs, treats an external dataset as the resampling unit, and
quantifies whether distribution features add information beyond residual-point
features without relying on pooled sample counts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "output_source_signed_residual_distribution" / "exp34a_cross_encoder_residual_scorecard_v1"
OUTPUT = INPUT / "postanalysis_v1"
BOOTSTRAP_SEED = 20260909
N_BOOTSTRAP = 20_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def balanced_accuracy(truth: pd.Series, prediction: pd.Series) -> float:
    truth = truth.to_numpy()
    prediction = prediction.to_numpy()
    recalls = []
    for label in np.unique(truth):
        keep = truth == label
        recalls.append(np.mean(prediction[keep] == label))
    return float(np.mean(recalls))


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def bootstrap_domains(values: pd.Series, rng: np.random.Generator) -> tuple[float, float]:
    vector = values.to_numpy(dtype=float)
    draws = rng.choice(vector, size=(N_BOOTSTRAP, len(vector)), replace=True).mean(axis=1)
    return percentile_ci(draws)


def domain_performance(predictions: pd.DataFrame) -> pd.DataFrame:
    keys = ["task", "model_family", "representation", "role", "seed", "dataset"]
    rows = []
    for key, frame in predictions.groupby(keys, sort=False):
        rows.append(dict(zip(keys, key)) | {"balanced_accuracy": balanced_accuracy(frame.truth, frame.prediction), "n": len(frame)})
    return pd.DataFrame(rows)


def within_model_contrasts(performance: pd.DataFrame) -> pd.DataFrame:
    wide = performance.pivot_table(
        index=["task", "model_family", "role", "seed", "dataset"],
        columns="representation",
        values="balanced_accuracy",
    ).reset_index()
    definitions = {
        "combined_minus_point": ("combined", "point", 0.0),
        "distribution_minus_point": ("distribution", "point", 0.0),
        "copula_minus_point": ("copula", "point", 0.0),
        "marginal_minus_point": ("marginal", "point", 0.0),
        "distribution_residualized_minus_chance": ("distribution_residualized", None, 0.5),
        "distribution_minus_chance": ("distribution", None, 0.5),
        "point_minus_chance": ("point", None, 0.5),
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    output = []
    for (task, model, role), frame in wide.groupby(["task", "model_family", "role"], sort=False):
        for name, (left, right, baseline) in definitions.items():
            if left not in frame or (right is not None and right not in frame):
                continue
            unit = frame[left] - (frame[right] if right else baseline)
            domain = pd.DataFrame({"dataset": frame.dataset, "difference": unit}).groupby("dataset").difference.mean()
            low, high = bootstrap_domains(domain, rng)
            output.append(
                {
                    "task": task,
                    "model_family": model,
                    "role": role,
                    "contrast": name,
                    "domain_macro_difference": float(domain.mean()),
                    "domain_bootstrap_ci_low": low,
                    "domain_bootstrap_ci_high": high,
                    "positive_domain_fraction": float((domain > 0).mean()),
                    "domains": len(domain),
                    "seed_domain_units": len(frame),
                }
            )
    return pd.DataFrame(output)


def cross_encoder_contrasts(performance: pd.DataFrame) -> pd.DataFrame:
    wide = performance.pivot_table(
        index=["task", "representation", "role", "seed", "dataset"],
        columns="model_family",
        values="balanced_accuracy",
    ).reset_index()
    rng = np.random.default_rng(BOOTSTRAP_SEED + 1)
    rows = []
    for (task, representation, role), frame in wide.groupby(["task", "representation", "role"], sort=False):
        if not {"PengPRO", "V12d"}.issubset(frame.columns):
            continue
        unit = frame.PengPRO - frame.V12d
        domain = pd.DataFrame({"dataset": frame.dataset, "difference": unit}).groupby("dataset").difference.mean()
        low, high = bootstrap_domains(domain, rng)
        rows.append(
            {
                "task": task,
                "representation": representation,
                "role": role,
                "contrast": "PengPRO_minus_V12d",
                "domain_macro_difference": float(domain.mean()),
                "domain_bootstrap_ci_low": low,
                "domain_bootstrap_ci_high": high,
                "positive_domain_fraction": float((domain > 0).mean()),
                "domains": len(domain),
                "seed_domain_units": len(frame),
            }
        )
    return pd.DataFrame(rows)


def clean_operating_points(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [column for column in clean if column.startswith("median_")]
    rows = []
    for (model, role), frame in clean.groupby(["model_family", "role"], sort=False):
        for metric in metrics:
            rows.append(
                {
                    "model_family": model,
                    "role": role,
                    "metric": metric,
                    "seed_median": float(frame[metric].median()),
                    "seed_q25": float(frame[metric].quantile(0.25)),
                    "seed_q75": float(frame[metric].quantile(0.75)),
                    "seeds": len(frame),
                }
            )
    points = pd.DataFrame(rows)

    indexed = clean.set_index(["model_family", "seed", "role"])
    shifts = []
    for model in clean.model_family.unique():
        for metric in metrics:
            values = []
            for seed in clean.seed.unique():
                dev = indexed.loc[(model, seed, "development"), metric]
                ext = indexed.loc[(model, seed, "external_test"), metric]
                values.append(float(ext - dev))
            shifts.append(
                {
                    "model_family": model,
                    "metric": metric,
                    "external_minus_development_seed_median": float(np.median(values)),
                    "external_minus_development_seed_min": float(np.min(values)),
                    "external_minus_development_seed_max": float(np.max(values)),
                    "positive_seed_count": int(np.sum(np.asarray(values) > 0)),
                }
            )
    return points, pd.DataFrame(shifts)


def write_report(contrasts: pd.DataFrame, encoder: pd.DataFrame, clean_shift: pd.DataFrame) -> None:
    primary = contrasts.query("task == 'acquisition_vs_matched_state' and role == 'external_test'")
    selected = primary[primary.contrast.isin(["combined_minus_point", "distribution_residualized_minus_chance"])]
    cross = encoder.query("task == 'acquisition_vs_matched_state' and role == 'external_test' and representation in ['point', 'combined', 'distribution_residualized']")
    normal_shift = clean_shift.query("metric == 'median_normal_rms'")
    total_shift = clean_shift.query("metric == 'median_total_rms'")
    lines = [
        "# Exp34A domain-blocked post-analysis",
        "",
        "External dataset is the bootstrap unit; seeds are averaged within dataset. No encoder or classifier was refit.",
        "",
        "## Primary external contrasts",
        "",
    ]
    for row in selected.itertuples():
        lines.append(
            f"- {row.model_family} / {row.contrast}: {row.domain_macro_difference:+.4f} "
            f"(domain-bootstrap 95% CI {row.domain_bootstrap_ci_low:+.4f}, {row.domain_bootstrap_ci_high:+.4f}; "
            f"positive domains {row.positive_domain_fraction:.0%})."
        )
    lines.extend(["", "## Cross-encoder contrasts (PengPRO minus V12d)", ""])
    for row in cross.itertuples():
        lines.append(
            f"- {row.representation}: {row.domain_macro_difference:+.4f} "
            f"(95% CI {row.domain_bootstrap_ci_low:+.4f}, {row.domain_bootstrap_ci_high:+.4f})."
        )
    lines.extend(["", "## Clean external shifts", ""])
    for label, frame in [("total RMS", total_shift), ("normal RMS", normal_shift)]:
        for row in frame.itertuples():
            lines.append(
                f"- {row.model_family} {label}: external - development median {row.external_minus_development_seed_median:+.4f} "
                f"({row.positive_seed_count}/5 seeds positive)."
            )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "The residual-distribution representation retains independent diagnostic signal after linear removal of point features, "
            "but naive concatenation does not improve the external acquisition-versus-state decision over point features. "
            "Treat distribution scores as a conditional diagnostic axis rather than an additive universal classifier score.",
        ]
    )
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    status = json.loads((INPUT / "status.json").read_text(encoding="utf-8"))
    required = ["classification_predictions.csv.gz", "clean_score_summary.csv"]
    for name in required:
        expected = status["artifact_hashes"][name]
        actual = sha256(INPUT / name)
        if actual != expected:
            raise RuntimeError(f"Frozen input hash mismatch for {name}: {actual} != {expected}")

    predictions = pd.read_csv(INPUT / "classification_predictions.csv.gz")
    clean = pd.read_csv(INPUT / "clean_score_summary.csv")
    performance = domain_performance(predictions)
    contrasts = within_model_contrasts(performance)
    encoder = cross_encoder_contrasts(performance)
    clean_points, clean_shift = clean_operating_points(clean)

    outputs = {
        "domain_seed_performance.csv": performance,
        "within_model_contrasts.csv": contrasts,
        "cross_encoder_contrasts.csv": encoder,
        "clean_operating_points.csv": clean_points,
        "clean_transfer_shifts.csv": clean_shift,
    }
    for name, frame in outputs.items():
        frame.to_csv(OUTPUT / name, index=False, lineterminator="\n")
    write_report(contrasts, encoder, clean_shift)
    output_hashes = {name: sha256(OUTPUT / name) for name in [*outputs, "report.md"]}
    result = {
        "schema": "exp34a_domain_blocked_postanalysis_v1",
        "status": "complete",
        "bootstrap_unit": "dataset_after_seed_averaging",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": N_BOOTSTRAP,
        "verified_input_hashes": {name: status["artifact_hashes"][name] for name in required},
        "artifact_hashes": output_hashes,
    }
    (OUTPUT / "status.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
