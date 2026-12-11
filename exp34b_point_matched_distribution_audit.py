"""Exp34B: point-matched conditional residual-distribution audit.

The experiment reuses only frozen Exp34A paired controlled responses.  Within
each observed-spectrum anchor, opposite mechanism arms are optimally matched
using residual-point geometry.  All scaling, calipers, residualization and
classifiers are fitted on development folds; external domains are evaluation
only.  External biochemical or transmission-error labels are never read.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "output_source_signed_residual_distribution" / "exp34a_cross_encoder_residual_scorecard_v1"
OUTPUT = ROOT / "output_source_signed_residual_distribution" / "exp34b_point_matched_distribution_audit_v1"
SEEDS = (11, 22, 33, 44, 55)
MODELS = ("V12d", "PengPRO")
CALIPER_QUANTILE = 0.75
CALIPER_GRID = (0.10, 0.25, 0.50, 0.75, 0.90)
BOOTSTRAP_SEED = 20260909
N_BOOTSTRAP = 20_000
EPS = 1e-12

POINT_FEATURES = (
    "delta_log_total_rms", "delta_log_tangent_rms", "delta_log_normal_rms",
    "delta_normal_fraction", "residual_change_ratio", "residual_change_normal_fraction",
)
MARGINAL_FEATURES = (
    "residual_marginal_delta", "tangent_marginal_delta", "normal_marginal_delta",
)
COPULA_FEATURES = (
    "residual_copula_delta", "residual_low_mode_delta",
    "tangent_copula_delta", "tangent_low_mode_delta",
    "normal_copula_delta", "normal_low_mode_delta",
)
DISTRIBUTION_FEATURES = (*MARGINAL_FEATURES, *COPULA_FEATURES)
REPRESENTATIONS = {
    "point": POINT_FEATURES,
    "marginal": MARGINAL_FEATURES,
    "copula": COPULA_FEATURES,
    "distribution": DISTRIBUTION_FEATURES,
    "distribution_residualized": DISTRIBUTION_FEATURES,
    "combined": (*POINT_FEATURES, *DISTRIBUTION_FEATURES),
}
TASKS = {
    "acquisition_vs_matched_state": {
        "keep": ("scale", "wavelength_shift", "noise", "state_single_cw", "state_joint_matched"),
        "positive": ("scale", "wavelength_shift", "noise"),
    },
    "matched_vs_mismatched_state_field": {
        "keep": ("state_joint_matched", "state_joint_mismatched"),
        "positive": ("state_joint_mismatched",),
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def finite_arrays(train: pd.DataFrame, test: pd.DataFrame, columns: tuple[str, ...]):
    left = train[list(columns)].to_numpy(float)
    right = test[list(columns)].to_numpy(float)
    finite = np.where(np.isfinite(left), left, np.nan)
    median = np.nanmedian(finite, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    return np.where(np.isfinite(left), left, median), np.where(np.isfinite(right), right, median)


def task_frame(frame: pd.DataFrame, task: str) -> pd.DataFrame:
    spec = TASKS[task]
    result = frame[frame.family.isin(spec["keep"])].copy()
    result["label"] = result.family.isin(spec["positive"]).astype(int)
    return result


def fit_point_scaler(frame: pd.DataFrame) -> StandardScaler:
    values, _ = finite_arrays(frame, frame.iloc[:0], POINT_FEATURES)
    return StandardScaler().fit(values)


def point_matrix(frame: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    values = frame[list(POINT_FEATURES)].to_numpy(float)
    median = scaler.mean_
    values = np.where(np.isfinite(values), values, median)
    return scaler.transform(values)


def anchor_matches(frame: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    rows = []
    group_keys = ["model_family", "seed", "dataset", "sample_id"]
    for key, anchor in frame.groupby(group_keys, sort=False):
        positive = anchor[anchor.label == 1]
        negative = anchor[anchor.label == 0]
        if positive.empty or negative.empty:
            continue
        pos_z, neg_z = point_matrix(positive, scaler), point_matrix(negative, scaler)
        cost = np.sqrt(np.maximum(((pos_z[:, None, :] - neg_z[None, :, :]) ** 2).sum(axis=2), 0.0))
        pos_index, neg_index = linear_sum_assignment(cost)
        for slot, (i, j) in enumerate(zip(pos_index, neg_index)):
            rows.append({
                "model_family": key[0], "seed": int(key[1]), "dataset": key[2],
                "sample_id": key[3], "pair_slot": int(slot),
                "positive_index": int(positive.index[i]), "negative_index": int(negative.index[j]),
                "positive_family": positive.iloc[i].family,
                "negative_family": negative.iloc[j].family,
                "point_distance": float(cost[i, j]),
            })
    return pd.DataFrame(rows)


def accepted_rows(frame: pd.DataFrame, pairs: pd.DataFrame, caliper: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    accepted = pairs[pairs.point_distance <= caliper].copy()
    pieces = []
    for item in accepted.itertuples():
        positive = frame.loc[[item.positive_index]].copy()
        negative = frame.loc[[item.negative_index]].copy()
        pair_id = f"{item.seed}:{item.dataset}:{item.sample_id}:{item.pair_slot}"
        positive["conditional_pair_id"] = pair_id
        negative["conditional_pair_id"] = pair_id
        pieces.extend([positive, negative])
    if not pieces:
        return frame.iloc[:0].copy(), accepted
    return pd.concat(pieces, ignore_index=False), accepted


def residualized_distribution(train: pd.DataFrame, test: pd.DataFrame):
    d_train, d_test = finite_arrays(train, test, DISTRIBUTION_FEATURES)
    p_train, p_test = finite_arrays(train, test, POINT_FEATURES)
    point_scaler = StandardScaler().fit(p_train)
    p_train, p_test = point_scaler.transform(p_train), point_scaler.transform(p_test)
    design_train = np.column_stack([np.ones(len(p_train)), p_train])
    design_test = np.column_stack([np.ones(len(p_test)), p_test])
    gram = design_train.T @ design_train
    ridge = np.eye(gram.shape[0]) * 1e-3
    ridge[0, 0] = 0.0
    coefficient = np.linalg.solve(gram + ridge, design_train.T @ d_train)
    return d_train - design_train @ coefficient, d_test - design_test @ coefficient


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, representation: str) -> np.ndarray:
    if representation == "distribution_residualized":
        x_train, x_test = residualized_distribution(train, test)
    else:
        x_train, x_test = finite_arrays(train, test, REPRESENTATIONS[representation])
    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    classifier = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=3000, random_state=BOOTSTRAP_SEED
    ).fit(x_train, train.label.to_numpy(int))
    return classifier.predict_proba(x_test)[:, 1]


def point_balance(frame: pd.DataFrame, scaler: StandardScaler) -> tuple[float, float]:
    if frame.empty or frame.label.nunique() < 2:
        return float("nan"), float("nan")
    positive = point_matrix(frame[frame.label == 1], scaler)
    negative = point_matrix(frame[frame.label == 0], scaler)
    if not len(positive) or not len(negative):
        return float("nan"), float("nan")
    variance = ((positive.var(axis=0, ddof=0) + negative.var(axis=0, ddof=0)) / 2.0)
    difference = positive.mean(axis=0) - negative.mean(axis=0)
    smd = np.divide(difference, np.sqrt(variance), out=np.where(np.abs(difference) < EPS, 0.0, np.inf), where=variance > EPS)
    return float(np.max(np.abs(smd))), float(np.sqrt(np.mean(difference ** 2)))


def evaluate_predictions(predictions: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["task", "model_family", "representation", "role", "seed", "dataset"]
    for key, part in predictions.groupby(keys, sort=False):
        pair_wide = part.pivot(index="conditional_pair_id", columns="truth", values="probability_class1")
        if not {0, 1}.issubset(pair_wide.columns):
            continue
        pair_margin = pair_wide[1] - pair_wide[0]
        predicted = (part.probability_class1 >= 0.5).astype(int)
        b = balance[
            (balance.task == key[0]) & (balance.model_family == key[1])
            & (balance.role == key[3]) & (balance.seed == key[4]) & (balance.dataset == key[5])
        ].iloc[0]
        rows.append(dict(zip(keys, key)) | {
            "rows": len(part), "pairs": len(pair_wide),
            "balanced_accuracy": float(balanced_accuracy_score(part.truth, predicted)),
            "auc": float(roc_auc_score(part.truth, part.probability_class1)),
            "pairwise_accuracy": float(np.mean(pair_margin > 0) + 0.5 * np.mean(pair_margin == 0)),
            "mean_pair_margin": float(pair_margin.mean()),
            "matching_coverage": float(b.matching_coverage),
            "max_abs_point_smd": float(b.max_abs_point_smd),
            "point_mean_difference_rms": float(b.point_mean_difference_rms),
            "median_point_distance": float(b.median_point_distance),
        })
    return pd.DataFrame(rows)


def run_folds(paired: pd.DataFrame):
    prediction_rows, balance_rows, match_rows, sensitivity_rows = [], [], [], []
    for task in TASKS:
        all_task = task_frame(paired, task)
        for model in MODELS:
            current = all_task[all_task.model_family == model]
            for target_seed in SEEDS:
                for role in ("development", "external_test"):
                    datasets = current[current.role == role].dataset.unique()
                    for dataset in datasets:
                        fit = current[(current.role == "development") & (current.seed != target_seed)]
                        if role == "development":
                            fit = fit[fit.dataset != dataset]
                        test = current[(current.role == role) & (current.seed == target_seed) & (current.dataset == dataset)]
                        scaler = fit_point_scaler(fit)
                        fit_pairs = anchor_matches(fit, scaler)
                        test_pairs = anchor_matches(test, scaler)
                        for quantile in CALIPER_GRID:
                            grid_caliper = float(fit_pairs.point_distance.quantile(quantile))
                            grid_selected, grid_accepted = accepted_rows(test, test_pairs, grid_caliper)
                            grid_smd, grid_rms = point_balance(grid_selected, scaler)
                            sensitivity_rows.append({
                                "task": task, "model_family": model, "role": role,
                                "seed": target_seed, "dataset": dataset,
                                "caliper_quantile": quantile, "caliper": grid_caliper,
                                "candidate_pairs": len(test_pairs), "accepted_pairs": len(grid_accepted),
                                "matching_coverage": len(grid_accepted) / max(len(test_pairs), 1),
                                "max_abs_point_smd": grid_smd,
                                "point_mean_difference_rms": grid_rms,
                            })
                        caliper = float(fit_pairs.point_distance.quantile(CALIPER_QUANTILE))
                        fit_selected, fit_accepted = accepted_rows(fit, fit_pairs, caliper)
                        test_selected, test_accepted = accepted_rows(test, test_pairs, caliper)
                        if fit_selected.label.nunique() != 2 or test_selected.label.nunique() != 2:
                            continue
                        max_smd, mean_rms = point_balance(test_selected, scaler)
                        coverage = len(test_accepted) / max(len(test_pairs), 1)
                        balance_rows.append({
                            "task": task, "model_family": model, "role": role,
                            "seed": target_seed, "dataset": dataset,
                            "candidate_pairs": len(test_pairs), "accepted_pairs": len(test_accepted),
                            "matching_coverage": coverage, "caliper": caliper,
                            "max_abs_point_smd": max_smd, "point_mean_difference_rms": mean_rms,
                            "median_point_distance": float(test_accepted.point_distance.median()),
                        })
                        for item in test_accepted.itertuples():
                            match_rows.append({
                                "task": task, "model_family": model, "role": role,
                                "seed": target_seed, "dataset": dataset,
                                "sample_id": item.sample_id, "pair_slot": item.pair_slot,
                                "positive_family": item.positive_family,
                                "negative_family": item.negative_family,
                                "point_distance": item.point_distance, "caliper": caliper,
                            })
                        for representation in REPRESENTATIONS:
                            probability = fit_predict(fit_selected, test_selected, representation)
                            for (_, item), value in zip(test_selected.iterrows(), probability):
                                prediction_rows.append({
                                    "task": task, "model_family": model,
                                    "representation": representation, "role": role,
                                    "seed": target_seed, "dataset": dataset,
                                    "sample_id": item.sample_id,
                                    "conditional_pair_id": item.conditional_pair_id,
                                    "family": item.family, "truth": int(item.label),
                                    "probability_class1": float(value),
                                })
    predictions = pd.DataFrame(prediction_rows)
    balance = pd.DataFrame(balance_rows)
    matches = pd.DataFrame(match_rows)
    sensitivity = pd.DataFrame(sensitivity_rows)
    return predictions, balance, matches, sensitivity, evaluate_predictions(predictions, balance)


def summarize_sensitivity(sensitivity: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["task", "model_family", "role", "caliper_quantile"]
    for key, part in sensitivity.groupby(keys, sort=False):
        finite_smd = part.max_abs_point_smd.replace([np.inf, -np.inf], np.nan)
        rows.append(dict(zip(keys, key)) | {
            "folds": len(part),
            "folds_with_pairs": int((part.accepted_pairs > 0).sum()),
            "mean_matching_coverage": float(part.matching_coverage.mean()),
            "median_accepted_pairs": float(part.accepted_pairs.median()),
            "median_max_abs_point_smd": float(finite_smd.median()),
            "median_point_mean_difference_rms": float(part.point_mean_difference_rms.median()),
        })
    return pd.DataFrame(rows)


def pooled_performance(predictions: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, part in predictions.groupby(["task", "model_family", "representation", "role"], sort=False):
        pair_wide = part.pivot(index=["seed", "dataset", "conditional_pair_id"], columns="truth", values="probability_class1")
        margin = pair_wide[1] - pair_wide[0]
        predicted = (part.probability_class1 >= 0.5).astype(int)
        b = balance[(balance.task == key[0]) & (balance.model_family == key[1]) & (balance.role == key[3])]
        rows.append(dict(zip(["task", "model_family", "representation", "role"], key)) | {
            "rows": len(part), "pairs": len(pair_wide),
            "balanced_accuracy": float(balanced_accuracy_score(part.truth, predicted)),
            "auc": float(roc_auc_score(part.truth, part.probability_class1)),
            "pairwise_accuracy": float(np.mean(margin > 0) + 0.5 * np.mean(margin == 0)),
            "mean_pair_margin": float(margin.mean()),
            "mean_matching_coverage": float(b.matching_coverage.mean()),
            "median_max_abs_point_smd": float(b.max_abs_point_smd.median()),
        })
    return pd.DataFrame(rows)


def domain_inference(performance: pd.DataFrame) -> pd.DataFrame:
    external = performance[performance.role == "external_test"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for (task, model, representation), part in external.groupby(["task", "model_family", "representation"], sort=False):
        domain = part.groupby("dataset", sort=False).agg(
            pairwise_accuracy=("pairwise_accuracy", "mean"),
            mean_pair_margin=("mean_pair_margin", "mean"),
            balanced_accuracy=("balanced_accuracy", "mean"),
        )
        values = domain.pairwise_accuracy.to_numpy(float)
        boot = rng.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True).mean(axis=1)
        ci_low, ci_high = np.quantile(boot, [0.025, 0.975])
        margins = domain.mean_pair_margin.to_numpy(float)
        null_means = []
        for signs in itertools.product((-1.0, 1.0), repeat=len(margins)):
            null_means.append(float(np.mean(margins * np.asarray(signs))))
        observed = float(np.mean(margins))
        p_value = (1 + np.sum(np.asarray(null_means) >= observed - 1e-15)) / (1 + len(null_means))
        rows.append({
            "task": task, "model_family": model, "representation": representation,
            "domains": len(domain), "domain_macro_pairwise_accuracy": float(values.mean()),
            "domain_bootstrap_ci_low": float(ci_low), "domain_bootstrap_ci_high": float(ci_high),
            "positive_domain_count": int(np.sum(values > 0.5)),
            "domain_macro_balanced_accuracy": float(domain.balanced_accuracy.mean()),
            "domain_macro_pair_margin": observed, "domain_sign_flip_p_one_sided": float(p_value),
        })
    return pd.DataFrame(rows)


def gate_summary(pooled: pd.DataFrame, inference: pd.DataFrame, performance: pd.DataFrame) -> dict:
    evidence = {}
    for model in MODELS:
        pool = pooled[(pooled.task == "acquisition_vs_matched_state") & (pooled.model_family == model) & (pooled.role == "external_test")].set_index("representation")
        inf = inference[(inference.task == "acquisition_vs_matched_state") & (inference.model_family == model)].set_index("representation")
        seed = performance[(performance.task == "acquisition_vs_matched_state") & (performance.model_family == model) & (performance.role == "external_test") & (performance.representation == "distribution_residualized")].groupby("seed").pairwise_accuracy.mean()
        evidence[model] = {
            "matching_coverage": float(pool.loc["point", "mean_matching_coverage"]),
            "point_pairwise_accuracy": float(pool.loc["point", "pairwise_accuracy"]),
            "median_max_abs_point_smd": float(pool.loc["point", "median_max_abs_point_smd"]),
            "residualized_distribution_bacc": float(pool.loc["distribution_residualized", "balanced_accuracy"]),
            "residualized_distribution_pairwise_accuracy": float(pool.loc["distribution_residualized", "pairwise_accuracy"]),
            "residualized_distribution_ci_low": float(inf.loc["distribution_residualized", "domain_bootstrap_ci_low"]),
            "positive_external_domains": int(inf.loc["distribution_residualized", "positive_domain_count"]),
            "positive_seeds": int(np.sum(seed > 0.5)),
            "combined_minus_point_bacc": float(pool.loc["combined", "balanced_accuracy"] - pool.loc["point", "balanced_accuracy"]),
        }
    passed = all(
        value["matching_coverage"] >= 0.50
        and value["point_pairwise_accuracy"] <= 0.60
        and value["median_max_abs_point_smd"] <= 0.25
        and value["residualized_distribution_bacc"] > 0.55
        and value["residualized_distribution_ci_low"] > 0.50
        and value["positive_external_domains"] >= 5
        and value["positive_seeds"] >= 4
        for value in evidence.values()
    )
    return {"conditional_distribution_gate": bool(passed), "evidence": evidence}


def plot_summary(pooled: pd.DataFrame, output: Path) -> None:
    frame = pooled[(pooled.task == "acquisition_vs_matched_state") & (pooled.role == "external_test")]
    names = list(REPRESENTATIONS)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(names))
    width = 0.36
    for offset, model in enumerate(MODELS):
        current = frame[frame.model_family == model].set_index("representation")
        axes[0].bar(x + (offset - 0.5) * width, [current.loc[name, "balanced_accuracy"] for name in names], width, label=model)
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, names, rotation=35, ha="right")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].set_title("A  Point-matched external separation", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)
    point = frame[frame.representation == "point"].set_index("model_family")
    axes[1].bar(np.arange(len(MODELS)) - 0.18, [point.loc[m, "mean_matching_coverage"] for m in MODELS], 0.36, label="coverage")
    axes[1].bar(np.arange(len(MODELS)) + 0.18, [point.loc[m, "median_max_abs_point_smd"] for m in MODELS], 0.36, label="max |SMD|")
    axes[1].axhline(0.25, color="black", linestyle="--", linewidth=1)
    axes[1].set_xticks(np.arange(len(MODELS)), MODELS)
    axes[1].set_title("B  Matching diagnostics", loc="left", fontweight="bold")
    axes[1].legend(frameon=False)
    figure.suptitle("Exp34B conditional residual-distribution audit", fontweight="bold")
    figure.tight_layout()
    figure.savefig(output / "exp34b_summary.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_report(pooled: pd.DataFrame, inference: pd.DataFrame, sensitivity_summary: pd.DataFrame, gate: dict) -> None:
    lines = [
        "# Exp34B point-matched conditional distribution audit", "",
        "All matching scales, calipers, distribution residualization and classifiers are fitted in development folds. External domains are evaluation only.", "",
        "## External acquisition versus matched state", "",
    ]
    primary = pooled[(pooled.task == "acquisition_vs_matched_state") & (pooled.role == "external_test")]
    for model in MODELS:
        current = primary[primary.model_family == model].set_index("representation")
        lines.append(
            f"- {model}: coverage {current.loc['point', 'mean_matching_coverage']:.3f}; median max |point SMD| "
            f"{current.loc['point', 'median_max_abs_point_smd']:.3f}; point/distribution/residualized-distribution/combined BAcc "
            f"{current.loc['point', 'balanced_accuracy']:.3f}/{current.loc['distribution', 'balanced_accuracy']:.3f}/"
            f"{current.loc['distribution_residualized', 'balanced_accuracy']:.3f}/{current.loc['combined', 'balanced_accuracy']:.3f}."
        )
    lines.extend(["", "## Domain-blocked inference", ""])
    selected = inference[(inference.task == "acquisition_vs_matched_state") & (inference.representation == "distribution_residualized")]
    for row in selected.itertuples():
        lines.append(
            f"- {row.model_family}: domain-macro paired accuracy {row.domain_macro_pairwise_accuracy:.3f} "
            f"(95% CI {row.domain_bootstrap_ci_low:.3f}, {row.domain_bootstrap_ci_high:.3f}); "
            f"positive domains {row.positive_domain_count}/{row.domains}; domain sign-flip p={row.domain_sign_flip_p_one_sided:.4f}."
        )
    lines.extend(["", "## Caliper sensitivity and common support", ""])
    frontier = sensitivity_summary[
        (sensitivity_summary.task == "acquisition_vs_matched_state")
        & (sensitivity_summary.role == "external_test")
    ]
    for model in MODELS:
        current = frontier[frontier.model_family == model]
        eligible = current[current.mean_matching_coverage >= 0.50]
        best = eligible.sort_values("median_max_abs_point_smd").iloc[0] if len(eligible) else current.sort_values("median_max_abs_point_smd").iloc[0]
        lines.append(
            f"- {model}: best median max |point SMD| among calipers with at least 50% mean coverage is "
            f"{best.median_max_abs_point_smd:.3f} at q={best.caliper_quantile:.2f} "
            f"(coverage {best.mean_matching_coverage:.3f})."
        )
    lines.extend(["", "## Registered gate", "", f"- Conditional distribution gate: `{gate['conditional_distribution_gate']}`.", ""])
    for model, value in gate["evidence"].items():
        lines.append(f"- {model}: `{json.dumps(value, sort_keys=True)}`")
    lines.extend([
        "", "The gate requires adequate common support and point balance before interpreting any distribution result. "
        "A distribution signal with failed point balance is descriptive but cannot establish information beyond residual-point geometry.",
    ])
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    upstream = json.loads((INPUT / "status.json").read_text(encoding="utf-8"))
    input_name = "paired_sample_scores.csv.gz"
    expected = upstream["artifact_hashes"][input_name]
    actual = sha256(INPUT / input_name)
    if actual != expected:
        raise RuntimeError(f"Frozen Exp34A input hash mismatch: {actual} != {expected}")
    paired = pd.read_csv(INPUT / input_name)
    predictions, balance, matches, sensitivity, performance = run_folds(paired)
    pooled = pooled_performance(predictions, balance)
    inference = domain_inference(performance)
    sensitivity_summary = summarize_sensitivity(sensitivity)
    gate = gate_summary(pooled, inference, performance)
    outputs = {
        "conditional_predictions.csv.gz": (
            predictions, {"index": False, "compression": {"method": "gzip", "mtime": 0}}
        ),
        "matching_diagnostics.csv": (balance, {"index": False}),
        "accepted_matches.csv": (matches, {"index": False}),
        "caliper_sensitivity.csv": (sensitivity, {"index": False}),
        "caliper_sensitivity_summary.csv": (sensitivity_summary, {"index": False}),
        "domain_seed_performance.csv": (performance, {"index": False}),
        "pooled_performance.csv": (pooled, {"index": False}),
        "domain_inference.csv": (inference, {"index": False}),
    }
    for name, (frame, options) in outputs.items():
        frame.to_csv(OUTPUT / name, lineterminator="\n", **options)
    plot_summary(pooled, OUTPUT)
    write_report(pooled, inference, sensitivity_summary, gate)
    manifest = {
        "schema": "exp34b_point_matched_distribution_audit_v1",
        "input": str((INPUT / input_name).relative_to(ROOT)),
        "input_sha256": actual,
        "code_sha256": sha256(Path(__file__)),
        "caliper_quantile": CALIPER_QUANTILE,
        "caliper_sensitivity_grid": CALIPER_GRID,
        "matching_scope": "within model/seed/dataset/sample_id",
        "bootstrap_unit": "external_dataset_after_seed_averaging",
        "bootstrap_draws": N_BOOTSTRAP,
        "external_labels_read": False,
        "network_training": False,
    }
    write_json(OUTPUT / "protocol_manifest.json", manifest)
    artifact_names = [*outputs, "exp34b_summary.png", "report.md", "protocol_manifest.json"]
    write_json(OUTPUT / "status.json", {
        "schema": manifest["schema"], "status": "complete",
        **gate, "rows": len(predictions), "accepted_match_rows": len(matches),
        "artifact_hashes": {name: sha256(OUTPUT / name) for name in artifact_names},
    })


if __name__ == "__main__":
    main()
