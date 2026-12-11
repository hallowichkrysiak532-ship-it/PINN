"""Read-only source-validation (n=503) control check for P1-1 single-spectrum alarms.

Purpose:
In run_01/P1-1_missed_alarms, source-frozen q95 normal-channel thresholds were applied
only to external_test spectra, where 87.39% (783/896; 75.78% in QGRAD) of UNPERTURBED
spectra already exceeded the q95 threshold due to domain shift. This control applies
the same locked checkpoints, reference distributions, perturbations, and physical harm
cuts to clean vs perturbed source_validation spectra (n=503), using dataset-stratified
spectrum-level 5-fold out-of-fold (OOF) q95 thresholds as the primary metric (note: the
5-fold split treats individual spectra as units and includes 6 CABO spectra from 3 plant
groups crossing folds, so it is spectrum-level OOF rather than plant-independent CV;
the full-sample `normal_q95_frozen` column is recomputed from clean `normal_score` as an
in-sample check alongside archived `normal_q95_p11`, differing by 0.0058 on 5B seed 44
due to archived float32 ECDF rounding without affecting OOF results).

No upstream or run_01 files are modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("DEFENCE_TORCH_THREADS", "4")

DEST = Path(__file__).resolve().parent
RUN01 = DEST.parent / "run_01"
sys.path.insert(0, str(RUN01))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from audit_tools import (
    A,
    KEY,
    LOCK,
    MODELS,
    PRIMARY,
    SCALE,
    SEEDS,
    audit,
    csv,
    datasets,
    fg,
    locked_scores,
    normal_score,
    readlabels,
    runtime,
    savej,
    seedref,
    shift,
    system,
)


def wilson(k: int, n: int) -> tuple[float, float]:
    if not n:
        return (np.nan, np.nan)
    z = 1.95996398454
    p = k / n
    d = 1.0 + z * z / n
    mid = (p + z * z / (2.0 * n)) / d
    rad = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return float(mid - rad), float(mid + rad)


def compute_oof_q95(values: np.ndarray, strata: np.ndarray, q: float = 0.95) -> np.ndarray:
    """5-fold stratified out-of-fold empirical quantile to avoid in-sample thresholding."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261211)
    oof_th = np.empty(len(values), dtype=np.float64)
    for tr_idx, te_idx in skf.split(np.zeros(len(values)), strata):
        oof_th[te_idx] = float(np.quantile(values[tr_idx], q))
    return oof_th


def run_models(model_list: list[str]) -> None:
    t0 = time.time()
    proto = json.loads((RUN01 / "P1-1_missed_alarms" / "protocol.json").read_text(encoding="utf-8"))
    cut = proto["harm_cut_physical"]

    rt = runtime()
    _, ev, reg = datasets()
    reg = reg.reset_index(drop=True)
    src_idx = np.flatnonzero(reg.role == "source_validation")
    assert len(src_idx) == 503, f"Expected 503 source_validation rows, got {len(src_idx)}"

    x0 = ev[src_idx]
    raw = x0[:, 0, :2000].numpy().astype(np.float64)
    g = reg.iloc[src_idx].copy().reset_index(drop=True)
    strata = g["dataset"].to_numpy()

    # Exact same deterministic per-spectrum Gaussian noise rule as run_01/P1-1_missed_alarms/run.py
    noise = []
    for row in g.itertuples():
        key = f"20261210|{row.dataset}|{row.sample_id}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        noise.append(rng.normal(0.0, 0.005, 2000))
    noise = np.asarray(noise, dtype=np.float64)

    probes = [
        ("clean", raw),
        ("scale_plus_2pct", 1.02 * raw),
        ("offset_plus_0p005", raw + 0.005),
        ("shift_plus_1nm", shift(raw, 1)),
        ("shift_minus_1nm", shift(raw, -1)),
        ("Gaussian_sd_0p005", raw + noise),
    ]

    scores_dir = DEST / "scores"
    scores_dir.mkdir(exist_ok=True)
    checks = []

    for name in model_list:
        for seed in SEEDS:
            ts = time.time()
            tag = f"{name}_{seed}"
            out_path = scores_dir / f"{tag}.csv.gz"
            lock_path = scores_dir / f"{tag}.json"
            if out_path.is_file() and lock_path.is_file():
                old = json.loads(lock_path.read_text(encoding="utf-8"))
                if old.get("output_sha256") == audit.sha256(out_path) and old.get("weights_sha256") == LOCK[name, seed]:
                    checks.append(old)
                    print(f"Reusing verified {tag}", flush=True)
                    continue

            enc, dec = system(rt, name, seed)
            refpath = seedref(name, seed)
            ref = dict(np.load(refpath))

            # Verify against run_01 P1-1 archived thresholds
            p11_lock = json.loads((RUN01 / "P1-1_missed_alarms" / "scores" / f"{tag}.json").read_text(encoding="utf-8"))
            z_arc = locked_scores(name, seed, reg)
            arc_norm = z_arc.normal_conditional_index.to_numpy()[src_idx]

            # Clean forward pass
            b_clean = rt.base(enc, dec, x0)
            clean_state = b_clean["state"].astype(np.float64)
            clean_rmse = np.mean(b_clean["residual"][:, :2000].astype(np.float64) ** 2, axis=1) ** 0.5
            clean_norm = normal_score(rt, dec, b_clean, ref)

            # Consistency audit vs archived scores & P1-1 thresholds
            corr_arc = float(np.corrcoef(clean_norm, arc_norm)[0, 1])
            med_abs_diff = float(np.median(np.abs(clean_norm - arc_norm)))
            rmse_q95_frozen = float(np.quantile(clean_rmse, 0.95))
            norm_q95_frozen = float(np.quantile(clean_norm, 0.95))
            norm_q95_p11 = float(p11_lock["thresholds"]["normal"])
            rmse_q95_p11 = float(p11_lock["thresholds"]["RMSE"])
            assert abs(rmse_q95_frozen - rmse_q95_p11) < 1e-6, f"RMSE q95 mismatch: {rmse_q95_frozen} vs {rmse_q95_p11}"
            assert corr_arc > 0.995, f"Low correlation with archived normal score: {corr_arc}"

            # 5-fold stratified OOF q95 thresholds (eliminates in-sample clean circularity)
            rmse_q95_oof = compute_oof_q95(clean_rmse, strata, 0.95)
            norm_q95_oof = compute_oof_q95(clean_norm, strata, 0.95)

            rows = []
            for probe_name, proposed in probes:
                if probe_name == "clean":
                    b = b_clean
                    rm = clean_rmse
                    nm = clean_norm
                    clipped = np.zeros(len(g), dtype=int)
                else:
                    v = x0.clone()
                    v[:, 0, :2000] = torch.from_numpy(np.clip(proposed, 0.0, 1.0).astype("float32"))
                    b = rt.base(enc, dec, v)
                    rm = np.mean(b["residual"][:, :2000].astype(np.float64) ** 2, axis=1) ** 0.5
                    nm = normal_score(rt, dec, b, ref)
                    clipped = ((proposed < 0.0) | (proposed > 1.0)).sum(axis=1)

                rows.append(
                    g.assign(
                        model=name,
                        seed=seed,
                        probe=probe_name,
                        RMSE=rm,
                        normal=nm,
                        RMSE_q95_frozen=rmse_q95_frozen,
                        normal_q95_frozen=norm_q95_frozen,
                        normal_q95_p11=norm_q95_p11,
                        RMSE_q95_oof=rmse_q95_oof,
                        normal_q95_oof=norm_q95_oof,
                        clipped_bands=clipped,
                        **{"clean_" + t: clean_state[:, j] for t, j in PRIMARY.items()},
                        **{"pred_" + t: b["state"][:, j].astype(np.float64) for t, j in PRIMARY.items()},
                    )
                )

            res = pd.concat(rows, ignore_index=True)
            assert np.isfinite(res.select_dtypes(include=np.number)).all().all()
            csv(res, out_path)
            info = dict(
                model=name,
                seed=seed,
                weights_sha256=LOCK[name, seed],
                reference_sha256=audit.sha256(refpath),
                output_sha256=audit.sha256(out_path),
                rows=len(res),
                corr_with_archived_normal=corr_arc,
                median_abs_diff_archived_normal=med_abs_diff,
                rmse_q95_frozen=rmse_q95_frozen,
                rmse_q95_p11=rmse_q95_p11,
                normal_q95_frozen=norm_q95_frozen,
                normal_q95_p11=norm_q95_p11,
                elapsed_sec=round(time.time() - ts, 2),
            )
            savej(info, lock_path)
            checks.append(info)
            print(
                f"Done {tag}: {info['elapsed_sec']:.1f}s | corr_arc={corr_arc:.5f} | "
                f"norm_q95={norm_q95_frozen:.4f} (p11={norm_q95_p11:.4f})",
                flush=True,
            )

    # === POST-LABEL EVALUATION ===
    print("\nRunning post-label evaluation on source_validation (n=503)...", flush=True)
    all_raw = pd.concat(
        [pd.read_csv(scores_dir / f"{m}_{s}.csv.gz", dtype={"sample_id": str}) for m in model_list for s in SEEDS],
        ignore_index=True,
    )
    all_raw["RMSE_margin_frozen"] = all_raw["RMSE"] / all_raw["RMSE_q95_frozen"]
    all_raw["normal_margin_frozen"] = all_raw["normal"] / all_raw["normal_q95_frozen"]
    all_raw["RMSE_margin_oof"] = all_raw["RMSE"] / all_raw["RMSE_q95_oof"]
    all_raw["normal_margin_oof"] = all_raw["normal"] / all_raw["normal_q95_oof"]

    # 1. Pure detection summary (label-free): alarm rates, median margin, and clean-vs-perturbed AUROC
    det_rows = []
    # Seed-level AUROC & alarm rate, plus 5-seed median leaf-level alarm rate (exact P1-1 aggregation rule)
    leaf_lf = all_raw.groupby(["model", "probe", "dataset", "source_row_index", "sample_id"], as_index=False)[
        ["RMSE_margin_frozen", "normal_margin_frozen", "RMSE_margin_oof", "normal_margin_oof"]
    ].median()

    for name in model_list:
        mraw = all_raw[all_raw["model"] == name]
        mleaf = leaf_lf[leaf_lf["model"] == name]
        for probe_name in [p[0] for p in probes]:
            pl = mleaf[mleaf["probe"] == probe_name]
            aucs_r, aucs_n = [], []
            seed_alarm_r_f, seed_alarm_n_f = [], []
            seed_alarm_r_o, seed_alarm_n_o = [], []
            for s in SEEDS:
                c_s = mraw[(mraw["seed"] == s) & (mraw["probe"] == "clean")]
                p_s = mraw[(mraw["seed"] == s) & (mraw["probe"] == probe_name)]
                seed_alarm_r_f.append((p_s["RMSE_margin_frozen"] > 1.0).mean())
                seed_alarm_n_f.append((p_s["normal_margin_frozen"] > 1.0).mean())
                seed_alarm_r_o.append((p_s["RMSE_margin_oof"] > 1.0).mean())
                seed_alarm_n_o.append((p_s["normal_margin_oof"] > 1.0).mean())
                if probe_name != "clean":
                    y_bin = np.r_[np.zeros(len(c_s)), np.ones(len(p_s))]
                    aucs_r.append(roc_auc_score(y_bin, np.r_[c_s["RMSE"], p_s["RMSE"]]))
                    aucs_n.append(roc_auc_score(y_bin, np.r_[c_s["normal"], p_s["normal"]]))

            det_rows.append(
                dict(
                    model=name,
                    probe=probe_name,
                    n_spectra=len(pl),
                    RMSE_alarm_leaf_frozen_pct=(pl["RMSE_margin_frozen"] > 1.0).mean() * 100.0,
                    normal_alarm_leaf_frozen_pct=(pl["normal_margin_frozen"] > 1.0).mean() * 100.0,
                    RMSE_alarm_leaf_oof_pct=(pl["RMSE_margin_oof"] > 1.0).mean() * 100.0,
                    normal_alarm_leaf_oof_pct=(pl["normal_margin_oof"] > 1.0).mean() * 100.0,
                    RMSE_alarm_seed_mean_oof_pct=np.mean(seed_alarm_r_o) * 100.0,
                    normal_alarm_seed_mean_oof_pct=np.mean(seed_alarm_n_o) * 100.0,
                    RMSE_med_margin_oof=pl["RMSE_margin_oof"].median(),
                    normal_med_margin_oof=pl["normal_margin_oof"].median(),
                    RMSE_AUROC_vs_clean=np.mean(aucs_r) if aucs_r else np.nan,
                    normal_AUROC_vs_clean=np.mean(aucs_n) if aucs_n else np.nan,
                )
            )
    det_df = pd.DataFrame(det_rows)
    csv(det_df, DEST / "alarm_and_auroc_summary.csv")

    # Per-domain alarm rates (OOF q95, 5-seed median leaf level)
    dom_rows = []
    for (name, probe_name, ds), g_d in leaf_lf.groupby(["model", "probe", "dataset"]):
        dom_rows.append(
            dict(
                model=name,
                probe=probe_name,
                dataset=ds,
                n=len(g_d),
                RMSE_alarm_oof_pct=(g_d["RMSE_margin_oof"] > 1.0).mean() * 100.0,
                normal_alarm_oof_pct=(g_d["normal_margin_oof"] > 1.0).mean() * 100.0,
                RMSE_med_margin_oof=g_d["RMSE_margin_oof"].median(),
                normal_med_margin_oof=g_d["normal_margin_oof"].median(),
            )
        )
    csv(pd.DataFrame(dom_rows), DEST / "alarm_by_source_domain.csv")

    # 2. Join source_validation ground-truth labels and build exact 2x2 missed-damage quadrants
    yy = readlabels(reg)
    reg_lab = reg.assign(**{"truth_" + t: yy[:, i] for t, i in PRIMARY.items()})
    pert_raw = all_raw[all_raw["probe"] != "clean"].merge(reg_lab, on=KEY, validate="many_to_one")

    parts = []
    for t, i in PRIMARY.items():
        q = pert_raw[pert_raw["truth_" + t].notna()].copy()
        truth = q["truth_" + t]
        a = (q["clean_" + t] - truth).abs() * SCALE[i]
        b = (q["pred_" + t] - truth).abs() * SCALE[i]
        q = q.assign(
            trait=t,
            truth_physical=truth * SCALE[i],
            clean_abs_error=a,
            perturbed_abs_error=b,
            delta_e=b - a,
            drift=(q["pred_" + t] - q["clean_" + t]).abs() * SCALE[i],
        )
        parts.append(q)

    d = pd.concat(parts, ignore_index=True)
    assert (d["delta_e"].abs() <= d["drift"] + 1e-8).all()
    keys = ["model", "dataset", "source_row_index", "sample_id", "probe", "trait"]
    num = [
        "truth_physical",
        "clean_abs_error",
        "perturbed_abs_error",
        "delta_e",
        "drift",
        "RMSE_margin_frozen",
        "normal_margin_frozen",
        "RMSE_margin_oof",
        "normal_margin_oof",
    ]
    leaf = d.groupby(keys, as_index=False)[num].median()
    csv(leaf, DEST / "source_val_paired_drift_and_damage.csv.gz")

    q_rows = []
    for (name, t, probe_name), gp in leaf.groupby(["model", "trait", "probe"]):
        for mult in [0.5, 1.0, 2.0]:
            th = cut[t] * mult
            harm = gp["delta_e"].to_numpy() > th
            for th_mode in ["frozen", "oof"]:
                for det in ["RMSE", "normal"]:
                    alarm = gp[f"{det}_margin_{th_mode}"].to_numpy() > 1.0
                    tp = int(np.sum(harm & alarm))
                    fn = int(np.sum(harm & ~alarm))
                    fp = int(np.sum(~harm & alarm))
                    tn = int(np.sum(~harm & ~alarm))
                    den = tp + fn
                    wlo, whi = wilson(fn, den)
                    q_rows.append(
                        dict(
                            model=name,
                            trait=t,
                            probe=probe_name,
                            harm_multiplier=mult,
                            harm_threshold=th,
                            threshold_mode=th_mode,
                            detector=det,
                            n=len(gp),
                            TP=tp,
                            FN=fn,
                            FP=fp,
                            TN=tn,
                            n_harmed=den,
                            missed_fraction=fn / den if den else np.nan,
                            fp_rate=fp / (fp + tn) if (fp + tn) else np.nan,
                            wilson_low=wlo,
                            wilson_high=whi,
                        )
                    )
    qdf = pd.DataFrame(q_rows)
    assert ((qdf.TP + qdf.FN + qdf.FP + qdf.TN) == qdf.n).all()
    csv(qdf, DEST / "source_val_quadrants.csv")

    savej(
        dict(
            models=model_list,
            seeds=list(SEEDS),
            n_source_val=len(src_idx),
            harm_cut_physical=cut,
            total_elapsed_sec=round(time.time() - t0, 2),
            seed_checks=checks,
        ),
        DEST / "validation.json",
    )

    print("\n================ LABEL-FREE ALARM RATE & AUROC (SOURCE VAL n=503) ================")
    print(det_df.round(3).to_string(index=False))

    print("\n================ 2x2 MISSED-DAMAGE QUADRANTS (harm_multiplier=1.0, threshold_mode=oof, n_harmed>0) ================")
    qshow = qdf[(qdf["harm_multiplier"] == 1.0) & (qdf["threshold_mode"] == "oof") & (qdf["n_harmed"] > 0)]
    print(
        qshow[["model", "trait", "probe", "detector", "n", "n_harmed", "TP", "FN", "FP", "TN", "missed_fraction", "fp_rate"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["PROSPECT-5B", "PROSPECT-PRO"])
    args = parser.parse_args()
    ms = list(MODELS) if args.models == ["all"] else args.models
    run_models(ms)
