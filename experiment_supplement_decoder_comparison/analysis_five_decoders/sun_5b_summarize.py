"""Paired source-reference and downstream checks for the three Sun decoders versus 5B."""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from fixed_geometry import FIVE, OUT, SEEDS, sun
from sun_5b_real_residuals import DEST, MODELS, PRED_TRAITS, SCHEMA, audit


METRICS = ("point_index", "distribution_index", "conditional_distribution_index",
           "residual_conditional_index", "tangent_conditional_index", "normal_conditional_index")
KEYS = ["role", "dataset", "source_row_index", "sample_id"]
BS_SEED, REPEATS = 20260912, 4000


def read_locked_rows():
    expected_reg = pd.read_csv(audit.OUTPUT/"evaluation_registry.csv", dtype={"sample_id":str})
    locked = json.loads((OUT/"loop_manifest.json").read_text(encoding="utf-8"))
    weights = {(x["model"],x["seed"]): x["file_sha256"] for x in locked["checkpoints"]}
    records, metadata = [], []
    for name in MODELS:
        for seed in SEEDS:
            path = DEST/"seeds"/name/f"seed_{seed}"
            info = json.loads((path/"complete.json").read_text(encoding="utf-8"))
            if (info["schema"] != SCHEMA or info["checkpoint_sha256"] != weights[name,seed]
                    or info["rows_sha256"] != audit.sha256(path/"audit.csv.gz")
                    or info["reference_sha256"] != audit.sha256(path/"reference.npz")):
                raise ValueError(f"Invalid frozen audit for {name} seed {seed}")
            data = pd.read_csv(path/"audit.csv.gz", dtype={"sample_id":str})
            pd.testing.assert_frame_equal(data[KEYS], expected_reg[KEYS], check_dtype=False)
            if set(data.model_family) != {name} or set(data.seed) != {seed}:
                raise ValueError(f"Unexpected run identity {name}/{seed}")
            with np.load(path/"reference.npz") as ref:
                point = (data[list(audit.POINT_FEATURES)].to_numpy()-ref["point_center"])/ref["point_scale"]
                shape = (data[list(audit.DIST_FEATURES)].to_numpy()-ref["dist_center"])/ref["dist_scale"]
                residual = shape-point@ref["ridge_coef"].T-ref["ridge_intercept"]
                reconstructed = np.sqrt(np.mean(residual**2,axis=1))
                np.testing.assert_allclose(reconstructed,data.conditional_distribution_index,rtol=1e-5,atol=1e-5)
                info["frozen_score_max_abs_difference"] = float(np.abs(reconstructed-data.conditional_distribution_index).max())
            info["effective_rank_counts"] = data.effective_rank.astype(int).value_counts().to_dict()
            records.append(data)
            metadata.append(info)
    rows = pd.concat(records, ignore_index=True)
    audit.write_json(DEST/"manifest.json", dict(
        schema=SCHEMA, model_families=list(MODELS), seeds=list(SEEDS), chart=list(sun.TRAITS),
        calibration_per_source=128, calibration_rows=640, evaluation_per_domain_max=128,
        calibration_seed=audit.Config().calibration_seed,
        registry_sha256={f:audit.sha256(audit.OUTPUT/f) for f in ("calibration_registry.csv","evaluation_registry.csv")},
        eval_role_counts=expected_reg.role.value_counts().to_dict(), neural_training_during_audit=False,
        external_labels_used_to_fit_scores=False, wavelength_nm=[400,2399], forward="FP32 CPU",
        residual_reference="per seed and model, fitted on the same source-training rows only",
        finite_difference_step=0.01, svd_relative_cutoff=0.0001, ridge_alpha=10, bootstrap_replicates=REPEATS,
        source_domains=5, external_domains=7,
        bootstrap_seed=BS_SEED, model_records=metadata))
    return rows


def auc_matrices(frame, val_names, ext_names):
    positives = [frame[frame.dataset.eq(name)] for name in ext_names]
    negatives = [frame[frame.dataset.eq(name)] for name in val_names]
    sizes = np.outer([len(p) for p in positives], [len(n) for n in negatives])
    if sizes.min() == 0:
        raise ValueError("Missing domain in paired resampling")
    counts = np.empty((len(METRICS), *sizes.shape))
    for k, metric in enumerate(METRICS):
        for j, negative in enumerate(negatives):
            sorted_neg = np.sort(negative[metric].to_numpy())
            for i, positive in enumerate(positives):
                pos = positive[metric].to_numpy()
                counts[k,i,j] = 0.5*(np.searchsorted(sorted_neg,pos,"left").sum() +
                                     np.searchsorted(sorted_neg,pos,"right").sum())
    return counts, sizes


def intervals(x):
    return tuple(np.quantile(x, [0.025,0.975]).astype(float))


def domain_auc(rows):
    val_names = sorted(rows.loc[rows.role.eq("source_validation"),"dataset"].unique())
    ext_names = sorted(rows.loc[rows.role.eq("external_test"),"dataset"].unique())
    rng = np.random.default_rng(BS_SEED)
    draws = []
    for _ in range(REPEATS):
        e = np.bincount(rng.integers(len(ext_names), size=len(ext_names)), minlength=len(ext_names))
        v = np.bincount(rng.integers(len(val_names), size=len(val_names)), minlength=len(val_names))
        draws.append(np.outer(e,v).ravel())
    draws = np.asarray(draws)
    seed_rows, sampled = [], {}
    for model in MODELS:
        matrices = []
        for seed in SEEDS:
            frame = rows[rows.model_family.eq(model) & rows.seed.eq(seed)]
            counts, sizes = auc_matrices(frame,val_names,ext_names)
            values = counts.sum(axis=(1,2))/sizes.sum()
            y = frame.role.eq("external_test")
            for i, metric in enumerate(METRICS):
                expected = roc_auc_score(y,frame[metric])
                np.testing.assert_allclose(values[i],expected,atol=1e-12,rtol=0)
                seed_rows.append(dict(model=model, seed=seed, metric=metric, auc=expected))
            matrices.append(counts)
        weighted = draws @ np.mean(matrices,axis=0).reshape(len(METRICS),-1).T
        sampled[model] = weighted / (draws @ sizes.ravel())[:,None]
    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv(DEST/"auc_by_seed.csv",index=False)
    wide = seeds.pivot(index=["metric","seed"], columns="model", values="auc")
    summary, gains = [], []
    for model in MODELS:
        for k, metric in enumerate(METRICS):
            this = wide.loc[metric,model]
            diff = this - wide.loc[metric,FIVE]
            lo,hi = intervals(sampled[model][:,k])
            dlo,dhi = intervals(sampled[model][:,k]-sampled[FIVE][:,k])
            summary.append(dict(model=model,metric=metric,auc=this.mean(),seed_min=this.min(),seed_max=this.max(),
                                ci_low=lo,ci_high=hi,delta_vs_5b=diff.mean(),delta_low=dlo,delta_high=dhi,
                                seeds_higher_than_5b=int((diff>0).sum())))
        k = METRICS.index("conditional_distribution_index")
        d = sampled[model][:,k] - sampled[model][:,0]
        gap = wide.loc[METRICS[k],model] - wide.loc[METRICS[0],model]
        lo,hi = intervals(d)
        gains.append(dict(model=model,conditional_minus_point=gap.mean(),seed_min=gap.min(),seed_max=gap.max(),
                          ci_low=lo,ci_high=hi))
    result = pd.DataFrame(summary)
    result.to_csv(DEST/"auc_comparison.csv",index=False)
    pd.DataFrame(gains).to_csv(DEST/"conditional_vs_point.csv",index=False)
    original = pd.read_csv(audit.OUTPUT/"role_shift_auc_by_seed.csv").query("model_family=='Peng5B' and geometry=='shared6'")
    check = seeds[seeds.model.eq(FIVE)].merge(original[["seed","metric","external_vs_validation_auc"]],
                                              on=["seed","metric"],validate="one_to_one")
    if len(check) != 3*len(SEEDS):
        raise ValueError("Missing archived 5B AUC entries")
    check["delta_cpu_minus_archived"] = check.auc-check.external_vs_validation_auc
    check.to_csv(DEST/"fiveb_reproduction.csv",index=False)
    return result


def clean_contrasts(rows):
    metrics = ["reflectance_rms","reflectance_normal_rms","reflectance_normal_fraction",
               *audit.POINT_FEATURES,*audit.DIST_FEATURES,"point_index","distribution_index",
               "conditional_distribution_index","normal_conditional_index"]
    per_domain = rows.groupby(["role","dataset","seed","model_family"])[metrics].mean().reset_index()
    per_domain.to_csv(DEST/"clean_by_domain_seed.csv",index=False)
    by_seed = rows.groupby(["role","seed","model_family"])[metrics].mean().reset_index()
    by_seed.groupby(["role","model_family"])[metrics].mean().reset_index().to_csv(DEST/"clean_summary.csv",index=False)
    combined = rows.set_index(["model_family","seed",*KEYS])[metrics].sort_index()
    contrasts = []
    for name in sun.VARIANTS:
        for seed in SEEDS:
            for role in ("source_validation","external_test"):
                x,y = combined.loc[(name,seed,role)], combined.loc[(FIVE,seed,role)]
                if not x.index.equals(y.index):
                    raise ValueError("Unpaired clean residual comparison")
                for metric in metrics:
                    delta = (x[metric]-y[metric]).mean()
                    pooled_sd = np.sqrt((x[metric].var()+y[metric].var())/2)
                    contrasts.append(dict(model=name,seed=seed,role=role,metric=metric,
                                          mean_difference=delta, effect=delta/max(pooled_sd,audit.EPS),
                                          spearman=x[metric].corr(y[metric],method="spearman")))
    pd.DataFrame(contrasts).to_csv(DEST/"clean_paired_contrasts.csv",index=False)


def error_association(rows):
    # Read evaluation labels only after all 20 reference fits, scores and hashes are frozen.
    from source_encoder_scorecard_error_linkage import load_target_labels
    _, source, _, _ = sun.load_comparison_data()
    external = load_target_labels()
    registered = rows[KEYS].drop_duplicates().copy()
    parts = []
    for (role,name), part in registered.groupby(["role","dataset"],sort=False):
        if role == "source_validation":
            values = source[name][1].numpy()[part.source_row_index.to_numpy()]
        else:
            tensor,ids = external[name]
            index = pd.Index(ids)
            ix = index.get_indexer(part.sample_id)
            if np.any(ix<0) or not index.is_unique:
                raise ValueError(f"Unmatched trait labels for {name}")
            values = tensor.numpy()[ix]
        parts.append(part.assign(**{f"true_{t}":values[:,i] for t,i in zip(PRED_TRAITS,(1,2,5))}))
    labelled = rows.merge(pd.concat(parts),on=KEYS,how="left",validate="many_to_one")
    diagnostics = ("reflectance_rms","point_index","conditional_distribution_index","normal_conditional_index")
    units = []
    for (role,name,model,seed), part in labelled.groupby(["role","dataset","model_family","seed"]):
        for trait in PRED_TRAITS:
            valid = part[f"true_{trait}"].notna()
            error = (part.loc[valid,f"true_{trait}"]-part.loc[valid,f"pred_{trait}"]).abs()
            if len(error)<10 or error.nunique()<2:
                continue
            for metric in diagnostics:
                rho = spearmanr(part.loc[valid,metric],error).statistic
                units.append(dict(role=role,dataset=name,model=model,seed=seed,trait=trait,
                                  metric=metric,n=len(error),rho=rho))
    df = pd.DataFrame(units)
    if not np.isfinite(df.rho).all():
        raise ValueError("Undefined within-domain rank correlation")
    df.to_csv(DEST/"error_ranks_by_domain_trait_seed.csv",index=False)
    unit = df.groupby(["role","model","metric","dataset","trait"]).rho.mean().reset_index()
    result = unit.groupby(["role","model","metric"]).agg(
        mean_rho=("rho","mean"),median_rho=("rho","median"),min_unit=("rho","min"),
        max_unit=("rho","max"),positive_units=("rho",lambda x:(x>0).sum()),units=("rho","count")).reset_index()
    result.to_csv(DEST/"error_ranks_summary.csv",index=False)
    return result


def combined_summary(auc,risk):
    fixed = pd.read_csv(OUT/"fixed_summary.csv").query("role=='all' and chart=='shared6' and probe=='measured_shift_1nm'")
    shift = pd.read_csv(OUT/"loop_summary.csv").query("role=='all' and probe=='measured_shift_1nm'").set_index("model")
    loop = pd.read_csv(OUT/"loop_summary.csv")
    probes = loop[(loop.role=="all") & (loop.generator==FIVE) & loop.probe.str.startswith("state_")]
    angle = pd.read_csv(OUT/"pair_summary.csv").query("role=='all' and first==@FIVE").set_index("second")
    task = pd.read_csv(OUT/"trait_accuracy/scores_by_model.csv").pivot(index="model",columns="role",values="macro_mse")
    r = fixed.set_index("model").loc[list(MODELS),["tangent_fraction"]].rename(columns={"tangent_fraction":"measured_shift_tangent"})
    r["max_angle_to_5b_deg"] = angle.max_angle_deg
    r.loc[FIVE,"max_angle_to_5b_deg"] = 0
    r["measured_shift_gain"] = shift.response_gain
    r["measured_shift_residual_normal"] = shift.normal_at_local6
    r["fiveb_state_target_error"] = probes.groupby("model").state6_relative_error.mean()
    r["source_trait_mse"],r["external_trait_mse"] = task.source_validation,task.external
    r["cabo_validation_trait_mse"] = task.CABO_48_val_anchors
    correction = pd.read_csv(DEST/"forward_correction_summary.csv").query("role=='all'").set_index("model")
    parts = ["total_reduction_pct","tangent_contribution_pp","normal_contribution_pp"]
    r = r.join(correction[[*parts,"correction_tangent_fraction"]])
    r.loc[FIVE,parts] = 0
    swaps = pd.read_csv(DEST/"encoder_swap_summary.csv").query("role=='validation'").set_index("model")
    r["registered_val_spectral_mse_change_pct"] = -swaps.registered_gain_pct
    r["fitted_val_spectral_mse_change_pct"] = -swaps.fitted_gain_pct
    r.loc[FIVE,["registered_val_spectral_mse_change_pct","fitted_val_spectral_mse_change_pct"]] = 0
    r = r.join(auc.pivot(index="model",columns="metric",values="auc").add_suffix("_auc"))
    rr = risk.query("role=='external_test' and metric=='conditional_distribution_index'").set_index("model")
    r["external_within_domain_error_rho"] = rr.mean_rho
    r.to_csv(DEST/"comparison_summary.csv")


if __name__ == "__main__":
    rows = read_locked_rows()
    result = domain_auc(rows)
    clean_contrasts(rows)
    # Frozen scores and cross-decoder comparisons are complete before the labelled diagnostic.
    risk = error_association(rows)
    combined_summary(result,risk)
    print(f"Verified and summarized {len(rows)} paired evaluation rows.",flush=True)
