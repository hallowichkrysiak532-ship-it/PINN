"""Check shared and PRO-specific projections against feasible directions at zero pigment."""

from itertools import combinations

import numpy as np
import pandas as pd

from fixed_geometry import CFG, MODELS, OUT, PHYSICAL, PRO, SEEDS, inputs, native_jac, setup, shared6_jacobian, sun


def fit_faces(j, vectors, bounded):
    """Project all columns of vectors onto the cone with the specified coefficients >= 0."""
    power = np.sum(vectors**2, axis=0)
    best = np.full(len(power), -np.inf)
    linear = None
    coef_full = None
    for count in range(len(bounded) + 1):
        for active in combinations(bounded, count):
            free = [k for k in range(j.shape[1]) if k not in active]
            design = j[:, free]
            coef = np.linalg.lstsq(design, vectors, rcond=CFG.rank_cutoff)[0]
            fit = 1 - np.sum((vectors - design @ coef)**2, axis=0) / power
            if count == 0:
                linear, coef_full = fit, coef
            feasible = np.ones(len(power), dtype=bool)
            for pos, index in enumerate(free):
                if index in bounded:
                    feasible &= coef[pos] >= -1e-12
            best = np.maximum(best, np.where(feasible, fit, -np.inf))
    if not np.isfinite(best).all() or (best > linear + 1e-9).any() or (best < -1e-9).any():
        raise ValueError("Invalid projection onto a feasible face")
    return linear, best, coef_full


def pro_charts(rt, theta, reg, refs, chosen):
    native = native_jac(rt, refs[PRO], theta)
    six = shared6_jacobian(native, theta)
    a = native[:, :, 3:4]
    c = native[:, :, 6:7] - 0.1*native[:, :, 7:8]
    charts = {
        "named6": (six, (3,)), "plus_anth": (np.concatenate((six, a), axis=2), (3, 6)),
        "plus_composition": (np.concatenate((six, c), axis=2), (3,)),
        "full8": (np.concatenate((six, a, c), axis=2), (3, 6)),
    }
    rows = []
    for i, anchor in reg.iterrows():
        v = np.stack([data[i] for data in chosen.values()], axis=1)
        for name, (j, bounded) in charts.items():
            linear, feasible, coef = fit_faces(j[i], v, bounded)
            for col, family in enumerate(chosen):
                rows.append(dict(anchor_id=anchor.anchor_id, role=anchor.role, probe=family, chart=name,
                                 linear_fraction=linear[col], feasible_fraction=feasible[col],
                                 linear_brown_negative=float(coef[3, col] < 0),
                                 linear_anth_negative=float(coef[6, col] < 0) if 6 in bounded else np.nan))
    leaf = pd.DataFrame(rows)
    leaf.to_csv(OUT / "pro_boundary_by_leaf.csv.gz", index=False)
    summary = sun.by_split(leaf).groupby(["role", "probe", "chart"]).agg(
        linear_fraction=("linear_fraction", "mean"), feasible_fraction=("feasible_fraction", "mean"),
        fraction_brown_negative=("linear_brown_negative", "mean"),
        fraction_anth_negative=("linear_anth_negative", "mean")).reset_index()
    summary.to_csv(OUT / "pro_boundary.csv", index=False)
    print(f"Checked {len(leaf)} PRO constrained projections.", flush=True)


def common_chart(rt, theta, reg, refs, chosen):
    rows = []
    for name in MODELS:
        for seed in ((0,) if name in PHYSICAL else SEEDS):
            model = refs[name] if name in PHYSICAL else sun.load_sun(name, seed)[0]
            jac = sun.control.shared_jacobian(rt, model, theta, CFG.jacobian_step)
            for i, anchor in reg.iterrows():
                vectors = np.stack([data[i] for data in chosen.values()], axis=1)
                linear, feasible, coef = fit_faces(jac[i], vectors, (3,))
                for k, family in enumerate(chosen):
                    rows.append(dict(anchor_id=anchor.anchor_id, role=anchor.role, seed=seed, model=name,
                                     probe=family, linear_fraction=linear[k], feasible_fraction=feasible[k],
                                     linear_brown_negative=float(coef[3, k] < 0)))
        print(f"Checked shared feasible chart for {name}", flush=True)
    leaf = pd.DataFrame(rows)
    leaf.to_csv(OUT / "shared_boundary_by_leaf.csv.gz", index=False)
    seed = sun.by_split(leaf).groupby(["role", "model", "probe", "seed"]).agg(
        linear_fraction=("linear_fraction", "mean"), feasible_fraction=("feasible_fraction", "mean"),
        fraction_brown_negative=("linear_brown_negative", "mean")).reset_index()
    seed.to_csv(OUT / "shared_boundary_by_seed.csv", index=False)
    seed.groupby(["role", "model", "probe"]).agg(
        n_repeats=("seed", "size"), linear_fraction=("linear_fraction", "mean"),
        feasible_fraction=("feasible_fraction", "mean"), fraction_brown_negative=("fraction_brown_negative", "mean"),
    ).reset_index().to_csv(OUT / "shared_boundary.csv", index=False)


def main():
    rt = setup()
    _, theta, reg, refs, _, probes, _ = inputs(rt)
    interior = theta[:, [0, 1, 2, 5, 6, 7]]
    if np.any(theta[:, [3, 4]] != 0) or interior.min() <= 0 or interior.max() >= 1:
        raise ValueError("Only Anth and Brown should be at their bounds in this control")
    chosen = {k: v for (k, _), v in probes.items() if not k.startswith("state_")}
    chosen["negated_shift_vector"] = -chosen["acq_shift_1nm"]
    pro_charts(rt, theta, reg, refs, chosen)
    common_chart(rt, theta, reg, refs, chosen)


if __name__ == "__main__":
    main()
