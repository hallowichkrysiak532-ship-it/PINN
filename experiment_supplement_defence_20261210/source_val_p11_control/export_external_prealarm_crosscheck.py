"""Export direct leaf-level cross-check table for PROSPECT-5B external pre-alarming (52/58).

Joins:
- run_01/P1-2_source_AUC/clean_scores.csv.gz (unperturbed external_test + source_validation)
- run_01/P1-1_missed_alarms/scores/PROSPECT-5B_*.csv.gz (perturbed +1 nm external_test)
- run_01/P1-1_missed_alarms/paired_drift_and_damage.csv.gz (paired Cab delta_e on QGRAD)

Read-only on run_01. Outputs:
- external_5B_prealarm_crosscheck.csv (all 896 external leaves)
- external_5B_prealarm_summary.json (exact denominators 896, 128, 126, 58 and counts)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parent
RUN01 = DEST.parent / "run_01"


def main() -> None:
    proto = json.loads((RUN01 / "P1-1_missed_alarms" / "protocol.json").read_text(encoding="utf-8"))
    cab_cut = float(proto["harm_cut_physical"]["Cab"])

    clean = pd.read_csv(RUN01 / "P1-2_source_AUC" / "clean_scores.csv.gz", dtype={"sample_id": str})
    c5 = clean[clean["model"] == "PROSPECT-5B"].copy()
    src5 = c5[c5["role"] == "source_validation"]
    ext5 = c5[c5["role"] == "external_test"].copy()

    # Exact archived P1-1 thresholds per seed (verified identical to clean source_validation q95)
    p11_parts = []
    th_map = {}
    for seed in (11, 22, 33, 44, 55):
        lock = json.loads((RUN01 / "P1-1_missed_alarms" / "scores" / f"PROSPECT-5B_{seed}.json").read_text(encoding="utf-8"))
        r_q95 = float(lock["thresholds"]["RMSE"])
        n_q95 = float(lock["thresholds"]["normal"])
        th_map[seed] = (r_q95, n_q95)
        sg = src5[src5["seed"] == seed]
        assert abs(sg["RMSE"].quantile(0.95) - r_q95) < 1e-6
        assert abs(sg["normal"].quantile(0.95) - n_q95) < 1e-6
        df = pd.read_csv(RUN01 / "P1-1_missed_alarms" / "scores" / f"PROSPECT-5B_{seed}.csv.gz", dtype={"sample_id": str})
        p11_parts.append(df[df["probe"] == "shift_plus_1nm"])

    ext5["clean_RMSE_margin"] = ext5.apply(lambda r: r["RMSE"] / th_map[int(r["seed"])][0], axis=1)
    ext5["clean_normal_margin"] = ext5.apply(lambda r: r["normal"] / th_map[int(r["seed"])][1], axis=1)
    clean_leaf = ext5.groupby(["dataset", "source_row_index", "sample_id"], as_index=False)[
        ["clean_RMSE_margin", "clean_normal_margin"]
    ].median()

    p11 = pd.concat(p11_parts, ignore_index=True)
    p11["shift1nm_RMSE_margin"] = p11["RMSE"] / p11["RMSE_q95"]
    p11["shift1nm_normal_margin"] = p11["normal"] / p11["normal_q95"]
    pert_leaf = p11.groupby(["dataset", "source_row_index", "sample_id", "common224"], as_index=False)[
        ["shift1nm_RMSE_margin", "shift1nm_normal_margin"]
    ].median()

    merged = pert_leaf.merge(clean_leaf, on=["dataset", "source_row_index", "sample_id"], validate="one_to_one")
    assert len(merged) == 896

    merged["clean_RMSE_alarm"] = merged["clean_RMSE_margin"] > 1.0
    merged["clean_normal_alarm"] = merged["clean_normal_margin"] > 1.0
    merged["shift1nm_RMSE_alarm"] = merged["shift1nm_RMSE_margin"] > 1.0
    merged["shift1nm_normal_alarm"] = merged["shift1nm_normal_margin"] > 1.0

    # Join Cab paired damage (QGRAD n=126)
    pd_df = pd.read_csv(RUN01 / "P1-1_missed_alarms" / "paired_drift_and_damage.csv.gz", dtype={"sample_id": str})
    cab = pd_df[
        (pd_df["model"] == "PROSPECT-5B")
        & (pd_df["trait"] == "Cab")
        & (pd_df["probe"] == "shift_plus_1nm")
    ][["dataset", "source_row_index", "sample_id", "truth_physical", "clean_abs_error", "perturbed_abs_error", "delta_e", "drift"]].rename(
        columns={
            "truth_physical": "Cab_truth",
            "clean_abs_error": "Cab_clean_abs_error",
            "perturbed_abs_error": "Cab_shift1nm_abs_error",
            "delta_e": "Cab_delta_e",
            "drift": "Cab_drift",
        }
    )
    merged = merged.merge(cab, on=["dataset", "source_row_index", "sample_id"], how="left", validate="one_to_one")
    merged["has_Cab_label"] = merged["Cab_delta_e"].notna()
    harmed_col = pd.Series(pd.NA, index=merged.index, dtype="boolean")
    has_lab = merged["has_Cab_label"]
    harmed_col.loc[has_lab] = (merged.loc[has_lab, "Cab_delta_e"] > cab_cut).to_numpy()
    merged["Cab_harmed_1x"] = harmed_col

    cols = [
        "dataset", "source_row_index", "sample_id", "common224",
        "clean_RMSE_margin", "clean_normal_margin", "clean_RMSE_alarm", "clean_normal_alarm",
        "shift1nm_RMSE_margin", "shift1nm_normal_margin", "shift1nm_RMSE_alarm", "shift1nm_normal_alarm",
        "has_Cab_label", "Cab_truth", "Cab_clean_abs_error", "Cab_shift1nm_abs_error", "Cab_delta_e", "Cab_drift", "Cab_harmed_1x",
    ]
    merged = merged[cols].sort_values(["dataset", "source_row_index"]).reset_index(drop=True)
    merged.to_csv(DEST / "external_5B_prealarm_crosscheck.csv", index=False, encoding="utf-8-sig", float_format="%.12g")

    qgrad_all = merged[merged["dataset"] == "QGRAD"]
    qgrad_cab = qgrad_all[qgrad_all["has_Cab_label"]]
    harmed = qgrad_cab[qgrad_cab["Cab_harmed_1x"].fillna(False)]
    unharmed = qgrad_cab[~qgrad_cab["Cab_harmed_1x"].fillna(False)]

    summary = {
        "model": "PROSPECT-5B",
        "probe": "shift_plus_1nm",
        "Cab_harm_cut_ug_cm2": cab_cut,
        "denominators": {
            "all_external_spectra": int(len(merged)),
            "QGRAD_all_spectra": int(len(qgrad_all)),
            "QGRAD_Cab_labelled_spectra": int(len(qgrad_cab)),
            "QGRAD_Cab_harmed_spectra": int(len(harmed)),
            "QGRAD_Cab_unharmed_spectra": int(len(unharmed)),
        },
        "all_external_896": {
            "clean_normal_alarm_count": int(merged["clean_normal_alarm"].sum()),
            "clean_normal_alarm_pct": round(float(merged["clean_normal_alarm"].mean() * 100), 2),
            "shift1nm_normal_alarm_count": int(merged["shift1nm_normal_alarm"].sum()),
            "shift1nm_normal_alarm_pct": round(float(merged["shift1nm_normal_alarm"].mean() * 100), 2),
            "clean_RMSE_alarm_count": int(merged["clean_RMSE_alarm"].sum()),
            "shift1nm_RMSE_alarm_count": int(merged["shift1nm_RMSE_alarm"].sum()),
        },
        "QGRAD_all_128": {
            "clean_normal_alarm_count": int(qgrad_all["clean_normal_alarm"].sum()),
            "clean_normal_alarm_pct": round(float(qgrad_all["clean_normal_alarm"].mean() * 100), 2),
            "shift1nm_normal_alarm_count": int(qgrad_all["shift1nm_normal_alarm"].sum()),
            "shift1nm_normal_alarm_pct": round(float(qgrad_all["shift1nm_normal_alarm"].mean() * 100), 2),
            "clean_RMSE_alarm_count": int(qgrad_all["clean_RMSE_alarm"].sum()),
            "shift1nm_RMSE_alarm_count": int(qgrad_all["shift1nm_RMSE_alarm"].sum()),
        },
        "QGRAD_Cab_harmed_58": {
            "prealarmed_clean_normal": int(harmed["clean_normal_alarm"].sum()),
            "prealarmed_clean_normal_pct": round(float(harmed["clean_normal_alarm"].mean() * 100), 2),
            "alarmed_after_shift1nm_normal": int(harmed["shift1nm_normal_alarm"].sum()),
            "newly_alarmed_by_shift1nm_normal": int((~harmed["clean_normal_alarm"] & harmed["shift1nm_normal_alarm"]).sum()),
            "missed_after_shift1nm_normal": int((~harmed["shift1nm_normal_alarm"]).sum()),
            "missed_after_shift1nm_RMSE": int((~harmed["shift1nm_RMSE_alarm"]).sum()),
        },
        "QGRAD_Cab_unharmed_68": {
            "prealarmed_clean_normal": int(unharmed["clean_normal_alarm"].sum()),
            "alarmed_after_shift1nm_normal": int(unharmed["shift1nm_normal_alarm"].sum()),
            "newly_alarmed_by_shift1nm_normal": int((~unharmed["clean_normal_alarm"] & unharmed["shift1nm_normal_alarm"]).sum()),
            "alarmed_after_shift1nm_RMSE": int(unharmed["shift1nm_RMSE_alarm"].sum()),
        },
    }
    (DEST / "external_5B_prealarm_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
