"""Integrity and design-contract checks for the formal Exp36B artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output_source_signed_residual_distribution/exp36b_cross_decoder_geometry_control_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "exp36b_cross_decoder_geometry_control_v1"
    for name, digest in manifest["files"].items():
        path = OUTPUT / name
        assert path.is_file(), name
        assert sha256(path) == digest, f"hash mismatch: {name}"

    registry = pd.read_csv(OUTPUT / "common_anchor_registry.csv")
    with np.load(OUTPUT / "common_anchor_payload.npz") as payload:
        observed = payload["observed"]
        state = payload["normalized_state"]
    assert len(registry) == 96 and registry.anchor_id.is_unique
    assert registry.groupby("role").size().to_dict() == {"train": 48, "validation": 48}
    assert observed.shape == (96, 2001) and state.shape == (96, 8)
    assert np.isfinite(observed).all() and np.isfinite(state).all()
    assert np.max(np.abs(state[:, 3])) == 0.0

    geometry = pd.read_csv(OUTPUT / "geometry_by_anchor.csv")
    assert len(geometry) == 96 and geometry.anchor_id.is_unique
    assert set(geometry.native_rank_pro) == {8}
    assert set(geometry.native_rank_5b) == {6}
    assert set(geometry.shared_rank_pro) == {6}
    assert set(geometry.shared_rank_5b) == {6}
    for column in ("native_rm_angle_max_deg", "shared_angle_max_deg"):
        assert geometry[column].between(0.0, 90.0 + 1e-8).all(), column

    fixed = pd.read_csv(OUTPUT / "fixed_j_probe_allocation.csv.gz")
    assert len(fixed) == 2880
    assert fixed.probe_id.nunique() == 1440
    assert (fixed.groupby("probe_id").size() == 2).all()
    assert (fixed.groupby("probe_id").audit_model.nunique() == 2).all()
    for column in ("native_tangent_fraction", "rank_matched_tangent_fraction", "shared_tangent_fraction"):
        assert fixed[column].between(-1e-8, 1.0 + 1e-6).all(), column

    closed = pd.read_csv(OUTPUT / "closed_loop_common_probe_rows.csv.gz")
    assert len(closed) == 14400
    assert set(closed.seed) == {11, 22, 33, 44, 55}
    assert set(closed.model_family) == {"PengPRO", "Peng5B"}
    assert (closed.groupby(["probe_id", "model_family", "seed"]).size() == 1).all()
    assert (closed.groupby("probe_id").size() == 10).all()
    for column in (
        "input_tangent_fraction", "response_gain", "response_alignment",
        "response_error_ratio", "residual_change_normal_fraction", "state_delta_norm",
    ):
        assert np.isfinite(closed[column]).all(), column
    assert closed.input_tangent_fraction.between(-1e-8, 1.0 + 1e-6).all()
    assert closed.residual_change_normal_fraction.between(-1e-8, 1.0 + 1e-6).all()
    state_rows = closed.shared_trait != "none"
    assert np.isfinite(closed.loc[state_rows, "state_target_relative_error"]).all()
    assert closed.loc[~state_rows, "state_target_relative_error"].isna().all()

    contrasts = pd.read_csv(OUTPUT / "paired_seed_model_contrasts.csv")
    shift_normal = contrasts[
        (contrasts.family == "acq_shift_1nm")
        & (contrasts.metric == "residual_change_normal_fraction")
    ].iloc[0]
    assert shift_normal.negative_seeds == 5 and shift_normal.positive_seeds == 0

    result = {
        "status": "passed",
        "anchors": len(registry),
        "fixed_j_rows": len(fixed),
        "closed_loop_rows": len(closed),
        "native_ranks": {"PengPRO": 8, "Peng5B": 6},
        "shared_max_angle_median_deg": float(geometry.shared_angle_max_deg.median()),
        "shift_normal_fraction_PRO_minus_5B": float(shift_normal.mean_PRO_minus_5B),
    }
    (OUTPUT / "validation_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
