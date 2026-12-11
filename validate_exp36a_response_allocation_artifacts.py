"""Independent structural and hash validation for Exp36A artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output_source_signed_residual_distribution/exp36a_response_allocation_construct_validity_v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    status = json.loads((OUTPUT / "status.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUTPUT / "protocol_manifest.json").read_text(encoding="utf-8"))
    post = json.loads((OUTPUT / "postanalysis_status.json").read_text(encoding="utf-8"))
    evidence = json.loads((OUTPUT / "evidence.json").read_text(encoding="utf-8"))
    assert status["status"] == "complete"
    assert status["network_training"] is False
    assert status["external_labels_read"] is False
    assert manifest["trait_error_labels_read"] is False
    assert manifest["transmittance_labels_read"] is False
    assert manifest["selection_from_external"] is False
    for name, expected in status["artifact_hashes"].items():
        assert sha256(OUTPUT / name) == expected, name
    for name, expected in post["artifacts"].items():
        assert sha256(OUTPUT / name) == expected, name

    scores = pd.read_csv(OUTPUT / "controller_sample_scores.csv.gz")
    assert len(scores) == 19440
    assert scores[[
        "model_family", "seed", "dataset", "sample_id", "family", "controller"
    ]].duplicated().sum() == 0
    assert set(scores.model_family) == {"PengPRO", "Peng5B"}
    assert set(scores.seed) == {11, 22, 33, 44, 55}
    assert set(scores.family) == {
        "scale", "wavelength_shift", "noise",
        "state_single_cw", "state_joint_matched",
    }
    assert set(scores[scores.controller == "target_oracle"].mechanism) == {"matched_state"}
    assert len(scores[scores.controller == "actual"]) == 3600
    assert np.isfinite(scores.allocation_identity_relative_error).all()
    assert np.isfinite(scores.normal_balance_relative_error).all()
    assert scores.allocation_identity_relative_error.max() < 1e-5
    assert scores.normal_balance_relative_error.max() < 1e-5

    replay = pd.read_csv(OUTPUT / "actual_replay_audit.csv")
    assert replay[replay.metric_group == "core"].max_abs_difference.max() < 1e-4
    assert replay[replay.metric_group == "distribution"].max_abs_difference.max() < 0.05
    assert all(evidence["gates"][name] for name in (
        "actual_replay_core_pass",
        "actual_distribution_replay_tolerance_pass",
        "allocation_identity_pass",
        "normal_balance_pass",
        "reverse_controller_changes_point_bacc",
    ))

    performance = pd.read_csv(OUTPUT / "mechanism_performance.csv")
    pooled = performance[
        (performance.representation == "point")
        & (performance.seed.astype(str) == "pooled")
    ].pivot(index="model_family", columns="controller", values="balanced_accuracy")
    assert abs(pooled.loc["PengPRO", "actual"] - 0.9091269841269841) < 1e-12
    assert abs(pooled.loc["Peng5B", "actual"] - 0.9059523809523810) < 1e-12
    assert (pooled["reverse_lsq"] < pooled["actual"] - 0.20).all()
    assert (pooled["frozen"] > 0.75).all()

    result = {
        "status": "pass",
        "rows": len(scores),
        "models": sorted(scores.model_family.unique()),
        "seeds": sorted(map(int, scores.seed.unique())),
        "actual_replay_core_max_abs_difference": float(
            replay[replay.metric_group == "core"].max_abs_difference.max()
        ),
        "allocation_identity_max_relative_error": float(
            scores.allocation_identity_relative_error.max()
        ),
        "normal_balance_max_relative_error": float(
            scores.normal_balance_relative_error.max()
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
