"""Integrity and protocol checks for formal Exp36C artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import exp36c_shared_geometry_real_residual_audit as exp36c


OUTPUT = exp36c.OUTPUT


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    manifest = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == exp36c.SCHEMA
    assert manifest["external_labels_read"] is False
    assert manifest["network_training"] is False
    assert manifest["selection_on_external"] is False
    for name, digest in manifest["files"].items():
        path = OUTPUT / name
        assert path.is_file(), name
        assert sha256(path) == digest, f"hash mismatch: {name}"

    calibration = pd.read_csv(OUTPUT / "calibration_registry.csv")
    evaluation = pd.read_csv(OUTPUT / "evaluation_registry.csv")
    assert len(calibration) == 640
    assert calibration.groupby("dataset").size().to_dict() == {
        "Angers": 128, "CABO": 128, "IFGG": 128, "Lopex": 128, "UW": 128,
    }
    assert len(evaluation) == 1399
    assert evaluation.groupby("role").size().to_dict() == {
        "external_test": 896, "source_validation": 503,
    }
    assert evaluation.groupby(["role", "dataset"]).size().max() <= 128
    assert not evaluation.duplicated(["role", "dataset", "source_row_index"]).any()

    rows = pd.read_csv(OUTPUT / "real_spectrum_audit_rows.csv.gz")
    assert len(rows) == 27980
    assert set(rows.model_family) == {"PengPRO", "Peng5B"}
    assert set(rows.seed) == {11, 22, 33, 44, 55}
    assert set(rows.geometry) == {"native", "shared6"}
    assert not rows.duplicated([
        "model_family", "seed", "geometry", "role", "dataset", "source_row_index"
    ]).any()
    assert (rows.groupby(["model_family", "seed", "geometry"]).size() == 1399).all()
    numeric = [*exp36c.POINT_FEATURES, *exp36c.DIST_FEATURES, "effective_rank", "point_index", "distribution_index", "conditional_distribution_index"]
    assert np.isfinite(rows[numeric].to_numpy()).all()

    key = ["model_family", "seed", "role", "dataset", "source_row_index", "sample_id"]
    paired = rows.pivot(index=key, columns="geometry", values=list(exp36c.DIST_FEATURES))
    residual_features = [name for name in exp36c.DIST_FEATURES if name.startswith("residual_")]
    for feature in residual_features:
        assert np.max(np.abs(paired[(feature, "native")] - paired[(feature, "shared6")])) == 0.0
    assert set(rows.query("model_family == 'PengPRO' and geometry == 'native'").effective_rank) == {8.0}
    assert set(rows.query("model_family == 'PengPRO' and geometry == 'shared6'").effective_rank) == {6.0}
    assert set(rows.query("model_family == 'Peng5B' and geometry == 'shared6'").effective_rank) == {6.0}

    for model in exp36c.MODELS:
        for seed in exp36c.SEEDS:
            cache = OUTPUT / "seed_cache" / f"{model}_{seed}"
            complete = json.loads((cache / "complete.json").read_text(encoding="utf-8"))
            assert complete["rows"] == 2798
            assert sha256(cache / "audit_rows.csv.gz") == complete["audit_rows_sha256"]
            for name, digest in complete["reference_hashes"].items():
                assert sha256(cache / name) == digest

    auc = pd.read_csv(OUTPUT / "role_shift_auc_by_seed.csv")
    component_auc = pd.read_csv(OUTPUT / "component_role_shift_auc.csv")
    assert len(auc) == 60 and len(component_auc) == 120
    assert auc.external_vs_validation_auc.between(0, 1).all()
    assert component_auc.external_vs_validation_auc.between(0, 1).all()
    result = {
        "status": "passed",
        "calibration_rows": len(calibration),
        "evaluation_spectra": len(evaluation),
        "audit_rows": len(rows),
        "raw_residual_geometry_invariance": True,
        "conditional_distribution_auc_range": [
            float(auc.query("metric == 'conditional_distribution_index'").external_vs_validation_auc.min()),
            float(auc.query("metric == 'conditional_distribution_index'").external_vs_validation_auc.max()),
        ],
    }
    (OUTPUT / "validation_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
