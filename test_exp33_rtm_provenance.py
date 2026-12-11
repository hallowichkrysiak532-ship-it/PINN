import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from exp33_rtm_provenance import (
    DATASETS,
    LOPEX_COMMIT,
    PROSPECT_COMMIT,
    PROSPECT_VERSION,
    SCHEMA,
    QualificationError,
    _file_sha256,
    assess_official_inversions,
    build_lopex_registries,
    compare_optical_constants,
    load_lopex_dataset,
    official_asset_specs,
    qualify_stage0,
    verify_source_lock,
)


class SyntheticExp33Assets:
    def __init__(self, root: Path, n_samples: int = 3) -> None:
        self.root = root
        self.n_samples = n_samples
        self.wavelength = np.arange(400, 2501)
        self.local_coefficients = root / "project_coefficients.csv"
        self._write_lopex()
        self._write_coefficients()
        self._write_lock()

    def _write_lopex(self) -> None:
        x = (self.wavelength - 400) / 2100.0
        for dataset_index, dataset in enumerate(DATASETS):
            base = self.root / "raw" / "lopex" / dataset
            base.mkdir(parents=True, exist_ok=True)
            samples = [f"sample#{i + 1}" for i in range(self.n_samples)]
            chemistry = pd.DataFrame(
                {
                    "EWT": 0.004 + 0.001 * np.arange(self.n_samples) + dataset_index * 1e-4,
                    "LMA": 0.010 + 0.002 * np.arange(self.n_samples) + dataset_index * 1e-4,
                    "Proteins_Belgium": 0.001 + 0.0002 * np.arange(self.n_samples),
                    "unused": np.arange(self.n_samples),
                }
            )
            chemistry.to_csv(base / "DataBioch.txt", sep="\t", index=False)
            reflectance = pd.DataFrame({"wavelength": self.wavelength})
            transmittance = pd.DataFrame({"wavelength": self.wavelength})
            for sample_index, sample in enumerate(samples):
                offset = dataset_index * 0.01 + sample_index * 0.002
                reflectance[sample] = 0.05 + 0.35 * x + offset
                transmittance[sample] = 0.02 + 0.25 * x + 0.5 * offset
            reflectance.to_csv(base / "ReflectanceData.txt", sep="\t", index=False)
            transmittance.to_csv(base / "TransmittanceData.txt", sep="\t", index=False)

    def _write_coefficients(self) -> None:
        x = (self.wavelength - 400) / 2100.0
        official = pd.DataFrame(
            {
                "lambda": self.wavelength,
                "nrefrac": 1.5 - 0.2 * x,
                "sac_chl": 0.1 * (1 - x),
                "sac_car": 0.08 * (1 - x),
                "sac_ant": 0.05 * (1 - x),
                "sac_brown": 0.03 * (1 - x),
                "sac_ewt": 0.2 * x,
                "sac_lma": 0.15 * x,
                "sac_prot": 0.12 * x,
                "sac_cbc": 0.10 * x,
            }
        )
        official_path = self.root / "raw" / "prospect" / "dataSpec_PRO_v2.txt"
        official_path.parent.mkdir(parents=True, exist_ok=True)
        official.to_csv(official_path, sep="\t", index=False)
        (official_path.parent / "DESCRIPTION").write_text(
            f"Package: prospect\nVersion: {PROSPECT_VERSION}\n", encoding="utf-8"
        )
        pd.DataFrame(
            {
                "WL": official["lambda"],
                "n": official["nrefrac"],
                "Cab": official["sac_chl"],
                "Car": official["sac_car"],
                "Anth": official["sac_ant"],
                "Brown": official["sac_brown"],
                "Cw": official["sac_ewt"],
                "Prot": official["sac_prot"],
                "CBC": official["sac_cbc"],
            }
        ).to_csv(self.local_coefficients, index=False)

    def _write_lock(self) -> None:
        files = []
        for spec in official_asset_specs():
            path = self.root / spec["relative_path"]
            files.append(
                {
                    **spec,
                    "bytes": path.stat().st_size,
                    "sha256": _file_sha256(path),
                }
            )
        lock = {
            "schema": SCHEMA,
            "prospect": {
                "version": PROSPECT_VERSION,
                "commit": PROSPECT_COMMIT,
            },
            "lopex": {"commit": LOPEX_COMMIT},
            "files": files,
        }
        (self.root / "source_lock.json").write_text(
            json.dumps(lock, indent=2), encoding="utf-8"
        )


class Exp33ProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.assets = SyntheticExp33Assets(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_stage0_qualifies_frozen_splits_and_constants(self) -> None:
        output_root = self.root / "outputs"
        status = qualify_stage0(
            self.root,
            output_root,
            self.assets.local_coefficients,
            require_lock=True,
        )
        self.assertEqual(status["stage0"]["status"], "pass")
        self.assertEqual(status["overall_route"], "stage0_qualified_stage1_pending")
        output = output_root / "exp33_rtm_data_provenance_v1"
        datasets = pd.read_csv(output / "dataset_registry.csv")
        samples = pd.read_csv(output / "sample_registry.csv.gz")
        self.assertEqual(set(datasets["dataset"]), set(DATASETS))
        self.assertEqual(len(samples), 4 * self.assets.n_samples)
        self.assertEqual(int((samples["split"] == "CAL").sum()), 6)
        self.assertEqual(int((samples["split"] == "VAL").sum()), 6)
        self.assertLess(float(samples["lma_definition_error"].abs().max()), 1e-14)

    def test_source_lock_detects_tampering(self) -> None:
        verify_source_lock(self.root)
        path = self.root / "raw" / "lopex" / "LOPEX_DRY_CAL" / "DataBioch.txt"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(QualificationError, "modified"):
            verify_source_lock(self.root)

    def test_wavelength_mismatch_is_a_hard_failure(self) -> None:
        path = (
            self.root
            / "raw"
            / "lopex"
            / "LOPEX_FRESH_VAL"
            / "ReflectanceData.txt"
        )
        frame = pd.read_csv(path, sep="\t")
        frame.loc[10, "wavelength"] = 9999
        frame.to_csv(path, sep="\t", index=False)
        with self.assertRaisesRegex(QualificationError, "wavelength grid"):
            load_lopex_dataset(self.root, "LOPEX_FRESH_VAL")

    def test_exact_cal_val_spectral_duplicate_is_rejected(self) -> None:
        source = self.root / "raw" / "lopex" / "LOPEX_DRY_CAL"
        target = self.root / "raw" / "lopex" / "LOPEX_DRY_VAL"
        for filename in ("ReflectanceData.txt", "TransmittanceData.txt"):
            target.joinpath(filename).write_bytes(source.joinpath(filename).read_bytes())
        with self.assertRaisesRegex(QualificationError, "duplicates"):
            build_lopex_registries(self.root)

    def test_coefficient_difference_is_reported_not_hidden(self) -> None:
        local = pd.read_csv(self.assets.local_coefficients)
        local.loc[100, "Prot"] += 1e-5
        local.to_csv(self.assets.local_coefficients, index=False)
        comparison, status = compare_optical_constants(
            self.root, self.assets.local_coefficients
        )
        self.assertFalse(status["passed"])
        prot = comparison[comparison["project_column"] == "Prot"].iloc[0]
        self.assertFalse(bool(prot["within_registered_tolerance"]))
        self.assertGreater(float(prot["max_abs_difference"]), 0)

    def test_r_assessment_keeps_cal_val_separate_and_marks_stage2_partial(self) -> None:
        _, registry, _ = build_lopex_registries(self.root)
        rows = []
        for protocol, scale in (("official_rt", 1.01), ("r_only_n_prior", 1.05)):
            for sample in registry.itertuples(index=False):
                prot = sample.prot_measured * scale
                cbc = sample.cbc_derived * scale
                rows.append(
                    {
                        "dataset": sample.dataset,
                        "sample_id": sample.sample_id,
                        "protocol": protocol,
                        "ewt": sample.ewt_measured * scale,
                        "prot": prot,
                        "cbc": cbc,
                        "lma_model": prot + cbc,
                        "n_struct": np.nan if protocol == "official_rt" else 1.5,
                    }
                )
        predictions_path = self.root / "official_predictions.csv"
        pd.DataFrame(rows).to_csv(predictions_path, index=False)
        output = self.root / "assessment"
        status = assess_official_inversions(predictions_path, registry, output)
        self.assertTrue(status["stage1_official_baseline_pass"])
        self.assertTrue(status["stage2_r_only_n_prior_quantified"])
        self.assertFalse(status["stage2_current_project_r_only_present"])
        self.assertFalse(status["stage2_complete"])
        metrics = pd.read_csv(output / "official_inversion_metrics.csv")
        self.assertEqual(set(metrics["split"]), {"CAL", "VAL"})
        self.assertEqual(set(metrics["state"]), {"dry", "fresh"})


if __name__ == "__main__":
    unittest.main()
