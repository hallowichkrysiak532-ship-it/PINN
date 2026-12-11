# Physics-Guided Leaf Trait Inversion: Compensation, Boundary Geometry, and Residual Structure

Official code repository for the study:
> *When Spectral Agreement Does Not Ensure Reliable Leaf Trait Retrieval: Physical Compensation and Residual Structure in Physics-Guided Inversion*

## Repository Structure

```text
.
├── retrain_peng_pro_adapted_encoder.py     # SunEnc-PRO (5-seed aligned training)
├── retrain_peng_5b_aligned_encoder.py      # SunEnc-5B (5-seed aligned training)
├── exp31a_clean_retrain.py                 # StructEnc-PRO (source-only 5-seed training)
├── pinn_paper_encoder_baseline.py          # 8-head spectral encoder definition
├── exp34a_*, exp34c_*, exp35a_*            # Residual scorecard & dose-response analyses
├── exp36a_*, exp36b_*, exp36c_*            # Construct validity, geometry control, real-residual audit
├── source_*.py, gaussian_copula_models.py  # Shared residual distribution & copula primitives
├── test_*.py                               # Unit tests for core mathematical & copula primitives
├── experiment_supplement_decoder_comparison/
│   ├── Sun_Tran/, Sun_Plate/, Sun_Both/    # Hybrid PROSPECT-5B + neural correction decoders
│   ├── cloud_joint_training/               # Joint training scripts & 5B alignment protocol
│   ├── analysis_five_decoders/             # Core 5-decoder geometry, closed-loop, forward & trait scripts
│   │   └── results/loop_manifest.json      # Locked SHA-256 manifest (expected path for run_01/common.py)
│   └── analysis_shared_geometry/           # Shared-6 subspace comparison scripts
├── experiment_supplement_defence_20261210/
│   ├── run_01/                             # Supplementary verification suite (P0-2..P0-4, P1-1..P1-3, metadata audit)
│   └── source_val_p11_control/             # In-domain spectrum-level OOF control & 52/58 pre-alarm cross-check
├── experiment_v3_20260812/formal_24gb/exp31a_source_only_models_v1/
│   └── source_split_registry.csv           # Locked source train/validation split registry
├── manifests/                              # Consolidated copies of SHA-256 locks & registries
└── create_peng5b_conda_env.sh              # Conda environment setup reference
```

## Systems Compared

| Unified Paper Name | Code Identifier | Description |
|---|---|---|
| `SunEnc-5B` | `PROSPECT-5B` | 8-head encoder + frozen pure PROSPECT-5B decoder |
| `SunEnc-PRO` | `PROSPECT-PRO` | 8-head encoder + frozen pure PROSPECT-PRO decoder |
| `SunEnc-5B-Tran` | `Sun_Tran` | Hybrid decoder with transmittance neural correction |
| `SunEnc-5B-Plate` | `Sun_Plate` | Hybrid decoder with plate-reflectance neural correction |
| `SunEnc-5B-Both` | `Sun_Both` | Hybrid decoder with both transmittance & plate corrections |
| `StructEnc-PRO` | `V12d` / `Exp31A` | Structured encoder baseline with frozen PROSPECT-PRO |

## Clean-Checkout vs. Full Reproduction

### 1. Commands Runnable Immediately on a Clean Checkout (No External Data Needed)

After installing the Python environment (`PyTorch`, `torchrtm`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `pytest`; plus `mistune` if running `run_01/00_protocol/report.py` to render the HTML summary), the following checks run directly on a clean checkout:

```bash
# Verify standalone mathematical/copula/encoder unit tests (93 passed on a clean checkout;
# test_registered_notebook_source_hashes requires the original SI_code_PINN.ipynb omitted from Git)
pytest test_gaussian_copula_models.py test_source_empirical_copula.py test_copula_transfer_primitives.py test_pinn_paper_encoder_baseline.py -k "not test_registered_notebook_source_hashes"

# Verify run_01/common.py resolves manifests cleanly on this layout
python -c "import sys; sys.path.insert(0, 'experiment_supplement_defence_20261210/run_01'); import common; print('Locked checkpoints:', len(common.LOCK))"
```

### 2. Separately Provisioned Inputs Required for Full Experiment Reproduction

Because GitHub blocks files >100 MB and third-party ecological datasets carry separate redistribution licenses, the following binary/data inputs are **not** stored in Git and must be placed at the paths below before running the full evaluation scripts:

| Artifact | Target Path Relative to Repo Root | Notes |
|---|---|---|
| Cleaned source & external spectra/traits + `CoefMat.csv` | `pinn_data_submission/` and `prospectpro_datasets/` | Split locked by `manifests/source_split_registry.csv` |
| Raw field metadata (only for `00_protocol/metadata.py`, `geography.py`, `cluster_check.py`) | `../../datasets/数据集testing/` (or override `raw` path) | Original QGRAD, Japan-Belgium, and `UW/uwgreenhousesoyancillary-2.csv` field tables |
| 25 formal five-decoder checkpoints (`best.pt`, ~122 MB each) & validation logs | `peng_5b_exp31a_aligned_v1_formal_8gb_2gpu/seed_*/{best.pt,best_validation_metrics.csv}`, `experiment_cross_encoder_20260908/peng_pro_exp31a_aligned_v2_formal_24gb/seed_*/{best.pt,best_validation_metrics.csv}`, `experiment_supplement_decoder_comparison/cloud_joint_training/runs/formal/{Sun_Tran,Sun_Plate,Sun_Both}/seed_*/{best.pt,best_validation.csv}` | SHA-256 locked in `manifests/loop_manifest.json` and `manifests/checkpoint_hashes.csv`; `best_validation*.csv` is required by `trait_accuracy.py` |
| `StructEnc-PRO` (`Exp31A`) 5-seed checkpoints | `experiment_v3_20260812/formal_24gb/exp31a_source_only_models_v1/` | Trained via `exp31a_clean_retrain.py` (training module driven by notebook/caller script) |
| Upstream frozen reference caches, anchors & registries (`reference.npz`, `reference_shared6.npz`, `common_anchor_payload.npz`, `projection_summary.csv`, `plate_cabo_train_validation.csv`, `evaluation_registry.csv`, `calibration_registry.csv`, `forward_correction_by_leaf.csv.gz`) | Generated by Stage A below (`exp36b`, `exp36c`, `analysis_shared_geometry/compare.py`, and `analysis_five_decoders/*`) | Required by `experiment_supplement_defence_20261210/run_01/` and `source_val_p11_control/` |
| Historical equal-energy risk-stress inputs (only for `P1-1_missed_alarms/equal_energy.py`) | `output_source_signed_residual_distribution/residual_distribution_risk_stress_v1/{source_paired_risk_features.csv.gz,source_unit_evaluation.csv,target_label_free_lock.json}` | `source_paired_risk_features.csv.gz` SHA-256: `0ad36fadb8d5cb407c25827dc6841dce82f07e6c666aa98c15f24383fcab38e0`. Supply these three archived files directly (regenerating them via `source_residual_distribution_risk_stress.py --phase label-free` additionally requires archived Exp31E outputs, Exp20A `source_wavelength_scale.npy`, and `shared_transfer_v1/frozen_shared_models.npz`, which are outside this lightweight code repo) |

### 3. Full Reproduction Sequence (Once Inputs Above Are In Place)

```bash
# Stage A: Upstream geometry/residual caches & five-decoder core analyses
python exp36b_cross_decoder_geometry_control.py
python exp36c_shared_geometry_real_residual_audit.py
python experiment_supplement_decoder_comparison/analysis_shared_geometry/compare.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/fixed_geometry.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/pro_boundary.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/closed_loop.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/sun_5b_forward.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/check_plate_cabo_splits.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/sun_5b_real_residuals.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/trait_accuracy.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/sun_5b_summarize.py

# Stage B: Supplementary defence verification suite (or run all via run_01/run_all.ps1; legacy verify.py is opt-in via -IncludeLegacyDraftVerify)
python experiment_supplement_defence_20261210/run_01/P0-2_same_leaf/run.py
python experiment_supplement_defence_20261210/run_01/P0-2_same_leaf/pairwise.py
python experiment_supplement_defence_20261210/run_01/P0-3_refit/run.py
python experiment_supplement_defence_20261210/run_01/P0-4_boundary/run.py
python experiment_supplement_defence_20261210/run_01/P1-2_source_AUC/run.py
python experiment_supplement_defence_20261210/run_01/P1-2_source_AUC/validate_random.py
python experiment_supplement_defence_20261210/run_01/P1-3_batch_risk/run.py
python experiment_supplement_defence_20261210/run_01/00_protocol/metadata.py
python experiment_supplement_defence_20261210/run_01/00_protocol/geography.py
# Requires residual_distribution_risk_stress_v1 inputs (see table above)
python experiment_supplement_defence_20261210/run_01/P1-1_missed_alarms/equal_energy.py
python experiment_supplement_defence_20261210/run_01/P1-1_missed_alarms/run.py
python experiment_supplement_defence_20261210/run_01/P1-1_missed_alarms/postlabel.py
python experiment_supplement_defence_20261210/run_01/P1-1_missed_alarms/cluster_check.py
python experiment_supplement_defence_20261210/run_01/00_protocol/report.py

# Stage C: In-domain spectrum-level OOF control & external 52/58 pre-alarm cross-check
python experiment_supplement_defence_20261210/source_val_p11_control/run_source_val_control.py --models PROSPECT-5B PROSPECT-PRO
python experiment_supplement_defence_20261210/source_val_p11_control/export_external_prealarm_crosscheck.py
```

## Notes on Archived Checksums & Historical Validators

- **`cloud_joint_training/SHA256SUMS`**: Archived from the original 30-file cloud training bundle (which also included raw CSV datasets and the `torchrtm` wheel excluded from Git); only the tracked training code/protocol files are present in this repository.
- **`manifests/defence_run01_files_sha256.csv`**: Byte-level SHA-256 lock of the raw local `run_01` output archive (153 files). Note that Git line-ending normalization (LF vs. CRLF on Windows) may change raw text-file hashes inside a Git working tree relative to the original local archive.
- **`run_01/00_protocol/verify.py`**: Historical pre-backfill integrity check written specifically for the 2026-12-10 draft Word document (which asserted exactly 6 pending placeholders); it should not be used to validate the finalized post-backfill Word document.
