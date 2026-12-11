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
├── experiment_supplement_decoder_comparison/
│   ├── Sun_Tran/, Sun_Plate/, Sun_Both/    # Hybrid PROSPECT-5B + neural correction decoders
│   ├── cloud_joint_training/               # Joint training pipeline & 5B alignment protocol
│   ├── analysis_five_decoders/             # Core 5-decoder geometry, closed-loop, forward & trait analyses
│   └── analysis_shared_geometry/           # Shared-6 subspace comparisons
├── experiment_supplement_defence_20261210/
│   ├── run_01/                             # Supplementary verification suite (P0-2..P0-4, P1-1..P1-3, metadata audit)
│   └── source_val_p11_control/             # In-domain source-validation OOF control for P1-1
├── manifests/                              # SHA-256 checkpoint locks & locked source split registry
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

## Data & Pretrained Checkpoints

To keep the Git repository lightweight and respect third-party dataset licensing, raw spectral datasets and 122 MB `.pt` checkpoints are **not** tracked in Git:

1. **Datasets**: Place the cleaned source/external datasets in `pinn_data_submission/` and `prospectpro_datasets/` following the paths referenced in `retrain_peng_5b_aligned_encoder.py`. The exact source train/validation split is locked in `manifests/source_split_registry.csv`.
2. **Pretrained Checkpoints**: The 25 formal five-decoder checkpoints (5 architectures × 5 seeds: `11, 22, 33, 44, 55`) are integrity-locked via SHA-256 in `manifests/loop_manifest.json` and `manifests/checkpoint_hashes.csv`.
3. **Experimental Result Tables & Figures**: Curated summary tables, figures, and verification reports are packaged separately in the companion result archive.

## Environment & Reproduction

```bash
# 1. Create environment (PyTorch, torchrtm, numpy, pandas, scipy, scikit-learn, matplotlib)
bash create_peng5b_conda_env.sh

# 2. Five-decoder geometry, closed-loop, forward decomposition & real-residual analyses
python experiment_supplement_decoder_comparison/analysis_five_decoders/fixed_geometry.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/pro_boundary.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/closed_loop.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/sun_5b_forward.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/sun_5b_real_residuals.py
python experiment_supplement_decoder_comparison/analysis_five_decoders/trait_accuracy.py

# 3. Supplementary verification suite (run_01 + in-domain P1-1 control)
python experiment_supplement_defence_20261210/run_01/P0-2_same_leaf/run.py
python experiment_supplement_defence_20261210/run_01/P0-3_refit/run.py
python experiment_supplement_defence_20261210/run_01/P0-4_boundary/run.py
python experiment_supplement_defence_20261210/run_01/P1-2_source_AUC/run.py
python experiment_supplement_defence_20261210/run_01/P1-3_batch_risk/run.py
python experiment_supplement_defence_20261210/source_val_p11_control/run_source_val_control.py
```
