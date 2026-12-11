"""Exp33: qualify the PROSPECT-PRO model--data provenance package.

This module deliberately contains no neural-network training.  It freezes and
audits the official LOPEX-PRO calibration/validation assets, compares this
project's optical constants with a pinned official ``prospect`` release, and
ingests externally generated R inversion results without mixing CAL and VAL.

The numerical R and Torch runners live in ``exp33_official_reference.R`` and
``exp33_torch_alignment.py``.  Missing external results are reported as
pending/blocked states; they are never silently treated as passes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import quote
from urllib.request import Request, urlopen

import argparse
import hashlib
import json
import math
import os
import tempfile

import numpy as np
import pandas as pd


SCHEMA = "exp33_rtm_data_provenance_v1"
OUTPUT_NAME = "exp33_rtm_data_provenance_v1"

# Frozen before downloading or inspecting any Exp33 numerical result.
PROSPECT_VERSION = "2.0.0"
PROSPECT_COMMIT = "0df0f4fa6dab1ca659e3c72b52800bf470503733"
LOPEX_COMMIT = "561ff7753d7f82688b1f8a18e36bacbd709786d3"

PROSPECT_PROJECT = "jbferet/prospect"
LOPEX_PROJECT = "jbferet/myshareddata"

DATASETS: dict[str, dict[str, str]] = {
    "LOPEX_DRY_CAL": {"state": "dry", "split": "CAL"},
    "LOPEX_FRESH_CAL": {"state": "fresh", "split": "CAL"},
    "LOPEX_DRY_VAL": {"state": "dry", "split": "VAL"},
    "LOPEX_FRESH_VAL": {"state": "fresh", "split": "VAL"},
}
LOPEX_FILES = ("DataBioch.txt", "ReflectanceData.txt", "TransmittanceData.txt")

OFFICIAL_COEFFICIENT_PATH = "data-raw/dataSpec_PRO_v2.txt"
OFFICIAL_DESCRIPTION_PATH = "DESCRIPTION"
LOCAL_COEFFICIENT_DEFAULT = Path("pinn_data_submission/PROSPECT_PRO_CoefMat.csv")

COEFFICIENT_MAP = {
    "WL": "lambda",
    "n": "nrefrac",
    "Cab": "sac_chl",
    "Car": "sac_car",
    "Anth": "sac_ant",
    "Brown": "sac_brown",
    "Cw": "sac_ewt",
    "Prot": "sac_prot",
    "CBC": "sac_cbc",
}

TRAIT_UNITS = {
    "N": "dimensionless leaf structure parameter",
    "Cab": "microgram cm^-2",
    "Car": "microgram cm^-2",
    "Anth": "microgram cm^-2",
    "Brown": "arbitrary unit",
    "Cw": "g cm^-2 (equivalent water thickness)",
    "Prot": "g cm^-2",
    "CBC": "g cm^-2",
    "LMA": "g cm^-2; measured LMA and derived Prot + CBC",
}


class QualificationError(RuntimeError):
    """Raised when an Exp33 provenance invariant is violated."""


@dataclass(frozen=True)
class Exp33Config:
    expected_wavelength_start: int = 400
    expected_wavelength_end: int = 2500
    project_wavelength_end: int = 2400
    coefficient_atol: float = 1e-12
    coefficient_rtol: float = 1e-10
    optical_lower_bound: float = -0.05
    optical_upper_bound: float = 1.05
    official_min_finite_fraction: float = 0.90
    official_val_min_spearman: float = 0.0
    torch_forward_rmse_max: float = 1e-6
    torch_forward_max_abs_max: float = 1e-5


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(dict(payload)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode("ascii"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def _gitlab_raw_url(project: str, revision: str, path: str) -> str:
    project_id = quote(project, safe="")
    file_id = quote(path, safe="")
    return (
        f"https://gitlab.com/api/v4/projects/{project_id}/repository/files/"
        f"{file_id}/raw?ref={revision}"
    )


def official_asset_specs() -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []
    for dataset in DATASETS:
        for filename in LOPEX_FILES:
            source_path = f"LOP/{dataset}/{filename}"
            specs.append(
                {
                    "kind": "lopex",
                    "revision": LOPEX_COMMIT,
                    "source_path": source_path,
                    "relative_path": f"raw/lopex/{dataset}/{filename}",
                    "url": _gitlab_raw_url(LOPEX_PROJECT, LOPEX_COMMIT, source_path),
                }
            )
    for source_path, filename in (
        (OFFICIAL_COEFFICIENT_PATH, "dataSpec_PRO_v2.txt"),
        (OFFICIAL_DESCRIPTION_PATH, "DESCRIPTION"),
    ):
        specs.append(
            {
                "kind": "prospect",
                "revision": PROSPECT_COMMIT,
                "source_path": source_path,
                "relative_path": f"raw/prospect/{filename}",
                "url": _gitlab_raw_url(
                    PROSPECT_PROJECT, PROSPECT_COMMIT, source_path
                ),
            }
        )
    return specs


def _download_bytes(url: str, timeout: int = 120) -> bytes:
    request = Request(url, headers={"User-Agent": f"{SCHEMA}/1.0"})
    with urlopen(request, timeout=timeout) as response:
        payload = response.read()
    if not payload:
        raise QualificationError(f"Official asset download returned no bytes: {url}")
    return payload


def download_official_assets(asset_root: str | Path) -> dict[str, Any]:
    """Download pinned official files and create an immutable byte-level lock."""

    root = Path(asset_root).expanduser().resolve()
    lock_path = root / "source_lock.json"
    if lock_path.exists():
        return verify_source_lock(root)

    files: list[dict[str, Any]] = []
    for spec in official_asset_specs():
        destination = root / spec["relative_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = _download_bytes(spec["url"])
        remote_sha = hashlib.sha256(payload).hexdigest()
        if destination.exists():
            existing_sha = _file_sha256(destination)
            if existing_sha != remote_sha:
                raise QualificationError(
                    f"Existing unlocked asset differs from pinned remote: {destination}"
                )
        else:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, delete=False
            ) as handle:
                handle.write(payload)
                temporary = Path(handle.name)
            os.replace(temporary, destination)
        files.append(
            {
                **spec,
                "bytes": len(payload),
                "sha256": remote_sha,
            }
        )

    lock = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prospect": {
            "project": PROSPECT_PROJECT,
            "version": PROSPECT_VERSION,
            "commit": PROSPECT_COMMIT,
        },
        "lopex": {"project": LOPEX_PROJECT, "commit": LOPEX_COMMIT},
        "files": files,
    }
    _write_json(lock_path, lock)
    return verify_source_lock(root)


def verify_source_lock(asset_root: str | Path) -> dict[str, Any]:
    root = Path(asset_root).expanduser().resolve()
    lock_path = root / "source_lock.json"
    if not lock_path.exists():
        raise QualificationError(f"Missing immutable source lock: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("schema") != SCHEMA:
        raise QualificationError("Exp33 source lock schema mismatch.")
    if lock.get("prospect", {}).get("commit") != PROSPECT_COMMIT:
        raise QualificationError("Pinned prospect commit differs from the protocol.")
    if lock.get("lopex", {}).get("commit") != LOPEX_COMMIT:
        raise QualificationError("Pinned LOPEX commit differs from the protocol.")
    expected_paths = {item["relative_path"] for item in official_asset_specs()}
    locked_paths = {item.get("relative_path") for item in lock.get("files", [])}
    if locked_paths != expected_paths:
        raise QualificationError("Source lock file registry is incomplete or unexpected.")
    for item in lock["files"]:
        path = root / item["relative_path"]
        if not path.is_file():
            raise QualificationError(f"Locked asset is missing: {path}")
        if _file_sha256(path) != item["sha256"]:
            raise QualificationError(f"Locked asset was modified: {path}")
        if path.stat().st_size != int(item["bytes"]):
            raise QualificationError(f"Locked asset size changed: {path}")
    return lock


def _read_tsv(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, sep="\t")
    except Exception as exc:  # pragma: no cover - pandas supplies details
        raise QualificationError(f"Cannot parse official table {path}: {exc}") from exc
    if frame.empty:
        raise QualificationError(f"Official table is empty: {path}")
    return frame


def _require_finite(frame: pd.DataFrame, label: str) -> np.ndarray:
    try:
        array = frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise QualificationError(f"{label} contains non-numeric values.") from exc
    if not np.isfinite(array).all():
        raise QualificationError(f"{label} contains missing or non-finite values.")
    return array


def _official_wavelengths(config: Exp33Config) -> np.ndarray:
    return np.arange(
        config.expected_wavelength_start,
        config.expected_wavelength_end + 1,
        dtype=np.float64,
    )


def load_lopex_dataset(
    asset_root: str | Path, dataset: str, config: Exp33Config = Exp33Config()
) -> dict[str, Any]:
    if dataset not in DATASETS:
        raise QualificationError(f"Unknown LOPEX dataset: {dataset}")
    base = Path(asset_root).expanduser().resolve() / "raw" / "lopex" / dataset
    paths = {name: base / name for name in LOPEX_FILES}
    for path in paths.values():
        if not path.is_file():
            raise QualificationError(f"Missing LOPEX asset: {path}")

    chemistry = _read_tsv(paths["DataBioch.txt"])
    reflectance_raw = _read_tsv(paths["ReflectanceData.txt"])
    transmittance_raw = _read_tsv(paths["TransmittanceData.txt"])
    if reflectance_raw.columns[0] != "wavelength":
        raise QualificationError(f"{dataset} reflectance has no wavelength column.")
    if transmittance_raw.columns[0] != "wavelength":
        raise QualificationError(f"{dataset} transmittance has no wavelength column.")

    wavelength_r = reflectance_raw.iloc[:, 0].to_numpy(dtype=np.float64)
    wavelength_t = transmittance_raw.iloc[:, 0].to_numpy(dtype=np.float64)
    expected_wavelengths = _official_wavelengths(config)
    if not np.array_equal(wavelength_r, expected_wavelengths):
        raise QualificationError(f"{dataset} reflectance wavelength grid changed.")
    if not np.array_equal(wavelength_t, expected_wavelengths):
        raise QualificationError(f"{dataset} transmittance wavelength grid changed.")

    sample_columns = list(reflectance_raw.columns[1:])
    if sample_columns != list(transmittance_raw.columns[1:]):
        raise QualificationError(f"{dataset} R/T sample columns are not aligned.")
    if len(sample_columns) != len(chemistry):
        raise QualificationError(
            f"{dataset} chemistry rows ({len(chemistry)}) != spectra samples "
            f"({len(sample_columns)})."
        )
    required_chemistry = {"EWT", "LMA", "Proteins_Belgium"}
    missing = sorted(required_chemistry - set(chemistry.columns))
    if missing:
        raise QualificationError(
            f"{dataset} chemistry misses official PRO derivation fields: {missing}"
        )

    reflectance = _require_finite(reflectance_raw.iloc[:, 1:], f"{dataset} R")
    transmittance = _require_finite(transmittance_raw.iloc[:, 1:], f"{dataset} T")
    for name, array in (("R", reflectance), ("T", transmittance)):
        if array.min() < config.optical_lower_bound or array.max() > config.optical_upper_bound:
            raise QualificationError(
                f"{dataset} {name} falls outside registered physical tolerance."
            )

    chemistry_values = chemistry.loc[:, sorted(required_chemistry)].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(chemistry_values.to_numpy()).all():
        raise QualificationError(f"{dataset} required chemistry contains non-finite values.")
    ewt = chemistry["EWT"].to_numpy(dtype=np.float64)
    lma = chemistry["LMA"].to_numpy(dtype=np.float64)
    prot = chemistry["Proteins_Belgium"].to_numpy(dtype=np.float64)
    cbc = lma - prot
    if np.any(ewt < 0) or np.any(lma <= 0) or np.any(prot < 0) or np.any(cbc < 0):
        raise QualificationError(f"{dataset} has impossible derived PRO chemistry values.")

    return {
        "dataset": dataset,
        **DATASETS[dataset],
        "paths": paths,
        "wavelength": expected_wavelengths,
        "sample_columns": sample_columns,
        "chemistry": chemistry,
        "reflectance": reflectance,
        "transmittance": transmittance,
        "ewt": ewt,
        "lma": lma,
        "prot": prot,
        "cbc": cbc,
    }


def build_lopex_registries(
    asset_root: str | Path, config: Exp33Config = Exp33Config()
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    dataset_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    spectral_fingerprints: dict[str, list[str]] = {"CAL": [], "VAL": []}

    for dataset in DATASETS:
        item = load_lopex_dataset(asset_root, dataset, config)
        paths = item["paths"]
        dataset_rows.append(
            {
                "dataset": dataset,
                "state": item["state"],
                "split": item["split"],
                "n_samples": len(item["sample_columns"]),
                "n_wavelengths": len(item["wavelength"]),
                "wavelength_start_nm": int(item["wavelength"][0]),
                "wavelength_end_nm": int(item["wavelength"][-1]),
                "chemistry_source": "DataBioch.txt",
                "prot_definition": "Proteins_Belgium",
                "cbc_definition": "LMA - Proteins_Belgium",
                "chemistry_sha256": _file_sha256(paths["DataBioch.txt"]),
                "reflectance_sha256": _file_sha256(paths["ReflectanceData.txt"]),
                "transmittance_sha256": _file_sha256(paths["TransmittanceData.txt"]),
            }
        )
        chemistry_numeric = item["chemistry"].select_dtypes(include=[np.number])
        for index, sample_id in enumerate(item["sample_columns"]):
            r_vector = item["reflectance"][:, index]
            t_vector = item["transmittance"][:, index]
            fingerprint = _array_sha256(np.concatenate([r_vector, t_vector]))
            spectral_fingerprints[item["split"]].append(fingerprint)
            sample_rows.append(
                {
                    "global_sample_id": f"{dataset}::{sample_id}",
                    "dataset": dataset,
                    "state": item["state"],
                    "split": item["split"],
                    "sample_index": index,
                    "sample_id": sample_id,
                    "reflectance_sha256": _array_sha256(r_vector),
                    "transmittance_sha256": _array_sha256(t_vector),
                    "chemistry_row_sha256": _array_sha256(
                        chemistry_numeric.iloc[index].to_numpy(dtype=np.float64)
                    ),
                    "ewt_measured": item["ewt"][index],
                    "lma_measured": item["lma"][index],
                    "prot_measured": item["prot"][index],
                    "cbc_derived": item["cbc"][index],
                    "lma_definition_error": item["lma"][index]
                    - item["prot"][index]
                    - item["cbc"][index],
                }
            )

    duplicated = sorted(
        set(spectral_fingerprints["CAL"]) & set(spectral_fingerprints["VAL"])
    )
    if duplicated:
        raise QualificationError(
            "Exact R+T sample duplicates were found across official CAL and VAL."
        )
    audit = {
        "cal_val_partition_source": "official dataset object names",
        "sample_ids_are_dataset_scoped": True,
        "exact_rt_duplicates_across_cal_val": len(duplicated),
        "cal_samples": len(spectral_fingerprints["CAL"]),
        "val_samples": len(spectral_fingerprints["VAL"]),
    }
    return pd.DataFrame(dataset_rows), pd.DataFrame(sample_rows), audit


def compare_optical_constants(
    asset_root: str | Path,
    local_coefficient_path: str | Path,
    config: Exp33Config = Exp33Config(),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = Path(asset_root).expanduser().resolve()
    official_path = root / "raw" / "prospect" / "dataSpec_PRO_v2.txt"
    local_path = Path(local_coefficient_path).expanduser().resolve()
    if not official_path.is_file():
        raise QualificationError(f"Missing official coefficient table: {official_path}")
    if not local_path.is_file():
        raise QualificationError(f"Missing project coefficient table: {local_path}")
    official = _read_tsv(official_path)
    local = pd.read_csv(local_path)
    if list(local.columns) != list(COEFFICIENT_MAP):
        raise QualificationError(
            "Project coefficient columns/order differ from the registered Decoder contract."
        )
    expected_wavelengths = _official_wavelengths(config)
    if not np.array_equal(official["lambda"].to_numpy(), expected_wavelengths):
        raise QualificationError("Official PROSPECT coefficient wavelength grid changed.")
    if not np.array_equal(local["WL"].to_numpy(), expected_wavelengths):
        raise QualificationError("Project coefficient wavelength grid is not 400--2500 nm.")

    rows: list[dict[str, Any]] = []
    all_pass = True
    for local_name, official_name in COEFFICIENT_MAP.items():
        observed = local[local_name].to_numpy(dtype=np.float64)
        reference = official[official_name].to_numpy(dtype=np.float64)
        delta = observed - reference
        passed = bool(
            np.allclose(
                observed,
                reference,
                atol=config.coefficient_atol,
                rtol=config.coefficient_rtol,
            )
        )
        all_pass &= passed
        rows.append(
            {
                "project_column": local_name,
                "official_column": official_name,
                "n": len(delta),
                "max_abs_difference": float(np.max(np.abs(delta))),
                "rmse": float(np.sqrt(np.mean(delta**2))),
                "exact_float64_equal": bool(np.array_equal(observed, reference)),
                "within_registered_tolerance": passed,
            }
        )

    project_wavelengths = local.loc[
        local["WL"] <= config.project_wavelength_end, "WL"
    ].to_numpy()
    expected_project = np.arange(
        config.expected_wavelength_start, config.project_wavelength_end + 1
    )
    support_pass = bool(np.array_equal(project_wavelengths, expected_project))
    status = {
        "passed": bool(all_pass and support_pass),
        "official_path": str(official_path),
        "official_sha256": _file_sha256(official_path),
        "project_path": str(local_path),
        "project_sha256": _file_sha256(local_path),
        "official_columns": list(official.columns),
        "project_columns": list(local.columns),
        "sac_lma_intentionally_excluded_from_project_pro_decoder": True,
        "project_decoder_support_nm": [
            config.expected_wavelength_start,
            config.project_wavelength_end,
        ],
        "project_decoder_support_count": len(project_wavelengths),
        "support_pass": support_pass,
        "atol": config.coefficient_atol,
        "rtol": config.coefficient_rtol,
    }
    return pd.DataFrame(rows), status


def _regression_metrics(measured: np.ndarray, estimated: np.ndarray) -> dict[str, Any]:
    measured = np.asarray(measured, dtype=np.float64)
    estimated = np.asarray(estimated, dtype=np.float64)
    finite = np.isfinite(measured) & np.isfinite(estimated)
    n_total = len(measured)
    n = int(finite.sum())
    result: dict[str, Any] = {
        "n_total": n_total,
        "n_finite": n,
        "finite_fraction": n / n_total if n_total else 0.0,
        "rmse": np.nan,
        "mae": np.nan,
        "bias": np.nan,
        "r2": np.nan,
        "spearman": np.nan,
    }
    if n == 0:
        return result
    truth = measured[finite]
    prediction = estimated[finite]
    residual = prediction - truth
    result.update(
        {
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "mae": float(np.mean(np.abs(residual))),
            "bias": float(np.mean(residual)),
        }
    )
    denominator = float(np.sum((truth - np.mean(truth)) ** 2))
    if denominator > 0:
        result["r2"] = float(1.0 - np.sum(residual**2) / denominator)
    if n >= 3 and np.unique(truth).size > 1 and np.unique(prediction).size > 1:
        result["spearman"] = float(
            pd.Series(truth).corr(pd.Series(prediction), method="spearman")
        )
    return result


def assess_official_inversions(
    predictions_path: str | Path,
    sample_registry: pd.DataFrame,
    output_dir: str | Path,
    config: Exp33Config = Exp33Config(),
) -> dict[str, Any]:
    """Validate and score outputs produced by the pinned official R runner."""

    path = Path(predictions_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    predictions = pd.read_csv(path)
    required = {
        "dataset",
        "sample_id",
        "protocol",
        "ewt",
        "prot",
        "cbc",
        "lma_model",
        "n_struct",
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise QualificationError(f"Official R output misses columns: {missing}")
    known_protocols = {
        "official_rt",
        "r_only_n_prior",
        "current_project_r_only",
    }
    unknown = sorted(set(predictions["protocol"]) - known_protocols)
    if unknown:
        raise QualificationError(f"Unknown Exp33 inversion protocols: {unknown}")
    required_protocols = {"official_rt", "r_only_n_prior"}
    if not required_protocols.issubset(set(predictions["protocol"])):
        raise QualificationError("Official R output must contain R+T and R-only/N-prior.")

    registry = sample_registry.copy()
    key_columns = ["dataset", "sample_id"]
    expected_keys = set(map(tuple, registry[key_columns].to_numpy()))
    for protocol, group in predictions.groupby("protocol", sort=False):
        keys = list(map(tuple, group[key_columns].to_numpy()))
        if len(keys) != len(set(keys)):
            raise QualificationError(f"Duplicate predictions in protocol {protocol}.")
        if set(keys) != expected_keys:
            raise QualificationError(
                f"Protocol {protocol} does not cover the frozen sample registry exactly."
            )

    merged = predictions.merge(
        registry[
            key_columns
            + [
                "state",
                "split",
                "ewt_measured",
                "prot_measured",
                "cbc_derived",
                "lma_measured",
            ]
        ],
        on=key_columns,
        how="left",
        validate="many_to_one",
    )
    metric_rows: list[dict[str, Any]] = []
    trait_columns = {
        "ewt": ("ewt_measured", "ewt"),
        "prot": ("prot_measured", "prot"),
        "cbc": ("cbc_derived", "cbc"),
        "lma": ("lma_measured", "lma_model"),
    }
    for keys, group in merged.groupby(["protocol", "split", "state"], sort=True):
        protocol, split, state = keys
        for trait, (truth_column, prediction_column) in trait_columns.items():
            metric_rows.append(
                {
                    "protocol": protocol,
                    "split": split,
                    "state": state,
                    "trait": trait,
                    **_regression_metrics(
                        group[truth_column].to_numpy(),
                        group[prediction_column].to_numpy(),
                    ),
                }
            )
    metrics = pd.DataFrame(metric_rows)
    output.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output / "official_inversion_predictions_audited.csv.gz", index=False)
    metrics.to_csv(output / "official_inversion_metrics.csv", index=False)

    rt_val = metrics[
        (metrics["protocol"] == "official_rt") & (metrics["split"] == "VAL")
    ]
    finite_pass = bool(
        (rt_val["finite_fraction"] >= config.official_min_finite_fraction).all()
    )
    association_rows = rt_val[rt_val["trait"].isin(["ewt", "prot", "cbc"])]
    association_pass = bool(
        association_rows["spearman"].notna().all()
        and (association_rows["spearman"] > config.official_val_min_spearman).all()
    )
    current_present = "current_project_r_only" in set(predictions["protocol"])

    penalty_rows: list[dict[str, Any]] = []
    pivot = metrics.pivot_table(
        index=["split", "state", "trait"], columns="protocol", values="rmse"
    )
    if {"official_rt", "r_only_n_prior"}.issubset(pivot.columns):
        for index, row in pivot.iterrows():
            split, state, trait = index
            rt_rmse = float(row["official_rt"])
            r_rmse = float(row["r_only_n_prior"])
            penalty_rows.append(
                {
                    "split": split,
                    "state": state,
                    "trait": trait,
                    "official_rt_rmse": rt_rmse,
                    "r_only_n_prior_rmse": r_rmse,
                    "absolute_rmse_penalty": r_rmse - rt_rmse,
                    "rmse_ratio": r_rmse / rt_rmse if rt_rmse > 0 else np.nan,
                }
            )
    pd.DataFrame(penalty_rows).to_csv(output / "r_only_loss_summary.csv", index=False)
    status = {
        "schema": SCHEMA,
        "predictions_path": str(path),
        "predictions_sha256": _file_sha256(path),
        "cal_val_metrics_are_separate": True,
        "official_rt_val_finite_pass": finite_pass,
        "official_rt_val_positive_association_pass": association_pass,
        "stage1_official_baseline_pass": bool(finite_pass and association_pass),
        "stage2_r_only_n_prior_quantified": bool(len(penalty_rows)),
        "stage2_current_project_r_only_present": current_present,
        "stage2_complete": bool(len(penalty_rows) and current_present),
        "thresholds": {
            "minimum_finite_fraction": config.official_min_finite_fraction,
            "minimum_val_spearman_exclusive": config.official_val_min_spearman,
        },
    }
    _write_json(output / "official_inversion_status.json", status)
    return status


def _load_optional_status(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def qualify_stage0(
    asset_root: str | Path,
    output_root: str | Path,
    local_coefficient_path: str | Path = LOCAL_COEFFICIENT_DEFAULT,
    config: Exp33Config = Exp33Config(),
    require_lock: bool = True,
) -> dict[str, Any]:
    root = Path(asset_root).expanduser().resolve()
    output_dir = Path(output_root).expanduser().resolve() / OUTPUT_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = verify_source_lock(root) if require_lock else None
    datasets, samples, split_audit = build_lopex_registries(root, config)
    coefficient_rows, coefficient_status = compare_optical_constants(
        root, local_coefficient_path, config
    )
    datasets.to_csv(output_dir / "dataset_registry.csv", index=False)
    samples.to_csv(output_dir / "sample_registry.csv.gz", index=False)
    coefficient_rows.to_csv(output_dir / "optical_constants_comparison.csv", index=False)
    pd.DataFrame(
        [{"trait": key, "registered_unit": value} for key, value in TRAIT_UNITS.items()]
    ).to_csv(output_dir / "trait_unit_registry.csv", index=False)

    manifest = {
        "schema": SCHEMA,
        "config": asdict(config),
        "source_lock_path": str(root / "source_lock.json") if lock else None,
        "source_lock_sha256": _file_sha256(root / "source_lock.json") if lock else None,
        "prospect_version": PROSPECT_VERSION,
        "prospect_commit": PROSPECT_COMMIT,
        "lopex_commit": LOPEX_COMMIT,
        "official_dataset_order": list(DATASETS),
        "chemistry_definition": {
            "ewt": "DataBioch.EWT",
            "lma": "DataBioch.LMA",
            "prot": "DataBioch.Proteins_Belgium",
            "cbc": "DataBioch.LMA - DataBioch.Proteins_Belgium",
        },
        "modalities": ["directional-hemispherical reflectance", "transmittance"],
        "cal_val_partition": "official named objects; never re-split",
        "split_audit": split_audit,
        "local_coefficient_path": str(Path(local_coefficient_path).resolve()),
    }
    _write_json(output_dir / "protocol_manifest.json", manifest)

    inversion_status = _load_optional_status(output_dir / "official_inversion_status.json")
    torch_status = _load_optional_status(output_dir / "torch_alignment_status.json")
    stage0_pass = bool(coefficient_status["passed"] and split_audit["exact_rt_duplicates_across_cal_val"] == 0)
    stage1_pass = bool(
        inversion_status
        and inversion_status.get("stage1_official_baseline_pass")
        and torch_status
        and torch_status.get("passed")
    )
    stage2_complete = bool(inversion_status and inversion_status.get("stage2_complete"))
    status = {
        "schema": SCHEMA,
        "stage0": {
            "status": "pass" if stage0_pass else "fail",
            "official_assets_locked": bool(lock),
            "official_cal_val_preserved": True,
            "optical_constants_aligned": coefficient_status["passed"],
        },
        "stage1": {
            "status": "pass" if stage1_pass else "pending_external_r_and_torch_runs",
            "official_inversion_status_present": inversion_status is not None,
            "torch_alignment_status_present": torch_status is not None,
        },
        "stage2": {
            "status": "complete" if stage2_complete else "pending_current_project_r_only",
            "official_r_only_n_prior_quantified": bool(
                inversion_status
                and inversion_status.get("stage2_r_only_n_prior_quantified")
            ),
            "current_project_r_only_present": bool(
                inversion_status
                and inversion_status.get("stage2_current_project_r_only_present")
            ),
        },
        "stage3": {
            "status": "eligible_to_start" if stage1_pass and stage2_complete else "blocked",
            "reason": "requires Stage 1 pass and Stage 2 completion",
        },
        "stage4": {
            "status": "blocked",
            "reason": "requires a qualified provenance-matched Encoder",
        },
        "overall_route": (
            "stage0_qualified_stage1_pending"
            if stage0_pass and not stage1_pass
            else "stage1_qualified_stage2_pending"
            if stage1_pass and not stage2_complete
            else "stage2_complete_encoder_eligible"
            if stage1_pass and stage2_complete
            else "stage0_failed_stop"
        ),
    }
    _write_json(output_dir / "qualification_status.json", status)
    return status


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    download = subparsers.add_parser("download", help="Download pinned official assets")
    download.add_argument("--asset-root", default="exp33_assets")
    qualify = subparsers.add_parser("qualify", help="Run Stage 0 qualification")
    qualify.add_argument("--asset-root", default="exp33_assets")
    qualify.add_argument("--output-root", default="output_exp33")
    qualify.add_argument(
        "--local-coefficients", default=str(LOCAL_COEFFICIENT_DEFAULT)
    )
    assess = subparsers.add_parser("assess-r", help="Assess official R outputs")
    assess.add_argument("--predictions", required=True)
    assess.add_argument("--asset-root", default="exp33_assets")
    assess.add_argument("--output-root", default="output_exp33")
    assess.add_argument(
        "--local-coefficients", default=str(LOCAL_COEFFICIENT_DEFAULT)
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "download":
        lock = download_official_assets(args.asset_root)
        print(json.dumps({"status": "locked", "files": len(lock["files"])}, indent=2))
        return 0
    if args.command == "qualify":
        status = qualify_stage0(
            args.asset_root, args.output_root, args.local_coefficients
        )
        print(json.dumps(status, indent=2))
        return 0 if status["stage0"]["status"] == "pass" else 2
    if args.command == "assess-r":
        output_dir = Path(args.output_root).expanduser().resolve() / OUTPUT_NAME
        registry_path = output_dir / "sample_registry.csv.gz"
        if not registry_path.is_file():
            raise QualificationError("Run Stage 0 qualification before assess-r.")
        status = assess_official_inversions(
            args.predictions, pd.read_csv(registry_path), output_dir
        )
        # Refresh the stage route after writing the external status.
        qualify_stage0(
            args.asset_root,
            args.output_root,
            args.local_coefficients,
        )
        print(json.dumps(status, indent=2))
        return 0 if status["stage1_official_baseline_pass"] else 2
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
