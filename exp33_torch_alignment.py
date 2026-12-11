"""Compare the current project Torch Decoder with pinned official R spectra.

The implementation below intentionally mirrors the Decoder cell in
``SI_code_PINN_VAE_v3.ipynb``: normalized eight-trait inputs are converted back
to physical units, the project's seven PRO absorption columns are used, and
only 400--2400 nm reflectance is returned.  This script does not repair or tune
the Decoder; it is a qualification test of the implementation as it exists.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import argparse
import hashlib
import importlib.metadata
import json

import numpy as np
import pandas as pd


SCHEMA = "exp33_torch_decoder_alignment_v1"
TRAITS = ("N", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC")
X_MIN = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
X_MAX = np.array(
    [5.0, 200.0, 50.0, 40.0, 2.0, 0.06, 0.005, 0.05], dtype=np.float32
)
PROJECT_WAVELENGTHS = np.arange(400, 2401)
RMSE_MAX = 1e-6
MAX_ABS_MAX = 1e-5


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _load_dependencies():
    try:
        import torch
        from torch.autograd import Variable
        from torchrtm.leaf.fresnel import tav
        from torchrtm.leaf.prospect import plate_torch
        from torchrtm.utils import exp1
    except ImportError as exc:
        raise RuntimeError(
            "Exp33 Torch alignment requires torch and the same torchrtm package "
            "used by SI_code_PINN_VAE_v3.ipynb."
        ) from exc
    return torch, Variable, tav, plate_torch, exp1


def run_alignment(
    reference_path: str | Path,
    coefficient_path: str | Path,
    output_dir: str | Path,
    device_name: str = "cpu",
) -> dict:
    torch, Variable, tav, plate_torch, exp1 = _load_dependencies()
    reference_path = Path(reference_path).expanduser().resolve()
    coefficient_path = Path(coefficient_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    reference = pd.read_csv(reference_path)
    required = {"case_id", "wavelength", "reflectance", *TRAITS}
    missing = sorted(required - set(reference.columns))
    if missing:
        raise ValueError(f"Official forward reference misses columns: {missing}")
    coefficients = pd.read_csv(coefficient_path)
    expected_columns = ["WL", "n", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC"]
    if list(coefficients.columns) != expected_columns:
        raise ValueError("Project coefficient table no longer matches the Decoder contract.")
    if not np.array_equal(coefficients["WL"].to_numpy()[:2001], PROJECT_WAVELENGTHS):
        raise ValueError("Project Decoder coefficient support is not 400--2400 nm.")

    case_order = list(dict.fromkeys(reference["case_id"].astype(str)))
    states = []
    official_rows = []
    for case_id in case_order:
        case = reference[reference["case_id"].astype(str) == case_id].sort_values(
            "wavelength"
        )
        case = case[case["wavelength"].isin(PROJECT_WAVELENGTHS)]
        if not np.array_equal(case["wavelength"].to_numpy(), PROJECT_WAVELENGTHS):
            raise ValueError(f"Official reference grid changed for case {case_id}.")
        state = case.loc[:, list(TRAITS)].iloc[0].to_numpy(dtype=np.float32)
        if not np.all(case.loc[:, list(TRAITS)].to_numpy(dtype=np.float32) == state):
            raise ValueError(f"Trait state varies across wavelengths for case {case_id}.")
        states.append(state)
        official_rows.append(case["reflectance"].to_numpy(dtype=np.float64))

    physical = np.stack(states)
    normalized = (physical - X_MIN) / (X_MAX - X_MIN)
    if np.any(normalized < 0) or np.any(normalized > 1):
        raise ValueError("Official forward grid exceeds current Decoder normalization bounds.")

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(device_name)
    torch.manual_seed(20260830)
    traits_normalized = torch.as_tensor(normalized, dtype=torch.float32, device=device)
    lower = torch.as_tensor(X_MIN, dtype=torch.float32, device=device)
    upper = torch.as_tensor(X_MAX, dtype=torch.float32, device=device)
    traits_physical = traits_normalized * (upper - lower) + lower
    n_struct = traits_physical[:, 0]
    absorbers = traits_physical[:, 1:]

    coefficient_array = coefficients.to_numpy(dtype=np.float32)
    refractive_index = torch.as_tensor(
        coefficient_array[:2001, 1], dtype=torch.float32, device=device
    )
    # Mirrors CoefMat_3[:, 1:] in the notebook: discard n, retain 7 PRO columns.
    absorption_coefficients = Variable(
        torch.as_tensor(
            coefficient_array[:2001, 2:], dtype=torch.float32, device=device
        )
    )
    alpha = absorbers / n_struct[:, None]
    t12 = tav(torch.tensor(40.0, device=device), refractive_index)
    tav90n = tav(torch.tensor(90.0, device=device), refractive_index)
    t21 = tav90n / torch.pow(refractive_index, 2)
    r12 = 1 - t12
    r21 = 1 - t21
    xp = t12 / tav90n
    yp = xp * (tav90n - 1) + 1 - t12
    k_pd = torch.matmul(alpha, absorption_coefficients.T)
    trans_rtm = (
        (1 - k_pd) * torch.exp(-k_pd)
        + torch.square(k_pd) * exp1(k_pd.detach().cpu()).to(device).squeeze()
    )
    project_output = plate_torch(
        trans_rtm, r12, t12, t21, r21, xp, yp, n_struct, print_both=False
    )
    if isinstance(project_output, (tuple, list)):
        project_output = project_output[0]
    predicted = project_output.detach().cpu().numpy().reshape(len(case_order), -1)
    if predicted.shape != (len(case_order), len(PROJECT_WAVELENGTHS)):
        raise RuntimeError(f"Unexpected project Decoder shape: {predicted.shape}")

    official = np.stack(official_rows)
    metric_rows = []
    prediction_rows = []
    for index, case_id in enumerate(case_order):
        delta = predicted[index].astype(np.float64) - official[index]
        rmse = float(np.sqrt(np.mean(delta**2)))
        max_abs = float(np.max(np.abs(delta)))
        metric_rows.append(
            {
                "case_id": case_id,
                "rmse": rmse,
                "mae": float(np.mean(np.abs(delta))),
                "bias": float(np.mean(delta)),
                "max_abs": max_abs,
                "rmse_pass": rmse <= RMSE_MAX,
                "max_abs_pass": max_abs <= MAX_ABS_MAX,
            }
        )
        prediction_rows.append(
            pd.DataFrame(
                {
                    "case_id": case_id,
                    "wavelength": PROJECT_WAVELENGTHS,
                    "official_reflectance": official[index],
                    "project_torch_reflectance": predicted[index],
                    "difference": delta,
                }
            )
        )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "torch_alignment_metrics.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        output_dir / "torch_forward_predictions.csv.gz", index=False
    )
    status = {
        "schema": SCHEMA,
        "passed": bool(metrics["rmse_pass"].all() and metrics["max_abs_pass"].all()),
        "reference_path": str(reference_path),
        "reference_sha256": _file_sha256(reference_path),
        "coefficient_path": str(coefficient_path),
        "coefficient_sha256": _file_sha256(coefficient_path),
        "n_cases": len(case_order),
        "wavelength_support_nm": [400, 2400],
        "reflectance_only": True,
        "current_decoder_semantics": "SI_code_PINN_VAE_v3.ipynb Decoder cell",
        "thresholds": {"rmse_max": RMSE_MAX, "max_abs_max": MAX_ABS_MAX},
        "worst_rmse": float(metrics["rmse"].max()),
        "worst_max_abs": float(metrics["max_abs"].max()),
        "environment": {
            "torch": torch.__version__,
            "torchrtm": _package_version("torchrtm"),
            "device": str(device),
        },
    }
    _write_json(output_dir / "torch_alignment_status.json", status)
    return status


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument(
        "--coefficients", default="pinn_data_submission/PROSPECT_PRO_CoefMat.csv"
    )
    parser.add_argument(
        "--output-dir", default="output_exp33/exp33_rtm_data_provenance_v1"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    status = run_alignment(
        args.reference, args.coefficients, args.output_dir, args.device
    )
    print(json.dumps(status, indent=2))
    return 0 if status["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
