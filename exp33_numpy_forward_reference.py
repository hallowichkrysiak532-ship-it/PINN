"""Independent diagnostic port of the pinned official PROSPECT-PRO forward code.

This is useful on machines without R, but it is not a substitute for the
formal ``exp33_official_reference.R`` run.  The equations mirror
``prospect::prospect`` and ``prospect::calctav`` at the commit frozen by Exp33.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import exp1

from exp33_rtm_provenance import PROSPECT_COMMIT, _file_sha256


SCHEMA = "exp33_pinned_numpy_forward_diagnostic_v1"


def calctav(alpha: float, refractive_index: np.ndarray) -> np.ndarray:
    rd = np.pi / 180.0
    n2 = refractive_index**2
    np_plus = n2 + 1
    nm = n2 - 1
    a = (refractive_index + 1) ** 2 / 2
    k = -(n2 - 1) ** 2 / 4
    sa = np.sin(alpha * rd)
    b2 = sa**2 - np_plus / 2
    b1 = np.zeros_like(b2) if alpha == 90 else np.sqrt(b2**2 + k)
    b = b1 - b2
    ts = (
        k**2 / (6 * b**3) + k / b - b / 2
        - (k**2 / (6 * a**3) + k / a - a / 2)
    )
    tp1 = -2 * n2 * (b - a) / np_plus**2
    tp2 = -2 * n2 * np_plus * np.log(b / a) / nm**2
    tp3 = n2 * (1 / b - 1 / a) / 2
    tp4 = (
        16
        * n2**2
        * (n2**2 + 1)
        * np.log((2 * np_plus * b - nm**2) / (2 * np_plus * a - nm**2))
        / (np_plus**3 * nm**2)
    )
    tp5 = (
        16
        * n2**3
        * (1 / (2 * np_plus * b - nm**2) - 1 / (2 * np_plus * a - nm**2))
        / np_plus**3
    )
    return (ts + tp1 + tp2 + tp3 + tp4 + tp5) / (2 * sa**2)


def prospect_pro_forward(coefficients: pd.DataFrame, state: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    n_struct = state["N"]
    total_absorption = (
        state["Cab"] * coefficients["sac_chl"].to_numpy()
        + state["Car"] * coefficients["sac_car"].to_numpy()
        + state["Anth"] * coefficients["sac_ant"].to_numpy()
        + state["Brown"] * coefficients["sac_brown"].to_numpy()
        + state["Cw"] * coefficients["sac_ewt"].to_numpy()
        + state["Prot"] * coefficients["sac_prot"].to_numpy()
        + state["CBC"] * coefficients["sac_cbc"].to_numpy()
    ) / n_struct
    tau = np.ones_like(total_absorption)
    positive = total_absorption > 0
    k = total_absorption[positive]
    tau[positive] = (1 - k) * np.exp(-k) + k**2 * exp1(k)

    nr = coefficients["nrefrac"].to_numpy()
    talf = calctav(40, nr)
    ralf = 1 - talf
    t12 = calctav(90, nr)
    r12 = 1 - t12
    t21 = t12 / nr**2
    r21 = 1 - t21
    denominator = 1 - r21**2 * tau**2
    ta = talf * tau * t21 / denominator
    ra = ralf + r21 * tau * ta
    t = t12 * tau * t21 / denominator
    r = r12 + r21 * tau * t

    d = np.sqrt((1 + r + t) * (1 + r - t) * (1 - r + t) * (1 - r - t))
    a = (1 + r**2 - t**2 + d) / (2 * r)
    b = (1 - r**2 + t**2 + d) / (2 * t)
    b_nm1 = b ** (n_struct - 1)
    denominator = a**2 * b_nm1**2 - 1
    r_sub = a * (b_nm1**2 - 1) / denominator
    t_sub = b_nm1 * (a**2 - 1) / denominator
    zero_absorption = r + t >= 1
    t_sub[zero_absorption] = t[zero_absorption] / (
        t[zero_absorption] + (1 - t[zero_absorption]) * (n_struct - 1)
    )
    r_sub[zero_absorption] = 1 - t_sub[zero_absorption]
    denominator = 1 - r_sub * r
    transmittance = ta * t_sub / denominator
    reflectance = ra + ta * r_sub * t / denominator
    return reflectance, transmittance


def forward_grid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "case_id": [
                "baseline", "low_matrix", "high_matrix", "low_n", "high_n",
                "high_chl", "high_car", "high_ant", "high_brown", "high_ewt",
                "high_prot", "high_cbc",
            ],
            "N": [1.5, 1.2, 2.0, 1.0, 3.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
            "Cab": [40, 10, 80, 40, 40, 100, 40, 40, 40, 40, 40, 40],
            "Car": [8, 3, 15, 8, 8, 8, 25, 8, 8, 8, 8, 8],
            "Anth": [0, 0, 2, 0, 0, 0, 0, 20, 0, 0, 0, 0],
            "Brown": [0, 0, 0.2, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            "Cw": [.01, .004, .025, .01, .01, .01, .01, .01, .01, .04, .01, .01],
            "Prot": [.001, .0003, .003, .001, .001, .001, .001, .001, .001, .001, .004, .001],
            "CBC": [.009, .003, .025, .009, .009, .009, .009, .009, .009, .009, .009, .04],
        }
    )


def generate(asset_root: str | Path, output_path: str | Path) -> dict:
    coefficient_path = (
        Path(asset_root).expanduser().resolve()
        / "raw"
        / "prospect"
        / "dataSpec_PRO_v2.txt"
    )
    output_path = Path(output_path).expanduser().resolve()
    coefficients = pd.read_csv(coefficient_path, sep="\t")
    rows = []
    for state in forward_grid().to_dict(orient="records"):
        reflectance, transmittance = prospect_pro_forward(coefficients, state)
        rows.append(
            pd.DataFrame(
                {
                    "case_id": state["case_id"],
                    "wavelength": coefficients["lambda"],
                    "reflectance": reflectance,
                    "transmittance": transmittance,
                    **{key: state[key] for key in ("N", "Cab", "Car", "Anth", "Brown", "Cw", "Prot", "CBC")},
                }
            )
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(output_path, index=False)
    status = {
        "schema": SCHEMA,
        "formal_official_r_substitute": False,
        "source_formula": "pinned prospect::prospect and prospect::calctav port",
        "prospect_commit": PROSPECT_COMMIT,
        "coefficient_path": str(coefficient_path),
        "coefficient_sha256": _file_sha256(coefficient_path),
        "output_path": str(output_path),
        "output_sha256": _file_sha256(output_path),
        "n_cases": len(forward_grid()),
    }
    status_path = output_path.with_name("numpy_forward_diagnostic_status.json")
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", default="exp33_assets")
    parser.add_argument(
        "--output",
        default=(
            "output_exp33/exp33_rtm_data_provenance_v1/diagnostic/"
            "numpy_forward_reference.csv.gz"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    print(json.dumps(generate(args.asset_root, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
