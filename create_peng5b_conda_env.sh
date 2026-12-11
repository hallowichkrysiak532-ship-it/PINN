#!/usr/bin/env bash
set -euo pipefail

# Existing CUDA driver/toolkit is left untouched.  Override when needed:
#   PYTORCH_CUDA=cu118 bash create_peng5b_conda_env.sh
#   ENV_NAME=my_env PYTORCH_CUDA=cu124 bash create_peng5b_conda_env.sh
ENV_NAME="${ENV_NAME:-peng5b}"
PYTORCH_CUDA="${PYTORCH_CUDA:-auto}"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda is not available on PATH" >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is not available; the CUDA driver is not visible" >&2
    exit 1
fi

eval "$(conda shell.bash hook)"

if [[ "${PYTORCH_CUDA}" == "auto" ]]; then
    DRIVER_CUDA="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9.]*\).*/\1/p' | head -n 1)"
    if [[ -z "${DRIVER_CUDA}" ]]; then
        echo "Could not read the driver CUDA capability; set PYTORCH_CUDA=cu118 or cu124" >&2
        exit 1
    fi
    if awk -v value="${DRIVER_CUDA}" 'BEGIN { exit !(value >= 12.4) }'; then
        PYTORCH_CUDA="cu124"
    else
        PYTORCH_CUDA="cu118"
    fi
fi

case "${PYTORCH_CUDA}" in
    cu118|cu124) ;;
    *) echo "PYTORCH_CUDA must be auto, cu118 or cu124" >&2; exit 1 ;;
esac

if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
    echo "Conda environment ${ENV_NAME} already exists; packages will be checked/upgraded."
else
    conda create -y -n "${ENV_NAME}" python=3.10 pip
fi

conda run -n "${ENV_NAME}" python -m pip install --upgrade pip setuptools wheel
conda run -n "${ENV_NAME}" python -m pip install \
    torch==2.6.0 --index-url "https://download.pytorch.org/whl/${PYTORCH_CUDA}"
conda run -n "${ENV_NAME}" python -m pip install \
    numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 \
    torchrtm==1.4.3 jupyterlab ipykernel
conda run -n "${ENV_NAME}" python -m ipykernel install \
    --user --name "${ENV_NAME}" --display-name "Python (${ENV_NAME})"

conda run -n "${ENV_NAME}" python - <<'PY'
import numpy
import pandas
import scipy
import torch
import torchrtm

print("torch:", torch.__version__)
print("torch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    print(f"GPU {index}:", torch.cuda.get_device_name(index))
print("numpy/pandas/scipy:", numpy.__version__, pandas.__version__, scipy.__version__)
print("torchrtm:", getattr(torchrtm, "__version__", "unknown"))
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see CUDA")
if torch.cuda.device_count() < 2:
    raise SystemExit("Expected two visible GPUs")
PY

echo
echo "Environment ready. Activate with:"
echo "  conda activate ${ENV_NAME}"
