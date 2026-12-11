#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin="${PYTHON_BIN:-python3}"
venv="${SUN_VENV:-$PWD/.venv}"
if ! command -v nvidia-smi >/dev/null; then
    echo "nvidia-smi is unavailable. Select the GPU instance before installing the CUDA environment." >&2
    exit 1
fi
if [[ ! -x "$venv/bin/python" ]]; then
    "$python_bin" -m venv "$venv"
fi
py="$venv/bin/python"
wheel="${PYTORCH_CUDA:-auto}"
if [[ "$wheel" == auto ]]; then
    driver_cuda="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p' | head -n 1)"
    if [[ -z "$driver_cuda" ]]; then
        echo "Set PYTORCH_CUDA=cu118 or cu124 for the installed NVIDIA driver." >&2
        exit 1
    fi
    if awk -v v="$driver_cuda" 'BEGIN {exit !(v+0 >= 12.4)}'; then wheel=cu124; else wheel=cu118; fi
fi
case "$wheel" in cu118|cu124) ;; *) echo "Expected cu118 or cu124" >&2; exit 1 ;; esac
"$py" -m pip install "torch==2.6.0" --index-url "https://download.pytorch.org/whl/$wheel"
"$py" -m pip install "setuptools==80.10.2" "numpy==2.2.6" "pandas==2.3.3" "scipy==1.15.3" "filelock>=3.12" \
    "$PWD/vendor/torchrtm-1.4.3-py3-none-any.whl"
"$py" -c 'import torch, torchrtm; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); assert torch.cuda.is_available(), "CUDA unavailable"'
echo "Environment ready. Use $py run_cloud.py all"
