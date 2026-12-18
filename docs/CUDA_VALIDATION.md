# CUDA Score Validation

## Check recorded on 2026-12-19

The Week 2 GPU parity check could not be run on this host. The available machine
reports Darwin 25.4.0 on Apple Silicon arm64. Python package checks found
NumPy, Numba, and pytest unavailable, and `nvidia-smi` is not installed. There
is no CUDA device/driver available here, so this report makes no claim that the
CUDA kernel has been validated on a GPU.

## Steps to finish on a CUDA machine

After the `kernel/sw-cuda-v2` and `feat/py-cuda-demo` changes are integrated,
use a machine with a supported NVIDIA GPU and CUDA driver:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,gpu]"
python -c "from numba import cuda; print(cuda.is_available()); print(cuda.get_current_device())"
python -m pytest -q tests/test_cuda.py
```

Record the GPU model, driver/runtime versions, the command output, and the
parity test result here. The parity test compares several batches against the
CPU Smith-Waterman implementation and reuses one scorer across batches of
different sizes. Do not mark GPU parity complete unless that test runs on a
real supported CUDA device.
