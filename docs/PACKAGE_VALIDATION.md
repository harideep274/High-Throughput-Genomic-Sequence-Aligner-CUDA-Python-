# Package Build and Install Check

## Check recorded on 2026-12-20

The wheel was built from the Week 2 kernel branch (`kernel/sw-cuda-v2`) with
the package discovery configuration from `feat/py-cuda-demo` in an isolated
temporary checkout. The project checkout was not modified by the build.

- Host Python: 3.14.7, macOS arm64
- Build backend: setuptools 84.2.1
- Wheel: `genalign-0.1.0-py3-none-any.whl`
- Wheel contents include `genalign` and `kernels`, including
  `kernels/sw_cuda.py`.
- The wheel installed with `--no-deps` in a temporary environment; importing
  both `genalign` and `kernels.sw_cuda` succeeded.
- Wheel metadata declares the `gpu` extra and its Numba requirement.

The optional dependencies were not installed. `pip install '.[gpu]'` could
not reach PyPI to obtain isolated build dependencies (`setuptools>=68`), so
dependency resolution for the GPU extra remains unverified. The package
metadata check confirms the extra is declared, but it does not confirm that
Numba installs or that a CUDA device is available.

## Repeating the check

With PyPI access, install the build backend and build/install the wheel in a
clean environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "setuptools>=68"
python -m pip wheel --no-deps --no-build-isolation . --wheel-dir dist
python -m pip install --no-deps dist/genalign-0.1.0-py3-none-any.whl
python -m pip install -e ".[gpu]"
```

The last command verifies the optional dependency installation separately.
CUDA score parity still needs to be run on a machine with a supported NVIDIA
GPU and driver; see [`CUDA_VALIDATION.md`](CUDA_VALIDATION.md).
