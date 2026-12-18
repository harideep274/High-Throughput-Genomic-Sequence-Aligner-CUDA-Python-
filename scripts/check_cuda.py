"""Report whether this Python environment can run genalign's CUDA kernels."""
from __future__ import annotations

import importlib
import sys


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    missing = []
    for package in ("numpy", "numba"):
        try:
            module = importlib.import_module(package)
        except ImportError:
            print(f"{package}: missing")
            missing.append(package)
        else:
            print(f"{package}: {getattr(module, '__version__', 'installed')}")

    if missing:
        print("CUDA ready: no (install project GPU dependencies with: pip install -e '.[gpu]')")
        return 1

    try:
        from numba import cuda
        available = cuda.is_available()
    except Exception as exc:
        print(f"CUDA ready: no ({type(exc).__name__}: {exc})")
        return 1

    print(f"CUDA device/driver available: {'yes' if available else 'no'}")
    if not available:
        print("CUDA ready: no (use a machine with a supported NVIDIA GPU and driver)")
        return 1
    print("CUDA ready: yes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
