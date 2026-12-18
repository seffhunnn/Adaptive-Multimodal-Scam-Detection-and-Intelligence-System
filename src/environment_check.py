"""
Environment verification for the Adaptive Multimodal Scam Detection project.

Checks (offline only - downloads nothing):
  1. Python version
  2. PyTorch installation
  3. CUDA availability
  4. GPU name / capability (if available)
  5. Basic imports of the project stack

Run from the project root with the venv active:
    python src/environment_check.py
"""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# Make the project root importable regardless of how/where this script is run.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_PYTHON = (3, 12)
MINIMUM_PYTHON = (3, 11)

# Package import name -> (distribution name on PyPI)
CORE_PACKAGES = {
    "torch": ("torch", "PyTorch (audio branch + fusion)"),
    "torchaudio": ("torchaudio", "TorchAudio (audio utilities)"),
    "torchvision": ("torchvision", "TorchVision (ResNet18 baseline utilities)"),
    "fastapi": ("fastapi", "FastAPI (backend REST API)"),
    "uvicorn": ("uvicorn", "Uvicorn (ASGI web server)"),
    "pydantic": ("pydantic", "Pydantic (request/response schemas)"),
    "faster_whisper": ("faster-whisper", "faster-whisper (local ASR)"),
    "transformers": ("transformers", "Transformers (DistilBERT text branch)"),
    "librosa": ("librosa", "Librosa (Mel-spectrograms)"),
    "soundfile": ("soundfile", "SoundFile (audio I/O)"),
    "scipy": ("scipy", "SciPy (Butterworth filtering)"),
    "soxr": ("soxr", "soxr (resampling)"),
    "numpy": ("numpy", "NumPy"),
    "pandas": ("pandas", "pandas"),
    "sklearn": ("scikit-learn", "scikit-learn"),
    "dotenv": ("python-dotenv", "python-dotenv"),
}


def check_python_version() -> bool:
    actual = sys.version_info[:2]
    ok = actual >= MINIMUM_PYTHON
    if actual == REQUIRED_PYTHON:
        note = "matches the target version"
    elif actual > REQUIRED_PYTHON:
        note = "newer than the target version"
    else:
        note = "older than the target version"
    print(f"[{'OK' if ok else 'FAIL'}] Python {sys.version.split()[0]} ({note})")
    if not ok:
        print(f"       -> Python {MINIMUM_PYTHON[0]}.{MINIMUM_PYTHON[1]}+ is required.")
    return ok


def check_torch() -> dict:
    info = {"installed": False, "cuda": False, "device_name": None}
    try:
        import torch

        info["installed"] = True
        print(f"[ OK ] PyTorch {torch.__version__}")
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            name = torch.cuda.get_device_name(0)
            capability = torch.cuda.get_device_capability(0)
            info["device_name"] = name
            print(f"[ OK ] CUDA is available")
            print(f"       -> GPU: {name} (compute capability {capability[0]}.{capability[1]})")
            print(f"       -> device count: {torch.cuda.device_count()}")
        else:
            print("[WARN] CUDA is NOT available - training will run on CPU.")
            print("       -> (Expected if PyTorch CPU wheels were installed.)")
    except ImportError:
        print("[FAIL] PyTorch is not installed.")
    return info


def check_basic_imports() -> bool:
    all_ok = True
    for module, (dist, purpose) in CORE_PACKAGES.items():
        try:
            ver = version(dist)
            __import__(module)
            print(f"[ OK ] {dist} {ver:<10} ({purpose})")
        except PackageNotFoundError:
            print(f"[FAIL] {dist:<14} missing ({purpose})")
            all_ok = False
        except ImportError:
            print(f"[FAIL] {dist:<14} installed but import '{module}' failed ({purpose})")
            all_ok = False
    return all_ok


def check_project_imports() -> bool:
    try:
        import src  # noqa: F401

        print("[ OK ] project package 'src' importable (run from project root)")
        return True
    except ImportError as exc:
        print(f"[FAIL] project package 'src' not importable: {exc}")
        return False


def main() -> int:
    print("=" * 62)
    print("Adaptive Multimodal Scam Detection - Environment Check")
    print("=" * 62)

    py_ok = check_python_version()
    torch_info = check_torch()
    imports_ok = check_basic_imports()
    pkg_ok = check_project_imports()

    print("-" * 62)
    if torch_info["installed"]:
        device = (
            torch_info["device_name"]
            if torch_info["cuda"]
            else "CPU only"
        )
        print(f"Summary: Python OK={py_ok} | torch OK | CUDA={torch_info['cuda']} | {device}")
    else:
        print("Summary: PyTorch missing - install requirements.txt first.")
    print(f"Summary: package imports OK={imports_ok} | project package OK={pkg_ok}")
    return 0 if (py_ok and imports_ok and pkg_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
