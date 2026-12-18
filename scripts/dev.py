#!/usr/bin/env python3
"""
Adaptive Multimodal Scam Detection and Intelligence System Development Server Startup Script.

Automatically detects and utilizes the project's virtual environment (.venv),
verifies required dependencies, displays access URLs, enables auto-reload,
and manages clean shutdown upon Ctrl+C.
"""

from __future__ import annotations

import argparse
import atexit
import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_venv_python(root: Path) -> Path:
    """Return the absolute path to the virtual environment Python interpreter."""
    if sys.platform == "win32":
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def print_missing_venv_error() -> None:
    """Print actionable instructions when .venv does not exist."""
    sep = "=" * 72
    print(sep, file=sys.stderr)
    print(" [ERROR] Virtual Environment (.venv) Not Found!", file=sys.stderr)
    print(sep, file=sys.stderr)
    print(f" Expected virtual environment at:\n   {PROJECT_ROOT / '.venv'}\n", file=sys.stderr)
    print(" Please complete the one-time environment setup before starting:\n", file=sys.stderr)
    print(" 1. Create the virtual environment (Python 3.12 recommended):", file=sys.stderr)
    print("    py -3.12 -m venv .venv\n", file=sys.stderr)
    print(" 2. Activate the virtual environment in PowerShell:", file=sys.stderr)
    print("    .\\.venv\\Scripts\\Activate.ps1\n", file=sys.stderr)
    print(" 3. Install PyTorch (NVIDIA GPU build with CUDA 12.4):", file=sys.stderr)
    print("    pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124\n", file=sys.stderr)
    print("    (Or for CPU-only: pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu)\n", file=sys.stderr)
    print(" 4. Install remaining project dependencies:", file=sys.stderr)
    print("    pip install -r requirements.txt", file=sys.stderr)
    print(sep, file=sys.stderr)


def check_dependencies() -> bool:
    """Verify that essential server and ML libraries are installed using fast spec discovery."""
    required_packages = {
        "uvicorn": "uvicorn",
        "fastapi": "fastapi",
        "torch": "torch",
        "transformers": "transformers",
        "librosa": "librosa",
    }
    missing = []
    for import_name, pkg_name in required_packages.items():
        try:
            if importlib.util.find_spec(import_name) is None:
                missing.append(pkg_name)
        except Exception:
            missing.append(pkg_name)

    if missing:
        sep = "=" * 72
        print(sep, file=sys.stderr)
        print(" [ERROR] Missing Required Python Packages in .venv!", file=sys.stderr)
        print(sep, file=sys.stderr)
        print(f" Missing packages: {', '.join(missing)}\n", file=sys.stderr)
        print(" To install required dependencies, run:", file=sys.stderr)
        print("    pip install -r requirements.txt\n", file=sys.stderr)
        if "torch" in missing:
            print(" For PyTorch installation (CUDA 12.4), run:", file=sys.stderr)
            print("    pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124\n", file=sys.stderr)
        print(sep, file=sys.stderr)
        return False

    return True


def print_banner(host: str, port: int) -> None:
    """Print the startup banner and clickable local access URLs."""
    display_host = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    app_url = f"http://{display_host}:{port}/app"
    docs_url = f"http://{display_host}:{port}/docs"
    health_url = f"http://{display_host}:{port}/api/health"

    sep = "=" * 72
    print("\n" + sep)
    print("   Adaptive Multimodal Scam Detection and Intelligence System")
    print(sep)
    print(f"   Frontend Web App:    {app_url}")
    print(f"   API Documentation:   {docs_url}")
    print(f"   Health Check:        {health_url}")
    print(sep)
    print("   Mode:        Development (Auto-Reload Enabled)")
    print(f"   Bound:       http://{host}:{port}")
    print(f"   Interpreter: {sys.executable}")
    print(sep)
    print("   Press Ctrl+C to stop the server cleanly.")
    print(sep + "\n", flush=True)


def terminate_process_tree(pid: int) -> None:
    """Ensure process and all child workers are terminated."""
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except Exception:
            pass
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Adaptive Multimodal Scam Detection and Intelligence System development server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind socket host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind socket port (default: 8000)")
    parser.add_argument("--no-reload", action="store_true", help="Disable auto-reload")
    args = parser.parse_args()

    venv_python = get_venv_python(PROJECT_ROOT)

    # 1. Verify virtual environment existence
    if not venv_python.exists():
        print_missing_venv_error()
        sys.exit(1)

    # 2. Re-execute using the .venv Python if not already inside it
    try:
        is_same_executable = Path(sys.executable).resolve().samefile(venv_python.resolve())
    except Exception:
        is_same_executable = Path(sys.executable).resolve() == venv_python.resolve()

    if not is_same_executable:
        env = os.environ.copy()
        current_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{PROJECT_ROOT}{os.pathsep}{current_pythonpath}"
            if current_pythonpath
            else str(PROJECT_ROOT)
        )
        cmd = [str(venv_python), str(__file__)] + sys.argv[1:]
        proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env)

        def forward_signal(sig, frame):
            terminate_process_tree(proc.pid)
            sys.exit(0)

        signal.signal(signal.SIGINT, forward_signal)
        signal.signal(signal.SIGTERM, forward_signal)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, forward_signal)

        atexit.register(lambda: terminate_process_tree(proc.pid) if proc.poll() is None else None)

        try:
            returncode = proc.wait()
            sys.exit(returncode)
        except KeyboardInterrupt:
            terminate_process_tree(proc.pid)
            sys.exit(0)

    # 3. Running inside .venv: Check dependencies quickly
    if not check_dependencies():
        sys.exit(1)

    # 4. Print application banner and URLs
    print_banner(args.host, args.port)

    # 5. Build Uvicorn launch command
    cmd = [
        str(venv_python),
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        args.host,
        "--port",
        str(args.port),
        f"--app-dir={PROJECT_ROOT}",
    ]

    if not args.no_reload:
        cmd.extend([
            "--reload",
            f"--reload-dir={PROJECT_ROOT / 'backend'}",
            f"--reload-dir={PROJECT_ROOT / 'frontend'}",
        ])

    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{PROJECT_ROOT}{os.pathsep}{current_pythonpath}"
        if current_pythonpath
        else str(PROJECT_ROOT)
    )

    # 6. Execute Uvicorn server and handle Ctrl+C cleanly
    proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env)

    def handle_shutdown(sig, frame):
        print("\n\n[Server] Shutting down development server cleanly...", flush=True)
        terminate_process_tree(proc.pid)
        print("[Server] Server stopped.", flush=True)
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, handle_shutdown)

    atexit.register(lambda: terminate_process_tree(proc.pid) if proc.poll() is None else None)

    try:
        proc.wait()
    except KeyboardInterrupt:
        print("\n\n[Server] Shutting down development server cleanly...", flush=True)
        terminate_process_tree(proc.pid)
        print("[Server] Server stopped.", flush=True)
        sys.exit(0)


if __name__ == "__main__":
    main()
