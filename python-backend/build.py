#!/usr/bin/env python3
"""
Build script for creating the Python backend binary using PyInstaller.

This produces a standalone executable that Tauri can run as a sidecar.

Usage:
    python build.py                    # Build for current platform
    python build.py --target-triple    # Print current target triple
"""

import platform
import subprocess
import sys
import os
from pathlib import Path


def get_target_triple() -> str:
    machine = platform.machine().lower()
    system = platform.system().lower()

    arch_map = {
        "x86_64": "x86_64",
        "amd64": "x86_64",
        "arm64": "aarch64",
        "aarch64": "aarch64",
    }
    arch = arch_map.get(machine, machine)

    if system == "darwin":
        return f"{arch}-apple-darwin"
    elif system == "windows":
        return f"{arch}-pc-windows-msvc"
    elif system == "linux":
        return f"{arch}-unknown-linux-gnu"
    else:
        raise RuntimeError(f"Unsupported platform: {system}")


def build():
    root = Path(__file__).parent
    dist_dir = root.parent / "src-tauri" / "binaries"
    dist_dir.mkdir(parents=True, exist_ok=True)

    triple = get_target_triple()
    output_name = f"python-backend-{triple}"

    if platform.system() == "Windows":
        output_name += ".exe"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--name",
        output_name,
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(root / "build"),
        "--specpath",
        str(root / "build"),
        "--clean",
        "--noconfirm",
        "--hidden-import=uvicorn.logging",
        "--hidden-import=uvicorn.lifespan",
        "--hidden-import=uvicorn.lifespan.on",
        "--hidden-import=uvicorn.lifespan.off",
        "--hidden-import=uvicorn.protocols",
        "--hidden-import=uvicorn.protocols.http",
        "--hidden-import=uvicorn.protocols.http.auto",
        "--hidden-import=uvicorn.protocols.http.h11_impl",
        "--hidden-import=uvicorn.protocols.http.httptools_impl",
        "--hidden-import=uvicorn.protocols.websockets",
        "--hidden-import=uvicorn.protocols.websockets.auto",
        "--hidden-import=uvicorn.loops",
        "--hidden-import=uvicorn.loops.auto",
        "--hidden-import=sklearn.utils._typedefs",
        "--hidden-import=sklearn.utils._heap",
        "--hidden-import=sklearn.utils._sorting",
        "--hidden-import=sklearn.utils._vector_sentinel",
        "--hidden-import=sklearn.neighbors._partition_nodes",
        str(root / "main.py"),
    ]

    models_dir = root / "models"
    if models_dir.exists() and any(models_dir.iterdir()):
        cmd.extend(["--add-data", f"{models_dir}{os.pathsep}models"])

    print(f"Building for target: {triple}")
    print(f"Output: {dist_dir / output_name}")

    result = subprocess.run(cmd, cwd=str(root))
    if result.returncode != 0:
        print("Build failed!", file=sys.stderr)
        sys.exit(1)

    print(f"Build successful: {dist_dir / output_name}")


if __name__ == "__main__":
    if "--target-triple" in sys.argv:
        print(get_target_triple())
    else:
        build()
