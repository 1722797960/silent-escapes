#!/usr/bin/env python3
"""Unified CLI dispatcher for all 14 Silent Escapes experiment families."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    os.chdir(root)
    commands = {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "experiments").glob("*/commands.json"))
    }
    if len(sys.argv) < 3:
        for name, items in commands.items():
            if len(sys.argv) == 1 or name == sys.argv[1]:
                print(name, *sorted(items), sep="\n    ")
        return 0

    group, cmd, *args = sys.argv[1:]
    if cmd not in commands.get(group, {}):
        sys.exit(f"Unknown operation '{group} {cmd}'. Run: python run.py {group}")

    action = root / commands[group][cmd]
    env_name = (
        "inpainting"
        if cmd in {"generate_lama_condition", "generate_approx_masks", "inpainting_lama"}
        else "core"
    )
    managed_python = root / "environment" / env_name / "bin" / "python"
    setup_python = root / "venvs" / "c2pa" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python_bin = next((p for p in (managed_python, setup_python) if p.is_file()), Path(sys.executable))

    py_paths = [
        root,
        *sorted(p for p in (root / "src").iterdir() if p.is_dir()),
        root / "third_party" / "watermark-anything",
    ]
    if env_name == "inpainting" and (root / "third_party" / "lama").exists():
        py_paths.append(root / "third_party" / "lama")

    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH")
    joined = os.pathsep.join(str(p) for p in py_paths)
    env["PYTHONPATH"] = f"{joined}{os.pathsep}{existing_py}" if existing_py else joined
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    core_python = root / "environment" / "core" / "bin" / "python"
    if not core_python.is_file():
        core_python = setup_python
    if core_python.is_file():
        env.setdefault("C2PA_PY", str(core_python))
    if (root / "models" / "huggingface").exists():
        env.setdefault("HF_HOME", str(root / "models" / "huggingface"))
        env.setdefault("HF_HUB_OFFLINE", "1")
    if (root / "environment" / "tmp").exists():
        env.setdefault("TMPDIR", str(root / "environment" / "tmp"))

    argv = [str(python_bin), str(action), *args]
    if os.name == "nt":
        return subprocess.run(argv, env=env).returncode
    os.execve(str(python_bin), argv, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
