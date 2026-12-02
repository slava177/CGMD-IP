#!/usr/bin/env python
"""Check that env/ is the environment built by scripts/build_env.sh (seconds).

PASS / FAIL per item, exit 1 on any FAIL:
  * the interpreter is this repository's env/bin/python, and `cgmde` resolves inside this repository.
  * Ecole 0.8.2 (read from the conda-forge build record: ecole.__version__ prints 0.8.1 in that build), libecole 0.8.2,
    SCIP 10.0.x loaded by PySCIPOpt 6.2.x, torch 2.11.0+cu128, numpy >= 2.
  * `import torch` then `import ecole` works in a fresh interpreter (the libstdc++ preload of build_env.sh).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    sys.path.insert(0, str(ROOT))
    ok_all = True

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    exe = Path(sys.executable).resolve()
    check("interpreter", str(exe).startswith(str((ROOT / "env").resolve())), str(exe))
    import cgmde
    from cgmde.generators.ecole_gen import ecole_versions
    check("cgmde location", Path(cgmde.__file__).resolve().is_relative_to(ROOT), cgmde.__file__)
    v = ecole_versions()
    check("ecole build", v.get("ecole", "").startswith("0.8.2=") and v.get("libecole", "").startswith("0.8.2="),
          f"ecole {v.get('ecole')} / libecole {v.get('libecole')} (module prints {v.get('ecole_module')})")
    check("SCIP / PySCIPOpt", v.get("scip", "").startswith("10.0") and v.get("pyscipopt", "").startswith("6.2"),
          f"SCIP {v.get('scip')} / PySCIPOpt {v.get('pyscipopt')}")
    import numpy
    import torch
    check("torch", torch.__version__ == "2.11.0+cu128", torch.__version__)
    check("numpy", int(numpy.__version__.split(".")[0]) >= 2, numpy.__version__)
    r = subprocess.run([sys.executable, "-c", "import torch, ecole; print('ok')"], capture_output=True, text=True)
    check("import torch then ecole", r.returncode == 0 and r.stdout.strip() == "ok", (r.stderr or r.stdout).strip()[-200:])
    print("[check_env] " + ("ALL PASS" if ok_all else "SOME FAIL"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
