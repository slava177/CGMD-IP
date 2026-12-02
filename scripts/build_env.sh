#!/usr/bin/env bash
# Build the Python environment at <repo>/env (gitignored) from the lock files in environment/:
#
#   * environment/conda-linux-64.lock: an explicit conda-forge lock (python 3.12, Ecole 0.8.2 built against
#     SCIP 10.0.3, PySCIPOpt 6.2.1, numpy, scipy, pandas, pyyaml, pytest, ...). Ecole and PySCIPOpt load ONE libscip.
#     PyPI has no Ecole 0.8.2, so the conda-forge build is needed.
#   * environment/requirements-torch.txt: torch 2.11.0+cu128 and the CUDA wheels it pulls in, installed by pip from
#     the PyTorch cu128 index. torch ships its own CUDA runtime, so an NVIDIA driver for CUDA 12.8 is enough.
#
# Needs linux-64, micromamba, mamba or conda (MM=<path> picks one), and network access to conda.anaconda.org and
# download.pytorch.org. Works from any checkout path.
#
# Usage:   bash scripts/build_env.sh          (idempotent: skips what is already there)
# Check:   env/bin/python scripts/check_env.py
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV="$ROOT/env"
MM="${MM:-$(command -v micromamba || command -v mamba || command -v conda || true)}"
TORCH_VER="2.11.0+cu128"

if [ ! -x "$ENV/bin/python" ]; then
  if [ -z "$MM" ]; then
    echo "build_env.sh: micromamba, mamba or conda is needed (or set MM to one of them)" >&2
    exit 1
  fi
  "$MM" create -y -p "$ENV" --file "$ROOT/environment/conda-linux-64.lock"
fi

if ! PYTHONNOUSERSITE=1 "$ENV/bin/python" -c "import torch" >/dev/null 2>&1; then
  # PIP_CONFIG_FILE=/dev/null: ignore any local pip configuration, so only the PyTorch index is used.
  # --no-cache-dir: no second copy of the CUDA wheels in the pip cache
  PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null "$ENV/bin/python" -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu128 -c "$ROOT/environment/requirements-torch.txt" \
    "torch==$TORCH_VER"
fi

# Import order: pip's torch resolves libstdc++.so.6 through LD_LIBRARY_PATH or the system, which can be older than
# conda-forge's, and `import torch; import ecole` then dies with "CXXABI_1.3.15 not found" (the other order works).
# A sitecustomize preloads THIS env's libgcc_s / libstdc++ (backward compatible) at interpreter start, so every later
# dlopen reuses them whatever the import order.
SP="$(PYTHONNOUSERSITE=1 "$ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cat > "$SP/sitecustomize.py" <<'EOF'
# Written by scripts/build_env.sh: preload this env's libgcc_s / libstdc++ (conda-forge) before any extension module,
# so pip-installed torch cannot load an older system libstdc++ first and break `import ecole` (CXXABI_1.3.15).
import ctypes as _ct
import os as _os
import sys as _sys

for _n in ("libgcc_s.so.1", "libstdc++.so.6"):
    _p = _os.path.join(_sys.prefix, "lib", _n)
    if _os.path.exists(_p):
        _ct.CDLL(_p, mode=_ct.RTLD_GLOBAL)
EOF

PYTHONNOUSERSITE=1 "$ENV/bin/python" - <<'EOF'
import torch, ecole, pyscipopt, numpy, scipy   # torch FIRST on purpose: the import-order check
print("ecole", ecole.__version__, "(0.8.2 builds report 0.8.1)", "| pyscipopt", pyscipopt.__version__,
      "| SCIP", pyscipopt.Model().version(), "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| numpy", numpy.__version__, "| scipy", scipy.__version__)
EOF
