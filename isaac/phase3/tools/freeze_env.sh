#!/usr/bin/env bash
# Server: record the exact software + asset state phase1 was run with (review must-fix 5). Writes env/.
cd "$(dirname "$0")/.."
: "${ISAAC_ENV:?set ISAAC_ENV to the Isaac Sim 6.2 Python 3.12 env, see the top-level README}"; export PATH="$ISAAC_ENV/bin:$PATH"
: "${REFUEL_ASSETS:?set REFUEL_ASSETS, see the top-level README}"
mkdir -p env
pip freeze > env/env6_pip_freeze.txt
conda list --explicit > env/env6_conda_explicit.txt 2>/dev/null
{ echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; python --version
  python -c "import importlib.metadata as m; print('isaacsim', m.version('isaacsim'))" 2>/dev/null
  nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
  uname -sr; } > env/system.txt
# robot / part assets (the URDF -> USD conversion was not scripted: 'URDF USD Converter v0.3.2' per the usda header)
( cd "${REFUEL_ASSETS:?}" && find gen3_lite fuel_parts -type f | sort | xargs md5sum ) > env/assets_md5.txt
pip show urdf-usd-converter 2>/dev/null | head -3 >> env/system.txt
grep -i -E "urdf|usd.?exchange|usdex" env/env6_pip_freeze.txt >> env/system.txt
