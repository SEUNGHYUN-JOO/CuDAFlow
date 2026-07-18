#!/bin/bash
# One-time golden generation for the cudaflow regression harness (NEEDS GPU).
#   bash regression/make_golden.sh
# Step 1 converges the ONERA-M6 1.7M case with the CURRENT (known-good) build
# -> regression/data/m6_golden.rst.  Step 2 records every case's metrics into
# golden.json.  Re-run only when you intentionally change the reference behavior.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=${CUDAFLOW_REG_WORK:-/tmp/cudaflow_reg}
mkdir -p "$WORK"
[ -x "$ROOT/cudaflow" ] || { echo "build cudaflow first: (cd $ROOT && make ARCH=sm_86)"; exit 1; }

echo "[1/2] converging ONERA-M6 1.7M golden (emlpvc + lowmach_flux, ~7 min) ..."
cat > "$WORK/m6_golden_gen.cfg" << EOF
grid = $ROOT/case/onera_m6/m6.p3d
bc = $ROOT/case/onera_m6/m6.bc
grid_binary = 1
mach = 0.8395
aoa = 3.06
reynolds = 14.6e6
tinf = 300
viscous = 1
turb = sa
order = 3
limiter = emlpvc
emlpvc_eps = 0.01
lowmach_flux = 1
implicit = 1
sweeps = 6
omega = 1.5
cfl = 0.5
cfl_max = 12
cfl_ramp = 3000
aref = 0.7598
niter = 12000
nprint = 2000
nsave = 100000
output = $WORK/m6_golden_gen
EOF
"$ROOT/cudaflow" "$WORK/m6_golden_gen.cfg"
cp "$WORK/m6_golden_gen.rst" "$ROOT/regression/data/m6_golden.rst"
echo "    wrote regression/data/m6_golden.rst"

echo "[2/2] recording golden metrics for all cases ..."
python3 "$ROOT/regression/run_regression.py" --update-golden
echo "done. verify with:  python3 regression/run_regression.py"
