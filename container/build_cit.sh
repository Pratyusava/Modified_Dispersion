#!/bin/bash
# Build the PE container on CIT.
#   usage: bash container/build_cit.sh [commit]      (default 08096b53)
# Produces container/pe_<commit>.sif. Run on a login node from the
# Modified_Dispersion checkout.
set -euo pipefail
COMMIT=${1:-08096b53}
HERE=$(cd "$(dirname "$0")" && pwd)
BUILD=$(mktemp -d "${TMPDIR:-/tmp}/pe-build.XXXX")
trap 'rm -rf "$BUILD"' EXIT

# Fresh clone at the requested commit, never the editable src/ checkout.
git clone -q git@git.ligo.org:pratyusava.baral/bilby-x-g.git "$BUILD/bilby-x-g"
git -C "$BUILD/bilby-x-g" checkout -q "$COMMIT"
SHORT=$(git -C "$BUILD/bilby-x-g" rev-parse --short=8 HEAD)

cp "$HERE/pe.def" "$HERE/requirements-pe.txt" "$BUILD/"
export APPTAINER_TMPDIR="$BUILD/tmp" APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$HOME/.apptainer/cache}"
mkdir -p "$APPTAINER_TMPDIR"
cd "$BUILD"
apptainer build --fakeroot "pe_${SHORT}.sif" pe.def
mv "pe_${SHORT}.sif" "$HERE/"
echo "Built $HERE/pe_${SHORT}.sif"
apptainer exec "$HERE/pe_${SHORT}.sif" cat /opt/VERSIONS
