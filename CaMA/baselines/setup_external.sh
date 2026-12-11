#!/bin/bash
# Fetch the original baseline implementations at the pinned commits the reported runs used (each run's args.json
# records the commit), into $EXTERNAL_ROOT (default: CaMA/baselines/external, ignored by git).
#
#   ./setup_external.sh
#
# Pinned code:
#   ENCO   github.com/phlippe/ENCO         7029244
#   PACER  github.com/mlbio-epfl/PACER     ce2bf44   (PACER and PACER-analytic)
#   DCDI   github.com/slachapelle/dcdi     594d328
#   IGSP   causaldag 0.1a163 (pip, uhlerlab), RCIT tests from causal-learn 0.1.4.8   -- installed by ../../setup_envs.sh
#   GIES   R pcalg 2.7.12 (CRAN)                                                     -- installed by ../../setup_envs.sh
# The Python / R environments are created by setup_envs.sh at the top of the repository.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXTERNAL_ROOT="${EXTERNAL_ROOT:-$HERE/external}"

clone() {  # <dir> <url> <commit>
    local dest="$EXTERNAL_ROOT/$1"
    if [ ! -d "$dest/.git" ]; then
        mkdir -p "$EXTERNAL_ROOT"; git clone -q "$2" "$dest"; git -C "$dest" checkout -q "$3"
        echo "cloned $2 -> $dest ($(git -C "$dest" rev-parse --short HEAD))"
    elif [ "$(git -C "$dest" rev-parse HEAD)" != "$3" ]; then
        echo "[WARN] $dest is at $(git -C "$dest" rev-parse --short HEAD), not ${3:0:7}; leaving it as is"
    else
        echo "ok: $dest at ${3:0:7}"
    fi
}
clone ENCO  https://github.com/phlippe/ENCO.git      70292442ae8aca5fc3902ba86dff7ea091fcca89
clone PACER https://github.com/mlbio-epfl/PACER.git  ce2bf4449fe7c923567854706f86fab1e39d6846
clone DCDI  https://github.com/slachapelle/dcdi.git  594d328eae7795785e0d1a1138945e28a4fec037
