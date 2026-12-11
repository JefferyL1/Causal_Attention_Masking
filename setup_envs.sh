#!/bin/bash
# Create the conda environments, pinned to the versions the cluster runs used (envs/*.txt).
#
#   ./setup_envs.sh                  all of them
#   ./setup_envs.sh cama cama_pacer  some of them
#
#   cama            Python 3.11   data generation, CaMA, ENCO          envs/cama.txt
#   cama_baselines  Python 3.10   IGSP, DCDI, GIES (Python side)        envs/cama_baselines.txt
#   cama_pacer      Python 3.11   PACER, PACER-analytic                 envs/cama_pacer.txt
#   cama_r          R 4.3.3       GIES (pcalg 2.7.12)
# Existing envs are left alone if their packages already import. Also run CaMA/baselines/setup_external.sh
# (clones ENCO, PACER and DCDI at the pinned commits).
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}"
set +u; source "$CONDA_BASE/etc/profile.d/conda.sh"; set -u
ENVS="${*:-cama cama_baselines cama_pacer cama_r}"

py_env() {  # <name> <python version> <requirements> <import check>
    local py="$CONDA_BASE/envs/$1/bin/python"
    if [ -x "$py" ] && "$py" -c "$4" 2>/dev/null; then echo "ok: $1"; return; fi
    # llvm-openmp: the OpenMP runtime (libomp) that xgboost (via causaldag) and torch need; macOS does not ship it
    [ -x "$py" ] || conda create -y -q -n "$1" -c conda-forge --override-channels "python=$2" llvm-openmp > /dev/null
    conda install -y -q -n "$1" -c conda-forge --override-channels llvm-openmp > /dev/null
    "$py" -m pip install -q -r "$3"
    "$py" -c "$4" && echo "ok: $1 ($("$py" --version))"
}
for e in $ENVS; do case "$e" in
    cama)           py_env cama 3.11 "$HERE/envs/cama.txt" "import numpy, scipy, sklearn, pandas, torch, networkx, matplotlib, seaborn, tqdm, wandb" ;;
    cama_baselines) py_env cama_baselines 3.10 "$HERE/envs/cama_baselines.txt" "import causaldag, conditional_independence, causallearn, cdt, torch, sklearn" ;;
    cama_pacer)     py_env cama_pacer 3.11 "$HERE/envs/cama_pacer.txt" "import jax, optax, torch, sklearn" ;;
    cama_r)  # R + pcalg (from CRAN; its Bioconductor dependencies graph / RBGL via BiocManager)
        R="$CONDA_BASE/envs/cama_r/bin/Rscript"
        if [ -x "$R" ] && "$R" -e 'library(pcalg)' > /dev/null 2>&1; then echo "ok: cama_r"; continue; fi
        [ -x "$R" ] || conda create -y -q -n cama_r -c conda-forge --override-channels r-base=4.3.3 r-biocmanager r-remotes \
            r-rcpp r-rcpparmadillo r-bh r-igraph r-corpcor r-robustbase r-vcd r-abind r-sfsmisc r-fastica r-clue compilers > /dev/null
        "$R" -e 'options(repos = "https://cloud.r-project.org");
            BiocManager::install(c("graph", "RBGL"), update = FALSE, ask = FALSE);
            install.packages("ggm");
            remotes::install_version("pcalg", version = "2.7.12", upgrade = "never");
            cat("pcalg", as.character(packageVersion("pcalg")), "\n")' ;;
    *) echo "unknown env '$e' (cama, cama_baselines, cama_pacer, cama_r)" >&2; exit 1 ;;
esac; done
