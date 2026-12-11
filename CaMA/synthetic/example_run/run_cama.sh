#!/bin/bash
# Run CaMA on the 10-node example data (../example_data: DAG 1 of e1_erdos, linear / ANM / NN) on a laptop CPU, with
# the settings of the cluster sweep (../run_scripts/run_common.sh at 10 nodes; lambda 0.004, 0.03 for NN), and check
# each SHD against the cluster's run of the same DAG (PASS if within 2). ~2-6 min per dataset on a laptop CPU.
#
# Usage:   ./run_cama.sh                                   all three datasets
#          DATASETS=linear_var_gaussian ./run_cama.sh      one dataset
# Setup:   ../../../setup_envs.sh (conda env cama), or set PY_CAMA to a python with torch.
# Other:   OUT (default results/)  FORCE=1 (rerun finished runs)  COMPILE=1 (torch.compile; off by default on CPU)
# Output:  results/cama/<noise>/ (Phase 2: run.log, metrics_log.json; Phase 1 in pretrained/), results/summary_cama.txt
#          Exit 0 = every dataset passed.

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
COMPILE="${COMPILE:-0}"
check_python "$PY_CAMA"
echo "CaMA example run | python $PY_CAMA"

run_method() {  # cama <dataset> <out dir> <input npz>: Phase 1 (pretraining) then Phase 2 (graph learning)
    local ds="$2" o="$3" f="$4" p1="$3/pretrained" flow="" common
    [ "$ds" = nn_nn ] && flow="--use_flow_model"
    mkdir -p "$p1"
    common="--graph_file $f --model_type full --num_layers 1 --sigmoid_attn --sigmoid_logn_bias --sigmoid_qk_norm $flow
            --hidden_size 64 --num_heads 4 --lr 5e-3 --batch_size 128 --seed 42 --save_model --no_wandb --no-autocast_bf16"
    [ "$COMPILE" = 1 ] && common="$common --compile_model"
    # shellcheck disable=SC2086
    "$PY_CAMA" -u "$CAMA_DIR/model/train_then_discover.py" $common --save_path "$p1" \
        --pretrain_epochs 50 --pretrain_iters 100 --warmup_frac 0.1 --graph_epochs 0 > "$p1/run.log" 2>&1 || return 1
    # shellcheck disable=SC2086
    "$PY_CAMA" -u "$CAMA_DIR/model/train_then_discover.py" $common --save_path "$o" \
        --reward_mode gradient_approx --exact_theta --pretrained_model_path "$p1/pretrained_model.pt" \
        --graph_epochs 15 --graph_iters 100 --num_graphs 1 --max_graph_stacking 1 --lambda_sparse "$(cama_lambda "$ds")" \
        --freeze_gamma_epochs 5 --lr_gamma 0.02 --lr_theta 0.1 > "$o/run.log" 2>&1
}

run_all cama cama
