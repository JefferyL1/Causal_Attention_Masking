"""
DCDI baseline (Brouillard, Lachapelle, Lacoste, Lacoste-Julien & Drouin, NeurIPS 2020), run through the authors' code:
https://github.com/slachapelle/dcdi (--dcdi_repo = a checkout of it; its commit is recorded in args.json). Runs in
the causal_baselines environment (see ../README.md), on the CPU: DCDI's --gpu mode indexes NumPy arrays with CUDA
tensors in several places, which current PyTorch rejects. Its networks are small (a 2 x 16 MLP per node, batch 64),
so the CPU suits them; --threads caps each run's threads.

Input conversion: the common subsample (common.py, the same rows the GRNTransformer runs use) is written in DCDI's
own file format -- the format our synthetic data was generated in (datasets/dcdi_context) -- to <out_dir>/dcdi_data/:
    DAG1.npy           [N, N] true adjacency (DCDI only uses it for its own logging, not for fitting)
    data_interv1.npy   [M + |usable| K, N] the observational rows, then every regime's rows
    intervention1.csv  one line per row: the intervened node ("" for an observational row)
    regime1.csv        one line per row: 0 = observational, r = the r-th interventional regime (1..|usable|)
and DCDI's main.py trains on it -- unchanged, through dcdi_launcher.py, which only stubs the R-based SID / CPDAG-SHD
of DCDI's final report (R is not installed) and fixes a CUDA-to-NumPy copy that fails with --gpu -- in the
perfect-intervention, known-target setting (--intervention
--intervention-type perfect --intervention-knowledge known), writing to <out_dir>/dcdi_exp/. DCDI itself holds
out 20% of the rows (--train-samples 0.8, its default) for its stopping criteria.

Model: DCDI-G (conditional Gaussians from an MLP) by default; DCDI-DSF (deep sigmoidal flow) with --use_flow_model,
used on nn_nn as for ENCO and our nll sweep. Hyperparameters: DCDI's defaults (2 hidden layers of 16, RMSprop
lr 1e-3, batch 64, augmented Lagrangian defaults) and --reg_coeff 0.5 (the README's example; the paper selects lambda
per dataset by held-out likelihood). Precision: float32 (DCDI's --float) by default; --float64 runs DCDI in its own
default double precision (the float32 DCDI-G runs at 50 nodes diverged to NaN after ~100k iterations).
--time_budget S (seconds, 0 = none): stop training after S seconds and apply DCDI's own final thresholding to the
model reached (dcdi_launcher.py; edges p > 0.5, raised only if needed for acyclicity), so a slow run still yields a
graph instead of nothing; such results carry time_limited = true (and the iteration / threshold) in args.json and
metrics_log.json. Runs that converge within S are unchanged.
--no-w-adjs-log is always passed: DCDI otherwise preallocates a
(num_train_iter, N, N) log, 10 GB at N = 50 with its default 1e6 iterations.

Outputs (common.py format): binary = dcdi_exp/train/DAG.npy (DCDI's final DAG, after its thresholding to
acyclicity); edge_scores = the trained model's get_w_adj() (the edge probabilities of its Gumbel adjacency, from
dcdi_exp/train/model.pkl). The written data files are deleted afterwards (--keep_data keeps them).

Usage:
    python run_dcdi.py --dcdi_repo ~/projects/CaMA_ICLR/external/DCDI \
        --graph_file .../data_p50_e50_n50000_linear_var_gaussian/dag_1_data.npz --out_dir <OUT>/baselines/dcdi/<data>/dag_1
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # baselines/common.py
import common  # noqa: E402


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_input_args(p)
    p.add_argument('--dcdi_repo', required=True, help='Checkout of github.com/slachapelle/dcdi')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--use_flow_model', action='store_true', help='DCDI-DSF instead of DCDI-G')
    p.add_argument('--reg_coeff', type=float, default=0.5)
    p.add_argument('--num_layers', type=int, default=2)
    p.add_argument('--hid_dim', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--train_batch_size', type=int, default=64)
    p.add_argument('--num_train_iter', type=int, default=1000000, help="DCDI's cap; it usually stops earlier")
    p.add_argument('--gpu', action='store_true',
                   help="DCDI's --gpu. Not usable with current PyTorch: DCDI indexes NumPy arrays with CUDA tensors")
    p.add_argument('--threads', type=int, default=4, help='CPU threads per run (OMP/MKL)')
    p.add_argument('--keep_data', action='store_true', help='Keep the DCDI-format data files')
    p.add_argument('--float64', action='store_true', help="DCDI's default double precision instead of --float")
    p.add_argument('--time_budget', type=float, default=0,
                   help='Seconds of DCDI training before it is stopped and its final thresholding applied (0 = none)')
    return p


write_dcdi_data = common.write_dcdi_data  # (moved to common.py: DCDFG reads the same format)


def main():
    args = get_parser().parse_args()
    repo = os.path.abspath(args.dcdi_repo)
    inp = common.args_from_input(args)
    data_dir, exp_dir = os.path.join(args.out_dir, 'dcdi_data'), os.path.join(args.out_dir, 'dcdi_exp')
    n_rows = write_dcdi_data(inp, data_dir)
    os.makedirs(exp_dir, exist_ok=True)  # DCDI's main() writes opt.pkl into it before creating it
    model = 'DCDI-DSF' if args.use_flow_model else 'DCDI-G'
    print(f'N={inp.num_vars} rows={n_rows} regimes={len(inp.usable) + 1} model={model}', flush=True)

    # dcdi_launcher.py runs DCDI's main.py unchanged apart from two compatibility patches (R-based report metrics,
    # a CUDA-to-NumPy copy); see its docstring.
    cmd = [sys.executable, '-u', os.path.join(HERE, 'dcdi_launcher.py'), os.path.join(repo, 'main.py'), '--train',
           '--data-path', data_dir, '--i-dataset', '1',
           '--num-vars', str(inp.num_vars), '--exp-path', exp_dir, '--model', model, '--intervention',
           '--intervention-type', 'perfect', '--intervention-knowledge', 'known', '--reg-coeff', str(args.reg_coeff),
           '--num-layers', str(args.num_layers), '--hid-dim', str(args.hid_dim), '--lr', str(args.lr),
           '--train-batch-size', str(args.train_batch_size), '--num-train-iter', str(args.num_train_iter),
           '--random-seed', str(args.seed), '--no-w-adjs-log'] + ([] if args.float64 else ['--float'])
    env = dict(os.environ)
    if args.gpu:
        cmd.append('--gpu')
    else:
        # cdt parses CUDA_VISIBLE_DEVICES at import and fails on an empty value; DCDI stays on the CPU without --gpu
        env.pop('CUDA_VISIBLE_DEVICES', None)
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[var] = str(args.threads)
    env['DCDI_TIME_BUDGET'] = str(args.time_budget or 0)
    t0 = time.time()
    with open(os.path.join(args.out_dir, 'dcdi_main.log'), 'w') as log:
        subprocess.run(cmd, check=True, cwd=repo, stdout=log, stderr=subprocess.STDOUT, env=env)
    seconds = time.time() - t0

    train_dir = os.path.join(exp_dir, 'train')
    binary = np.load(os.path.join(train_dir, 'DAG.npy')) != 0
    tl_file = os.path.join(train_dir, 'time_limited.json')
    time_limited = json.load(open(tl_file)) if os.path.exists(tl_file) else dict(time_limited=False)
    sys.path.insert(0, repo)
    import torch
    from dcdi.utils.save import load
    kind = 'DoubleTensor' if args.float64 else 'FloatTensor'
    torch.set_default_tensor_type(f'torch.cuda.{kind}' if args.gpu else f'torch.{kind}')
    scores = load(train_dir, 'model.pkl').get_w_adj().detach().cpu().numpy()
    if not args.keep_data:
        shutil.rmtree(data_dir)
    common.save_result(args.out_dir, scores, binary, inp,
                       dict(vars(args), model=model, dcdi_commit=common.git_commit(repo), **time_limited),
                       train_seconds=seconds,
                       timed='DCDI main.py --train (augmented Lagrangian, thresholding to a DAG, early stopping)'
                             + (' -- stopped at the time budget' if time_limited['time_limited'] else ''),
                       extra=dict(method='dcdi', model=model, threshold="DCDI's final DAG (train/DAG.npy)",
                                  float_dtype='float64' if args.float64 else 'float32', **time_limited))


if __name__ == '__main__':
    main()
