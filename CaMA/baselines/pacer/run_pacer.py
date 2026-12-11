"""
PACER baseline (Bernoulli-Plackett-Luce DAG model), run through the authors' code: https://github.com/mlbio-epfl/PACER
(--pacer_repo = a checkout of it, imported from its src/; its commit is recorded in args.json). PACER is written in
JAX, so it runs in its own environment (see ../README.md).

Input conversion: the common subsample (common.py, the same rows the GRNTransformer runs use) is stacked into
PACER's (x, masks, regimes):
    x        [M + |usable| * K, N]  observational rows, then every regime's rows
    masks    [., N]                 masks[r, v] = 0 iff v was intervened on in row r (1 = not intervened)
    regimes  [.]                    0 = observational, v + 1 = hard intervention on node v
and split 80/20 at random into train / validation as in the authors' demo (examples/demo_synthetic.ipynb); PACER
keeps the parameters with the best validation interventional log-likelihood.

Hyperparameters: PACER's README defaults (2 layers, hdim 4, 5000 steps, lr 1e-2, batch 64, 200 MC samples,
lambd 1, REINFORCE estimator). --fit_analytic uses the analytic estimator (linear-Gaussian mechanisms only).

Memory: --mc_chunk processes each step's Monte Carlo samples in chunks (chunked_reinforce.py; same estimator, same
random draws, gradients equal up to floating-point summation order). Upstream materializes a per-sample gradient of
weight_premask, [n_mc_samples, N, N, hdim] floats: 11.9 GiB at 500 nodes with hdim 64, so PACER does not fit on a 24 GB
GPU without it. 0 (default) = upstream code path, unchanged; auto = chunk only when that tensor exceeds 8 GB, in chunks
of <= 3 GB (a divisor of n_mc_samples); an integer = that chunk size. Ignored with --fit_analytic (no MC samples).

Outputs (common.py format): edge_scores = predict_proba() (P(i -> j)); binary = predict(threshold=0.5).

Usage:
    python run_pacer.py --pacer_repo ~/projects/CaMA_ICLR/external/PACER \
        --graph_file .../data_p50_e50_n50000_linear_var_gaussian/dag_1_data.npz --out_dir <OUT>/pacer/<data>/dag_1
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # baselines/common.py
import common  # noqa: E402


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_input_args(p)
    p.add_argument('--pacer_repo', required=True, help='Checkout of github.com/mlbio-epfl/PACER')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--n_layers', type=int, default=2)
    p.add_argument('--hdim', type=int, default=4)
    p.add_argument('--n_steps', type=int, default=5000)
    p.add_argument('--lr', type=float, default=1e-2)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--n_mc_samples', type=int, default=200)
    p.add_argument('--lambd', type=float, default=1.0)
    p.add_argument('--fit_analytic', action='store_true')
    p.add_argument('--val_frac', type=float, default=0.2)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--mc_chunk', default='0',
                   help='Monte Carlo samples per chunk: 0 = upstream (all at once), auto, or an integer (see above)')
    return p


def to_pacer(inp):
    N, K = inp.num_vars, inp.data_int.shape[1]
    xs, masks, regimes = [inp.data_obs], [np.ones_like(inp.data_obs)], [np.zeros(len(inp.data_obs), dtype=np.int32)]
    for v in inp.usable:
        m = np.ones((K, N), dtype=np.float32)
        m[:, v] = 0.0
        xs.append(inp.data_int[v]); masks.append(m); regimes.append(np.full(K, v + 1, dtype=np.int32))
    return np.concatenate(xs), np.concatenate(masks), np.concatenate(regimes)


def main():
    args = get_parser().parse_args()
    sys.path.insert(0, os.path.join(os.path.abspath(args.pacer_repo), 'src'))
    import jax
    from pacer.PACER import PACER

    inp = common.args_from_input(args)
    x, masks, regimes = to_pacer(inp)
    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(len(x))
    n_train = int((1 - args.val_frac) * len(x))
    tr, va = idx[:n_train], idx[n_train:]
    print(f'N={inp.num_vars} rows={len(x)} (train {len(tr)}, val {len(va)}) devices={jax.devices()}', flush=True)

    mc_chunk = 0
    if not args.fit_analytic:
        from chunked_reinforce import auto_chunk, install
        if args.mc_chunk == 'auto':
            mc_chunk = auto_chunk(inp.num_vars, args.hdim, args.n_mc_samples)
        else:
            mc_chunk = int(args.mc_chunk)
        if mc_chunk < 0 or (mc_chunk and args.n_mc_samples % mc_chunk):
            raise SystemExit(f'--mc_chunk {mc_chunk} must be 0 or a divisor of n_mc_samples {args.n_mc_samples}')
        if mc_chunk >= args.n_mc_samples:
            mc_chunk = 0
        if mc_chunk:
            install(mc_chunk)
            print(f'MC samples in chunks of {mc_chunk} ({args.n_mc_samples // mc_chunk} chunks per step)', flush=True)

    model = PACER(n_vars=inp.num_vars, n_layers=args.n_layers, hdim=args.hdim, fit_analytic=args.fit_analytic,
                  n_steps=args.n_steps, lr=args.lr, batch_size=args.batch_size, n_mc_samples=args.n_mc_samples,
                  lambd=args.lambd, seed=args.seed)
    t0 = time.time()
    # NumPy arrays, as in the authors' demo (PACER's validation code calls set() on the regimes).
    model.fit(x[tr], masks[tr], regimes[tr], x_val=x[va], masks_val=masks[va], regimes_val=regimes[va])
    seconds = time.time() - t0
    scores = np.asarray(model.predict_proba(), dtype=np.float32)
    binary = np.asarray(model.predict(threshold=args.threshold)).astype(bool)
    common.save_result(args.out_dir, scores, binary, inp,
                       dict(vars(args), pacer_commit=common.git_commit(args.pacer_repo)), train_seconds=seconds,
                       timed='PACER.fit (all n_steps, JIT compilation and periodic validation included)',
                       extra=dict(method='pacer', threshold=f'P(i->j) >= {args.threshold}', mc_chunk_used=mc_chunk),
                       device=jax.devices()[0].device_kind)  # the env's torch is CPU-only; JAX does the fitting


if __name__ == '__main__':
    main()
