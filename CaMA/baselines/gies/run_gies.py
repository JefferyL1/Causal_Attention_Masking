"""
GIES baseline (Hauser & Buehlmann, "Characterization and greedy learning of interventional Markov equivalence classes
of directed acyclic graphs", JMLR 2012), run through the authors' implementation: pcalg::gies (R package pcalg,
CRAN; its version is recorded in args.json) via gies.R. --backend python instead runs the Python port by Gamella &
Kolotuhina (github.com/juangamella/gies, `pip install gies`; gies.fit_bic), which implements the same l0-penalised
Gaussian (BIC) score and search.

Input conversion: the common subsample (common.py, the same rows the GRNTransformer runs use) as pcalg's
interventional data:
    data          [M + |usable| K, N]  the observational rows, then every regime's rows
    targets       list(integer(0), 1, 2, ...)  the observational target set, then one single-node set per regime
    target.index  per row, the index of its target set (known, hard single-node interventions)
(python backend: data = [data_obs, data_int[v] for v in usable], I = [[], [v] for v in usable]).

Settings: pcalg's defaults -- GaussL0penIntScore with lambda = 0.5 log(n) (BIC), phases forward / backward / turning,
iterate = TRUE, no degree bound (--max_degree caps the in-degree for speed on large graphs).

Outputs (common.py format): GIES returns an interventional essential graph, not scores. binary = that essential graph
with every undirected edge i - j counted in both directions (--output repr uses pcalg's DAG representative fit$repr
instead; both are saved, as gies_essgraph.npy / gies_repr.npy); edge_scores = binary.

Usage:
    python run_gies.py --graph_file .../dag_1_data.npz --out_dir <OUT>/baselines/gies/<data>/dag_1
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # baselines/common.py
import common  # noqa: E402


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_input_args(p)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--backend', choices=['pcalg', 'python'], default='pcalg',
                   help='pcalg (the authors\' R implementation, default) or the juangamella/gies Python port')
    p.add_argument('--lambda_', dest='lam', default='bic', help='l0 penalty: "bic" (0.5 log n, default) or a number')
    p.add_argument('--phases', default='forward,backward,turning')
    p.add_argument('--no_iterate', action='store_true', help='Run the phases once (pcalg default: iterate)')
    p.add_argument('--max_degree', type=int, default=0, help='pcalg maxDegree (0 = unbounded, the default)')
    p.add_argument('--output', choices=['essgraph', 'repr'], default='essgraph',
                   help='binary graph: the essential graph (default) or pcalg\'s DAG representative')
    p.add_argument('--rscript', default='Rscript')
    p.add_argument('--keep_data', action='store_true')
    return p


def run_pcalg(args, inp, X, target):
    tmp = os.path.join(args.out_dir, 'gies_r')
    n, p = common.write_for_r(tmp, X, target)
    common.run_rscript(os.path.join(HERE, 'gies.R'),
                       [tmp, tmp, n, p, args.lam, args.phases, 0 if args.no_iterate else 1, args.max_degree],
                       os.path.join(args.out_dir, 'gies_r.log'), rscript=args.rscript)
    ess = np.loadtxt(os.path.join(tmp, 'essgraph.csv'), delimiter=',', ndmin=2) != 0
    rep = np.loadtxt(os.path.join(tmp, 'repr.csv'), delimiter=',', ndmin=2) != 0
    seconds = float(open(os.path.join(tmp, 'gies_seconds.txt')).read())
    if not args.keep_data:
        shutil.rmtree(tmp)
    return ess, rep, seconds


def run_python(args, inp):
    import gies
    if args.lam != 'bic' or args.max_degree:
        raise ValueError('--backend python supports only the BIC score without a degree bound (gies.fit_bic)')
    data = [inp.data_obs.astype(np.float64)] + [inp.data_int[v].astype(np.float64) for v in inp.usable]
    I = [[]] + [[v] for v in inp.usable]
    t0 = time.time()
    est, score = gies.fit_bic(data, I, phases=args.phases.split(','), iterate=not args.no_iterate)
    seconds = time.time() - t0
    ess = np.asarray(est) != 0
    # A DAG representative of the essential graph (as pcalg's fit$repr), with the gies package's own utility.
    from gies.utils import pdag_to_dag
    rep = np.asarray(pdag_to_dag(est.astype(int))) != 0
    return ess, rep, seconds


def main():
    args = get_parser().parse_args()
    inp = common.args_from_input(args)
    X, target = common.stack_regimes(inp)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f'N={inp.num_vars} rows={len(X)} target sets={len(inp.usable) + 1} backend={args.backend}', flush=True)
    if args.backend == 'pcalg':
        ess, rep, seconds = run_pcalg(args, inp, X, target)
        version = dict(pcalg_version=common.r_package_version('pcalg', args.rscript))
    else:
        ess, rep, seconds = run_python(args, inp)
        version = dict(gies_version=common.python_package_version('gies'))
    np.save(os.path.join(args.out_dir, 'gies_essgraph.npy'), ess)
    np.save(os.path.join(args.out_dir, 'gies_repr.npy'), rep)
    binary = ess if args.output == 'essgraph' else rep
    n_undirected = int((ess & ess.T).sum() // 2)
    # The other reading of GIES's output, so both are on record: the essential graph (undirected edges in both
    # directions; our SHD charges each 1, like a reversal) and pcalg's DAG representative (an arbitrary member).
    other = rep if args.output == 'essgraph' else ess
    other_name = 'repr' if args.output == 'essgraph' else 'essgraph'
    other_m = common.compute_directed_metrics(common.torch.from_numpy(other & ~np.eye(len(other), dtype=bool)),
                                              common.torch.from_numpy(inp.adj))
    common.save_result(args.out_dir, binary.astype(np.float32), binary, inp, dict(vars(args), **version),
                       train_seconds=seconds, timed='gies() search' if args.backend == 'pcalg' else 'gies.fit_bic (score construction + search)',
                       extra=dict(method='gies', backend=args.backend, n_undirected_edges=n_undirected,
                                  threshold=f'single graph ({args.output}; no scores)',
                                  **{f'{other_name}_{k}': v for k, v in other_m.items()}),
                       device='cpu', has_scores=False)


if __name__ == '__main__':
    main()
