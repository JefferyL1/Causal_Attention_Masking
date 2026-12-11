"""
Shared input and evaluation for the CLEAR baselines (baselines/<method>/run_<method>.py: gies, igsp, dcdi,
enco, pacer). Copied from synthetic/run_scripts/baselines/common.py; only the model/ path differs.

INPUT -- every baseline reads the SAME file the GRNTransformer runs read (run_graph_learning.sh ->
model/train_then_discover.py --graph_file): one dag_<k>_data.npz with
    adj_matrix  [N, N]     ground truth, adj[i, j] = 1 means i -> j
    data_obs    [M, N]     observational rows
    data_int    [N, K, N]  data_int[v] = rows under a hard intervention on node v
and subsamples it exactly as train_then_discover.py does (np.random.seed(seed); a permutation of data_obs keeps
sample_size_obs rows; then one permutation of the K axis keeps sample_size_inters rows of every regime; defaults
5000 / 500 / 42 = the sweep's), so every method sees the same rows. Each baseline then converts this Input into its
own format internally.

OUTPUT (save_result), one directory per (method, dataset, dag):
    edge_scores.npy       [N, N] float32, score[i, j] = evidence for i -> j (higher = more likely); diagonal ignored
    binary_adjacency.npy  [N, N] bool, the predicted graph
    timing.json           train_seconds (the method's own fitting / readout time, see each script), total_seconds
                          (the whole script: loading data, building the model, fitting, evaluating), what was timed
    metrics_log.json      [final metrics] (a one-element list, as in graph_learning/; also the done marker);
                          includes train_seconds
    args.json             the run's arguments

METRICS (evaluate): the predicted graph's TP/FP/FN/SHD/reverse/precision/recall (model/metrics.py, same as the
graph-learning runs), plus threshold-free scores of edge_scores:
    auroc, auprc                 directed: every ordered off-diagonal pair, positive = true edge i -> j
    skeleton_auroc/_auprc        undirected: pair {i, j} scored max(s_ij, s_ji), positive = edge in either direction
    orientation_acc              over true edges i -> j: fraction with s_ij > s_ji (ties count 1/2)
    topk_*                       the directed metrics of the top-k pairs by score, k = number of true edges (an
                                 oracle-k threshold, so score-only methods get a graph without a tuned cutoff)
"""
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

START_TIME = time.time()  # the scripts import this module first, so this is ~ process start
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))  # CaMA/model

from metrics import compute_directed_metrics  # noqa: E402


@dataclass
class Input:
    adj: np.ndarray        # [N, N] bool
    data_obs: np.ndarray   # [M, N] float32
    data_int: np.ndarray   # [N, K, N] float32
    usable: list           # nodes with interventional data
    graph_file: str

    @property
    def num_vars(self):
        return self.adj.shape[0]


def add_input_args(parser):
    parser.add_argument('--graph_file', required=True, help='dag_<k>_<shifted|knockout>.npz or dag_<k>_data.npz (adj_matrix, data_obs, data_int)')
    parser.add_argument('--sample_size_obs', type=int, default=5000,
                        help='Observational rows kept (train_then_discover.py default, used by the sweep).')
    parser.add_argument('--sample_size_inters', type=int, default=500,
                        help='Rows kept per interventional regime (train_then_discover.py default).')
    parser.add_argument('--seed', type=int, default=42, help='Subsampling seed (the sweep uses 42).')
    parser.add_argument('--usable_vars_json', default=None,
                        help="Partial interventions: a CLEAR run's usable_interv_vars.json (train_then_discover.py "
                             "--partial_interv_frac). Only its usable_vars keep their interventional regime, so the "
                             "baseline sees exactly the intervention targets that CLEAR run saw.")
    parser.add_argument('--partial_interv_frac', type=float, default=None,
                        help='With --usable_vars_json: the expected partial_interv_frac recorded in it (checked).')


def load_input(graph_file, sample_size_obs=5000, sample_size_inters=500, seed=42, usable_vars_json=None,
               partial_interv_frac=None):
    """The rows train_then_discover.py trains on (same seed, same permutations, same order of RNG calls).
    usable_vars_json: restrict the interventional regimes to the usable_vars a CLEAR partial-intervention run
    recorded (its usable_interv_vars.json); the subsampled rows are unchanged."""
    arr = np.load(graph_file)
    adj = arr['adj_matrix'].astype(bool)
    data_obs, data_int = arr['data_obs'], arr['data_int']
    np.random.seed(seed)
    if sample_size_obs < data_obs.shape[0]:
        data_obs = data_obs[np.random.permutation(data_obs.shape[0])[:sample_size_obs]]
    if sample_size_inters < data_int.shape[1]:
        data_int = data_int[:, np.random.permutation(data_int.shape[1])[:sample_size_inters], :]
    usable = [v for v in range(adj.shape[0])
              if data_int[v].shape[0] > 0 and not np.all(np.isnan(data_int[v]))]
    if np.isnan(data_int[usable]).any() or np.isnan(data_obs).any():
        raise ValueError(f'{graph_file}: NaN entries in the data; the synthetic full_int data has none')
    if usable_vars_json is not None:
        with open(usable_vars_json) as f:
            spec = json.load(f)
        if spec['num_vars'] != adj.shape[0]:
            raise ValueError(f"{usable_vars_json}: num_vars={spec['num_vars']}, but {graph_file} has {adj.shape[0]}")
        if partial_interv_frac is not None and not np.isclose(spec['partial_interv_frac'], partial_interv_frac):
            raise ValueError(f"{usable_vars_json}: partial_interv_frac={spec['partial_interv_frac']}, "
                             f"expected {partial_interv_frac}")
        keep = set(spec['usable_vars'])
        if not keep <= set(usable):
            raise ValueError(f'{usable_vars_json}: targets {sorted(keep - set(usable))} have no interventional data '
                             f'in {graph_file}')
        usable = [v for v in usable if v in keep]
        print(f"[INFO] partial interventions from {usable_vars_json}: keeping {len(usable)}/{adj.shape[0]} "
              f"targets {usable}", flush=True)
    return Input(adj, data_obs.astype(np.float32), data_int.astype(np.float32), usable, graph_file)


def args_from_input(args):
    return load_input(args.graph_file, args.sample_size_obs, args.sample_size_inters, args.seed,
                      getattr(args, 'usable_vars_json', None), getattr(args, 'partial_interv_frac', None))


def top_k_graph(scores, k):
    """Binary graph of the k highest-scoring off-diagonal pairs."""
    N = scores.shape[0]
    s = np.where(np.eye(N, dtype=bool), -np.inf, np.nan_to_num(scores, nan=-np.inf))
    pred = np.zeros(N * N, dtype=bool)
    pred[np.argsort(-s, axis=None, kind='stable')[:k]] = True
    return pred.reshape(N, N)


def evaluate(scores, binary, true_adj):
    true_adj = true_adj.astype(bool)
    N = true_adj.shape[0]
    off = ~np.eye(N, dtype=bool)
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-np.inf, posinf=np.finfo(np.float64).max)
    s = np.where(np.isneginf(s), np.finfo(np.float64).min, s)
    m = compute_directed_metrics(torch.from_numpy(binary & off), torch.from_numpy(true_adj))
    m['n_predicted'] = int((binary & off).sum())
    y = true_adj[off]
    if 0 < y.sum() < y.size:
        m['auroc'] = float(roc_auc_score(y, s[off]))
        m['auprc'] = float(average_precision_score(y, s[off]))
    iu = np.triu_indices(N, 1)
    y_skel = (true_adj | true_adj.T)[iu]
    if 0 < y_skel.sum() < y_skel.size:
        s_skel = np.maximum(s, s.T)[iu]
        m['skeleton_auroc'] = float(roc_auc_score(y_skel, s_skel))
        m['skeleton_auprc'] = float(average_precision_score(y_skel, s_skel))
    ii, jj = np.where(true_adj & off)
    if len(ii):
        fwd, rev = s[ii, jj], s[jj, ii]
        m['orientation_acc'] = float(np.mean((fwd > rev) + 0.5 * (fwd == rev)))
    k = int((true_adj & off).sum())
    topk = compute_directed_metrics(torch.from_numpy(top_k_graph(scores, k)), torch.from_numpy(true_adj))
    m.update({f'topk_{key}': v for key, v in topk.items()})
    m['random_auprc'] = float(y.mean())
    return m


SCORE_ONLY_METRICS = ('auroc', 'auprc', 'skeleton_auroc', 'skeleton_auprc')


def save_result(out_dir, scores, binary, inp, args_dict, train_seconds, timed, extra=None, device=None,
                has_scores=True):
    """Write the standard outputs and return the metrics. metrics_log.json goes last (it is the done marker).
    train_seconds: wall time of the method's fitting (or, for a readout, its computation); timed: what that covers.
    device: what the method ran on; default torch's GPU (or 'cpu'), so a non-torch method (PACER: JAX) passes its own.
    has_scores=False for methods that output only a graph (GIES, CAM, IGSP; edge_scores = the binary graph): the
    ranking metrics (AUROC / AUPRC, skeleton AUROC / AUPRC, top-k) of a 0/1 matrix are not comparable with those of
    a scored method, so they are stored under binary_* names and the ranking keys are set to None."""
    os.makedirs(out_dir, exist_ok=True)
    if device is None:
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    timing = dict(train_seconds=float(train_seconds), total_seconds=time.time() - START_TIME, timed=timed,
                  device=device)
    with open(os.path.join(out_dir, 'timing.json'), 'w') as f:
        json.dump(timing, f, indent=2)
    scores = np.asarray(scores, dtype=np.float32)
    binary = np.asarray(binary, dtype=bool)
    np.save(os.path.join(out_dir, 'edge_scores.npy'), scores)
    np.save(os.path.join(out_dir, 'binary_adjacency.npy'), binary)
    with open(os.path.join(out_dir, 'args.json'), 'w') as f:
        json.dump(args_dict, f, indent=2)
    with open(os.path.join(out_dir, 'usable_interv_vars.json'), 'w') as f:  # the targets this run actually used
        json.dump(dict(num_vars=inp.num_vars, usable_vars=list(inp.usable),
                       source=args_dict.get('usable_vars_json')), f, indent=2)
    m = evaluate(scores, binary, inp.adj)
    m['has_scores'] = bool(has_scores)
    if not has_scores:
        for key in SCORE_ONLY_METRICS + tuple(k for k in list(m) if k.startswith('topk_')):
            if key in m:
                m[f'binary_{key}'] = m[key]
                m[key] = None
    m.update(extra or {})
    m['train_seconds'] = timing['train_seconds']
    with open(os.path.join(out_dir, 'metrics_log.json'), 'w') as f:
        json.dump([m], f, indent=2)
    print(f"[{out_dir}] SHD={m['SHD']} TP={m['TP']} FP={m['FP']} FN={m['FN']} rev={m['reverse']} "
          f"P={m['precision']:.3f} R={m['recall']:.3f} | AUROC={_fmt(m.get('auroc'))} "
          f"AUPRC={_fmt(m.get('auprc'))} skel-AUROC={_fmt(m.get('skeleton_auroc'))} "
          f"orient={_fmt(m.get('orientation_acc'))} | top-k SHD={m.get('topk_SHD')} | "
          f"train {timing['train_seconds']:.1f}s", flush=True)
    return m


def _fmt(v):
    return 'n/a' if v is None else f'{v:.3f}'


def git_commit(repo):
    """Commit of an external repo checkout (recorded in args.json), or None."""
    try:
        return subprocess.run(['git', '-C', repo, 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------------------------------------------------------------
# Helpers shared by several converters
# ---------------------------------------------------------------------------------------------------------------------

def stack_regimes(inp):
    """The common subsample as one data matrix: the observational rows, then every usable regime's rows.
    Returns X [M + |usable| K, N] float64 and target [.] int (-1 = observational row, v = hard intervention on v)."""
    xs, target = [inp.data_obs], [np.full(len(inp.data_obs), -1, dtype=np.int64)]
    for v in inp.usable:
        xs.append(inp.data_int[v])
        target.append(np.full(len(inp.data_int[v]), v, dtype=np.int64))
    return np.concatenate(xs).astype(np.float64), np.concatenate(target)


def write_for_r(in_dir, X, target):
    """Hand data to an R script without extra R packages: X as raw little-endian float64 (row-major) in X.bin, the
    per-row intervention target (-1 = observational, else the 0-based node) in target.txt. The R side reads them with
    readBin(..., 'double') / scan() (see r_common.R)."""
    os.makedirs(in_dir, exist_ok=True)
    np.ascontiguousarray(X, dtype='<f8').tofile(os.path.join(in_dir, 'X.bin'))
    np.savetxt(os.path.join(in_dir, 'target.txt'), target, fmt='%d')
    return X.shape


def run_rscript(script, args, log_path, rscript='Rscript', threads=1):
    """Run an R script (stdout/stderr -> log_path) and return its wall time. Raises on a non-zero exit."""
    env = dict(os.environ)
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[var] = str(threads)
    cmd = [rscript, '--vanilla', script] + [str(a) for a in args]
    t0 = time.time()
    with open(log_path, 'w') as log:
        log.write(' '.join(cmd) + '\n'); log.flush()
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        raise RuntimeError(f'{os.path.basename(script)} exited with {rc}; see {log_path}')
    return time.time() - t0


def r_package_version(pkg, rscript='Rscript'):
    """Installed version of an R package (recorded in args.json), or None."""
    try:
        return subprocess.run([rscript, '--vanilla', '-e', f'cat(as.character(packageVersion("{pkg}")))'],
                              capture_output=True, text=True, check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def python_package_version(pkg):
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:  # noqa: BLE001
        return None


def write_dcdi_data(inp, data_dir):
    """The common subsample in DCDI's file format (dcdi/data.py DataManagerFile, i_dataset = 1), which DCDFG's
    SimulationDataset (dcdfg/simulation_data.py) reads too."""
    os.makedirs(data_dir, exist_ok=True)
    rows = [inp.data_obs]
    targets = [''] * len(inp.data_obs)
    regimes = [0] * len(inp.data_obs)
    for r, v in enumerate(inp.usable, start=1):
        rows.append(inp.data_int[v])
        targets += [str(v)] * len(inp.data_int[v])
        regimes += [r] * len(inp.data_int[v])
    np.save(os.path.join(data_dir, 'DAG1.npy'), inp.adj.astype(np.float64))
    np.save(os.path.join(data_dir, 'data_interv1.npy'), np.concatenate(rows).astype(np.float64))
    with open(os.path.join(data_dir, 'intervention1.csv'), 'w') as f:
        f.write('\n'.join(targets) + '\n')
    with open(os.path.join(data_dir, 'regime1.csv'), 'w') as f:
        f.write('\n'.join(map(str, regimes)) + '\n')
    return sum(len(r) for r in rows)
