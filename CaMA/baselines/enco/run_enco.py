"""
ENCO baseline (Lippe et al., ICLR 2022), run through the authors' code: https://github.com/phlippe/ENCO
(--enco_repo = a checkout of it; its commit is recorded in args.json).

Input conversion: the common subsample (common.py, the same rows the GRNTransformer runs use) becomes ENCO's
CausalDAGDataset(adj_matrix bool, data_obs float32 [M, N], data_int float32 [N, K, N]) -- exactly what ENCO's
experiments/run_exported_graphs.py builds from an exported .npz; float32 is how ENCO recognises continuous data.
ENCO's sample_size_obs / sample_size_inters are set to the subsample's sizes, so it uses every row it is given.
ENCO reorders the variables by a topological sort of the given adj_matrix (graph_utils.sort_graph_by_vars, used only
for bookkeeping; the method treats all variables symmetrically), so its outputs are mapped back to our node order.

Hyperparameters: ENCO's continuous-data recipe (experiments/run_scripts/experiment_continuous.sh) for weight decay
(1e-4), with hidden 64 (ENCO's default; that script uses 32); lambda_sparse 0.004 (ENCO's default, and our p10 setting; its continuous script uses 0.001);
otherwise ENCO's defaults (30 epochs, 1000 distribution-fitting iters, 100
graph-fitting iters, 100 sampled graphs, batch 128, lr 5e-3 / 2e-2 / 1e-1). --use_theta_only_stage is ENCO's
recommendation for graphs with >= 100 nodes; --use_flow_model swaps the Gaussian MLP for a Deep Sigmoidal Flow.

Outputs (common.py format): edge_scores = sigmoid(gamma) * sigmoid(theta) (ENCO's edge probability); binary =
gamma > 0 and theta > 0 (ENCO's get_binary_adjmatrix); ENCO's own per-epoch metric log -> enco_metric_log.json;
gamma.npy / theta.npy in our node order.

Usage:
    python run_enco.py --enco_repo ~/projects/CaMA_ICLR/external/ENCO \
        --graph_file .../data_p50_e50_n50000_linear_var_gaussian/dag_1_data.npz --out_dir <OUT>/enco/<data>/dag_1
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from scipy.special import expit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # baselines/common.py
import common  # noqa: E402


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_input_args(p)
    p.add_argument('--enco_repo', required=True, help='Checkout of github.com/phlippe/ENCO')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--num_epochs', type=int, default=30)
    p.add_argument('--hidden_size', type=int, default=64)
    p.add_argument('--use_flow_model', action='store_true')
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--lambda_sparse', type=float, default=0.004)
    p.add_argument('--model_iters', type=int, default=1000)
    p.add_argument('--graph_iters', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr_model', type=float, default=5e-3)
    p.add_argument('--lr_gamma', type=float, default=2e-2)
    p.add_argument('--lr_theta', type=float, default=1e-1)
    p.add_argument('--GF_num_batches', type=int, default=1)
    p.add_argument('--GF_num_graphs', type=int, default=100)
    p.add_argument('--max_graph_stacking', type=int, default=200)
    p.add_argument('--use_theta_only_stage', action='store_true')
    p.add_argument('--theta_only_num_graphs', type=int, default=4)
    p.add_argument('--theta_only_iters', type=int, default=1000)
    return p


def import_enco(repo):
    if not hasattr(np, 'bool'):  # ENCO (2021) uses the np.bool alias that NumPy >= 1.24 removed
        np.bool = bool
    sys.path.insert(0, os.path.abspath(repo))
    from causal_discovery.enco import ENCO
    from causal_discovery.utils import get_device, set_cluster
    from causal_graphs.graph_definition import CausalDAGDataset
    set_cluster(True)  # no tqdm bars in the logs
    return ENCO, CausalDAGDataset, get_device


def set_seed(seed):  # ENCO's experiments/utils.py set_seed
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = get_parser().parse_args()
    ENCO, CausalDAGDataset, get_device = import_enco(args.enco_repo)
    inp = common.args_from_input(args)
    N = inp.num_vars
    missing = [v for v in range(N) if v not in inp.usable]
    data_int = inp.data_int.copy()
    data_int[missing] = 0.0  # never sampled: excluded below

    graph = CausalDAGDataset(adj_matrix=inp.adj, data_obs=inp.data_obs, data_int=data_int)
    order = np.asarray(graph.sorted_idxs)  # ENCO index a <-> our node order[a]
    pos = np.argsort(order)
    graph.exclude_inters = [int(pos[v]) for v in missing] or None

    set_seed(args.seed)
    enco = ENCO(graph=graph, hidden_dims=[args.hidden_size], use_flow_model=args.use_flow_model,
                lr_model=args.lr_model, weight_decay=args.weight_decay, lr_gamma=args.lr_gamma, lr_theta=args.lr_theta,
                model_iters=args.model_iters, graph_iters=args.graph_iters, batch_size=args.batch_size,
                GF_num_batches=args.GF_num_batches, GF_num_graphs=args.GF_num_graphs,
                lambda_sparse=args.lambda_sparse, use_theta_only_stage=args.use_theta_only_stage,
                theta_only_num_graphs=args.theta_only_num_graphs, theta_only_iters=args.theta_only_iters,
                max_graph_stacking=args.max_graph_stacking, sample_size_obs=inp.data_obs.shape[0],
                sample_size_inters=inp.data_int.shape[1])
    enco.to(get_device())
    t0 = time.time()
    enco.discover_graph(num_epochs=args.num_epochs)
    seconds = time.time() - t0

    def unsort(m):
        out = np.empty_like(m)
        out[np.ix_(order, order)] = m
        return out

    gamma, theta = enco.gamma.detach().cpu().numpy(), enco.theta.detach().cpu().numpy()
    scores = unsort(expit(gamma) * expit(theta))
    binary = unsort(enco.get_binary_adjmatrix().numpy().astype(bool))
    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, 'gamma.npy'), unsort(gamma))
    np.save(os.path.join(args.out_dir, 'theta.npy'), unsort(theta))
    with open(os.path.join(args.out_dir, 'enco_metric_log.json'), 'w') as f:
        json.dump(enco.metric_log, f, indent=2)
    common.save_result(args.out_dir, scores, binary, inp,
                       dict(vars(args), enco_commit=common.git_commit(args.enco_repo)), train_seconds=seconds,
                       timed='ENCO.discover_graph (all epochs: distribution + graph fitting, per-epoch metrics)',
                       extra=dict(method='enco', threshold='gamma>0 & theta>0',
                                  peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available()
                                  else None))


if __name__ == '__main__':
    main()
