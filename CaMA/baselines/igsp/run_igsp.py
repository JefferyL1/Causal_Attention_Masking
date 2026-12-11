"""
IGSP baseline (Wang, Solus, Yang & Uhler, NeurIPS 2017: interventional greedy sparsest permutation), run through the
causaldag package (github.com/uhlerlab/causaldag), the implementation the DCDI paper's IGSP baseline uses
(github.com/slachapelle/dcdi, igsp/igsp.py). Runs on the CPU, in the causal_baselines environment
(see ../README.md).

Input conversion: the common subsample (common.py, the same rows the GRNTransformer runs use) is split into IGSP's
observational samples and one interventional setting per intervened node:
    obs_samples      data_obs [M, N]
    iv_samples_list  [data_int[v] for v in usable]          (each [K, N])
    setting_list     [{'interventions': [v]} for v in usable] (known, single-node hard interventions)
    nodes            {0, ..., N-1}

Tests: Gaussian partial-correlation CI test on the observational samples and the Gaussian invariance test across
settings (the DCDI baseline's ci_test="gaussian"), alpha = alpha_inv = 1e-3 and nruns = 5 (its defaults). Nonlinear
mechanisms (anm, nn) violate the Gaussian tests' assumptions; the kernel tests (--ci_test hsic) are far slower.
--ci_test rcit (CLEAR addition): causal-learn's RCIT (Strobl, Zhang & Visweswaran 2019, randomized conditional
independence test: random Fourier features approximating KCI, no additive assumption) for the CI test, and for the
invariance test the same RCIT applied to the pooled observational + setting rows with a 0/1 setting indicator
(indicator independent of X_i given the conditioning set), the construction causaldag's hsic_invariance_test uses.
RCIT's random features draw from numpy's global RNG, which is seeded (--seed) before the search.

Outputs (common.py format): IGSP returns one DAG and no edge scores, so binary = that DAG and edge_scores = binary
(the threshold-free metrics then describe that single graph).

Usage:
    python run_igsp.py --graph_file .../data_p50_e50_n50000_linear_var_gaussian/dag_1_data.npz \
        --out_dir <OUT>/baselines/igsp/<data>/dag_1
"""
import argparse
import os
import sys
import random
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # baselines/common.py
import common  # noqa: E402


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_input_args(p)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--alpha', type=float, default=1e-3, help='CI test level')
    p.add_argument('--alpha_inv', type=float, default=1e-3, help='Invariance test level')
    p.add_argument('--nruns', type=int, default=5, help='Random initial permutations (the best DAG is kept)')
    p.add_argument('--depth', type=int, default=4, help='Search depth of each greedy run')
    p.add_argument('--ci_test', choices=['gaussian', 'hsic', 'rcit'], default='gaussian')
    return p


def import_igsp():
    """causaldag moved its tests to the conditional_independence package in 2020; accept either layout."""
    from causaldag import igsp
    try:
        from conditional_independence import (MemoizedCI_Tester, MemoizedInvarianceTester, gauss_invariance_suffstat,
                                              gauss_invariance_test, hsic_invariance_test, hsic_test,
                                              partial_correlation_suffstat, partial_correlation_test)
    except ImportError:  # causaldag < 0.1a100 (the DCDI baseline's version)
        from causaldag.utils.ci_tests import (MemoizedCI_Tester, gauss_ci_suffstat as partial_correlation_suffstat,
                                              gauss_ci_test as partial_correlation_test, hsic_test)
        from causaldag.utils.invariance_tests import (MemoizedInvarianceTester, gauss_invariance_suffstat,
                                                      gauss_invariance_test, hsic_invariance_test)
    return dict(igsp=igsp, MemoizedCI_Tester=MemoizedCI_Tester, MemoizedInvarianceTester=MemoizedInvarianceTester,
                gauss_invariance_suffstat=gauss_invariance_suffstat, gauss_invariance_test=gauss_invariance_test,
                hsic_invariance_test=hsic_invariance_test, hsic_test=hsic_test,
                partial_correlation_suffstat=partial_correlation_suffstat,
                partial_correlation_test=partial_correlation_test)


def make_rcit_tests(obs, iv):
    """(ci_test, invariance_test) with causaldag's tester signatures, backed by causal-learn's RCIT. One CIT object
    per data matrix (observational rows; and per setting, observational + setting rows plus an indicator column), so
    causal-learn's p-value cache is reused across the search."""
    from causallearn.utils.cit import CIT
    n_vars = obs.shape[1]
    obs_cit = CIT(obs, 'rcit')
    inv_cits = {}

    def inv_cit(context):
        if context not in inv_cits:
            pooled = np.vstack([obs, iv[context]])
            ind = np.concatenate([np.zeros(len(obs)), np.ones(len(iv[context]))])[:, None]
            mat = np.hstack([pooled, ind])   # indicator = column n_vars
            # RCIT sets each kernel bandwidth from the median pairwise distance of the FIRST 500 rows only; unshuffled,
            # those are all observational (indicator 0), the bandwidth is NaN and the test crashes. Shuffle (fixed seed).
            mat = mat[np.random.RandomState(1000 + context).permutation(len(mat))]
            inv_cits[context] = CIT(mat, 'rcit')
        return inv_cits[context]

    def rcit_ci_test(suffstat, i, j, cond_set=None, alpha=0.05):
        p_value = float(obs_cit(i, j, sorted(cond_set or [])))
        return dict(p_value=p_value, reject=p_value < alpha)

    def rcit_invariance_test(suffstat, context, i, cond_set=None, alpha=0.05):
        p_value = float(inv_cit(context)(i, n_vars, sorted(cond_set or [])))
        return dict(p_value=p_value, reject=p_value < alpha)

    return rcit_ci_test, rcit_invariance_test


def to_igsp(inp):
    obs = inp.data_obs.astype(np.float64)
    iv = [inp.data_int[v].astype(np.float64) for v in inp.usable]
    settings = [dict(interventions=[v]) for v in inp.usable]
    return obs, iv, settings, set(range(inp.num_vars))


def main():
    args = get_parser().parse_args()
    cd = import_igsp()
    inp = common.args_from_input(args)
    obs, iv, settings, nodes = to_igsp(inp)
    print(f'N={inp.num_vars} obs={len(obs)} settings={len(settings)} x {iv[0].shape[0] if iv else 0} rows', flush=True)

    t0 = time.time()
    if args.ci_test == 'gaussian':
        ci = cd['MemoizedCI_Tester'](cd['partial_correlation_test'], cd['partial_correlation_suffstat'](obs),
                                     alpha=args.alpha)
        inv = cd['MemoizedInvarianceTester'](cd['gauss_invariance_test'], cd['gauss_invariance_suffstat'](obs, iv),
                                             alpha=args.alpha_inv)
    elif args.ci_test == 'rcit':
        np.random.seed(args.seed)  # RCIT's random Fourier features
        rcit_ci, rcit_inv = make_rcit_tests(obs, iv)
        ci = cd['MemoizedCI_Tester'](rcit_ci, None, alpha=args.alpha)
        inv = cd['MemoizedInvarianceTester'](rcit_inv, None, alpha=args.alpha_inv)
    else:
        suff = {'obs_samples': obs, **{i: s for i, s in enumerate(iv)}}
        ci = cd['MemoizedCI_Tester'](cd['hsic_test'], obs, alpha=args.alpha)
        inv = cd['MemoizedInvarianceTester'](cd['hsic_invariance_test'], suff, alpha=args.alpha_inv)
    # causaldag / graphical_model_learning's gsp draws its initial permutations (and tie-breaks) with Python's random
    # module, not numpy: seed both, or every run starts from different permutations (full_int's runs did not).
    np.random.seed(args.seed)
    random.seed(args.seed)
    est = cd['igsp'](settings, nodes, ci, inv, depth=args.depth, nruns=args.nruns)
    seconds = time.time() - t0

    amat, order = est.to_amat()
    binary = np.zeros((inp.num_vars, inp.num_vars), dtype=bool)
    order = list(order)
    binary[np.ix_(order, order)] = np.asarray(amat) != 0
    common.save_result(args.out_dir, binary.astype(np.float32), binary, inp, vars(args), train_seconds=seconds,
                       timed='sufficient statistics + igsp search (all nruns)',
                       extra=dict(method='igsp', threshold='single DAG (no scores)'), has_scores=False)


if __name__ == '__main__':
    main()
