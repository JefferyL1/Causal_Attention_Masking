"""
edge_prefilter.py

Pre-filtering step that removes candidate edges based on mutual independence of the two variables
from observational data. This reduces the search space for structure learning and improves efficiency.
Thereotically, if we assume faithfulness, this pre-filtering step does not remove any true edges.

Two independent tests, selectable via `method`:

  'spearman' -- pairwise Spearman rank correlation; a pair is filtered out if
                |rho(i,j)| < epsilon. Cheap (closed-form, O(n log n) per pair via
                ranking), but only sensitive to monotonic association.
  'dcor'     -- pairwise (1D) distance correlation (Szekely, Rizzo & Bakirov 2007);
                a pair is filtered out if dcor(i,j) < epsilon. Sensitive to any form
                of statistical dependence, not just monotonic, but O(n^2) per pair
                -- data_obs is subsampled to at most max_samples rows before
                computing it.

The diagonal is always excluded from the returned mask, independent of `method`.
"""
import argparse
import glob
import os

import numpy as np
from scipy.stats import spearmanr


def _centered_distance_matrix(x):
    """
    Double-centered pairwise-distance matrix for a single 1D array (the "A" matrix
    in the distance-covariance formula). Depends only on this one variable, so
    callers should compute it once per variable and reuse it across every pair that
    variable appears in, rather than rebuilding it from scratch per pair.
    """
    a = np.abs(x[:, None] - x[None, :])
    return a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()


def spearman_candidate_mask(data_obs, epsilon):
    """
    Returns (mask, rho): mask[i,j] is True iff i != j and |rho(i,j)| >= epsilon; rho
    is the full [num_vars, num_vars] Spearman correlation matrix.
    """
    num_vars = data_obs.shape[1]
    rho, _ = spearmanr(data_obs)
    if num_vars == 2:
        # scipy returns bare scalars (not a 2x2 matrix) when there are exactly 2 columns.
        rho = np.array([[1.0, rho], [rho, 1.0]])
    rho = np.nan_to_num(rho, nan=0.0)
    mask = np.abs(rho) >= epsilon
    np.fill_diagonal(mask, False)
    return mask, rho


def distance_correlation_candidate_mask(data_obs, epsilon, candidate_pairs=None,
                                        max_samples=4000, seed=0):
    """
    Returns (mask, dcor_matrix). Only computes distance correlation for the pairs in
    `candidate_pairs` (list of (i, j) with i < j) -- every other entry of dcor_matrix
    stays NaN and mask stays False there. candidate_pairs=None (default) tests every
    off-diagonal pair. Subsamples data_obs to at most max_samples rows first (dcor is
    O(n^2) per pair), and computes in float32 -- halves memory and roughly doubles
    throughput versus float64, with no meaningful precision loss for a thresholding
    test like this.
    """
    n_samples, num_vars = data_obs.shape
    rng = np.random.RandomState(seed)
    if n_samples > max_samples:
        idx = rng.choice(n_samples, size=max_samples, replace=False)
        data_sub = data_obs[idx]
    else:
        data_sub = data_obs
    data_sub = data_sub.astype(np.float32, copy=False)
    n = data_sub.shape[0]

    if candidate_pairs is None:
        candidate_pairs = [(i, j) for i in range(num_vars) for j in range(i + 1, num_vars)]

    # Every pair's numerator (A_i * A_j).sum() -- and every variable's own
    # (A_i * A_i).sum() -- is just an entry of the Gram matrix of the variables'
    # flattened centered distance matrices. Stack them into one
    # (len(involved), n*n) array and compute that Gram matrix with a single BLAS
    # matmul instead of one elementwise-multiply-and-sum call per pair.
    involved = sorted({k for pair in candidate_pairs for k in pair})
    index_of = {k: row for row, k in enumerate(involved)}
    flat_mats = np.empty((len(involved), n * n), dtype=np.float32)
    for row, k in enumerate(involved):
        flat_mats[row] = _centered_distance_matrix(data_sub[:, k]).reshape(-1)

    # Some BLAS backends (e.g. Apple Accelerate) raise spurious divide-by-zero/
    # overflow/invalid-value warnings on float32 matmuls of this shape without the
    # result actually containing any non-finite values -- verified by inspecting
    # the output directly. Suppress the warning and defensively zero out any
    # non-finite entry that *does* slip through (any BLAS backend), since a
    # near-zero placeholder just fails the epsilon threshold below rather than
    # propagating a NaN/inf into the mask.
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        gram = (flat_mats @ flat_mats.T) / np.float32(n * n)
    gram = np.nan_to_num(gram, nan=0.0, posinf=0.0, neginf=0.0)
    dcov2_self = np.diag(gram)

    dcor_matrix = np.full((num_vars, num_vars), np.nan, dtype=np.float64)
    mask = np.zeros((num_vars, num_vars), dtype=bool)
    for (i, j) in candidate_pairs:
        ri, rj = index_of[i], index_of[j]
        denom = np.sqrt(dcov2_self[ri] * dcov2_self[rj])
        d = 0.0 if denom <= 0 else float(np.sqrt(max(gram[ri, rj], 0.0) / denom))
        dcor_matrix[i, j] = d
        dcor_matrix[j, i] = d
        keep = d >= epsilon
        mask[i, j] = keep
        mask[j, i] = keep
    return mask, dcor_matrix


def compute_candidate_mask(data_obs, method='spearman', epsilon=0.05, max_samples=4000, seed=0):
    """
    Computes the final candidate-edge mask that structure learning should be
    permanently restricted to -- entries that are False here should never be
    sampled or learned as an edge in either direction, regardless of what gamma's
    own REINFORCE-style updates would otherwise conclude.

    Parameters
    ----------
    data_obs : np.ndarray, shape [num_samples, num_vars]
               Observational data used for the marginal-independence screen.
    method : str
             'spearman' or 'dcor' (see module docstring).
    epsilon : float
             Minimum |correlation| (spearman) / distance-correlation required to
             keep a pair as a candidate edge.
    max_samples : int
             Subsample data_obs to at most this many rows before computing distance
             correlation (ignored for the spearman screen). Default 4000.
    seed : int
           RNG seed for the dcor subsampling.

    Returns
    -------
    mask : np.ndarray[bool], shape [num_vars, num_vars]
           True where the (i, j) pair remains a valid candidate edge. Symmetric;
           diagonal always False.
    info : dict
           Diagnostic detail -- 'spearman_rho' or 'dcor' (the full correlation
           matrix, depending on `method`), 'n_removed', 'n_candidates_final'.
    """
    if method not in ('spearman', 'dcor'):
        raise ValueError(f"Unknown method {method!r}. Choose from 'spearman', 'dcor'.")

    num_vars = data_obs.shape[1]
    full_mask = ~np.eye(num_vars, dtype=bool)
    info = {}

    if method == 'spearman':
        keep_mask, rho = spearman_candidate_mask(data_obs, epsilon)
        info['spearman_rho'] = rho
    else:
        keep_mask, dcor_matrix = distance_correlation_candidate_mask(
            data_obs, epsilon, candidate_pairs=None, max_samples=max_samples, seed=seed)
        info['dcor'] = dcor_matrix

    info['n_removed'] = int((full_mask & ~keep_mask).sum())
    full_mask = full_mask & keep_mask
    info['n_candidates_final'] = int(full_mask.sum())
    return full_mask, info


def cache_path_for(data_path, method='dcor'):
    """
    Returns the standard precomputed-candidate-mask cache path for a given data
    file. This is the single naming convention shared by this module's __main__
    CLI (which writes the cache) and enco.py's cache lookup (which reads it), so
    the two sides can never drift apart on where the file lives.

    ".../dag_7_data.npz" -> ".../dag_7_prefilter_dcor.npz"
    """
    base, _ext = os.path.splitext(data_path)
    if base.endswith('_data'):
        base = base[:-len('_data')]
    return f"{base}_prefilter_{method}.npz"


def discover_data_files(data_path):
    """
    Resolves a --data_path argument into a sorted list of dag_*_data.npz files
    to process. Accepts a single file, a directory directly containing such
    files, or a directory of subdirectories each containing such files (the
    full_data/data_p*/dag_*_data.npz layout used by run_scripts/) -- one
    recursive glob covers every depth, so no separate code path is needed per case.
    Shared by this module's __main__ CLI and any other script that needs to walk
    the same directory layout (e.g. prefilter_recall_report.py).
    """
    if os.path.isfile(data_path):
        return [data_path]
    return sorted(glob.glob(os.path.join(data_path, '**', 'dag_*_data.npz'),
                            recursive=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Precompute distance-correlation candidate-edge masks for one or "
                     "more dag_*_data.npz files, so run_enco.py/ENCO can load them "
                     "instead of recomputing (dcor is O(d^2 * n^2) and can take several "
                     "seconds and multiple GB per graph). Cache files are saved next to "
                     "their source file -- see cache_path_for().")
    parser.add_argument('--data_path', type=str, required=True,
                        help="A single dag_*_data.npz file, a directory containing such "
                             "files directly, or a directory of subdirectories each "
                             "containing such files.")
    parser.add_argument('--prefilter_epsilon', type=float, default=0.05,
                        help="Minimum distance-correlation required to keep a pair as a "
                             "candidate edge.")
    parser.add_argument('--prefilter_max_samples', type=int, default=4000,
                        help="Subsample data_obs to at most this many rows before "
                             "computing distance correlation.")
    parser.add_argument('--prefilter_seed', type=int, default=0,
                        help="RNG seed for the dcor subsampling.")
    args = parser.parse_args()

    method = 'dcor'
    files = discover_data_files(args.data_path)
    if not files:
        raise SystemExit(f"No dag_*_data.npz files found under {args.data_path!r}")
    print(f"Found {len(files)} file(s) under {args.data_path!r}; precomputing "
          f"method={method!r} candidate masks (epsilon={args.prefilter_epsilon}, "
          f"max_samples={args.prefilter_max_samples}, seed={args.prefilter_seed}).")

    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {path}")
        data_obs = np.load(path)['data_obs']
        mask, info = compute_candidate_mask(
            data_obs, method=method, epsilon=args.prefilter_epsilon,
            max_samples=args.prefilter_max_samples, seed=args.prefilter_seed)
        out_path = cache_path_for(path, method=method)
        np.savez(out_path,
                 mask=mask,
                 method=method,
                 epsilon=args.prefilter_epsilon,
                 max_samples=args.prefilter_max_samples,
                 seed=args.prefilter_seed,
                 num_vars=data_obs.shape[1],
                 n_removed=info['n_removed'],
                 n_candidates_final=info['n_candidates_final'])
        print(f"  -> saved {out_path} ({info['n_candidates_final']} candidates remain, "
              f"{info['n_removed']} removed)")

    print(f"Done. Precomputed {len(files)} candidate mask(s).")
