"""
datasets.py

Defines ObservationalCategoricalData and InterventionalDataset, which wrap
observational and interventional data for model training and graph fitting. 
"""

import random

import torch
import torch.utils.data as data
import numpy as np

class ObservationalCategoricalData(data.Dataset):

    def __init__(self, data_obs, adj_matrix=None, context=None, bert_mask=None):
        """
        Parameters
        ----------
        data_obs : np.ndarray
                   Pre-sampled observational data of shape [N, num_vars].
        adj_matrix : np.ndarray or None
                     Ground truth adjacency matrix of shape [num_vars, num_vars], if known.
                     None when no ground truth is available (e.g. a bare observational .npy
                     with no accompanying graph).
        context : np.ndarray or None
                  1-indexed context label per sample, shape [N]. None = no context.
        bert_mask : np.ndarray or None
                    Per-entry bool mask, shape [N, num_vars] (e.g. generate_obs_data.py's `mask`): True = a
                    node to predict and score. When given, items are (data, context, bert_mask) instead of
                    (data, context), and it replaces the random observational bert mask everywhere.
        """
        super().__init__()
        if adj_matrix is None:
            self.adj_matrix = None
        else:
            self.adj_matrix = torch.from_numpy(adj_matrix).bool() if isinstance(adj_matrix, np.ndarray) else adj_matrix.bool()
        d = torch.from_numpy(data_obs) if isinstance(data_obs, np.ndarray) else data_obs
        self.data = correct_data_types(d)
        N = self.data.shape[0]
        if context is not None:
            self.context = torch.from_numpy(context.astype(np.int64) - 1)  # convert to 0-indexed
        else:
            self.context = torch.full((N,), -1, dtype=torch.long)
        self.bert_mask = None if bert_mask is None else torch.as_tensor(np.asarray(bert_mask, dtype=bool))
        if self.bert_mask is not None and self.bert_mask.shape != self.data.shape:
            raise ValueError(f"bert_mask shape {tuple(self.bert_mask.shape)} != data shape {tuple(self.data.shape)}")

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        if self.bert_mask is not None:
            return self.data[idx], self.context[idx], self.bert_mask[idx]
        return self.data[idx], self.context[idx]


class InterventionalDataset(object):
    """
    Buckets interventional samples by *regime* -- the frozenset of variables that
    were simultaneously intervened upon to produce that sample -- and exposes one
    DataLoader per regime via get_batch(regime). A regime key is always a tuple of
    sorted variable indices, e.g. (3,) for a single-variable intervention.

    Both constructors build singleton regimes (var_idx,), matching model_ENCO.py's
    single-index `intervened` convention. Multi-variable interventions are not
    supported by these constructors.

    Two ways to build one:
      __init__       -- the original, rectangular [num_vars, dataset_size, num_vars]
                        convention: every variable has the SAME row count.
      from_flat      -- for data with a DIFFERENT row count per variable (e.g. real
                        Perturb-seq data, where rare targets may have far fewer
                        cells than common ones -- see causal_bench_code/
                        to_enco_input.py). No row is dropped, truncated, or
                        resampled to force equal counts; see _add_dataset for how
                        a regime with fewer rows than --batch_size is handled.

    mixed_batch_regimes: how many regimes get_mixed_batch spreads a batch over (also used by
    train_then_discover.pretrain_regular_transformer's mixed batch). 8 by default; train_then_discover sets
    MIXED_BATCH_REGIMES_INT_ONLY (16) when there is no observational data, since every batch is then mixed.
    """
    mixed_batch_regimes = 8

    def __init__(self, data_int, batch_size, adj_matrix, context=None):
        """
        Parameters
        ----------
        data_int : np.ndarray, shape [num_vars, dataset_size, num_vars].
        batch_size : int
                     Number of samples in a batch returned via 'get_batch'.
        adj_matrix : np.ndarray
                     Ground truth adjacency matrix of shape [num_vars, num_vars].
        context : np.ndarray or None
                  1-indexed context labels of shape [num_vars, dataset_size]. None = no context.
        """
        self.batch_size = batch_size
        self.adj_matrix = torch.from_numpy(adj_matrix).bool() if isinstance(adj_matrix, np.ndarray) else adj_matrix
        self.data_loaders = {}
        self.data_iter = {}
        self.regime_sizes = {}
        self.effective_batch_sizes = {}

        num_vars = data_int.shape[0]
        for var_idx in range(num_vars):
            ctx_slice = (context[var_idx] - 1) if context is not None else np.full(data_int.shape[1], -1, dtype=np.int64)
            self._add_dataset(data_int[var_idx], (var_idx,), ctx_slice)

        self.regime_keys = list(self.data_loaders.keys())

    @classmethod
    def from_flat(cls, data_interv_flat, regime_idx, num_vars, batch_size, adj_matrix=None):
        """
        Alternate constructor for RAGGED interventional data -- a different number
        of rows per variable, e.g. CausalBench's real Perturb-seq data (K562's
        rarest target has 101 cells, its most common 765; RPE1 ranges 101-3458).
        See causal_bench_code/to_enco_input.py, which produces exactly the
        (data_interv_flat, regime_idx) pair this expects, instead of the
        rectangular [num_vars, dataset_size, num_vars] convention __init__ needs.

        No row is dropped, truncated, or resampled to force equal per-variable
        counts -- every row in data_interv_flat is kept and assigned to its
        variable's regime. See _add_dataset for how a regime with fewer rows than
        --batch_size is handled (the batch-size-safety this was written for).

        Parameters
        ----------
        data_interv_flat : np.ndarray, shape [n_rows, num_vars]
                           ALL interventional rows concatenated, any row order.
        regime_idx : np.ndarray[int], shape [n_rows]
                     regime_idx[i] = which variable (0-indexed, into num_vars) row
                     i's intervention targeted.
        num_vars : int
        batch_size : int
                     Requested per-regime batch size; a regime with fewer rows
                     than this uses its own full row count instead (see
                     _add_dataset) -- never crashes, never silently starves.
        adj_matrix : np.ndarray, shape [num_vars, num_vars], or None
                     Ground truth adjacency, if known. None (default, e.g. for
                     CausalBench, which has no known ground truth) uses an
                     all-False placeholder so downstream code that reads
                     self.adj_matrix's shape still works, but it carries no real
                     information -- do not evaluate directed metrics against it.

        Returns
        -------
        InterventionalDataset. Variables with ZERO rows in regime_idx are skipped
        entirely (not added to self.regime_keys) rather than raising -- callers
        should cross-check self.regime_keys against the full variable universe
        (mirroring train_then_discover.py's detect_missing_intervention_nodes_flat)
        if they need to know which variables ended up usable.
        """
        self = cls.__new__(cls)
        self.batch_size = batch_size
        if adj_matrix is None:
            adj_matrix = np.zeros((num_vars, num_vars), dtype=bool)
        self.adj_matrix = torch.from_numpy(adj_matrix).bool() if isinstance(adj_matrix, np.ndarray) else adj_matrix
        self.data_loaders = {}
        self.data_iter = {}
        self.regime_sizes = {}
        self.effective_batch_sizes = {}

        regime_idx = np.asarray(regime_idx)
        skipped = []
        for var_idx in range(num_vars):
            rows = data_interv_flat[regime_idx == var_idx]
            if rows.shape[0] == 0:
                skipped.append(var_idx)
                continue
            ctx_slice = np.full(rows.shape[0], -1, dtype=np.int64)
            self._add_dataset(rows, (var_idx,), ctx_slice)
        if skipped:
            print(f"[INFO] InterventionalDataset.from_flat: {len(skipped)}/{num_vars} variables "
                 f"have zero interventional rows and were skipped entirely: {skipped[:20]}"
                 f"{' ...' if len(skipped) > 20 else ''}")

        self.regime_keys = list(self.data_loaders.keys())
        return self

    def _add_dataset(self, samples, regime_key, context_slice):
        if isinstance(samples, np.ndarray):
            samples = torch.from_numpy(samples)
        samples = correct_data_types(samples)
        ctx = torch.from_numpy(context_slice.astype(np.int64)) if isinstance(context_slice, np.ndarray) else context_slice
        dataset = data.TensorDataset(samples, ctx)

        # Batch-size safety: a regime can have fewer rows than the requested
        # --batch_size (real for CausalBench-scale data -- K562's rarest target has
        # only 101 cells, well under a typical batch_size=128). Rather than either
        # crashing (batch_size > dataset size is NOT an error in PyTorch, but
        # relying on that implicitly is fragile) or leaving drop_last=True (which
        # would silently drop the ENTIRE regime -- zero batches, forever, since
        # there's never a full batch_size-sized chunk to drop_last around), use the
        # regime's own full row count as its batch size instead. This is a no-op
        # for every regime with enough rows (effective_batch_size == self.batch_size
        # there), so nothing changes for existing rectangular-data callers.
        effective_batch_size = min(self.batch_size, len(dataset))
        if effective_batch_size < self.batch_size:
            print(f"[INFO] InterventionalDataset: regime {regime_key} has only "
                 f"{len(dataset)} rows (< --batch_size={self.batch_size}) -- using "
                 f"batch_size={effective_batch_size} for this regime only; every "
                 f"other regime is unaffected.")
        self.regime_sizes[regime_key] = len(dataset)
        self.effective_batch_sizes[regime_key] = effective_batch_size

        self.data_loaders[regime_key] = data.DataLoader(dataset, batch_size=effective_batch_size,
                                                        shuffle=True, pin_memory=False,
                                                        drop_last=(len(dataset) > effective_batch_size))
        self.data_iter[regime_key] = iter(self.data_loaders[regime_key])

    def get_batch(self, regime_key):
        """regime_key: tuple of sorted variable indices, e.g. (3,)."""
        try:
            batch = next(self.data_iter[regime_key])
        except StopIteration:
            self.data_iter[regime_key] = iter(self.data_loaders[regime_key])
            batch = next(self.data_iter[regime_key])
        return batch[0], batch[1]

    def get_mixed_batch(self, usable_vars, max_groups=None):
        """One batch of ~self.batch_size rows pooled across several interventions, for interventional-only data
        (where it stands in for the observational batch).

        The rows are split evenly over min(len(usable_vars), max_groups) distinct, randomly chosen intervened
        variables (the same construction as train_then_discover.pretrain_regular_transformer's mixed batch), so no
        single regime dominates; max_groups defaults to self.mixed_batch_regimes. Returns (x [B, num_vars], ctx [B],
        intervened [B] long): each row's own intervened variable, for the model's per-row `intervened=` argument and
        for excluding that node from scoring."""
        n_groups = min(len(usable_vars), max_groups or self.mixed_batch_regimes)
        group_size = max(1, self.batch_size // n_groups)
        xs, ctxs, intervened = [], [], []
        for var_idx in random.sample(list(usable_vars), n_groups):
            x_v, ctx_v = self.get_batch((var_idx,))
            xs.append(x_v[:group_size])
            ctxs.append(ctx_v[:group_size])
            intervened.append(torch.full((xs[-1].shape[0],), var_idx, dtype=torch.long))
        return torch.cat(xs, dim=0), torch.cat(ctxs, dim=0), torch.cat(intervened, dim=0)


def correct_data_types(data):
    if data.dtype in [torch.uint8, torch.int16, torch.int32]:
        data = data.long()
    elif data.dtype in [torch.float16, torch.float64]:
        data = data.float()
    return data
