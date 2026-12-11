"""
graph_fitting.py

Follows ENCO's classic joint gamma+theta REINFORCE gradient estimator,
but jointly trained in a transformer-based model. Estimates gamma and theta gradients
in JointGraphFitting from data while training under fixed parameters in 
continue_distribution_fitting_step to train the predictor under graph sampling. 
"""
import inspect
import math
import random

import torch

from edge_sensitivity import get_compiled
from gradient_estimators import resolve_estimator, validate_correction_k


def _unwrap_compiled(module):
    """torch.compile(module) returns an OptimizedModule whose type() does not resolve
    through __getattr__ delegation to the wrapped module (unlike plain attribute
    access, which does) -- see JointGraphFitting's reward_mode/dedupe_parent_sets
    type(cond).__name__ checks below, and edge_sensitivity.py's manual submodule
    extraction, both of which need the original module, not the wrapper."""
    return getattr(module, '_orig_mod', module)


def input_mask_kwargs(model, obs_mask):
    """{'input_mask': obs_mask} when a data-provided observational mask is given and the conditioner can hide
    inputs (FullGRNTransformer's input_mask), else {}. The mask then hides the same nodes it scores (bert_mask).
    BERTTransformer already hides bert_mask nodes itself; the XLNet conditioners have no input masking."""
    if obs_mask is None:
        return {}
    cond = _unwrap_compiled(getattr(model, 'condition_mlp', model))
    return {'input_mask': obs_mask} if 'input_mask' in inspect.signature(cond.forward).parameters else {}


def _apply_correction(A, D, rows, q):
    """Randomised control-variate correction: on the selected parent `rows`, A + (D - A)/q;
    elsewhere A unchanged. A, D: (G, N, N) with NaN off-candidate (D also NaN on unselected
    rows). Arithmetic touches only the selected rows, and only where both are finite, so no NaN
    from unselected / non-candidate entries is ever mixed in. Unbiased for D over the random
    row subset (inclusion probability q); deliberately NOT clipped."""
    A_sel, D_sel = A[:, rows, :], D[:, rows, :]
    corrected = torch.where(torch.isnan(D_sel), A_sel, A_sel + (D_sel - A_sel) / q)
    out = A.clone()
    out[:, rows, :] = corrected
    return out


class JointGraphFitting(object):

    def __init__(self, model, obs_data_loader, int_dataset, usable_vars, num_vars,
                 num_graphs, lambda_sparse, max_graph_stacking=200,
                 obs_bert_mask_num=-1, int_bert_mask_num=-1, candidate_mask=None,
                 exclude_inters=None, rows_per_graph=None, dedupe_parent_sets=False,
                 autocast_bf16=False, grad_estimator=None, reward_mode=None, exact_theta=False,
                 compile_model=False, correction_k=None, gamma_only=False):
        """
        Parameters
        ----------
        model : the conditioner (continues training separately, see
                continue_distribution_fitting_step -- this class only ever evaluates
                it under torch.no_grad()).
        obs_data_loader : torch.utils.data.DataLoader or None
                          Yields (data, context) batches of observational data. None = interventional-only data:
                          gamma's reference batch is then a mixed interventional batch (one row per intervened
                          variable, see InterventionalDataset.get_mixed_batch) in place of the observational one.
        int_dataset : datasets.InterventionalDataset
        usable_vars : list[int]
                      Variable indices with usable interventional data (regimes to
                      cycle through).
        num_vars : int
        num_graphs : int
                     Number of graph samples (K) used to estimate both gradients each step.
        lambda_sparse : float
                        Sparsity regularizer added only to gamma's reward.
        max_graph_stacking : int
                             Max number of graphs evaluated in parallel per forward pass.
        obs_bert_mask_num : int
                            BERT-style masking count for the observational rows
                            contributing to gamma's mixed-batch statistics.
        int_bert_mask_num : int
                            BERT-style masking count for the interventional rows
                            (besides the always-excluded intervened node). -1 masks
                            every non-intervened node.
        candidate_mask : torch.BoolTensor[num_vars, num_vars] or None
                         True where (i, j) remains a valid candidate edge. None
                         (default) excludes only the diagonal.
        exclude_inters : list[int] or None
                         Variable indices to exclude from intervention sampling.
        rows_per_graph : int or None
                         Evaluate each sampled graph on only this many rows of the
                         batch (a distinct, cycling subset per graph) instead of the
                         whole batch. Same expected pos/neg contrast, num_rows/R times
                         cheaper. None (default) = every graph sees every row.
        dedupe_parent_sets : bool
                         Exact shortcut for a 1-layer FullGRNTransformer, whose NLL for
                         node j depends on the sampled graph only through j's parent
                         set (column j of the adjacency): evaluate each node's DISTINCT
                         parent sets once, packed into max_j U_j synthetic graphs, then
                         gather. Identical statistics to the plain loop; cost scales
                         with unique parent sets rather than num_graphs. See
                         notes/finetune_efficiency.md.
        autocast_bf16 : bool
                         Run the grad-free graph evaluations under torch.autocast(bfloat16).
                         Not bit-exact (the NLL statistics carry bf16 rounding), but the
                         gradient is a Monte-Carlo estimate anyway.
        grad_estimator : str or None
                         Which gamma/theta gradient estimator to use -- a key of
                         gradient_estimators.ESTIMATORS (None = 'pos_neg'). 'pos_neg' is the Monte
                         Carlo pos_grads-neg_grads split. 'exact' (edge_sensitivity.
                         compute_edge_sensitivity), 'approx' (compute_edge_sensitivity_gradient,
                         first-order) and 'approx_exact_theta' (approx for gamma, exact
                         one-row sensitivity for theta, whose single row is too small a pool
                         for the linearisation error to average out) are per-edge NLL
                         sensitivities computed once per sampled background graph, so a much
                         smaller num_graphs (e.g. 5) suffices. They require a
                         FullGRNTransformer with sigmoid_attn=True and num_layers=1
                         (validated below) and cannot be combined with dedupe_parent_sets.
                         See gradient_estimators.py for how to add one.
        correction_k : int or None
                         Only for the 'approx_corrected*' estimators (required there, 1 <= k <=
                         num_vars; an error otherwise): number of candidate-parent rows whose
                         exact sensitivity is computed each step to correct the approximation.
        reward_mode, exact_theta :
                         DEPRECATED spelling of grad_estimator ('pos_neg' / 'exact_sensitivity'
                         / 'gradient_approx', plus exact_theta=True with 'gradient_approx');
                         mapped by gradient_estimators.legacy_to_estimator. Raises if combined with a
                         conflicting grad_estimator.
        compile_model : bool
                         For reward_mode='pos_neg', this flag has no effect here --
                         pos_neg compiles the WHOLE conditioner and that is done by the
                         caller (train_then_discover.py/bench_reward_mode.py), before
                         `model` is even passed in. For reward_mode in
                         ('exact_sensitivity', 'gradient_approx'), torch.compile-ing the
                         conditioner does nothing (edge_sensitivity.py's functions never
                         call conditioner.forward()), so this instead
                         torch.compile()s compute_edge_sensitivity itself (see
                         edge_sensitivity.get_compiled) for exact_sensitivity/exact_theta
                         -- measured ~3.5x alone, ~6.6x combined with autocast_bf16 at
                         N=100 (see notes/finetune_efficiency.md-style benchmarking via
                         bench_reward_mode.py). reward_mode='gradient_approx' itself is
                         NEVER compiled by this flag, even though it is requested:
                         compute_edge_sensitivity_gradient calls torch.autograd.grad() on
                         an intermediate activation, and that does not survive Dynamo's
                         tracing (crashes with "One of the differentiated Tensors appears
                         to not have been used in the graph"). Compiling is exact (fuses
                         elementwise ops only, changes no math) where it is applied --
                         unlike autocast_bf16 below, whose
                         numerical effect on 'exact_sensitivity' has NOT been validated
                         the way pos_neg's bf16 rounding was (see
                         notes/finetune_efficiency.md): 'exact_sensitivity' relies on
                         subtracting two close sigmoid values (weight_incl - weight_excl)
                         to get its per-edge delta, which is more exposed to bf16's ~7-bit
                         mantissa than pos_neg's plain NLL averaging. Default False.
        """
        self.model = model
        self.obs_data_loader = obs_data_loader
        self.obs_data_iter = iter(self.obs_data_loader) if obs_data_loader is not None else None
        if obs_data_loader is None and (int_dataset is None or not usable_vars):
            raise ValueError("JointGraphFitting needs observational data (obs_data_loader) or interventional data "
                             "(int_dataset with usable_vars); got neither")
        self.int_dataset = int_dataset
        self.usable_vars = list(usable_vars)
        self.num_vars = num_vars
        self.num_graphs = num_graphs
        self.lambda_sparse = lambda_sparse
        self.max_graph_stacking = max_graph_stacking
        self.obs_bert_mask_num = obs_bert_mask_num
        self.int_bert_mask_num = int_bert_mask_num
        self.exclude_inters = exclude_inters if exclude_inters is not None else list()
        self.inter_regimes = []
        self.rows_per_graph = rows_per_graph
        self.dedupe_parent_sets = dedupe_parent_sets
        self.autocast_bf16 = autocast_bf16
        self.compile_model = compile_model
        # gamma_only: graphs are sampled from sigmoid(gamma) alone (no theta factor), so gamma[i,j] and gamma[j,i]
        # are independent edge probabilities and both directions can be present; theta's reward and gradient are
        # never computed (see perform_update_step).
        self.gamma_only = gamma_only
        if dedupe_parent_sets:
            # Unwrap: model.condition_mlp may already be torch.compile-d in place by
            # the caller (train_then_discover.py's --compile_model, pos_neg's own
            # compile path) -- type() does not resolve through OptimizedModule's
            # __getattr__ delegation, so check the original module underneath.
            cond = _unwrap_compiled(getattr(model, 'condition_mlp', model))
            if not (type(cond).__name__ == 'FullGRNTransformer' and len(cond.attn_layers) == 1
                    and not cond.top_sort and not cond.full_attention):
                raise ValueError("dedupe_parent_sets is only exact for a 1-layer FullGRNTransformer "
                                 "without top_sort (node j's output must depend only on its parents)")

        spec = resolve_estimator(grad_estimator, reward_mode, exact_theta)
        if spec.needs_sigmoid_1layer:
            if dedupe_parent_sets:
                raise ValueError("dedupe_parent_sets cannot be combined with grad_estimator=%r: dedupe "
                                 "only accelerates the pos_neg forward loop and has no role once "
                                 "sampling+forwarding raw graphs is bypassed by per-edge sensitivity."
                                 % (spec.name,))
            # Same unwrap as above -- e.g. train_then_discover.py's --compile_model
            # compiles model.condition_mlp unconditionally (for pos_neg's benefit)
            # before reward_mode-specific code runs, so this constructor would
            # otherwise always see an OptimizedModule here for any non-pos_neg mode.
            cond = _unwrap_compiled(getattr(model, 'condition_mlp', model))
            if not (type(cond).__name__ == 'FullGRNTransformer' and len(cond.attn_layers) == 1
                    and cond.attn_layers[0].use_sigmoid and not cond.no_obs_attn
                    and not cond.top_sort and not cond.full_attention):
                raise ValueError(
                    "grad_estimator=%r requires the conditioner to be a FullGRNTransformer with "
                    "sigmoid_attn=True, num_layers=1, no_obs_attn=False, top_sort=False, and "
                    "full_attention=False -- sigmoid attention's per-edge independence is what "
                    "makes an exact (or linearized) edge-flip delta computable at all, and only "
                    "num_layers=1 is implemented so far (see edge_sensitivity.py)." % (spec.name,))
        validate_correction_k(spec, correction_k, num_vars)
        self.estimator = spec
        self.correction_k = correction_k
        # The model's own per-node loss, so the sensitivity estimators score what the model trains on
        # (Gaussian NLL, MSE, flow NLL). Bound once so torch.compile sees a stable callable.
        self._nll_fn = getattr(model, 'nll_from_output', None)
        self.last_stats = {}

        if candidate_mask is None:
            candidate_mask = ~torch.eye(num_vars, dtype=torch.bool)
        self.candidate_mask = candidate_mask.float().to(self.get_device())

    def get_device(self):
        return self.model.device

    def to(self, device):
        self.candidate_mask = self.candidate_mask.to(device)

    def _get_next_obs_batch(self):
        try:
            batch = next(self.obs_data_iter)
        except StopIteration:
            self.obs_data_iter = iter(self.obs_data_loader)
            batch = next(self.obs_data_iter)
        return batch

    def sample_next_regime(self):
        """Cycles through usable_vars in a shuffled order, skipping exclude_inters. None when there is no
        interventional data at all (observational-only, gamma_only)."""
        if len(self.inter_regimes) == 0:
            self.inter_regimes = [v for v in self.usable_vars if v not in self.exclude_inters]
            random.shuffle(self.inter_regimes)
        return self.inter_regimes.pop() if self.inter_regimes else None

    def _expand_rows(self, samples, ctx, graph_count, row_idx):
        """(graph_count*B, N) copies of the batch, or the per-graph row subset row_idx
        (graph_count, R) when rows_per_graph is set."""
        if row_idx is None:
            return (samples[None, :].expand(graph_count, -1, -1).flatten(0, 1),
                    ctx[None, :].expand(graph_count, -1).flatten(0, 1), samples.shape[0])
        return samples[row_idx].flatten(0, 1), ctx[row_idx].flatten(0, 1), row_idx.shape[1]

    def _forward_obs_chunk(self, samples, ctx, adj_matrix_chunk, row_idx=None, obs_mask=None):
        """
        Grad-free forward pass of observational `samples` under every graph in
        adj_matrix_chunk. Ported from JointFitting._forward_chunk (intervened=None).
        obs_mask (B, N) bool, if given (a mask provided with the data), is the bert mask: only those
        nodes are predicted and scored, instead of all nodes / obs_bert_mask_num random ones.

        Returns nll : (graph_count, B, N), NaN at excluded (bert-masked-out) positions.
        """
        device = self.get_device()
        graph_count = adj_matrix_chunk.shape[0]
        N = samples.shape[1]

        samples_expanded, ctx_expanded, B = self._expand_rows(samples, ctx, graph_count, row_idx)
        adj_expanded = adj_matrix_chunk[:, None].expand(-1, B, -1, -1).flatten(0, 1)
        mask_adj = adj_expanded.transpose(1, 2)

        if obs_mask is not None:
            bert_mask = (obs_mask[None].expand(graph_count, -1, -1).flatten(0, 1) if row_idx is None
                         else obs_mask[row_idx].flatten(0, 1))
        elif self.obs_bert_mask_num is not None and self.obs_bert_mask_num > 0:
            k = self.obs_bert_mask_num
            rand_scores = torch.rand(graph_count * B, N, device=device)
            rand_indices = torch.argsort(rand_scores, dim=1)[:, :k]
            bert_mask = torch.zeros(graph_count * B, N, dtype=torch.bool, device=device)
            bert_mask.scatter_(1, rand_indices, True)
        else:
            bert_mask = torch.ones(graph_count * B, N, dtype=torch.bool, device=device)

        ctx_arg = ctx_expanded if (ctx_expanded >= 0).any() else None

        preds = self.model(samples_expanded, mask=mask_adj, bert_mask=bert_mask,
                           intervened=None, context=ctx_arg,
                           **input_mask_kwargs(self.model, bert_mask if obs_mask is not None else None))
        nll = torch.full((graph_count * B, N), float('nan'), device=device)
        nll[bert_mask] = preds
        return nll.reshape(graph_count, B, N)

    def _expand_vec(self, vec, graph_count, row_idx):
        """Per-row vector (B,) laid out like _expand_rows' samples: (graph_count*B,), or the row_idx subset."""
        if row_idx is None:
            return vec[None, :].expand(graph_count, -1).flatten(0, 1)
        return vec[row_idx].flatten(0, 1)

    def _forward_int_chunk(self, samples, ctx, adj_matrix_chunk, var_idx, row_idx=None):
        """
        Grad-free forward pass of interventional `samples` (all intervened on
        var_idx) under every graph in adj_matrix_chunk. Ported from
        OrientationFitting.evaluate_likelihoods, but takes the adjacency chunk
        directly instead of sampling it internally.

        var_idx is one variable (every row intervened on it) or a (B,) long tensor with each row's own intervened
        variable (a mixed-regime batch, see InterventionalDataset.get_mixed_batch).

        Returns nll : (graph_count, B, N), NaN at excluded positions (each row's intervened variable is
        always excluded).
        """
        device = self.get_device()
        graph_count = adj_matrix_chunk.shape[0]
        N = samples.shape[1]

        samples_expanded, ctx_expanded, B = self._expand_rows(samples, ctx, graph_count, row_idx)
        adj_expanded = adj_matrix_chunk[:, None].expand(-1, B, -1, -1).flatten(0, 1)
        mask_adj = adj_expanded.transpose(1, 2)

        batch_size = graph_count * B
        if torch.is_tensor(var_idx):
            intervened = self._expand_vec(var_idx.to(device=device, dtype=torch.long), graph_count, row_idx)
        else:
            intervened = torch.full((batch_size,), var_idx, dtype=torch.long, device=device)
        rows = torch.arange(batch_size, device=device)
        if self.int_bert_mask_num is not None and self.int_bert_mask_num > 0:
            k = self.int_bert_mask_num
            rand_scores = torch.rand(batch_size, N, device=device)
            rand_scores[rows, intervened] = 2.0
            rand_indices = torch.argsort(rand_scores, dim=1)[:, :k]
            bert_mask = torch.zeros(batch_size, N, dtype=torch.bool, device=device)
            bert_mask.scatter_(1, rand_indices, True)
            assert not bert_mask[rows, intervened].any(), "an intervened node was found in bert_mask"
        else:
            bert_mask = torch.ones(batch_size, N, dtype=torch.bool, device=device)
            bert_mask[rows, intervened] = False

        ctx_arg = ctx_expanded if (ctx_expanded >= 0).any() else None

        preds = self.model(samples_expanded, mask=mask_adj, bert_mask=bert_mask,
                           intervened=intervened, context=ctx_arg)
        nll = torch.full((batch_size, N), float('nan'), device=device)
        nll[bert_mask] = preds
        return nll.reshape(graph_count, B, N)

    def _row_subsets(self, num_rows, graph_count):
        """(graph_count, rows_per_graph) row indices: a random permutation of the
        batch, cycled so consecutive graphs see disjoint rows until it wraps."""
        if self.rows_per_graph is None or self.rows_per_graph >= num_rows:
            return None
        device = self.get_device()
        flat = torch.arange(graph_count * self.rows_per_graph, device=device) % num_rows
        return torch.randperm(num_rows, device=device)[flat].reshape(graph_count, self.rows_per_graph)

    def _pack_unique_parent_sets(self, sample_matrix):
        """
        For each node j, find the distinct parent sets (columns sample_matrix[:, :, j])
        among the K sampled graphs and pack them into U_max = max_j U_j synthetic
        graphs whose column j holds node j's u-th distinct parent set (columns past
        U_j repeat the last one). Returns (synthetic (U_max, N, N), idx (K, N)) with
        idx[g, j] = which synthetic graph carries graph g's parent set for node j.
        Vectorised with a 64-bit random-projection hash of each column; the packing
        is then verified EXACTLY (the gathered synthetic columns must reproduce
        sample_matrix bit-for-bit), so a hash collision can never silently corrupt
        the statistics -- it returns None and the caller falls back to evaluating
        every sampled graph. Also returns U_max.
        """
        K, N, _ = sample_matrix.shape
        device = sample_matrix.device
        if not hasattr(self, '_hash_weights'):
            gen = torch.Generator(device='cpu').manual_seed(0)
            self._hash_weights = torch.randint(-2**62, 2**62, (N,), generator=gen).to(device)
        col_hash = (sample_matrix.long() * self._hash_weights[None, :, None]).sum(dim=1)  # (K, N)
        col_hash = col_hash.abs() % (2**53)
        node_id = torch.arange(N, device=device)[None, :].expand(K, -1)
        key = node_id * (2**53) + col_hash                       # sorted order groups by node
        uniq, inv = torch.unique(key.flatten(), return_inverse=True)
        uniq_node = uniq // (2**53)
        counts = torch.bincount(uniq_node, minlength=N)          # U_j per node
        first = torch.cumsum(counts, 0) - counts                  # first unique id of node j
        u_max = int(counts.max().item())
        idx = (inv - first[node_id.flatten()]).reshape(K, N)      # (K, N) in [0, U_j)
        # representative graph for each unique (j, u): the first g that produced it
        rep = torch.full((uniq.shape[0],), K, dtype=torch.long, device=device)
        rep.scatter_reduce_(0, inv, node_id.new_tensor(range(K))[:, None].expand(K, N).flatten(),
                            'amin')
        rep_gu = torch.full((N, u_max), -1, dtype=torch.long, device=device)
        rep_gu[uniq_node, torch.arange(uniq.shape[0], device=device) - first[uniq_node]] = rep
        rep_gu = torch.where(rep_gu < 0, rep_gu[:, :1].expand(-1, u_max), rep_gu)  # pad past U_j
        ar = torch.arange(N, device=device)
        # synthetic[u, i, j] = sample_matrix[rep_gu[j, u], i, j]
        synthetic = sample_matrix[rep_gu.t()[:, None, :], ar[None, :, None], ar[None, None, :]]
        reconstructed = synthetic[idx[:, None, :], ar[None, :, None], ar[None, None, :]]  # (K, N, N)
        if not torch.equal(reconstructed, sample_matrix):
            return None  # hash collision: caller evaluates all K graphs instead
        return synthetic, idx, u_max

    def _pos_neg_rewards(self, obs_batch, obs_ctx, int_batch, int_ctx, var_idx, sample_matrix, obs_mask=None,
                         obs_intervened=None):
        """
        reward_mode='pos_neg': the original Monte Carlo pos_grads-neg_grads split,
        unchanged behavior, extracted from perform_update_step as-is.

        obs_intervened (B,) long, if given: obs_batch is not observational but a mixed interventional reference
        batch (interventional-only data), each row intervened on its own variable; it is scored like the
        interventional rows, with that node excluded.

        Returns (diff_gamma, diff_theta, gamma_mask, theta_valid_mask), each
        (N, N), for perform_update_step's shared gamma.grad/theta_grads formulas.
        """
        device = self.get_device()

        # The graphs actually pushed through the model: the K samples themselves, or
        # (dedupe_parent_sets) U_max synthetic graphs packing every distinct parent set.
        packed = self._pack_unique_parent_sets(sample_matrix) if self.dedupe_parent_sets else None
        if packed is not None:
            eval_matrix, dedupe_idx, _ = packed
        else:
            eval_matrix, dedupe_idx = sample_matrix, None
        num_eval = eval_matrix.shape[0]
        obs_rows = self._row_subsets(obs_batch.shape[0], num_eval)
        int_rows = self._row_subsets(int_batch.shape[0], num_eval) if int_batch is not None else None
        n_int_rows = 0 if int_batch is None else (int_rows.shape[1] if int_rows is not None else int_batch.shape[0])
        self.last_stats = {'eval_graphs': num_eval,
                           'forward_rows': num_eval * ((obs_rows.shape[1] if obs_rows is not None else obs_batch.shape[0])
                                                       + n_int_rows)}

        num_graphs_list = [min(self.max_graph_stacking, num_eval - i * self.max_graph_stacking)
                           for i in range(math.ceil(num_eval * 1.0 / self.max_graph_stacking))]
        num_graphs_list = [(num_graphs_list[i], sum(num_graphs_list[:i])) for i in range(len(num_graphs_list))]

        self.model.eval()
        mixed_ll_chunks = []
        int_ll_chunks = []
        for graph_count, start_idx in num_graphs_list:
            adj_chunk = eval_matrix[start_idx:start_idx + graph_count]
            sl = slice(start_idx, start_idx + graph_count)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self.autocast_bf16):
                if obs_intervened is None:
                    nll_obs = self._forward_obs_chunk(obs_batch, obs_ctx, adj_chunk,
                                                      row_idx=obs_rows[sl] if obs_rows is not None else None,
                                                      obs_mask=obs_mask)
                else:
                    nll_obs = self._forward_int_chunk(obs_batch, obs_ctx, adj_chunk, obs_intervened,
                                                      row_idx=obs_rows[sl] if obs_rows is not None else None)
                # observational-only (no interventional data): gamma's batch is the obs rows alone
                nll_int = None if int_batch is None else self._forward_int_chunk(
                    int_batch, int_ctx, adj_chunk, var_idx, row_idx=int_rows[sl] if int_rows is not None else None)
            nll_obs = nll_obs.float()

            # gamma's statistics: concatenate obs+int rows before averaging, so both
            # sources contribute with equal per-row weight -- "the entire mixed batch".
            nll_mixed = nll_obs if nll_int is None else torch.cat([nll_obs, nll_int.float()], dim=1)
            mixed_ll_chunks.append(torch.nanmean(nll_mixed, dim=1).nan_to_num(0.0))
            # theta's statistics: interventional rows only.
            if not self.gamma_only:
                int_ll_chunks.append(torch.nanmean(nll_int.float(), dim=1).nan_to_num(0.0))
        self.model.train()

        mixed_means = torch.cat(mixed_ll_chunks, dim=0)  # (K, N)  (or (U_max, N) before gather)
        if dedupe_idx is not None:
            mixed_means = mixed_means.gather(0, dedupe_idx)

        num_pos = sample_matrix.sum(dim=0)  # (N, N)
        num_neg = self.num_graphs - num_pos
        valid_mask = ((num_pos > 0) * (num_neg > 0)).float()

        # --- gamma: mixed-batch pos/neg contrast ---
        pos_grads_gamma = (mixed_means[:, None, :] * sample_matrix).sum(dim=0) / num_pos.clamp(min=1e-5)
        neg_grads_gamma = (mixed_means[:, None, :] * (1 - sample_matrix)).sum(dim=0) / num_neg.clamp(min=1e-5)
        diff_gamma = pos_grads_gamma - neg_grads_gamma
        gamma_mask = valid_mask * self.candidate_mask
        if self.gamma_only:
            return diff_gamma, None, gamma_mask, None

        # --- theta: local-intervention-only pos/neg contrast ---
        int_means = torch.cat(int_ll_chunks, dim=0)      # (K, N)
        if dedupe_idx is not None:
            int_means = int_means.gather(0, dedupe_idx)
        pos_grads_theta = (int_means[:, None, :] * sample_matrix).sum(dim=0) / num_pos.clamp(min=1e-5)
        neg_grads_theta = (int_means[:, None, :] * (1 - sample_matrix)).sum(dim=0) / num_neg.clamp(min=1e-5)
        diff_theta = pos_grads_theta - neg_grads_theta

        return diff_gamma, diff_theta, gamma_mask, valid_mask

    def _sensitivity_rewards(self, obs_batch, obs_ctx, int_batch, int_ctx, var_idx, sample_matrix,
                             obs_intervened=None):
        """
        obs_intervened (B,) long, if given: obs_batch is a mixed interventional reference batch (interventional-only
        data) with each row's own intervened variable, passed to the estimator as its per-row `intervened`. A row
        gives zero sensitivity for its own intervened child (that node is blind to its parents), so gamma's
        row-count-weighted combination then divides each child column by its number of rows in which the child is
        NOT intervened, i.e. it averages over the rows that are actually scored (as pos_neg's nanmean does).

        reward_mode='exact_sensitivity'/'gradient_approx': per-edge NLL sensitivity
        (edge_sensitivity.py) computed once per sampled background graph, instead of
        the pos/neg split's need for many independent samples to disentangle each
        edge statistically -- see JointGraphFitting's class docstring and
        edge_sensitivity.py's module docstring.

        gamma's reward combines an obs-only and an int-only sensitivity delta with
        the same "concatenate obs+int rows before averaging, equal per-row weight"
        convention as _pos_neg_rewards' mixed_means (both deltas are themselves
        batch-mean NLL differences, and NLL is additive over rows, so a row-count-
        weighted average of the two group means equals the single mixed-batch mean).
        theta's reward uses the int-only delta alone, with the intervened node's own
        column excluded (its NLL is never scored -- matches _forward_int_chunk's
        bert_mask[:, var_idx] = False) before the existing theta_zero_mask/anti-
        symmetrization (applied by the caller) restricts it to var_idx-adjacent edges.
        If the estimator has a theta_fn (approx_exact_theta), theta's delta is instead computed via a SEPARATE call to
        compute_edge_sensitivity restricted to parent_indices=[var_idx] -- exact rather
        than gradient_approx's linearised delta, at negligible extra cost since it's
        only 1 row instead of all N (see exact_theta's docstring in __init__).

        Returns (diff_gamma, diff_theta, gamma_mask, theta_valid_mask), each (N, N).
        theta_valid_mask is 1.0 everywhere: unlike pos_neg, every candidate edge has
        a well-defined sensitivity reading regardless of what any sample_matrix draw
        happened to look like, so there is no analogous num_pos/num_neg gate.
        """
        device = self.get_device()
        # Unwrap in case model.condition_mlp was torch.compile-d in place for pos_neg's
        # benefit by the caller -- edge_sensitivity.py's functions pull submodules
        # (attn_layers[0], value_mlp, ...) directly off cond, which needs the plain
        # module, not an OptimizedModule wrapper.
        cond = _unwrap_compiled(getattr(self.model, 'condition_mlp', self.model))
        spec = self.estimator
        raw_sens_fn = spec.gamma_fn
        # self.compile_model here does NOT compile `cond` (see this class's own
        # compile_model docstring) -- it compiles the sensitivity FUNCTION itself,
        # since that function (not conditioner.forward()) is what actually runs the
        # GEMM-heavy Q/K/V projections and the masked_fill/sigmoid/where/permute
        # chain around them. compute_edge_sensitivity_gradient specifically is NOT
        # compiled even when self.compile_model, though: it calls
        # torch.autograd.grad() on an intermediate (non-leaf, non-input) activation,
        # and that manual double-use of the tensor does not survive Dynamo's tracing
        # -- compiling it raises "One of the differentiated Tensors appears to not
        # have been used in the graph" (verified: crashes as of torch 2.10).
        # compute_edge_sensitivity (used by 'exact' and the exact-theta row below)
        # has no such call and compiles safely. EstimatorSpec.compilable records this.
        sens_fn = get_compiled(raw_sens_fn, self.compile_model and spec.compilable)
        exact_theta_fn = get_compiled(spec.theta_fn, self.compile_model) if spec.theta_fn else None
        correction_fn = get_compiled(spec.correction_fn, self.compile_model) if spec.correction_fn else None
        candidate_mask_bool = self.candidate_mask.bool()

        has_int = int_batch is not None  # False: observational-only (gamma_only), obs rows alone
        B_obs, B_int = obs_batch.shape[0], (int_batch.shape[0] if has_int else 0)
        int_intervened = torch.full((B_int,), var_idx, dtype=torch.long, device=device) if has_int else None
        obs_ctx_arg = obs_ctx if (obs_ctx >= 0).any() else None
        int_ctx_arg = int_ctx if has_int and (int_ctx >= 0).any() else None
        var_idx_tensor = torch.tensor([var_idx], device=device, dtype=torch.long) if has_int else None

        self.last_stats = {'eval_graphs': self.num_graphs,
                           'forward_rows': self.num_graphs * (B_obs + B_int)}

        num_graphs_list = [min(self.max_graph_stacking, self.num_graphs - i * self.max_graph_stacking)
                           for i in range(math.ceil(self.num_graphs * 1.0 / self.max_graph_stacking))]
        num_graphs_list = [(num_graphs_list[i], sum(num_graphs_list[:i])) for i in range(len(num_graphs_list))]

        corr_rows, corr_q = None, None
        if correction_fn is not None:
            # One uniform k-subset of the N parent rows per step, shared by every chunk,
            # the obs and int batches: inclusion probability q = k/N for every row.
            corr_rows = torch.randperm(self.num_vars, device=device)[:self.correction_k]
            corr_q = self.correction_k / self.num_vars
            self.last_stats['correction_rows'] = corr_rows

        self.model.eval()
        mixed_chunks = []
        theta_chunks = []
        for graph_count, start_idx in num_graphs_list:
            adj_chunk = sample_matrix[start_idx:start_idx + graph_count]

            def run():
                # Same autocast convention as _pos_neg_rewards' own forward loop.
                # NOTE unlike pos_neg (validated in notes/finetune_efficiency.md),
                # bf16 here has NOT been checked against 'exact_sensitivity's claim to
                # be exact -- its per-edge delta subtracts two close sigmoid values,
                # which is more exposed to bf16 rounding than pos_neg's NLL averaging.
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                                    enabled=self.autocast_bf16):
                    delta_obs = sens_fn(cond, obs_batch, adj_chunk, candidate_mask_bool,
                                        ctx=obs_ctx_arg, intervened=obs_intervened, nll_fn=self._nll_fn)
                    delta_int = sens_fn(cond, int_batch, adj_chunk, candidate_mask_bool,
                                        ctx=int_ctx_arg, intervened=int_intervened,
                                        nll_fn=self._nll_fn) if has_int else None
                    if correction_fn is not None:
                        # D on the selected rows, on the SAME graphs/batches/contexts as A.
                        d_obs = correction_fn(cond, obs_batch, adj_chunk, candidate_mask_bool,
                                              ctx=obs_ctx_arg, intervened=obs_intervened, parent_indices=corr_rows,
                                              nll_fn=self._nll_fn)
                        delta_obs = _apply_correction(delta_obs, d_obs, corr_rows, corr_q)
                        if has_int:
                            d_int = correction_fn(cond, int_batch, adj_chunk, candidate_mask_bool,
                                                  ctx=int_ctx_arg, intervened=int_intervened,
                                                  parent_indices=corr_rows, nll_fn=self._nll_fn)
                            delta_int = _apply_correction(delta_int, d_int, corr_rows, corr_q)
                return delta_obs, delta_int

            if spec.needs_grad:
                # Needs a live autograd graph (torch.autograd.grad on an intermediate
                # activation) despite perform_update_step being @torch.no_grad()-decorated;
                # never touches any parameter's .grad, so this is safe to re-enable locally.
                with torch.enable_grad():
                    delta_obs, delta_int = run()
            else:
                delta_obs, delta_int = run()

            # theta: intervened node's own column is never scored (matches
            # _forward_int_chunk's bert_mask[:, var_idx] = False).
            if self.gamma_only:
                pass
            elif exact_theta_fn is not None:
                # Exact, restricted to the one row theta actually uses (parent=var_idx)
                # -- O(1) extra cost instead of exact_sensitivity's usual O(N) blowup,
                # since only P=1 of N candidate-parent columns is recomputed.
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16,
                                    enabled=self.autocast_bf16):
                    delta_int_theta = exact_theta_fn(
                        cond, int_batch, adj_chunk, candidate_mask_bool,
                        ctx=int_ctx_arg, intervened=int_intervened, parent_indices=var_idx_tensor,
                        nll_fn=self._nll_fn)
            else:
                delta_int_theta = delta_int.clone()
            if not self.gamma_only:
                delta_int_theta[:, :, var_idx] = float('nan')
                theta_chunks.append(delta_int_theta)

            # gamma: row-count-weighted combination of the two group means (both are
            # NaN at the same non-candidate positions, so nan_to_num(0.0) then a
            # re-mask below is safe -- see docstring).
            combined = delta_obs.nan_to_num(0.0) * B_obs
            if has_int:
                combined = combined + delta_int.nan_to_num(0.0) * B_int
            if obs_intervened is None:
                combined = combined / (B_obs + B_int)
            else:
                # per child column: rows in which that child is not itself intervened
                child = torch.arange(self.num_vars, device=device)
                n_rows = (obs_intervened[:, None] != child[None, :]).sum(0) + B_int * (child != var_idx)
                combined = combined / n_rows.clamp(min=1).to(combined.dtype)
            combined = torch.where(candidate_mask_bool[None], combined, torch.full_like(combined, float('nan')))
            mixed_chunks.append(combined)
        self.model.train()

        diff_gamma = torch.cat(mixed_chunks, dim=0).nanmean(dim=0).nan_to_num(0.0)  # (N, N)
        gamma_mask = self.candidate_mask
        if self.gamma_only:
            return diff_gamma, None, gamma_mask, None
        diff_theta = torch.cat(theta_chunks, dim=0).nanmean(dim=0).nan_to_num(0.0)  # (N, N)
        theta_valid_mask = torch.ones_like(self.candidate_mask)

        return diff_gamma, diff_theta, gamma_mask, theta_valid_mask

    @torch.no_grad()
    def perform_update_step(self, gamma, theta, regime=None):
        """
        Performs one joint update step: samples K graphs from the current
        sigmoid(gamma)*sigmoid(theta) belief, evaluates them under a mixed
        observational+interventional batch (gamma's reward source) and under the
        interventional batch alone (theta's reward source), then sets gamma.grad and
        theta.grad directly from the resulting pos/neg contrasts. Populates the
        gradients; the caller is responsible for zero_grad()/step() on both
        optimizers (theta via AdamTheta, which additionally needs the returned
        theta_mask).

        With gamma_only, graphs are sampled from sigmoid(gamma) alone, gamma.grad drops the
        sigmoid(theta) factor, and theta's reward and gradient are not computed (theta.grad
        is left untouched and the returned theta_mask is None).

        Returns
        -------
        regime : tuple[int] -- which variable was intervened on this step.
        theta_mask : torch.FloatTensor[num_vars, num_vars] -- for AdamTheta.step(); None if gamma_only.
        """
        device = self.get_device()
        var_idx = regime[0] if regime is not None else self.sample_next_regime()

        obs_intervened = None
        if self.obs_data_loader is None:
            # Interventional-only data: the reference batch is a mixed interventional batch (each row its own
            # intervened variable) instead of an observational one; theta's reward still uses only var_idx's batch.
            obs_batch, obs_ctx, obs_intervened = self.int_dataset.get_mixed_batch(self.usable_vars)
            obs_batch, obs_ctx, obs_intervened = obs_batch.to(device), obs_ctx.to(device), obs_intervened.to(device)
            obs_mask = None
        else:
            obs_items = self._get_next_obs_batch()
            obs_batch, obs_ctx = obs_items[0].to(device), obs_items[1].to(device)
            # Per-entry mask from the data (ObservationalCategoricalData's bert_mask): only those nodes are scored.
            obs_mask = obs_items[2].to(device) if len(obs_items) > 2 else None

        if var_idx is None:
            # No interventional data at all: only meaningful without theta (theta's reward is interventional).
            if not self.gamma_only:
                raise ValueError("No interventional data: joint gamma+theta fitting needs it; use gamma_only")
            int_batch, int_ctx = None, None
        else:
            int_batch, int_ctx = self.int_dataset.get_batch((var_idx,))
            int_batch, int_ctx = int_batch.to(device), int_ctx.to(device)

        if self.gamma_only:
            edge_prob = torch.sigmoid(gamma).detach()
        else:
            edge_prob = (torch.sigmoid(gamma) * torch.sigmoid(theta)).detach()
        edge_prob_batch = edge_prob[None].expand(self.num_graphs, -1, -1)
        sample_matrix = torch.bernoulli(edge_prob_batch)
        sample_matrix = sample_matrix * (1 - torch.eye(self.num_vars, device=device)[None])
        sample_matrix = sample_matrix * self.candidate_mask[None]

        edge_probs = torch.sigmoid(gamma)

        if self.estimator.kind == 'pos_neg':
            diff_gamma, diff_theta, gamma_mask, theta_valid_mask = self._pos_neg_rewards(
                obs_batch, obs_ctx, int_batch, int_ctx, var_idx, sample_matrix, obs_mask=obs_mask,
                obs_intervened=obs_intervened)
        elif obs_mask is not None:
            # data-provided observational mask: masked sensitivity estimators (masked_edge_sensitivity.py)
            from masked_edge_sensitivity import masked_sensitivity_rewards
            diff_gamma, diff_theta, gamma_mask, theta_valid_mask = masked_sensitivity_rewards(
                self, obs_batch, obs_ctx, obs_mask, int_batch, int_ctx, var_idx, sample_matrix)
        else:
            diff_gamma, diff_theta, gamma_mask, theta_valid_mask = self._sensitivity_rewards(
                obs_batch, obs_ctx, int_batch, int_ctx, var_idx, sample_matrix, obs_intervened=obs_intervened)

        # --- gamma: mixed-batch contrast + sparsity ---
        if self.gamma_only:
            gamma.grad = gamma_mask * edge_probs * (1 - edge_probs) * (diff_gamma + self.lambda_sparse)
            return (var_idx,), None
        orient_probs = torch.sigmoid(theta)
        gamma.grad = gamma_mask * edge_probs * (1 - edge_probs) * orient_probs * (diff_gamma + self.lambda_sparse)

        # --- theta: local-intervention-only contrast ---
        theta_grads = theta_valid_mask * orient_probs * (1 - orient_probs) * edge_probs * diff_theta

        theta_zero_mask = torch.zeros(self.num_vars, self.num_vars, device=device)
        for v in self.exclude_inters:
            theta_zero_mask[v, self.exclude_inters] = 1.0
        theta_zero_mask[var_idx, :] = self.candidate_mask[var_idx, :]
        theta_zero_mask[:, var_idx] = self.candidate_mask[:, var_idx]
        theta_grads = theta_grads * theta_zero_mask
        theta_grads = theta_grads - theta_grads.transpose(0, 1)  # theta_ij = -theta_ji
        theta.grad = theta_grads

        theta_mask = 0.1 * torch.ones(self.num_vars, self.num_vars, device=device)
        theta_mask[var_idx, :] = self.candidate_mask[var_idx, :]
        theta_mask[:, var_idx] = self.candidate_mask[:, var_idx]
        theta_mask[var_idx, var_idx] = 0.

        return (var_idx,), theta_mask


def continue_distribution_fitting_step(model, model_optimizer, obs_loader, obs_iter_holder,
                                       int_dataset, usable_vars, num_vars, gamma, theta,
                                       obs_mask_k, model_type, obs_frac, device, gamma_only=False,
                                       mixed_batch=False):
    """
    One continued-fine-tuning step for Phase 2: mirrors
    train_then_discover.pretrain_regular_transformer's obs/interventional branching
    (--obs_frac coin flip, same intervened=/bert_mask= construction), but samples
    mask = bernoulli(sigmoid(gamma).detach() * sigmoid(theta).detach()) instead of
    passing mask=None -- the conditioner now trains under the current graph belief
    instead of full attention.

    Parameters
    ----------
    obs_iter_holder : list[iterator] of length 1, holding the current obs_loader
                      iterator (mutable across calls without needing a class).
    gamma, theta : the current (detached-from) graph parameters.
    gamma_only : sample mask = bernoulli(sigmoid(gamma)) instead (theta is ignored).
    mixed_batch : an interventional step's batch is a mixed batch spread over several randomly chosen intervened
                  variables (InterventionalDataset.get_mixed_batch, as in Phase 1) instead of one random variable's
                  regime. Interventional-only data always uses mixed batches.

    Returns
    -------
    loss : float
    """
    model_optimizer.zero_grad()

    edge_prob = torch.sigmoid(gamma).detach()
    if not gamma_only:
        edge_prob = edge_prob * torch.sigmoid(theta).detach()
    sample_matrix = torch.bernoulli(edge_prob)
    sample_matrix = sample_matrix * (1 - torch.eye(num_vars, device=device))

    can_intervene = bool(usable_vars) and int_dataset is not None
    if obs_loader is None:
        # Interventional-only data: every step is a mixed interventional batch (each row its own intervened node)
        x, _, intervened = int_dataset.get_mixed_batch(usable_vars)
        x, intervened = x.to(device), intervened.to(device)
        batch_size = x.shape[0]
        bert_mask = torch.ones(batch_size, num_vars, dtype=torch.bool, device=device)
        bert_mask[torch.arange(batch_size, device=device), intervened] = False
        mask = sample_matrix[None].expand(batch_size, -1, -1).transpose(1, 2)

        nll = model(x, mask=mask, bert_mask=bert_mask, intervened=intervened)
    elif can_intervene and random.random() >= obs_frac:
        if mixed_batch:
            x, _, intervened = int_dataset.get_mixed_batch(usable_vars)
            x, intervened = x.to(device), intervened.to(device)
        else:
            var_idx = random.choice(usable_vars)
            x, _ = int_dataset.get_batch((var_idx,))
            x = x.to(device)
            intervened = torch.full((x.shape[0],), var_idx, dtype=torch.long, device=device)
        batch_size = x.shape[0]
        bert_mask = torch.ones(batch_size, num_vars, dtype=torch.bool, device=device)
        bert_mask[torch.arange(batch_size, device=device), intervened] = False
        mask = sample_matrix[None].expand(batch_size, -1, -1).transpose(1, 2)

        nll = model(x, mask=mask, bert_mask=bert_mask, intervened=intervened)
    else:
        try:
            items = next(obs_iter_holder[0])
        except StopIteration:
            obs_iter_holder[0] = iter(obs_loader)
            items = next(obs_iter_holder[0])
        x = items[0].to(device)
        batch_size = x.shape[0]
        if len(items) > 2:
            bert_mask = items[2].to(device)  # mask provided with the data: predict and score only those nodes
        elif model_type == 'bert':
            k = max(1, min(obs_mask_k, num_vars))
            rand_indices = torch.argsort(torch.rand(batch_size, num_vars, device=device), dim=1)[:, :k]
            bert_mask = torch.zeros(batch_size, num_vars, dtype=torch.bool, device=device)
            bert_mask.scatter_(1, rand_indices, True)
        else:
            bert_mask = None
        mask = sample_matrix[None].expand(batch_size, -1, -1).transpose(1, 2)

        nll = model(x, mask=mask, bert_mask=bert_mask, intervened=None,
                    **input_mask_kwargs(model, bert_mask if len(items) > 2 else None))

    loss = nll.mean()
    loss.backward()
    model_optimizer.step()
    return loss.item()
