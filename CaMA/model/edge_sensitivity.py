"""
edge_sensitivity.py

For FullGRNTransformer (1-layer) with sigmoid attention, calculates effect on model's NLL or MSE
for each candidate edge (i,j) by flipping it between "included" and "excluded" while 
holding the background graphs fixed. Used to estimate the reward for including/excluding 
each candidate edge in the REINFORCE gradient estimator.

Sigmoid allows us to exactly calculate the effect of flipping on/off a single edge on the
attention weights and attention output, without renormalization. The final effects on the 
NLL/MSE are computed exactly or approximated.

compute_edge_sensitivity    -- EXACT, but O(N) more expensive than a normal
                            forward pass (recomputes the network's FFNN
                            half over every (child, candidate-parent) pair).
                            Batched across all G background graphs in one
                            pass (a GB = G*B leading dim, like
                            compute_edge_sensitivity_gradient below).
  
compute_edge_sensitivity_gradient -- a first-order (gradient) LINEAR APPROXIMATION,
                                  about as cheap as a single ordinary
                                  forward+backward pass (i.e. comparable to
                                  pos_grads/neg_grads), at the cost of some
                                  per-edge/per-sample error that averages out
                                  across many sampled graphs but can be
                                  substantially wrong for any single graph.

Under interventional data, isolates interventional node from its parents but calculates the 
prediction and loss of intervened node - is masked out later in the process. 
"""
import math
from types import SimpleNamespace

import torch

from multivariable_flow import log_normal

_compiled_fn_cache = {}


def gaussian_nll(y, x):
    """Per-node Gaussian NLL from the conditioner output y (..., >=2) = (mean, log_var, ...) and the
    target x (...). The default `nll_fn` of every estimator below; a model supplies its own via
    `model.nll_from_output` (MSE, flow, ...) so the estimators score the SAME loss the model trains on."""
    return -log_normal(x, y[..., 0], y[..., 1])

# Max elements of the (G*B, N, Pc, D) hypothesis tensor per parent chunk (auto chunk size).
_HYPOTHESIS_ELEMENT_BUDGET = 2 ** 27


def get_compiled(fn, enabled):
    """Return a torch.compile-wrapped version of `fn`, cached per function object, or
    `fn` itself if `enabled` is False.

    Compiling here (the function itself) rather than `conditioner` -- the pattern
    train_then_discover.py/bench_reward_mode.py use for reward_mode='pos_neg' -- is
    required because neither compute_edge_sensitivity nor
    compute_edge_sensitivity_gradient ever calls conditioner.forward(): they pull
    conditioner's submodules out directly (value_mlp, attn_layers[0], norm/ff layers,
    output_proj) and compose their own matmul/einsum chain around them. Wrapping
    conditioner in torch.compile (as pos_neg does) would compile a forward method
    this code path never invokes; wrapping the module-level function instead lets
    torch.compile fuse the elementwise chain (masked_fill, sigmoid, where, permute,
    reshape) between the real matmuls, the same class of fusion that helps pos_neg.
    """
    if not enabled:
        return fn
    if fn not in _compiled_fn_cache:
        _compiled_fn_cache[fn] = torch.compile(fn, dynamic=False)
    return _compiled_fn_cache[fn]


def _logn_shift(attn, num_nodes):
    """The constant MultiStreamAttention subtracts from its sigmoid scores when
    sigmoid_logn_bias is on (log of the TOTAL number of keys, never of the number of
    candidate/active parents). The hypothesis weights below re-implement the attention
    sigmoid by hand instead of calling the module, so they must apply the identical shift
    or they would score a different function than the model's real forward pass."""
    return math.log(num_nodes) if getattr(attn, 'sigmoid_logn_bias', False) else 0.0


def _intervention_mask(intervened, B, N, device):
    """(B, 1, N, N) additive-mask-eligible bool: True where the query (child) row is
    intervened and the key (parent) column is NOT -- i.e. exactly the entries
    MultiStreamAttention.forward masks to -inf for an `intervened` argument."""
    is_intervened = torch.zeros(B, N, dtype=torch.bool, device=device)
    is_intervened[torch.arange(B, device=device), intervened] = True
    return is_intervened[:, None, :, None] & ~is_intervened[:, None, None, :]


def compute_edge_sensitivity(conditioner, x, adj_chunk, candidate_mask, ctx=None,
                              intervened=None, hard_exclude_value=-9e15, parent_indices=None,
                              parent_chunk=None, nll_fn=None):
    """
    Parameters
    ----------
    conditioner : FullGRNTransformer
                  Must be built with sigmoid_attn=True and num_layers=1; must not use
                  no_obs_attn=True (unsupported -- raises).
    x : torch.Tensor, shape (B, N)
        Observational or interventional batch.
    adj_chunk : torch.Tensor, shape (G, N, N)
                Sampled candidate graphs in the SAME convention as JointGraphFitting's
                sample_matrix: adj_chunk[g, i, j] = 1 means edge i->j (i parent, j
                child) is included in sampled graph g.
    candidate_mask : torch.Tensor, shape (N, N), bool
                Only (i, j) pairs where this is True are computed; all other entries
                of the output are NaN (including the diagonal).
    ctx : torch.Tensor, shape (B,), or None
                0-indexed context labels; used only if conditioner.n_contexts > 0.
    intervened : torch.Tensor, shape (B,), dtype long, or None
                Per-row intervened variable index, matching
                JointGraphFitting._forward_int_chunk's convention (every row of an
                interventional batch shares the same regime, but this accepts a
                per-row tensor for generality). None (default) = purely
                observational batch, no row is intervened.
    hard_exclude_value : float
                Additive mask value representing "excluded". Default -9e15, matching
                gamma's own excluded-pair pinning convention elsewhere in this
                codebase. Safe to be this extreme here because this method evaluates
                sigmoid directly (never differentiates it), so there is no vanishing-
                gradient concern -- unlike a gradient-based estimator, which would
                need a much more moderate value.
    parent_indices : torch.LongTensor, shape (P,), or None
                Restrict the exact back-half recomputation to only these P candidate-
                parent columns instead of all N (every other row of the output stays
                NaN regardless of candidate_mask). The O(N) blowup this function's
                docstring describes (recomputing the back half over every (child,
                candidate-parent) pair) is O(N * P) instead of O(N * N) when this is
                given -- e.g. P=1 (just the currently intervened variable, theta's own
                use case) makes the exact computation as cheap as an ordinary forward
                pass instead of N times more expensive. The real forward pass (which
                already computes the full (N, N) attention regardless, exactly like
                any ordinary forward pass) is NOT restricted -- only the per-pair
                hypothesis recomputation is. None (default) = all N columns (the
                original, full behavior).

    parent_chunk : int or None
                Candidate parents processed per chunk in the back-half recomputation
                (memory only; results are identical for any value). None = auto, from
                _HYPOTHESIS_ELEMENT_BUDGET.

    nll_fn : callable (y, x) -> per-node loss, or None
                Maps the conditioner output y (..., out_dim) and target x (...) to the loss
                (same leading shape as x). None = Gaussian NLL. Pass `model.nll_from_output`.

    Returns
    -------
    delta_nll : torch.Tensor, shape (G, N, N)
                delta_nll[g, i, j] = NLL(j; i included) - NLL(j; i excluded), averaged
                over the batch B, for background graph g. Matches the sign convention
                of pos_grads - neg_grads (negative = including the edge helps). NaN
                where candidate_mask is False, or where i is not in parent_indices (if
                given). Does NOT exclude the intervened node's own column -- see
                module docstring.
    """
    nll_fn = nll_fn or gaussian_nll
    if conditioner.no_obs_attn:
        raise NotImplementedError("compute_edge_sensitivity does not support no_obs_attn=True.")
    num_layers = len(conditioner.attn_layers)
    if num_layers != 1:
        raise NotImplementedError(
            f"compute_edge_sensitivity only supports num_layers == 1 (got {num_layers}). "
            "Deeper layers are tractable in principle (a node's own self-attention loop "
            "feeds its own previous-layer value back into itself, so only node j itself "
            "needs tracking through 2 layers; 3+ layers can require tracking multi-hop "
            "round trips through other nodes back to j) but are not implemented yet.")

    device = x.device
    dtype = conditioner.dtype
    x = x.to(device=device, dtype=dtype)
    N = conditioner.num_nodes
    G = adj_chunk.shape[0]
    B = x.shape[0]
    adj_chunk = adj_chunk.to(device=device, dtype=dtype)
    candidate_mask = candidate_mask.to(device=device, dtype=torch.bool)
    if intervened is not None:
        intervened = intervened.to(device=device, dtype=torch.long)
    if parent_indices is None:
        parent_indices = torch.arange(N, device=device)
    else:
        parent_indices = parent_indices.to(device=device, dtype=torch.long)
    P = parent_indices.shape[0]

    was_training = conditioner.training
    conditioner.eval()  # no dropout noise in the sensitivity estimate itself
    try:
        with torch.no_grad():
            # ---- shared, mask-independent embeddings (identical to FullGRNTransformer.forward) ----
            x_emb = conditioner.value_mlp(x.unsqueeze(-1))                          # (B, N, D)
            pos_emb = conditioner.pos_emb(torch.arange(N, device=device))           # (N, D)
            h_pos = pos_emb.unsqueeze(0).expand(B, -1, -1)                          # (B, N, D)
            h = h_pos + x_emb
            h_masked = h_pos + conditioner.mask_emb.unsqueeze(0).unsqueeze(0)
            if ctx is not None and conditioner.n_contexts > 0:
                ctx_emb = conditioner.context_emb(ctx.to(device)).unsqueeze(1)      # (B, 1, D)
                h = h + ctx_emb
                h_masked = h_masked + ctx_emb
                query0 = h_pos + ctx_emb
                key_pos0 = h_pos + ctx_emb
            else:
                query0 = h_pos
                key_pos0 = h_pos

            attn0 = conditioner.attn_layers[0]
            if getattr(conditioner, 'pre_ln', False):
                raise NotImplementedError("edge_sensitivity assumes the post-LN block; --pre_ln is not supported here.")
            norm1, ff, norm2 = conditioner.norm1_layers[0], conditioner.ff_layers[0], conditioner.norm2_layers[0]
            n_heads, d_k = attn0.n_heads, attn0.d_k
            D = n_heads * d_k
            stream_one_mask = ~torch.eye(N, dtype=torch.bool, device=device)
            eye = torch.eye(N, dtype=torch.bool, device=device)

            def heads(W, src):
                return W(src).view(src.shape[0], N, n_heads, d_k).transpose(1, 2)   # (GB, H, N, d_k)

            # Replicate every per-row quantity across all G background graphs at once
            # (a GB = G*B leading dim) instead of looping over graphs in Python -- matches
            # compute_edge_sensitivity_gradient's batching style, and the plain pos_neg
            # path's own _forward_obs_chunk (which already forwards every sampled graph
            # in one call, never one at a time).
            query0_r = query0[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            h_r = h[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            h_masked_r = h_masked[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            key_pos_r = key_pos0[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            h_pos_r = h_pos[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            x_r = x[None].expand(G, -1, -1).reshape(G * B, N)
            intervened_r = None
            if intervened is not None:
                intervened_r = intervened[None].expand(G, -1).reshape(G * B)

            # adj_chunk[g,i,j] = edge i(parent)->j(child) included. FullGRNTransformer's
            # mask is in (query=child, key=parent) order, so transpose -- matching
            # JointGraphFitting._forward_obs_chunk's own `mask_adj = adj_expanded.transpose(1, 2)`.
            adj_rep = adj_chunk[:, None].expand(-1, B, -1, -1).reshape(G * B, N, N)
            attn_mask_real = ~adj_rep.transpose(-1, -2).bool()
            attn_mask_real = attn_mask_real.masked_fill(eye.unsqueeze(0), False)

            attn_out_real, weights_real = attn0(
                query0_r, h_r, h_r, h_masked_r,
                attn_mask=attn_mask_real, intervened=intervened_r,
                stream_one_mask=stream_one_mask, key_pos=key_pos_r)
            # attn_out_real: (GB, N, D); weights_real: (GB, H, N_child, N_parent). This
            # real forward pass is NOT restricted by parent_indices -- it's the same
            # O(N) work an ordinary forward pass already does regardless of which
            # edges anyone cares about; only the per-pair hypothesis recomputation
            # below is narrowed to parent_indices' P columns.
            weights_real_p = weights_real[..., parent_indices]                       # (GB, H, Nc, P)

            Q = attn0.norm_q(heads(attn0.W_q, query0_r))
            K_p = attn0.norm_k(heads(attn0.W_k, h_r))[..., parent_indices, :]         # (GB, H, P, d_k)
            V_one_p = heads(attn0.W_v_1, h_r)[..., parent_indices, :]                 # (GB, H, P, d_k)
            scores = torch.matmul(Q, K_p.transpose(-2, -1)) / (d_k ** 0.5)            # (GB, H, N_child, P)
            if intervened_r is not None:
                interv_mask = _intervention_mask(intervened_r, G * B, N, device)[..., parent_indices]
                scores = scores.masked_fill(interv_mask, float('-inf'))

            scores = scores - _logn_shift(attn0, N)          # -inf (intervened) stays -inf
            weight_incl = torch.sigmoid(scores)
            weight_excl = torch.sigmoid(scores + hard_exclude_value)

            # Only ONE of the two hypotheses differs from the real forward pass: if the
            # sampled graph already has edge p->c, the "included" hypothesis IS the real
            # one (weight_incl == real weight) and only "excluded" needs recomputing, and
            # vice versa. So recompute just the flipped hypothesis and take the other from
            # the real forward pass -- exact, half the back-half work.
            edge_in = adj_rep.transpose(-1, -2)[..., parent_indices].bool()           # (GB, Nc, P)
            weight_flip = torch.where(edge_in[:, None], weight_excl, weight_incl)     # (GB, H, Nc, P)

            def back_half_nll(attn_out):
                # attn_out: (GB, Nc, D) or (GB, Nc, Pc, D) -> NLL of x[child], batch-meaned
                extra = attn_out.dim() == 4
                x1 = norm1((h_pos_r.unsqueeze(2) if extra else h_pos_r) + attn_out)
                x1 = norm2(x1 + ff(x1))
                y = conditioner.output_proj(x1)
                x_target = x_r.unsqueeze(2).expand(y.shape[:-1]) if extra else x_r
                nll = nll_fn(y, x_target)
                return nll.reshape(G, B, *nll.shape[1:]).mean(dim=1)                  # (G, Nc[, Pc])

            nll_real = back_half_nll(attn_out_real)                                    # (G, Nc)

            # Chunk over candidate parents: the (GB, Nc, Pc, D) intermediate is the memory
            # bottleneck (O(G*B*N*P*D)); chunks are independent so results are identical.
            if parent_chunk is None:
                parent_chunk = max(1, _HYPOTHESIS_ELEMENT_BUDGET // max(1, G * B * N * D))
            parent_chunk = min(parent_chunk, P)
            delta_chunks = []
            for s0 in range(0, P, parent_chunk):
                sl = slice(s0, s0 + parent_chunk)
                delta_w = weight_flip[..., sl] - weights_real_p[..., sl]               # (GB, H, Nc, Pc)
                Pc = delta_w.shape[-1]
                delta_per_head = torch.einsum('bhcp,bhpd->bhcpd', delta_w, V_one_p[..., sl, :])
                delta_concat = delta_per_head.permute(0, 2, 3, 1, 4).reshape(G * B, N, Pc, D)
                delta_attn_out = delta_concat @ attn0.W_o.weight.T                     # bias cancels
                nll_flip = back_half_nll(attn_out_real.unsqueeze(2) + delta_attn_out)  # (G, Nc, Pc)
                # delta = NLL(included) - NLL(excluded); real state supplies the other term.
                edge_in_g = edge_in.reshape(G, B, N, P)[:, 0, :, sl]                   # (G, Nc, Pc)
                diff = nll_flip - nll_real.unsqueeze(-1)
                delta_chunks.append(torch.where(edge_in_g, -diff, diff))
            delta_cp = torch.cat(delta_chunks, dim=-1)                                 # (G, Nc, P)
            # Row c = target j (child), column p = source i (candidate parent, indexed
            # INTO parent_indices); output convention is delta_nll[g, i, j] -> transpose
            # (c, p) to (p, c) = (i, j), then scatter the P computed rows back into the
            # full (G, N, N) output (every other row stays NaN).
            delta_p = delta_cp.transpose(-1, -2)                                      # (G, P, Nc=j)
            cand_rows = candidate_mask[parent_indices, :]                            # (P, N)
            delta_p = torch.where(cand_rows[None], delta_p, torch.full_like(delta_p, float('nan')))
            delta_nll = torch.full((G, N, N), float('nan'), device=device)
            delta_nll[:, parent_indices, :] = delta_p
    finally:
        conditioner.train(was_training)

    return delta_nll


def _check_gradient_supported(conditioner, name):
    if conditioner.no_obs_attn:
        raise NotImplementedError(f"{name} does not support no_obs_attn=True.")
    num_layers = len(conditioner.attn_layers)
    if num_layers != 1:
        raise NotImplementedError(
            f"{name} only supports num_layers == 1 (got {num_layers}). "
            "Deeper layers would need gradients threaded through multiple attention layers, "
            "not implemented yet.")


def _grad_forward(conditioner, x, adj_chunk, ctx, intervened, nll_fn=None):
    """Real forward pass over all G sampled graphs at once (GB = G*B leading dim), keeping
    the autograd graph back to the real attention weights. Shared by the gradient-based
    estimators (compute_edge_sensitivity_gradient / compute_edge_sensitivity_parameter).
    Must be called with autograd enabled."""
    device = x.device
    dtype = conditioner.dtype
    N = conditioner.num_nodes
    G = adj_chunk.shape[0]
    B = x.shape[0]
    adj_chunk = adj_chunk.to(device=device, dtype=dtype)

    x_rep = x[None].expand(G, -1, -1).reshape(G * B, N).to(device=device, dtype=dtype)

    x_emb = conditioner.value_mlp(x_rep.unsqueeze(-1))                          # (GB, N, D)
    pos_emb = conditioner.pos_emb(torch.arange(N, device=device))               # (N, D)
    h_pos = pos_emb.unsqueeze(0).expand(G * B, -1, -1)                          # (GB, N, D)
    h = h_pos + x_emb
    h_masked = h_pos + conditioner.mask_emb.unsqueeze(0).unsqueeze(0)
    if ctx is not None and conditioner.n_contexts > 0:
        ctx_rep = ctx[None].expand(G, -1).reshape(G * B).to(device)
        ctx_emb = conditioner.context_emb(ctx_rep).unsqueeze(1)                 # (GB, 1, D)
        h = h + ctx_emb
        h_masked = h_masked + ctx_emb
        query0 = h_pos + ctx_emb
        key_pos0 = h_pos + ctx_emb
    else:
        query0 = h_pos
        key_pos0 = h_pos

    attn0 = conditioner.attn_layers[0]
    if getattr(conditioner, 'pre_ln', False):
        raise NotImplementedError("edge_sensitivity assumes the post-LN block; --pre_ln is not supported here.")
    norm1, ff, norm2 = conditioner.norm1_layers[0], conditioner.ff_layers[0], conditioner.norm2_layers[0]
    stream_one_mask = ~torch.eye(N, dtype=torch.bool, device=device)
    eye = torch.eye(N, dtype=torch.bool, device=device)

    adj_rep = adj_chunk[:, None].expand(-1, B, -1, -1).reshape(G * B, N, N)
    # Same (query=child, key=parent) convention as JointGraphFitting._forward_obs_chunk.
    adj_g = adj_rep.transpose(-1, -2)
    attn_mask_real = ~adj_g.bool()
    attn_mask_real = attn_mask_real.masked_fill(eye.unsqueeze(0), False)

    intervened_rep = None
    if intervened is not None:
        intervened_rep = intervened.to(device=device, dtype=torch.long)[None].expand(G, -1).reshape(G * B)

    attn_out_real, weights_real = attn0(
        query0, h, h, h_masked,
        attn_mask=attn_mask_real, intervened=intervened_rep,
        stream_one_mask=stream_one_mask, key_pos=key_pos0)

    x1 = norm1(h_pos + attn_out_real)
    x1 = norm2(x1 + ff(x1))
    y = conditioner.output_proj(x1)
    nll = (nll_fn or gaussian_nll)(y, x_rep)                                    # (GB, N)
    # mean / log_var are only meaningful for 2-channel heads (Gaussian, MSE); parameter_approx uses them.
    return SimpleNamespace(G=G, B=B, N=N, device=device, x_rep=x_rep, attn0=attn0, query0=query0,
                           h=h, adj_g=adj_g, intervened_rep=intervened_rep,
                           weights_real=weights_real, y=y, mean=y[..., 0], log_var=y[..., 1], nll=nll)


def _flip_weight_delta(f, hard_exclude_value):
    """(GB, H, Nc, Np): attention weight if the edge is included minus if excluded --
    the exact change in a single edge's weight, independent of its current state."""
    with torch.no_grad():
        attn0, N = f.attn0, f.N
        n_heads, d_k = attn0.n_heads, attn0.d_k

        def heads(W, src):
            return W(src).view(src.shape[0], N, n_heads, d_k).transpose(1, 2)

        Q = attn0.norm_q(heads(attn0.W_q, f.query0))
        K = attn0.norm_k(heads(attn0.W_k, f.h))
        scores_raw = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)            # (GB, H, Nc, Np)
        if f.intervened_rep is not None:
            interv_mask = _intervention_mask(f.intervened_rep, f.G * f.B, N, f.device)
            scores_raw = scores_raw.masked_fill(interv_mask, float('-inf'))
        scores_raw = scores_raw - _logn_shift(attn0, N)     # -inf (intervened) stays -inf
        return torch.sigmoid(scores_raw) - torch.sigmoid(scores_raw + hard_exclude_value)


def compute_edge_sensitivity_gradient(conditioner, x, adj_chunk, candidate_mask, ctx=None,
                                      intervened=None, hard_exclude_value=-9e15, nll_fn=None):
    """
    Approximate per-edge NLL sensitivity, via a first-order (gradient-based) linear
    approximation instead of compute_edge_sensitivity's exact recomputation.

    Same idea as compute_edge_sensitivity (isolate the effect of flipping one edge
    i->j between included and excluded, holding every other edge fixed at whatever the
    background graph actually sampled), but instead of re-running the network's back
    half (LayerNorm/FFN/output projection) once per hypothesis per candidate pair --
    an O(N) blowup in that portion's working size, see this module's docstring -- it
    takes ONE gradient of the real forward pass's summed NLL with respect to the real
    attention weights, then extrapolates linearly from the actual weight to the
    hypothetical included/excluded weight: delta[i,j] ~= d(NLL_j)/d(weight[j,i]) *
    (weight_incl[j,i] - weight_excl[j,i]). This is exact only in the limit of a small
    perturbation; for edges whose inclusion swings the weight from ~0 to a large value,
    the linear extrapolation can be substantially wrong for that specific edge on that
    specific background graph (per-sample extrapolation error washes out on average
    across many sampled graphs, unlike the vanilla pos_grads/neg_grads estimator's
    systematic co-parent-confounding bias, which does not).

    Requires the SAME architecture as compute_edge_sensitivity: sigmoid attention (so a
    single edge's weight is an isolated additive term, computable without renormalizing
    the rest of the row) and num_layers == 1 (only the first layer's attention weights
    are captured here; deeper layers would need gradients threaded through multiple
    attention layers, not implemented).

    MUST be called with autograd enabled (e.g. inside `with torch.enable_grad():` if
    the ambient context is torch.no_grad() -- see JointGraphFitting.perform_update_step,
    which is itself @torch.no_grad()-decorated). Uses torch.autograd.grad (not
    .backward()), so it never populates any parameter's .grad and is always safe to
    call regardless of what else is accumulating gradients in the same step.

    Like compute_edge_sensitivity, this processes every graph in adj_chunk in ONE
    batched forward+backward pass (both avoid a Python loop over graphs). Unlike
    compute_edge_sensitivity, it does NOT recompute the O(N)-more-expensive back half
    per candidate pair -- it reuses a single ordinary forward+backward's cost (i.e.
    comparable to the pos_grads/neg_grads reward), since the one gradient call already
    captures every candidate pair's linearized sensitivity at once.

    Parameters
    ----------
    conditioner : FullGRNTransformer
                  Must be built with sigmoid_attn=True and num_layers=1; must not use
                  no_obs_attn=True (unsupported -- raises).
    x : torch.Tensor, shape (B, N)
        Observational or interventional batch.
    adj_chunk : torch.Tensor, shape (G, N, N)
                Sampled candidate graphs, same convention as compute_edge_sensitivity:
                adj_chunk[g, i, j] = 1 means edge i->j (i parent, j child) is included.
    candidate_mask : torch.Tensor, shape (N, N), bool
                Only (i, j) pairs where this is True are computed; all other entries of
                the output are NaN (including the diagonal).
    ctx : torch.Tensor, shape (B,), or None
                0-indexed context labels; used only if conditioner.n_contexts > 0.
    intervened : torch.Tensor, shape (B,), dtype long, or None
                Per-row intervened variable index. None (default) = purely
                observational batch.
    hard_exclude_value : float
                Additive mask value representing "excluded", matching
                compute_edge_sensitivity's convention. Default -9e15.

    Returns
    -------
    delta_nll : torch.Tensor, shape (G, N, N)
                Same convention as compute_edge_sensitivity: delta_nll[g, i, j]
                approximates NLL(j; i included) - NLL(j; i excluded), averaged over the
                batch B, for background graph g. NaN where candidate_mask is False.
    """
    _check_gradient_supported(conditioner, "compute_edge_sensitivity_gradient")
    was_training = conditioner.training
    conditioner.eval()  # no dropout noise in the sensitivity estimate itself
    try:
        f = _grad_forward(conditioner, x, adj_chunk, ctx, intervened, nll_fn)
        G, B, N = f.G, f.B, f.N

        # torch.autograd.grad (not .backward()) so this never touches any parameter's
        # .grad -- perform_update_step accumulates gamma/theta's own gradient by direct
        # tensor assignment, not backprop, but callers may still be mid-way through an
        # unrelated backward pass elsewhere in the same step, so this must not disturb it.
        grad_w, = torch.autograd.grad(f.nll.sum(), f.weights_real)                  # (GB, H, Nc, Np)
        delta_weight = _flip_weight_delta(f, hard_exclude_value)

        with torch.no_grad():
            # Total derivative of a joint (all-heads-at-once) edge flip: sum the per-head
            # partial derivatives, since attn_mask -- and therefore an edge's inclusion --
            # is shared across all heads, not toggled independently per head.
            delta_per_sample = (grad_w * delta_weight).sum(dim=1)                   # (GB, Nc, Np)
            delta_per_sample = delta_per_sample.reshape(G, B, N, N).mean(dim=1)      # (G, Nc, Np)
            delta_g = delta_per_sample.transpose(-1, -2)                            # (G, Np=i, Nc=j)

            delta_nll = torch.where(candidate_mask.to(f.device, torch.bool)[None], delta_g,
                                    torch.full_like(delta_g, float('nan')))
    finally:
        conditioner.train(was_training)

    return delta_nll


def compute_edge_sensitivity_parameter(conditioner, x, adj_chunk, candidate_mask, ctx=None,
                                  intervened=None, hard_exclude_value=-9e15, nll_fn=None):
    """
    'parameter_approx': linearise the network's predicted distribution PARAMETERS (mean and log-variance)
    in the attention representation, then evaluate the Gaussian NLL exactly at the
    linearised outputs -- instead of linearising the NLL itself like
    compute_edge_sensitivity_gradient.

    For child c, flipping edge p->c changes only c's attention output by an exact additive
    amount d[c, p] (sigmoid attention makes it an isolated term). With y = (mean, log_var),
    J_y = dy_c/d(attention output_c), and a = 1 if the edge is in the sampled graph else 0:

        y_in  = y + (1 - a) * J_y d        y_out = y - a * J_y d

    and the returned delta is NLL(x; y_in) - NLL(x; y_out), with the existing log_normal
    evaluated exactly (so the Gaussian's nonlinearity in mean / log_var is NOT linearised,
    only the FFN/LayerNorm/projection are).

    Cost: ONE forward and one backward per output channel (2), for ALL edges at once; the
    FFN is never rerun per edge. J_y d is computed without materialising d: because the
    attention output is linear in the attention weights,
        J_y d[c, p] = sum_h dy_c/dw[h, c, p] * (w_incl - w_excl)[h, c, p],
    so the autograd gradient of each channel w.r.t. the real attention weights is the whole
    Jacobian action. Output stays BIASED (the FFN/LayerNorm are linearised at the sampled
    state), like compute_edge_sensitivity_gradient.

    Same requirements, argument conventions, autograd requirement and return convention as
    compute_edge_sensitivity_gradient (sigmoid attention, num_layers == 1, must be called
    with autograd enabled). Returns delta_nll (G, N, N): delta_nll[g, i, j] ~
    NLL(j; i included) - NLL(j; i excluded), batch-meaned, NaN off-candidate.
    """
    _check_gradient_supported(conditioner, "compute_edge_sensitivity_parameter")
    was_training = conditioner.training
    conditioner.eval()
    try:
        if conditioner.output_proj.out_features != 2:
            raise NotImplementedError("compute_edge_sensitivity_parameter linearises exactly two output "
                                      "channels (mean, log_var); not available for the flow head.")
        nll_fn = nll_fn or gaussian_nll
        f = _grad_forward(conditioner, x, adj_chunk, ctx, intervened, nll_fn)
        G, B, N = f.G, f.B, f.N

        # One backward per output channel, shared by every edge.
        s_mean, = torch.autograd.grad(f.mean.sum(), f.weights_real, retain_graph=True)  # (GB,H,Nc,Np)
        s_logvar, = torch.autograd.grad(f.log_var.sum(), f.weights_real)
        delta_weight = _flip_weight_delta(f, hard_exclude_value)                        # (GB,H,Nc,Np)

        with torch.no_grad():
            jd_mean = (s_mean * delta_weight).sum(dim=1)                                # (GB, Nc, Np)
            jd_logvar = (s_logvar * delta_weight).sum(dim=1)
            a = f.adj_g.to(jd_mean.dtype)                                               # (GB, Nc, Np)
            mean = f.mean.detach().unsqueeze(-1)                                        # (GB, Nc, 1)
            log_var = f.log_var.detach().unsqueeze(-1)
            x_t = f.x_rep.unsqueeze(-1)
            nll_in = nll_fn(torch.stack([mean + (1 - a) * jd_mean, log_var + (1 - a) * jd_logvar], dim=-1), x_t)
            nll_out = nll_fn(torch.stack([mean - a * jd_mean, log_var - a * jd_logvar], dim=-1), x_t)
            delta = (nll_in - nll_out).reshape(G, B, N, N).mean(dim=1)                  # (G, Nc, Np)
            delta_g = delta.transpose(-1, -2)                                           # (G, Np=i, Nc=j)
            delta_nll = torch.where(candidate_mask.to(f.device, torch.bool)[None], delta_g,
                                    torch.full_like(delta_g, float('nan')))
    finally:
        conditioner.train(was_training)

    return delta_nll
