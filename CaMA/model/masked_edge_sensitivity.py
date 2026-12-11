"""
masked_edge_sensitivity.py

Masked counterparts of edge_sensitivity.py's per-edge sensitivity estimators, for observational data that comes
with a per-entry mask (e.g. experiments/scFM/scGPT/observational/generate_obs_data.py: True = value predicted by a
foundation model). The mask plays the role of a bert mask, exactly as in the model's own forward pass with
input_mask (FullGRNTransformer):

  * input hiding -- a masked node's value embedding is replaced by mask_emb, so it enters attention as
    "node j, value unknown" (its key/value stream equals the self-masked stream h_masked);
  * scoring      -- only masked nodes are scored: child c's delta is averaged over the rows where c is masked
                    (NaN for a child that is masked in no row), instead of over every row.

Everything else (sigmoid attention, num_layers == 1, the edge-flip arithmetic, conventions and return shapes) is
identical to edge_sensitivity.py, which is left unchanged; its helpers are reused. masked_sensitivity_rewards is
the masked counterpart of JointGraphFitting._sensitivity_rewards: the observational batch uses the masked
estimators, the interventional batch (which carries no data mask) uses the original ones.
"""
import math
from types import SimpleNamespace

import torch

from edge_sensitivity import (_HYPOTHESIS_ELEMENT_BUDGET, _check_gradient_supported, _flip_weight_delta,
                              _intervention_mask, _logn_shift, compute_edge_sensitivity,
                              compute_edge_sensitivity_gradient, compute_edge_sensitivity_parameter,
                              gaussian_nll, get_compiled)


def _masked_row_mean(v, w):
    """Mean of v (G, B, Nc, ...) over rows B, counting row b for child c only where w[b, c] (B, Nc) is True.
    NaN for a child with no masked row."""
    wf = w.to(v.dtype).reshape(1, *w.shape, *([1] * (v.dim() - 3)))
    return (v * wf).sum(dim=1) / wf.sum(dim=1)


def masked_compute_edge_sensitivity(conditioner, x, adj_chunk, candidate_mask, obs_mask, ctx=None,
                                    intervened=None, hard_exclude_value=-9e15, parent_indices=None,
                                    parent_chunk=None, nll_fn=None):
    """compute_edge_sensitivity (exact) with a per-entry mask obs_mask (B, N) bool: masked nodes' inputs are
    hidden (mask_emb) and child j's delta is averaged over the rows where j is masked. Returns delta_nll
    (G, N, N), same convention; also NaN for a child masked in no row."""
    nll_fn = nll_fn or gaussian_nll
    if conditioner.no_obs_attn:
        raise NotImplementedError("masked_compute_edge_sensitivity does not support no_obs_attn=True.")
    num_layers = len(conditioner.attn_layers)
    if num_layers != 1:
        raise NotImplementedError(f"masked_compute_edge_sensitivity only supports num_layers == 1 (got {num_layers}).")

    device = x.device
    dtype = conditioner.dtype
    x = x.to(device=device, dtype=dtype)
    N = conditioner.num_nodes
    G = adj_chunk.shape[0]
    B = x.shape[0]
    adj_chunk = adj_chunk.to(device=device, dtype=dtype)
    candidate_mask = candidate_mask.to(device=device, dtype=torch.bool)
    obs_mask = obs_mask.to(device=device, dtype=torch.bool)
    if intervened is not None:
        intervened = intervened.to(device=device, dtype=torch.long)
    if parent_indices is None:
        parent_indices = torch.arange(N, device=device)
    else:
        parent_indices = parent_indices.to(device=device, dtype=torch.long)
    P = parent_indices.shape[0]

    was_training = conditioner.training
    conditioner.eval()
    try:
        with torch.no_grad():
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
            # input hiding: a masked node is "value unknown" everywhere (= FullGRNTransformer's input_mask)
            h = torch.where(obs_mask[..., None], h_masked, h)

            attn0 = conditioner.attn_layers[0]
            if getattr(conditioner, 'pre_ln', False):
                raise NotImplementedError("masked_edge_sensitivity assumes the post-LN block; --pre_ln is not supported.")
            norm1, ff, norm2 = conditioner.norm1_layers[0], conditioner.ff_layers[0], conditioner.norm2_layers[0]
            n_heads, d_k = attn0.n_heads, attn0.d_k
            D = n_heads * d_k
            stream_one_mask = ~torch.eye(N, dtype=torch.bool, device=device)
            eye = torch.eye(N, dtype=torch.bool, device=device)

            def heads(W, src):
                return W(src).view(src.shape[0], N, n_heads, d_k).transpose(1, 2)   # (GB, H, N, d_k)

            query0_r = query0[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            h_r = h[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            h_masked_r = h_masked[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            key_pos_r = key_pos0[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            h_pos_r = h_pos[None].expand(G, -1, -1, -1).reshape(G * B, N, D)
            x_r = x[None].expand(G, -1, -1).reshape(G * B, N)
            intervened_r = None
            if intervened is not None:
                intervened_r = intervened[None].expand(G, -1).reshape(G * B)

            adj_rep = adj_chunk[:, None].expand(-1, B, -1, -1).reshape(G * B, N, N)
            attn_mask_real = ~adj_rep.transpose(-1, -2).bool()
            attn_mask_real = attn_mask_real.masked_fill(eye.unsqueeze(0), False)

            attn_out_real, weights_real = attn0(
                query0_r, h_r, h_r, h_masked_r,
                attn_mask=attn_mask_real, intervened=intervened_r,
                stream_one_mask=stream_one_mask, key_pos=key_pos_r)
            weights_real_p = weights_real[..., parent_indices]                       # (GB, H, Nc, P)

            Q = attn0.norm_q(heads(attn0.W_q, query0_r))
            K_p = attn0.norm_k(heads(attn0.W_k, h_r))[..., parent_indices, :]         # (GB, H, P, d_k)
            V_one_p = heads(attn0.W_v_1, h_r)[..., parent_indices, :]                 # (GB, H, P, d_k)
            scores = torch.matmul(Q, K_p.transpose(-2, -1)) / (d_k ** 0.5)            # (GB, H, Nc, P)
            if intervened_r is not None:
                interv_mask = _intervention_mask(intervened_r, G * B, N, device)[..., parent_indices]
                scores = scores.masked_fill(interv_mask, float('-inf'))

            scores = scores - _logn_shift(attn0, N)
            weight_incl = torch.sigmoid(scores)
            weight_excl = torch.sigmoid(scores + hard_exclude_value)

            edge_in = adj_rep.transpose(-1, -2)[..., parent_indices].bool()           # (GB, Nc, P)
            weight_flip = torch.where(edge_in[:, None], weight_excl, weight_incl)     # (GB, H, Nc, P)

            def back_half_nll(attn_out):
                # attn_out: (GB, Nc, D) or (GB, Nc, Pc, D) -> NLL of x[child], meaned over its masked rows
                extra = attn_out.dim() == 4
                x1 = norm1((h_pos_r.unsqueeze(2) if extra else h_pos_r) + attn_out)
                x1 = norm2(x1 + ff(x1))
                y = conditioner.output_proj(x1)
                x_target = x_r.unsqueeze(2).expand(y.shape[:-1]) if extra else x_r
                nll = nll_fn(y, x_target)
                return _masked_row_mean(nll.reshape(G, B, *nll.shape[1:]), obs_mask)    # (G, Nc[, Pc])

            nll_real = back_half_nll(attn_out_real)                                    # (G, Nc)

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
                delta_attn_out = delta_concat @ attn0.W_o.weight.T
                nll_flip = back_half_nll(attn_out_real.unsqueeze(2) + delta_attn_out)  # (G, Nc, Pc)
                edge_in_g = edge_in.reshape(G, B, N, P)[:, 0, :, sl]                   # (G, Nc, Pc)
                diff = nll_flip - nll_real.unsqueeze(-1)
                delta_chunks.append(torch.where(edge_in_g, -diff, diff))
            delta_cp = torch.cat(delta_chunks, dim=-1)                                 # (G, Nc, P)
            delta_p = delta_cp.transpose(-1, -2)                                      # (G, P, Nc=j)
            cand_rows = candidate_mask[parent_indices, :]                            # (P, N)
            delta_p = torch.where(cand_rows[None], delta_p, torch.full_like(delta_p, float('nan')))
            delta_nll = torch.full((G, N, N), float('nan'), device=device)
            delta_nll[:, parent_indices, :] = delta_p
    finally:
        conditioner.train(was_training)

    return delta_nll


def _masked_grad_forward(conditioner, x, adj_chunk, ctx, intervened, obs_mask, nll_fn=None):
    """edge_sensitivity._grad_forward with masked nodes' inputs hidden (mask_emb). Also returns the repeated
    mask w_rep (GB, N)."""
    device = x.device
    dtype = conditioner.dtype
    N = conditioner.num_nodes
    G = adj_chunk.shape[0]
    B = x.shape[0]
    adj_chunk = adj_chunk.to(device=device, dtype=dtype)

    x_rep = x[None].expand(G, -1, -1).reshape(G * B, N).to(device=device, dtype=dtype)
    w_rep = obs_mask.to(device=device, dtype=torch.bool)[None].expand(G, -1, -1).reshape(G * B, N)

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
    h = torch.where(w_rep[..., None], h_masked, h)                              # input hiding

    attn0 = conditioner.attn_layers[0]
    if getattr(conditioner, 'pre_ln', False):
        raise NotImplementedError("masked_edge_sensitivity assumes the post-LN block; --pre_ln is not supported.")
    norm1, ff, norm2 = conditioner.norm1_layers[0], conditioner.ff_layers[0], conditioner.norm2_layers[0]
    stream_one_mask = ~torch.eye(N, dtype=torch.bool, device=device)
    eye = torch.eye(N, dtype=torch.bool, device=device)

    adj_rep = adj_chunk[:, None].expand(-1, B, -1, -1).reshape(G * B, N, N)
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
    return SimpleNamespace(G=G, B=B, N=N, device=device, x_rep=x_rep, w_rep=w_rep, attn0=attn0, query0=query0,
                           h=h, adj_g=adj_g, intervened_rep=intervened_rep,
                           weights_real=weights_real, y=y, mean=y[..., 0], log_var=y[..., 1], nll=nll)


def masked_compute_edge_sensitivity_gradient(conditioner, x, adj_chunk, candidate_mask, obs_mask, ctx=None,
                                             intervened=None, hard_exclude_value=-9e15, nll_fn=None):
    """compute_edge_sensitivity_gradient ('approx') with a per-entry mask obs_mask (B, N): inputs hidden, child
    j's linearised delta averaged over the rows where j is masked. Must be called with autograd enabled."""
    _check_gradient_supported(conditioner, "masked_compute_edge_sensitivity_gradient")
    was_training = conditioner.training
    conditioner.eval()
    try:
        f = _masked_grad_forward(conditioner, x, adj_chunk, ctx, intervened, obs_mask, nll_fn)
        G, B, N = f.G, f.B, f.N
        # Child c's NLL depends only on attention row c (1 layer), so the masked-sum gradient is each masked
        # child's own gradient and zero for unmasked children.
        grad_w, = torch.autograd.grad((f.nll * f.w_rep.to(f.nll.dtype)).sum(), f.weights_real)  # (GB,H,Nc,Np)
        delta_weight = _flip_weight_delta(f, hard_exclude_value)

        with torch.no_grad():
            delta_per_sample = (grad_w * delta_weight).sum(dim=1)                   # (GB, Nc, Np)
            delta = _masked_row_mean(delta_per_sample.reshape(G, B, N, N), f.w_rep[:B])  # (G, Nc, Np)
            delta_g = delta.transpose(-1, -2)                                       # (G, Np=i, Nc=j)
            delta_nll = torch.where(candidate_mask.to(f.device, torch.bool)[None], delta_g,
                                    torch.full_like(delta_g, float('nan')))
    finally:
        conditioner.train(was_training)
    return delta_nll


def masked_compute_edge_sensitivity_parameter(conditioner, x, adj_chunk, candidate_mask, obs_mask, ctx=None,
                                              intervened=None, hard_exclude_value=-9e15, nll_fn=None):
    """compute_edge_sensitivity_parameter ('parameter_approx') with a per-entry mask obs_mask (B, N): inputs
    hidden, child j's delta averaged over the rows where j is masked. Must be called with autograd enabled."""
    _check_gradient_supported(conditioner, "masked_compute_edge_sensitivity_parameter")
    was_training = conditioner.training
    conditioner.eval()
    try:
        if conditioner.output_proj.out_features != 2:
            raise NotImplementedError("masked_compute_edge_sensitivity_parameter linearises exactly two output "
                                      "channels (mean, log_var); not available for the flow head.")
        nll_fn = nll_fn or gaussian_nll
        f = _masked_grad_forward(conditioner, x, adj_chunk, ctx, intervened, obs_mask, nll_fn)
        G, B, N = f.G, f.B, f.N

        s_mean, = torch.autograd.grad(f.mean.sum(), f.weights_real, retain_graph=True)  # (GB,H,Nc,Np)
        s_logvar, = torch.autograd.grad(f.log_var.sum(), f.weights_real)
        delta_weight = _flip_weight_delta(f, hard_exclude_value)

        with torch.no_grad():
            jd_mean = (s_mean * delta_weight).sum(dim=1)                                # (GB, Nc, Np)
            jd_logvar = (s_logvar * delta_weight).sum(dim=1)
            a = f.adj_g.to(jd_mean.dtype)
            mean = f.mean.detach().unsqueeze(-1)
            log_var = f.log_var.detach().unsqueeze(-1)
            x_t = f.x_rep.unsqueeze(-1)
            nll_in = nll_fn(torch.stack([mean + (1 - a) * jd_mean, log_var + (1 - a) * jd_logvar], dim=-1), x_t)
            nll_out = nll_fn(torch.stack([mean - a * jd_mean, log_var - a * jd_logvar], dim=-1), x_t)
            delta = _masked_row_mean((nll_in - nll_out).reshape(G, B, N, N), f.w_rep[:B])  # (G, Nc, Np)
            delta_g = delta.transpose(-1, -2)
            delta_nll = torch.where(candidate_mask.to(f.device, torch.bool)[None], delta_g,
                                    torch.full_like(delta_g, float('nan')))
    finally:
        conditioner.train(was_training)
    return delta_nll


# original estimator function -> its masked counterpart (EstimatorSpec.gamma_fn / correction_fn are looked up here)
MASKED_COUNTERPART = {
    compute_edge_sensitivity: masked_compute_edge_sensitivity,
    compute_edge_sensitivity_gradient: masked_compute_edge_sensitivity_gradient,
    compute_edge_sensitivity_parameter: masked_compute_edge_sensitivity_parameter,
}


def masked_sensitivity_rewards(jgf, obs_batch, obs_ctx, obs_mask, int_batch, int_ctx, var_idx, sample_matrix):
    """JointGraphFitting._sensitivity_rewards for an observational batch with a data-provided mask obs_mask
    (B_obs, N). The observational deltas come from the masked estimators; the interventional batch (no data mask)
    and theta use the original ones. gamma's reward per child j weights the observational and interventional
    deltas by their row counts, counting only the rows where j is masked on the observational side -- the same
    "concatenate rows, average per node" rule as _pos_neg_rewards with the mask as bert mask. int_batch may be
    None (observational-only, gamma_only). Returns (diff_gamma, diff_theta, gamma_mask, theta_valid_mask)."""
    from graph_fitting import _apply_correction, _unwrap_compiled   # graph_fitting imports this module lazily

    device = jgf.get_device()
    cond = _unwrap_compiled(getattr(jgf.model, 'condition_mlp', jgf.model))
    spec = jgf.estimator
    compile_on = jgf.compile_model and spec.compilable
    sens_fn = get_compiled(spec.gamma_fn, compile_on)
    msens_fn = get_compiled(MASKED_COUNTERPART[spec.gamma_fn], compile_on)
    exact_theta_fn = get_compiled(spec.theta_fn, jgf.compile_model) if spec.theta_fn else None
    correction_fn = get_compiled(spec.correction_fn, jgf.compile_model) if spec.correction_fn else None
    mcorrection_fn = (get_compiled(MASKED_COUNTERPART[spec.correction_fn], jgf.compile_model)
                      if spec.correction_fn else None)
    candidate_mask_bool = jgf.candidate_mask.bool()
    obs_mask = obs_mask.to(device=device, dtype=torch.bool)

    has_int = int_batch is not None
    B_obs, B_int = obs_batch.shape[0], (int_batch.shape[0] if has_int else 0)
    n_obs = obs_mask.sum(dim=0).float()                                     # (N,) masked obs rows per child
    int_intervened = torch.full((B_int,), var_idx, dtype=torch.long, device=device) if has_int else None
    obs_ctx_arg = obs_ctx if (obs_ctx >= 0).any() else None
    int_ctx_arg = int_ctx if has_int and (int_ctx >= 0).any() else None
    var_idx_tensor = torch.tensor([var_idx], device=device, dtype=torch.long) if has_int else None

    jgf.last_stats = {'eval_graphs': jgf.num_graphs, 'forward_rows': jgf.num_graphs * (B_obs + B_int)}
    num_graphs_list = [min(jgf.max_graph_stacking, jgf.num_graphs - i * jgf.max_graph_stacking)
                       for i in range(math.ceil(jgf.num_graphs * 1.0 / jgf.max_graph_stacking))]
    num_graphs_list = [(num_graphs_list[i], sum(num_graphs_list[:i])) for i in range(len(num_graphs_list))]

    corr_rows, corr_q = None, None
    if correction_fn is not None:
        corr_rows = torch.randperm(jgf.num_vars, device=device)[:jgf.correction_k]
        corr_q = jgf.correction_k / jgf.num_vars
        jgf.last_stats['correction_rows'] = corr_rows

    jgf.model.eval()
    mixed_chunks, theta_chunks = [], []
    for graph_count, start_idx in num_graphs_list:
        adj_chunk = sample_matrix[start_idx:start_idx + graph_count]

        def run():
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=jgf.autocast_bf16):
                delta_obs = msens_fn(cond, obs_batch, adj_chunk, candidate_mask_bool, obs_mask,
                                     ctx=obs_ctx_arg, intervened=None, nll_fn=jgf._nll_fn)
                delta_int = sens_fn(cond, int_batch, adj_chunk, candidate_mask_bool,
                                    ctx=int_ctx_arg, intervened=int_intervened,
                                    nll_fn=jgf._nll_fn) if has_int else None
                if correction_fn is not None:
                    d_obs = mcorrection_fn(cond, obs_batch, adj_chunk, candidate_mask_bool, obs_mask,
                                           ctx=obs_ctx_arg, intervened=None, parent_indices=corr_rows,
                                           nll_fn=jgf._nll_fn)
                    delta_obs = _apply_correction(delta_obs, d_obs, corr_rows, corr_q)
                    if has_int:
                        d_int = correction_fn(cond, int_batch, adj_chunk, candidate_mask_bool,
                                              ctx=int_ctx_arg, intervened=int_intervened,
                                              parent_indices=corr_rows, nll_fn=jgf._nll_fn)
                        delta_int = _apply_correction(delta_int, d_int, corr_rows, corr_q)
            return delta_obs, delta_int

        if spec.needs_grad:
            with torch.enable_grad():
                delta_obs, delta_int = run()
        else:
            delta_obs, delta_int = run()

        if has_int and not jgf.gamma_only:
            if exact_theta_fn is not None:
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=jgf.autocast_bf16):
                    delta_int_theta = exact_theta_fn(
                        cond, int_batch, adj_chunk, candidate_mask_bool,
                        ctx=int_ctx_arg, intervened=int_intervened, parent_indices=var_idx_tensor,
                        nll_fn=jgf._nll_fn)
            else:
                delta_int_theta = delta_int.clone()
            delta_int_theta[:, :, var_idx] = float('nan')
            theta_chunks.append(delta_int_theta)

        # gamma: per child j, row-count-weighted combination; obs rows count only where j is masked
        w_obs = n_obs.view(1, 1, -1)                                            # broadcast over (G, i, j)
        num = delta_obs.nan_to_num(0.0) * w_obs
        den = w_obs.expand_as(delta_obs).clone()
        if has_int:
            num = num + delta_int.nan_to_num(0.0) * B_int
            den = den + B_int
        combined = num / den                                                    # NaN where no row scores j
        combined = torch.where(candidate_mask_bool[None], combined, torch.full_like(combined, float('nan')))
        mixed_chunks.append(combined)
    jgf.model.train()

    diff_gamma = torch.cat(mixed_chunks, dim=0).nanmean(dim=0).nan_to_num(0.0)
    gamma_mask = jgf.candidate_mask
    if jgf.gamma_only or not has_int:
        return diff_gamma, None, gamma_mask, None
    diff_theta = torch.cat(theta_chunks, dim=0).nanmean(dim=0).nan_to_num(0.0)
    return diff_gamma, diff_theta, gamma_mask, torch.ones_like(jgf.candidate_mask)
