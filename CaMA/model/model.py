import math
import torch
import torch.nn as nn
import numpy as np
from collections import deque


def _kahn_chunk_worker(payload):
    """
    Module-level worker for process-based parallelism.

    Must live at module scope (not as a closure or bound method) so that
    ProcessPoolExecutor can pickle it. Receives a *chunk* of graphs rather than
    a single graph so that the pickling / IPC cost is amortised over many graphs
    instead of paid once per graph.

    Args:
        payload (tuple): (chunk, break_cycles_by, intervened_chunk) where chunk
            is a list of (N, N) numpy adjacency matrices and intervened_chunk is
            the aligned list of per-graph intervened indices (int or None).

    Returns:
        list[tuple[np.ndarray, int]]: (order, n_broken) for each graph in the chunk.
    """
    chunk, break_cycles_by, intervened_chunk = payload
    fn = XLNetGRNTransformer.kahn_pseudo_topological_sort
    return [fn(a, break_cycles_by=break_cycles_by, intervened=iv)
            for a, iv in zip(chunk, intervened_chunk)]


def topological_sort_ranks(mask, intervened=None):
    """
    Vectorised, fully on-device (pseudo-)topological permutation ranks, shared by
    XLNetGRNTransformer and FullGRNTransformer when top_sort is enabled.

    A topological order is equivalent to node depth = longest path from a source,
    computed by N-1 rounds of batched parallel relaxation:

        depth[i] = max over parents j of depth[j] + 1   (0 if no parents)

    Every round is a single batched (B, N, N) masked-max over the whole batch, so
    there is no host transfer and no Python per-graph loop. Parents always get a
    strictly smaller depth than their children, so the derived ranks place parents
    before children exactly as a topological sort would; cyclic graphs saturate at
    depth N-1, yielding a stable pseudo-order.

    Args:
        mask (Tensor): (B, N, N) or (N, N) adjacency; mask[b, i, j] = 1 means
            query i attends key j, i.e. j is a parent of i.
        intervened (Tensor | None): (B,) intervened node indices. Their incoming
            edges are severed (do(x) cuts parents) and they are forced first,
            matching _sample_permutation.

    Returns:
        ranks (Tensor): (B, N) long tensor, rank 0 = first, on mask.device.
    """
    device = mask.device
    M = mask.bool()
    if M.dim() == 2:
        M = M.unsqueeze(0)
    B, N = M.shape[0], M.shape[1]

    # Drop self-loops; mask[b, i, j] = parents of i along row i.
    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
    M = M & ~eye

    # Perfect intervention severs incoming edges -> intervened nodes are sources.
    if intervened is not None:
        M = M.clone()
        M[torch.arange(B, device=device), intervened, :] = False

    # Longest-path depth via N-1 rounds of batched parallel relaxation.
    zero = torch.zeros((), device=device)
    depth = torch.zeros(B, N, device=device)
    for _ in range(max(N - 1, 1)):
        # cand[b, i, j] = depth[b, j] + 1 if j is a parent of i, else 0
        cand = torch.where(M, depth.unsqueeze(1) + 1.0, zero)
        depth = cand.amax(dim=2)

    # Force intervened nodes strictly first (below depth-0 sources).
    if intervened is not None:
        depth[torch.arange(B, device=device), intervened] = -1.0

    # Depth -> distinct ranks (ties broken arbitrarily); parents < children kept.
    # Double argsort matches _sample_permutation's rank construction, all on-device.
    return torch.argsort(torch.argsort(depth, dim=-1), dim=-1)


class MultiStreamAttention(nn.Module):
    """ Custom attention module that utilizes separate embeddings for value embeddings e.g. self-attention
    attends to masked value while non-self attention attends to observed value embeddings. Attention 
    score calculation are shared across two streams. """

    def __init__(self, d_model, n_heads, use_sigmoid=False, use_dual_stream=False, sigmoid_logn_bias=False,
                 qk_norm=False):
        """
        Initializes the MultiStreamAttention module.

        Args:
            d_model (int): Total embedding dimension.
            n_heads (int): Number of attention heads.
            use_sigmoid (bool): Whether to use independent sigmoid activations for each edge (instead of softmax). Default: False.
            use_dual_stream (bool): Whether to use separate value streams for masked vs unmasked nodes. Default: False.
            sigmoid_logn_bias (bool): Only with use_sigmoid. Shift the pre-sigmoid scores by -log(N), N = number
                of keys (scores.shape[-1]), so the unnormalized attention weights sum to ~1 per row at init (as
                softmax's do) instead of ~N/2. Without it the attention output scales with N, which slows sigmoid
                training sharply on large graphs. A constant (no parameters), so state_dicts are unchanged, but a
                checkpoint must be loaded with the same setting it was trained with. Masked (-inf) scores stay
                -inf and still get weight 0. Default: False.
            qk_norm (bool): Only with use_sigmoid. LayerNorm over the head dimension of the queries and keys before
                the dot product ("QK norm", Dehghani et al. 2023; a stabilizer recommended for sigmoid attention in
                Ramapuram et al. 2024, arXiv:2409.04431). Adds learnable parameters (q_norm.*, k_norm.*, shared
                across heads), so a checkpoint must be loaded with the same setting it was trained with. Default: False.
        """
        super().__init__()
        self.n_heads = n_heads
        assert d_model % n_heads == 0, "embedding dimension of model must be divisible by n_heads"
        if sigmoid_logn_bias and not use_sigmoid:
            raise ValueError("sigmoid_logn_bias=True requires use_sigmoid=True (it only shifts the sigmoid scores).")
        self.d_k = d_model // n_heads
        self.d_model = d_model
        self.use_sigmoid = use_sigmoid
        self.sigmoid_logn_bias = sigmoid_logn_bias
        if qk_norm and not use_sigmoid:
            raise ValueError("qk_norm=True requires use_sigmoid=True (QK norm is only implemented for sigmoid attention).")
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = nn.LayerNorm(self.d_k)
            self.k_norm = nn.LayerNorm(self.d_k)
        self.use_dual_stream = use_dual_stream

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v_1 = nn.Linear(d_model, d_model)
        if use_dual_stream:
            self.W_v_2 = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def norm_q(self, Q):
        """QK norm on per-head queries (..., d_k); identity when qk_norm is off. Also used by edge_sensitivity.py,
        which recomputes the attention scores by hand and must apply the identical transform."""
        return self.q_norm(Q) if self.qk_norm else Q

    def norm_k(self, K):
        return self.k_norm(K) if self.qk_norm else K

    def forward(self, query, key, value_stream_one, value_stream_two=None,
                attn_mask=None, intervened=None, stream_one_mask=None, key_pos=None):
        """
        Forward pass for the MultiStreamAttention module.

        Args:
            query (Tensor): Query embeddings of shape (B, N, d_model). Should be position-only (never contains node values).
            key (Tensor): Key embeddings of shape (B, N, d_model).
            value_stream_one (Tensor): Value embeddings for stream one of shape (B, N, d_model).
            value_stream_two (Tensor): Value embeddings for stream two of shape (B, N, d_model).
            attn_mask (Tensor, optional): Attention mask of shape (N, N) where True indicates no attention. Default: None.
            intervened (Tensor, optional): Tensor of shape (B,) with indices of intervened nodes. Default: None.
            stream_one_mask (Tensor, optional): Boolean tensor of shape (N, N) where True indicates attn that should use value_stream_one. Default: None (if None, all nodes use value_stream_one).
            key_pos (Tensor, optional): Position-only key embeddings for diagonal positions. Shape (B, N, d_model). Default: None."""

        B, N, D = query.shape

        # project query, key, and value streams to multi-head format
        Q = self.norm_q(self.W_q(query).view(B, N, self.n_heads, self.d_k).transpose(1, 2))
        K = self.norm_k(self.W_k(key  ).view(B, N, self.n_heads, self.d_k).transpose(1, 2))
        V_one = self.W_v_1(value_stream_one).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        if value_stream_two is not None:
            V_two = self.W_v_2(value_stream_two).view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        # calculate attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)

        # if key_pos provided, replace diagonal scores with position-only key scores
        if key_pos is not None:
            K_pos = self.norm_k(self.W_k(key_pos).view(B, N, self.n_heads, self.d_k).transpose(1, 2))
            scores_pos = torch.matmul(Q, K_pos.transpose(-2, -1)) / (self.d_k ** 0.5)
            # Replace diagonal (i==j) with position-only scores
            eye = torch.eye(N, dtype=torch.bool, device=scores.device)
            scores = scores * (~eye).unsqueeze(0).unsqueeze(0) + scores_pos * eye.unsqueeze(0).unsqueeze(0)

        # apply attention mask to remove non-edges from attn
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 3:
                attn_mask = attn_mask.unsqueeze(1)
            else:
                raise ValueError("attn_mask must be 2D or 3D")
            scores = scores.masked_fill(attn_mask, float('-inf'))

        # apply intervention mask to prevent attention from intervened nodes (assumed perfect intervention)
        if intervened is not None:
            is_intervened = torch.zeros(B, N, dtype=torch.bool, device=query.device)
            is_intervened[torch.arange(B, device=query.device), intervened] = True
            intervention_mask = is_intervened[:, None, :, None] & ~is_intervened[:, None, None, :]
            scores = scores.masked_fill(intervention_mask, float('-inf'))

        # normalize scores to get attention weights
        if self.use_sigmoid:
            # Each edge scored independently — no competition between edges
            if self.sigmoid_logn_bias:
                # -inf (masked) stays -inf -> weight 0; only the finite scores shift
                scores = scores - math.log(scores.shape[-1])
            weights = torch.sigmoid(scores)
        else:
            # Standard softmax — edges compete, sums to 1 per row
            weights = torch.softmax(scores, dim=-1)

            # Patch NaN for fully-masked rows (all -inf) that softmax turns into nan
            if intervened is not None:
                with torch.no_grad():
                    one_hot = (is_intervened[:, None, :, None] & is_intervened[:, None, None, :]).float()
                weights = torch.where(is_intervened[:, None, :, None].expand_as(weights), one_hot, weights)

        # multiple streams of attention
        if value_stream_two is not None and stream_one_mask is not None:
            assert self.use_dual_stream, "use_dual_stream must be True to use multiple value streams"
            weights_one = weights * stream_one_mask.unsqueeze(0).unsqueeze(1)
            weights_two = weights * (~stream_one_mask).unsqueeze(0).unsqueeze(1)
            out_stream_one = torch.matmul(weights_one, V_one).transpose(1, 2).contiguous().view(B, N, D)
            out_stream_two = torch.matmul(weights_two, V_two).transpose(1, 2).contiguous().view(B, N, D)
            out = out_stream_one + out_stream_two  

        # single stream of attention
        else:
            out = torch.matmul(weights, V_one).transpose(1, 2).contiguous().view(B, N, D)
        
        return self.W_o(out), weights
    

class TwoStreamAttention(nn.Module):
    """
    XLNet-style two-stream self-attention.

    Two representations are maintained in parallel and updated together:

      Content stream h — attends to all positions including self (diagonal open).
                         Carries the full observed signal; used as K and V source
                         for both streams so the query stream can draw on all context.

      Query   stream g — attends to all positions EXCEPT self (diagonal blocked).
                         Initialized with position only (no observed value), so the
                         final g_j representation for masked node j never sees x_j
                         directly — preventing self-content leakage during prediction.

    Projection weights W_q, W_k, W_v, W_o are shared between both streams (XLNet design).
    K and V are always computed from h; only Q differs between the two streams.
    """

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_k = d_model // n_heads
        self.d_model = d_model

        # Shared projections (same weights for both streams)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, h, g, attn_mask_h=None, attn_mask_g=None):
        """
        Args:
            h           (Tensor): Content stream, shape (B, N, D).
            g           (Tensor): Query stream, shape (B, N, D).
            attn_mask_h (Tensor): Additive mask for content stream (B * n_heads, N, N);
                                  0 = allow, -inf = block. Diagonal should be 0 (self open).
            attn_mask_g (Tensor): Additive mask for query stream (B * n_heads, N, N).
                                  With permutation sampling the diagonal is already -inf
                                  via q_perm; the explicit block below is a safety net.
        Returns:
            h_out (Tensor): Updated content stream, shape (B, N, D).
            g_out (Tensor): Updated query stream, shape (B, N, D).
        """
        B, N, D = h.shape

        # K and V from content stream only (shared by both streams)
        K = self.W_k(h).view(B, N, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, N, d_k)
        V = self.W_v(h).view(B, N, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, N, d_k)

        def to_4d(mask):
            if mask is not None:
                return mask.view(B, self.n_heads, N, N)
            return torch.zeros(B, self.n_heads, N, N, device=h.device, dtype=h.dtype)

        # --- Content stream: Q from h, diagonal open (self-content visible) ---
        Q_h = self.W_q(h).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        scores_h = torch.matmul(Q_h, K.transpose(-2, -1)) / (self.d_k ** 0.5) + to_4d(attn_mask_h)
        weights_h = torch.softmax(scores_h, dim=-1)
        h_out = self.W_o(torch.matmul(weights_h, V).transpose(1, 2).contiguous().view(B, N, D))

        # --- Query stream: multi-stream self-attention ---
        # Off-diagonal entries attend to the CONTENT stream (K/V from h, i.e. other
        # nodes' observed values); the diagonal (self-attention) attends to the QUERY
        # stream (K_g/V_g from g, which is position-only), so a node may attend to
        # itself without ever seeing its own observed value (no leakage).
        Q_g = self.W_q(g).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        K_g = self.W_k(g).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        V_g = self.W_v(g).view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        eye = torch.eye(N, dtype=torch.bool, device=h.device).view(1, 1, N, N)
        am_g = to_4d(attn_mask_g).masked_fill(eye, 0.0)  # open the diagonal; self handled below
        scores_off  = torch.matmul(Q_g, K.transpose(-2, -1))   / (self.d_k ** 0.5) + am_g  # content keys
        scores_self = torch.matmul(Q_g, K_g.transpose(-2, -1)) / (self.d_k ** 0.5)         # query keys
        scores_g = torch.where(eye, scores_self, scores_off)   # diagonal: query stream; off-diag: content

        # The diagonal (self) score always comes from scores_self (unmasked), so no row
        # is ever fully -inf -> softmax is always well-defined and cannot NaN.
        weights_g = torch.softmax(scores_g, dim=-1)

        # dual value stream: off-diagonal from content V, diagonal (self) from query V_g
        out = torch.matmul(weights_g * (~eye), V) + torch.matmul(weights_g * eye, V_g)
        g_out = self.W_o(out.transpose(1, 2).contiguous().view(B, N, D))

        return h_out, g_out
    
class FullGRNTransformer(nn.Module):

    def __init__(self, num_nodes, hidden_dim, output_dim, num_heads, num_layers, ff_depth=2, lambda_sparse=0.0,
                 no_obs_attn=False, sigmoid_attn=False, n_contexts=0, top_sort=False, full_attention=False,
                 device=torch.device('cuda'), dtype=torch.float32, sigmoid_logn_bias=False, sigmoid_qk_norm=False,
                 pre_ln=False):
        """
        Initialize the GRN Transformer model.

        Args:
            num_nodes       (int):    Number of graph nodes (genes).
            hidden_dim      (int):    Internal transformer embedding dimension.
            output_dim      (int):    Output dimension per node (2 for mean + log_var).
            num_heads       (int):    Number of attention heads in each transformer encoder layer.
            num_layers      (int):    Number of stacked transformer encoder layers.
            ff_depth        (int):    Number of linear layers in each FFN sublayer. Default: 2.
            lambda_sparse   (float):  L1-style sparsity penalty on the graph edges. Default: 0.00.
            no_obs_attn     (bool):   For attention calculation, remove observation from key, query calculation i.e.
                                      only utilize positional / context embeddings in graph attention calculations
                                      (only when attention mask is applied). Default: False.
            sigmoid_attn    (bool):   Whether to use independent sigmoid activations for each edge (instead of softmax). Default: False.
            sigmoid_logn_bias (bool): Only with sigmoid_attn. Shift the pre-sigmoid attention scores by -log(N) so the
                                      unnormalized weights sum to ~1 per row at init (see MultiStreamAttention).
                                      Default: False.
            sigmoid_qk_norm (bool):   Only with sigmoid_attn. LayerNorm on the per-head queries and keys (see
                                      MultiStreamAttention). Default: False.
            pre_ln          (bool):   Pre-LN block instead of the default post-LN one. Each sublayer reads a
                                      LayerNorm'd input and the residual stream stays raw:
                                        x = x + attn(LN1(streams));  x = x + ff(LN2(x));  out = proj(LN_f(x))
                                      (all three attention streams h_pos / h / h_masked share LN1). Adds a final
                                      LayerNorm (final_norm.*), so a checkpoint must be loaded with the same
                                      setting it was trained with. Not supported by edge_sensitivity.py (the
                                      gradient_approx / exact_theta Phase-2 estimators). Default: False.
            n_contexts      (int):    Number of exogenous contexts. If > 0, a learnable context embedding is added
                                      as an extra node to which all gene nodes can always attend. Default: 0.
            top_sort        (bool):   If True, a (pseudo-)topological-sort permutation mask of each sampled
                                      graph is combined with the adjacency attention mask, so a node may only
                                      attend to keys that precede it in the causal order (parents before
                                      children). Diagonal stays open. Default: False.
            full_attention  (bool):   If True, the model is a vanilla (graph-free) transformer: the adjacency
                                      `mask` and any topological-sort ordering are ignored so every node may
                                      attend to every other node (full attention). Self-value leakage is still
                                      prevented by the dual value stream. Used by model_type='transformer'.
                                      Default: False.
            device          (device): Target device (e.g. 'cuda', 'cpu'). Default: None (CPU).
            dtype           (dtype):  Target floating-point dtype (e.g. torch.float32). Default: None (torch.float32).
        """
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.lambda_sparse = lambda_sparse
        self.no_obs_attn = no_obs_attn
        self.n_contexts = n_contexts
        self.top_sort = top_sort
        self.full_attention = full_attention
        self.pre_ln = pre_ln

        # Embed inputs and position separately
        self.value_mlp = self.create_value_MLP(output_dim=hidden_dim)
        self.pos_emb = nn.Embedding(num_embeddings=num_nodes, embedding_dim=hidden_dim)
        self.mask_emb = nn.Parameter(torch.randn(hidden_dim))
        if n_contexts > 0:
            self.context_emb = nn.Embedding(n_contexts, hidden_dim)

        # Create transformer layers
        self.attn_layers  = nn.ModuleList([MultiStreamAttention(hidden_dim, num_heads, sigmoid_attn, True,
                                                                  sigmoid_logn_bias=sigmoid_logn_bias,
                                                                  qk_norm=sigmoid_qk_norm)
                                           for _ in range(num_layers)])
        self.norm1_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.ff_layers    = nn.ModuleList([self._build_ff(hidden_dim, ff_depth) for _ in range(num_layers)])
        self.norm2_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        if pre_ln:
            self.final_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)

        self.to(device=device, dtype=dtype)

    @staticmethod
    def _build_ff(hidden_dim, depth):
        assert depth >= 1, "ff_depth must be at least 1"
        layers = []
        for i in range(depth):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            if i < depth - 1:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def create_value_MLP(self, output_dim, hidden_dim = 32):
        """ Small 3 layer MLP to embed the observed values at each node."""
        return nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x, mask=None, intervened=None, bert_mask=None, context=None, top_sort=False,
                input_mask=None):
        """
        ENCO-compatible forward pass.

        Args:s
            x         (Tensor): Continuous input of shape (batch_size, num_vars).
            mask      (Tensor): Sampled adjacency matrix of shape (batch_size, num_vars, num_vars)
                                or (num_vars, num_vars), where 1 = attention allowed, 0 = blocked.
            intervened(Tensor): Optional shape (batch_size,) with indices of intervened nodes.
            bert_mask (Tensor): Accepted for API compatibility; not used by this model.
            input_mask(Tensor): Optional shape (batch_size, num_vars) bool, True = hide this node's value from
                                every node: its value embedding is replaced by mask_emb, so it enters attention
                                exactly like the self-masked stream h_masked ("node j, value unknown"). Set
                                from a data-provided mask (e.g. generate_obs_data.py), matching bert_mask.
            context   (Tensor): Optional shape (batch_size,) with 0-indexed context IDs.
                                When provided and n_contexts > 0, a context embedding is broadcast
                                across all nodes and added to the key stream h so that attention
                                weights become context-dependent.
            top_sort  (bool):   Override for self.top_sort. When effective, a topological-sort
                                permutation mask of the sampled graph is combined with the adjacency
                                attention mask (a node attends only to keys earlier in the causal order).

        Returns:
            Tensor: Output tensor of shape (B, N, output_dim).
        """
        x = x.to(dtype=self.dtype, device=self.device)

        # embed values and positions
        x_emb = self.value_mlp(x.unsqueeze(-1))                               # (B, N, D)
        if input_mask is not None:
            x_emb = torch.where(input_mask.to(x_emb.device).bool()[..., None], self.mask_emb.to(x_emb.dtype), x_emb)
        pos_emb = self.pos_emb(torch.arange(self.num_nodes, device=x.device)) # (N, D)
        h_pos = pos_emb.repeat(x.size(0), 1, 1)                               # (B, N, D)
        h = h_pos + x_emb                                                      # (B, N, D)
        h_masked = h_pos + self.mask_emb.unsqueeze(0).unsqueeze(0)            # (B, N, D)

        # inject context into key stream: broadcast (B, D) → (B, 1, D) over all N nodes
        if context is not None and self.n_contexts > 0:
            ctx_emb = self.context_emb(context.to(self.device)).unsqueeze(1)  # (B, 1, D)
            h = h + ctx_emb
            h_masked = h_masked + ctx_emb

        # create boolean attn mask where True = block. When full_attention is set the model
        # is a graph-free vanilla transformer: the adjacency `mask` (the learnable causal
        # mask) is ignored so every node may attend to every other node.
        if self.full_attention:
            attn_mask = None
        else:
            attn_mask = ~mask.bool() if mask is not None else None
            attn_mask = attn_mask.masked_fill(torch.eye(self.num_nodes, dtype=torch.bool, device=attn_mask.device), False) if attn_mask is not None else None

        # topological-sort permutation: block keys that come later in the causal order than
        # the query (parents before children), then OR into the adjacency mask. Diagonal stays
        # open (rank_j == rank_i is not blocked). Uses the same on-device sort as XLNet.
        # Skipped entirely under full_attention (no graph / no causal order).
        if not self.full_attention and (self.top_sort or top_sort) and mask is not None:
            adj = mask if mask.dim() == 3 else mask.unsqueeze(0).expand(x.size(0), -1, -1)
            ranks = topological_sort_ranks(adj, intervened=intervened)          # (B, N)
            later = ranks.unsqueeze(1) > ranks.unsqueeze(2)                      # [b,i,j]: key j after query i
            attn_mask = later if attn_mask is None else (attn_mask | later)

        # create stream one mask i.e use h for non self-attention
        stream_one_mask = ~torch.eye(self.num_nodes, dtype=torch.bool, device=x.device)

        # calling attention by applying stacked transformer layers
        x_out = h_pos
        for i, (attn, norm1, ff, norm2) in enumerate(
            zip(self.attn_layers, self.norm1_layers, self.ff_layers, self.norm2_layers)):

            if i == 0:
                if self.no_obs_attn:
                    key = h_pos + ctx_emb if context is not None and self.n_contexts > 0 else h_pos
                    key_pos = None
                else:
                    key = h 
                    key_pos = h_pos + ctx_emb if context is not None and self.n_contexts > 0 else h_pos

                query = h_pos + ctx_emb if context is not None and self.n_contexts > 0 else h_pos
                if self.pre_ln:
                    attn_out, _ = attn(norm1(query), norm1(key), norm1(h), norm1(h_masked), attn_mask=attn_mask,
                                       intervened=intervened, stream_one_mask=stream_one_mask,
                                       key_pos=norm1(key_pos) if key_pos is not None else None)
                    x_out = x_out + attn_out
                    x_out = x_out + ff(norm2(x_out))
                else:
                    attn_out, _ = attn(query, key, h, h_masked, attn_mask=attn_mask,
                                       intervened=intervened, stream_one_mask=stream_one_mask,
                                       key_pos=key_pos)
                    x_out = norm1(x_out + attn_out)
                    x_out = norm2(x_out + ff(x_out))

            else:
                if self.no_obs_attn:
                    key = h_pos
                    key_pos = None
                else:
                    key = x_out
                    key_pos = h_pos

                query = h_pos
                if self.pre_ln:
                    attn_out, _ = attn(norm1(query), norm1(key), norm1(x_out), attn_mask=attn_mask,
                                       intervened=intervened,
                                       key_pos=norm1(key_pos) if key_pos is not None else None)
                    x_out = x_out + attn_out
                    x_out = x_out + ff(norm2(x_out))
                else:
                    attn_out, _ = attn(query, key, x_out, attn_mask=attn_mask,
                                       intervened=intervened, key_pos=key_pos)
                    x_out = norm1(x_out + attn_out)
                    x_out = norm2(x_out + ff(x_out))

        if self.pre_ln:
            x_out = self.final_norm(x_out)
        out = self.output_proj(x_out)
        return out
    
    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype
    

class BERTTransformer(nn.Module):

    def __init__(self, num_nodes, hidden_dim, output_dim, num_heads, num_layers,
                 lambda_sparse=0.0, no_obs_attn=False, device=torch.device('cuda'), dtype=torch.float32):
        """
        Initialize the BERT GRN Transformer model. Uses nn.TransformerEncoder with a
        per-sample additive attention mask (adjacency + intervention) built by
        _build_attn_mask and passed via the mask= argument at each forward call.

        Args:
            num_nodes       (int):    Number of graph nodes (genes).
            hidden_dim      (int):    Internal transformer embedding dimension.
            output_dim      (int):    Output dimension per node (2 for mean + log_var).
            num_heads       (int):    Number of attention heads in each transformer encoder layer.
            num_layers      (int):    Number of stacked transformer encoder layers.
            lambda_sparse   (float):  L1-style sparsity penalty on the graph edges. Default: 0.00.
            no_obs_attn     (bool):   Use position-only embeddings for key/query in attention.
                                      Values still contain observed data. Default: False.
            device          (device): Target device (e.g. 'cuda', 'cpu'). Default: cuda.
            dtype           (dtype):  Target floating-point dtype (e.g. torch.float32). Default: torch.float32.
        """
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.lambda_sparse = lambda_sparse
        self.num_heads = num_heads
        self.no_obs_attn = no_obs_attn

        # Embed inputs and position separately
        self.value_mlp = self.create_value_MLP(output_dim=hidden_dim)
        self.pos_emb = nn.Embedding(num_embeddings=num_nodes, embedding_dim=hidden_dim)
        self.mask_emb = nn.Parameter(torch.randn(hidden_dim))

        # nn.TransformerEncoder with per-sample mask injection.
        # mask= in TransformerEncoder.forward is passed straight through as attn_mask to each
        # layer's nn.MultiheadAttention, which accepts (B * num_heads, N, N) for per-sample masks.
        if no_obs_attn:
            # Use custom layers to separate key/query from value
            self.attn_layers = nn.ModuleList([nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True) for _ in range(num_layers)])
            self.norm1_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
            self.ff_layers = nn.ModuleList([nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(num_layers)])
            self.norm2_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        else:
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads,
                                           dim_feedforward=hidden_dim, dropout = 0.0, batch_first=True),
                num_layers=num_layers
            )

        self.output_proj = nn.Linear(hidden_dim, output_dim)

        self.to(device=device, dtype=dtype)

    def create_value_MLP(self, output_dim, hidden_dim=32):
        """ Small 3 layer MLP to embed the observed values at each node."""
        return nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )

    def _build_attn_mask(self, x, mask, intervened):
        """
        Build a combined additive float mask of shape (B * num_heads, N, N) for
        nn.MultiheadAttention. Merges two sources of blocking (0.0 = allow, -inf = block):

          adjacency mask  — absent edges are blocked; diagonal always unblocked.
          intervention mask — intervened node (as query) cannot attend to any
                              non-intervened node (as key), matching CustomAttention's
                              perfect-intervention semantics exactly.

        The intervened node's self-attention entry is never blocked, so no softmax NaN
        can arise from a fully-masked row.
        """
        B, N = x.shape[0], self.num_nodes
        device, dtype = x.device, x.dtype

        combined = torch.zeros(B, N, N, device=device, dtype=dtype)

        if mask is not None:
            adj = mask.bool()
            if adj.dim() == 2:
                adj = adj.unsqueeze(0).expand(B, -1, -1)
            diag = torch.eye(N, dtype=torch.bool, device=device)
            blocked = (~adj) & ~diag.unsqueeze(0)           # absent edges; diagonal kept open
            combined = combined.masked_fill(blocked, float('-inf'))

        if intervened is not None:
            is_intervened = torch.zeros(B, N, dtype=torch.bool, device=device)
            is_intervened[torch.arange(B, device=device), intervened] = True
            # intervention_mask[b, i, j] = True when query i is intervened AND key j is not.
            # Mirrors: is_intervened[:, None, :, None] & ~is_intervened[:, None, None, :]
            # used in CustomAttention, rewritten for (B, N_query, N_key) layout.
            intervention_mask = is_intervened[:, :, None] & ~is_intervened[:, None, :]
            combined = combined.masked_fill(intervention_mask, float('-inf'))

        # nn.MultiheadAttention requires (B * num_heads, N, N) for per-sample masks.
        return combined.unsqueeze(1).expand(-1, self.num_heads, -1, -1).reshape(B * self.num_heads, N, N)

    def forward(self, x, mask=None, intervened=None, bert_mask=None):
        """
        ENCO-compatible forward pass.

        Args:
            x         (Tensor): Continuous input of shape (batch_size, num_vars).
            mask      (Tensor): Sampled adjacency matrix of shape (batch_size, num_vars, num_vars)
                                or (num_vars, num_vars), where 1 = attention allowed, 0 = blocked.
            intervened(Tensor): Optional shape (batch_size,) with indices of intervened nodes.
            bert_mask (Tensor): Optional shape (batch_size, num_vars) boolean tensor where
                                True indicates node is masked for BERT-style prediction.

        Returns:
            Tensor: Output tensor of shape (B, N, output_dim).
        """
        x = x.to(dtype=self.dtype, device=self.device)
        B = x.shape[0]

        # Embed values and positions
        x_emb = self.value_mlp(x.unsqueeze(-1))                                # (B, N, D)
        pos_emb = self.pos_emb(torch.arange(self.num_nodes, device=x.device))  # (N, D)

        if bert_mask is not None:
            x_emb = x_emb.clone()
            x_emb[bert_mask] = self.mask_emb  # Replace with mask token

        h = pos_emb.unsqueeze(0).expand(B, -1, -1) + x_emb                    # (B, N, D)

        attn_mask = self._build_attn_mask(x, mask, intervened)                 # (B * num_heads, N, N)

        if self.no_obs_attn:
            # Use position-only embeddings for key/query, but full embeddings for value
            h_pos = pos_emb.unsqueeze(0).expand(B, -1, -1)  # (B, N, D)
            x_out = h_pos
            attn_mask_reshaped = attn_mask.view(B, self.num_heads, self.num_nodes, self.num_nodes)

            for attn, norm1, ff, norm2 in zip(self.attn_layers, self.norm1_layers, self.ff_layers, self.norm2_layers):
                # Attention with position-only key/query but value from h (position + observed/masked)
                attn_out, _ = attn(h_pos, h_pos, h, attn_mask=attn_mask_reshaped.view(-1, self.num_nodes, self.num_nodes))
                x_out = norm1(x_out + attn_out)
                x_out = norm2(x_out + ff(x_out))
                h = x_out  # Update value stream for next layer
        else:
            x_out = self.transformer(h, mask=attn_mask)                         # (B, N, D)

        return self.output_proj(x_out)                                          # (B, N, output_dim)

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype


class XLNetGRNTransformer(nn.Module):
    """
    XLNet-style two-stream GRN Transformer for ENCO causal discovery.

    Maintains a content stream (h) and a query stream (g) through each layer:

      h  — full observed embedding (position + value); attends to self → rich context.
      g  — position-only embedding (no observed value); self-attention blocked → used
           for predicting masked nodes without leaking their own values.

    At the output, g is used for masked nodes and h for observed nodes, so the loss
    is naturally conditioned only on causal parents (via the adjacency mask) and never
    on the target node's own value.

    FFN weights are shared between h and g (XLNet design); LayerNorms are separate.
    Intervention masking follows the same logic as CustomAttention: the intervened
    node (as query) cannot attend to any non-intervened key in either stream.
    """

    def __init__(self, num_nodes, hidden_dim, output_dim, num_heads, num_layers,
                 lambda_sparse=0.0, top_sort=False, n_contexts=0,
                 device=torch.device('cuda'), dtype=torch.float32):
        """
        Args:
            num_nodes     (int):    Number of graph nodes (genes).
            hidden_dim    (int):    Internal transformer embedding dimension.
            output_dim    (int):    Output dimension per node (2 for mean + log_var).
            num_heads     (int):    Number of attention heads per layer.
            num_layers    (int):    Number of stacked two-stream layers.
            lambda_sparse (float):  L1-style sparsity penalty (unused in forward; stored for callers). Default: 0.0.
            top_sort      (bool):   If True, the XLNet permutation for each sample is derived from a
                                    (pseudo-)topological sort of that sample's sampled graph (parents
                                    before children) instead of a uniformly random permutation. This
                                    makes the autoregressive factorisation follow the causal order, so
                                    every node is predicted from its ancestors. Falls back to a random
                                    permutation when no graph mask is supplied. Default: False.
            n_contexts    (int):    Number of exogenous contexts. If > 0, a learnable context embedding
                                    is added to all streams at initialisation, making attention
                                    context-dependent. Default: 0.
            device        (device): Target device. Default: cuda.
            dtype         (dtype):  Target float dtype. Default: torch.float32.
        """
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.lambda_sparse = lambda_sparse
        self.num_heads = num_heads
        self.top_sort = top_sort
        self.n_contexts = n_contexts

        # Shared value embedder (same MLP as GRNTransformer / BERTGRNTransformer)
        self.value_mlp = self.create_value_MLP(output_dim=hidden_dim)
        self.pos_emb   = nn.Embedding(num_embeddings=num_nodes, embedding_dim=hidden_dim)
        if n_contexts > 0:
            self.context_emb = nn.Embedding(n_contexts, hidden_dim)
        # Learnable query-stream initializer: added to position embedding for every node
        self.query_emb = nn.Parameter(torch.randn(hidden_dim))

        # Two-stream attention layers with shared FFN (XLNet design), separate LayerNorms
        self.attn_layers   = nn.ModuleList([TwoStreamAttention(hidden_dim, num_heads) for _ in range(num_layers)])
        self.norm1h_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.norm1g_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.ff_layers     = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)) for _ in range(num_layers)])
        self.norm2h_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.norm2g_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.output_proj   = nn.Linear(hidden_dim, output_dim)

        self.to(device=device, dtype=dtype)

    def create_value_MLP(self, output_dim, hidden_dim=32):
        """ Small 3-layer MLP to embed the observed scalar value at each node."""
        return nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim)
        )

    @staticmethod
    def kahn_pseudo_topological_sort(adj, break_cycles_by="min_indegree", intervened=None):
        """
        Kahn's algorithm producing a *pseudo*-topological order that stays
        well-defined even when the graph contains cycles. The traversal itself
        is O(V + E): every node is dequeued exactly once and every edge is
        relaxed exactly once.

        A true topological order exists only for a DAG. With a cycle present,
        classic Kahn's stalls — the zero-in-degree frontier empties while nodes
        remain, each with in-degree > 0. To still return a *total* order over
        all V nodes, whenever the frontier empties early we force-emit one
        remaining node (breaking the cheapest cycle edge), then resume Kahn's.
        Each node is emitted exactly once, so `order` is always a permutation of
        [0, N).

        Memory: a single CSR-style successor array (`succ` + `off`) is built
        once and reused; no per-node Python lists, no dict, no per-step
        allocation inside the loop. In-degrees live in one preallocated int64
        array that is mutated in place.

        Args:
            adj (np.ndarray | torch.Tensor): (N, N) adjacency where adj[i, j] != 0
                is a directed edge i -> j (so node j gains one in-edge). bool /
                int / float dtypes are all accepted; self-loops are ignored.
            break_cycles_by (str):
                "min_indegree" (default) — when stalled, force-emit the remaining
                    node closest to being a source (fewest unsatisfied parents),
                    which minimises the number of violated ("back") edges. Each
                    break costs an O(V) scan, so total cost is O(V + E + B·V)
                    where B = number of cycle breaks (B = 0 for a DAG).
                "index" — force-emit the lowest-indexed remaining node via a
                    monotonic pointer. Strictly O(V + E) regardless of cycles,
                    at the cost of a less informative tie-break.
            intervened (int | iterable[int] | None): node(s) under perfect
                intervention. Each is emitted FIRST (before any natural source),
                mirroring `_sample_permutation`, which ranks intervened nodes
                ahead of all others so every other node can attend to them.
                Because a perfect intervention severs the node's incoming edges,
                emitting it first is consistent with a topological order of the
                post-intervention graph — so it is NOT counted as a cycle break.
                Multiple intervened nodes are emitted in the order given. None
                (default) reproduces the plain sort.

        Returns:
            order    (np.ndarray[int64], shape (N,)): pseudo-topological order.
            n_broken (int): number of cycle-break forced emissions (intervened
                     placements excluded). 0 iff the graph was a DAG, in which
                     case `order` is a genuine topological sort of the
                     (post-intervention) graph.
        """
        if not isinstance(adj, np.ndarray):
            adj = adj.detach().cpu().numpy()

        # Boolean view, self-loops stripped (a self-loop is never orderable and
        # would otherwise count as a permanent in-edge).
        A = adj != 0
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"adj must be a square (N, N) matrix, got shape {adj.shape}")
        np.fill_diagonal(A, False)
        N = A.shape[0]
        if N == 0:
            return np.empty(0, dtype=np.int64), 0

        # CSR successor structure: children of node i are succ[off[i]:off[i+1]].
        # np.nonzero returns (row, col) in row-major order, so column indices are
        # already grouped by source node — exactly the CSR layout we need.
        indeg = A.sum(axis=0).astype(np.int64)              # parents per node
        out_counts = A.sum(axis=1).astype(np.int64)         # children per node
        off = np.empty(N + 1, dtype=np.int64)
        off[0] = 0
        np.cumsum(out_counts, out=off[1:])
        succ = np.nonzero(A)[1].astype(np.int64)            # flat child array

        order = np.empty(N, dtype=np.int64)
        emitted = np.zeros(N, dtype=bool)
        pos = 0
        n_broken = 0
        ptr = 0  # monotonic pointer for "index" cycle-breaking

        # Intervened nodes go first (do(x)=v cuts their parents, so they have no
        # incoming dependency). Emit them up front and relax their out-edges so
        # children may surface as natural sources; not counted as cycle breaks.
        if intervened is not None:
            iv_list = [int(intervened)] if np.isscalar(intervened) else [int(v) for v in intervened]
            for node in iv_list:
                if not (0 <= node < N):
                    raise ValueError(f"intervened index {node} out of range [0, {N})")
                if emitted[node]:
                    continue  # duplicate intervened index
                emitted[node] = True
                order[pos] = node
                pos += 1
                for k in range(off[node], off[node + 1]):
                    j = succ[k]
                    if not emitted[j]:
                        indeg[j] -= 1

        # Seed frontier with all natural sources (in-degree 0) not already emitted.
        frontier = deque(int(v) for v in np.nonzero((indeg == 0) & ~emitted)[0])

        while pos < N:
            if not frontier:
                # Cycle detected: nothing is a source. Force-emit one node.
                if break_cycles_by == "min_indegree":
                    masked = np.where(emitted, np.iinfo(np.int64).max, indeg)
                    node = int(np.argmin(masked))
                else:  # "index": advance monotonic pointer to next live node
                    while emitted[ptr]:
                        ptr += 1
                    node = ptr
                n_broken += 1
            else:
                node = frontier.popleft()
                if emitted[node]:       # stale duplicate; skip in O(1)
                    continue

            emitted[node] = True
            order[pos] = node
            pos += 1

            # Relax out-edges; each edge is touched exactly once over the whole run.
            for k in range(off[node], off[node + 1]):
                j = succ[k]
                if emitted[j]:
                    continue
                indeg[j] -= 1
                if indeg[j] == 0:
                    frontier.append(int(j))

        return order, n_broken

    @classmethod
    def batch_pseudo_topological_sort(cls, adj_batch, n_jobs=None,
                                      break_cycles_by="min_indegree", backend="process",
                                      device=None, dtype=torch.long, return_breaks=False,
                                      intervened=None):
        """
        Pseudo-topological sort over a batch of independent graphs, parallelised
        across CPU cores, returned in the SAME format as `_sample_permutation`.

        Output format (matches `_sample_permutation`): a `(B, N)` torch tensor of
        ranks, where `ranks[b, i]` is the position of node `i` in sample `b`'s
        ordering (0 = first). This is the inverse of the per-graph `order` array
        from `kahn_pseudo_topological_sort` (`order[pos] = node`), obtained via
        `ranks = argsort(order)`. The tensor can be fed directly to
        `_build_perm_masks` exactly like a sampled permutation, so a graph's
        causal order can drive the XLNet permutation instead of a random one.

        Each (N, N) graph is independent, so the batch is embarrassingly parallel.
        Note on backends: Kahn's inner loop is pure-Python pointer chasing and
        holds the GIL, so *threads do not give real CPU parallelism* for the
        traversal — only the vectorised numpy setup overlaps. Genuine multi-core
        scaling therefore requires `backend="process"`, which is the default.

        Be aware of the cost model: for the small, sparse graphs typical here
        (tens of genes), a single graph sorts in microseconds, while spawning
        processes and pickling adjacency matrices costs milliseconds. Processes
        only win for large batches and/or large N — this method chunks the batch
        so the per-graph IPC cost is amortised, and falls back to serial for
        small batches where parallelism would be pure overhead. If these sorts
        sit on the training hot path, prefer `backend="serial"`.

        Args:
            adj_batch (np.ndarray | torch.Tensor | list): batch of graphs, shape
                (B, N, N), or any iterable of (N, N) adjacency matrices.
            n_jobs (int | None): worker count. None -> os.cpu_count().
            break_cycles_by (str): forwarded to kahn_pseudo_topological_sort.
            backend (str): "process" (default, true multi-core), "thread"
                (overlaps numpy setup only), or "serial" (no parallelism).
            device (torch.device | str | None): device for the returned tensor(s).
                None -> CPU (this is a classmethod with no bound module device).
            dtype (torch.dtype): integer dtype for the ranks tensor. Default long,
                matching `_sample_permutation`.
            return_breaks (bool): if True, also return a `(B,)` long tensor with
                the per-graph cycle-break count (0 = that graph was a DAG).
            intervened (Tensor | np.ndarray | iterable | None): per-graph
                intervened node index, shape (B,) — matching `_sample_permutation`
                and the model's `forward` signature. Each graph's intervened node
                is placed first in its order. None (default) for no intervention.

        Returns:
            ranks (Tensor, shape (B, N)): rank tensor, identical in format to
                `_sample_permutation`. If `return_breaks`, returns
                `(ranks, n_broken)` where `n_broken` is a `(B,)` long tensor.
        """
        import os

        # Normalise to a list of contiguous numpy matrices once, up front, so
        # workers receive plain arrays (cheap to pickle, no torch dependency).
        if isinstance(adj_batch, torch.Tensor):
            adj_batch = adj_batch.detach().cpu().numpy()
        if isinstance(adj_batch, np.ndarray):
            if adj_batch.ndim == 2:
                adj_batch = adj_batch[None]
            graphs = [np.ascontiguousarray(adj_batch[i]) for i in range(adj_batch.shape[0])]
        else:
            graphs = [g if isinstance(g, np.ndarray) else np.asarray(g) for g in adj_batch]

        B = len(graphs)
        if B == 0:
            empty = torch.empty(0, 0, dtype=dtype, device=device)
            return (empty, torch.empty(0, dtype=torch.long, device=device)) if return_breaks else empty

        # Normalise intervened to a per-graph python list of length B (int or None).
        if intervened is None:
            iv = [None] * B
        else:
            if isinstance(intervened, torch.Tensor):
                intervened = intervened.detach().cpu().tolist()
            elif isinstance(intervened, np.ndarray):
                intervened = intervened.tolist()
            iv = [int(v) for v in intervened]
            if len(iv) != B:
                raise ValueError(f"intervened length {len(iv)} does not match batch size {B}")

        n_jobs = n_jobs or os.cpu_count() or 1
        n_jobs = max(1, min(n_jobs, B))

        # Small batches: parallel overhead dwarfs the work — just run serially.
        if backend == "serial" or n_jobs == 1 or B < 64:
            results = [cls.kahn_pseudo_topological_sort(g, break_cycles_by=break_cycles_by, intervened=v)
                       for g, v in zip(graphs, iv)]
        else:
            # Contiguous chunks so IPC / GIL hand-off is paid once per worker, not per graph.
            chunk_size = (B + n_jobs - 1) // n_jobs
            chunks, iv_chunks, start = [], [], 0
            while start < B:
                chunks.append(graphs[start:start + chunk_size])
                iv_chunks.append(iv[start:start + chunk_size])
                start += chunk_size

            if backend == "thread":
                from concurrent.futures import ThreadPoolExecutor as Pool
            elif backend == "process":
                from concurrent.futures import ProcessPoolExecutor as Pool
            else:
                raise ValueError(f"backend must be 'process', 'thread', or 'serial', got {backend!r}")

            results = []
            with Pool(max_workers=n_jobs) as pool:
                for chunk_result in pool.map(_kahn_chunk_worker,
                                             [(c, break_cycles_by, ic) for c, ic in zip(chunks, iv_chunks)]):
                    results.extend(chunk_result)

        # order[b, pos] = node  ->  ranks[b, node] = pos  (inverse permutation).
        orders = np.stack([order for order, _ in results])      # (B, N)
        ranks = np.argsort(orders, axis=1)                       # (B, N)
        ranks = torch.as_tensor(ranks, dtype=dtype, device=device)

        if return_breaks:
            n_broken = torch.as_tensor([nb for _, nb in results], dtype=torch.long, device=device)
            return ranks, n_broken
        return ranks

    def _build_attn_mask(self, x, mask, intervened):
        """
        Build adjacency + intervention additive mask of shape (B, N, N).
        0 = allow, -inf = block. Diagonal is always 0 (kept open for content stream;
        the query-stream permutation mask will block it via q_perm >= condition).

        Sources of blocking:
          adjacency    — absent edges blocked; diagonal unblocked.
          intervention — intervened node (query) cannot attend to non-intervened keys.
        """
        B, N = x.shape[0], self.num_nodes
        device, dtype = x.device, x.dtype

        combined = torch.zeros(B, N, N, device=device, dtype=dtype)

        # attn mask: blocks abset edges; diagonal always open for self-attn
        if mask is not None:
            adj = mask.bool()
            if adj.dim() == 2:
                adj = adj.unsqueeze(0).expand(B, -1, -1)
            diag = torch.eye(N, dtype=torch.bool, device=device)
            blocked = (~adj) & ~diag.unsqueeze(0)
            combined = combined.masked_fill(blocked, float('-inf'))

        # intervention mask: blocks attn from intervened node, assumed perfect int
        if intervened is not None:
            is_intervened = torch.zeros(B, N, dtype=torch.bool, device=device)
            is_intervened[torch.arange(B, device=device), intervened] = True
            intervention_mask = is_intervened[:, :, None] & ~is_intervened[:, None, :]
            combined = combined.masked_fill(intervention_mask, float('-inf'))

        return combined  # (B, N, N)

    def _expand_to_heads(self, combined):
        """(B, N, N) → (B * num_heads, N, N) for nn.MultiheadAttention / TwoStreamAttention."""
        B, N, _ = combined.shape
        return combined.unsqueeze(1).expand(-1, self.num_heads, -1, -1).contiguous().reshape(B * self.num_heads, N, N)

    def _sample_permutation(self, B, N, intervened = None, bert_mask = None, device = None):
        """
        Sample a permutation rank for every node in every batch sample.
        ranks[b, i] = rank of node i in the permutation for sample b (0 = first, N-1 = last).

        Places intervened node at the beginning so that all nodes can observe.

        XLNet partial prediction: when bert_mask is provided, the target (masked) nodes
        are pushed to the END of the permutation (highest ranks). Each target therefore
        attends to every non-target node — the full available context — which removes the
        degenerate zero-context case (a target landing first) and stabilises training,
        matching XLNet's strategy of predicting only the last-K nodes in a sampled order.
        """
        device = device if device is not None else self.device

        # random base scores in [0, 1); lowest score goes first in the permutation
        rand_scores = torch.rand(B, N, device=device)

        # intervened nodes: score < 0 -> placed first, so all nodes can observe them
        if intervened is not None:
            rand_scores[torch.arange(B, device=device), intervened] = -0.1

        # target (bert-masked) nodes: score > 1 -> placed last, so they see all context.
        # Small per-node jitter keeps a well-defined (random) order within the target block.
        if bert_mask is not None:
            rand_scores = torch.where(bert_mask.bool(),
                                      1.0 + torch.rand(B, N, device=device),
                                      rand_scores)

        # turn random scores into permutation ranks: lowest score -> rank 0 (first)
        rank = torch.argsort(torch.argsort(rand_scores, dim=-1), dim=-1)
        return rank

    def _build_perm_masks(self, rank, dtype, device):
        """
        Build autoregressive permutation masks from node ranks.

        Content stream c_perm: block key j when rank[j] > rank[i]  (j appears after i).
                               Diagonal stays 0 — node i can attend to its own content.
        Query   stream q_perm: block key j when rank[j] >= rank[i] (j at or after i).
                               Diagonal is -inf — no self-content for prediction.

        Returns c_perm, q_perm both of shape (B, N, N), additive float.
        """
        rank_i = rank.unsqueeze(2)  # (B, N, 1) — query ranks
        rank_j = rank.unsqueeze(1)  # (B, 1, N) — key ranks

        c_perm = torch.zeros(rank.shape[0], rank.shape[1], rank.shape[1], device=device, dtype=dtype)
        c_perm = c_perm.masked_fill(rank_j > rank_i, float('-inf'))   # block future keys (where node j is later in permutation than node i)

        q_perm = torch.zeros_like(c_perm)
        q_perm = q_perm.masked_fill(rank_j >= rank_i, float('-inf'))   # block current and future keys

        return c_perm, q_perm

    def _topo_sort_ranks(self, mask, intervened=None):
        """
        Fully on-device (pseudo-)topological permutation ranks — the fast path for
        top_sort during training. Thin wrapper around the shared module-level
        topological_sort_ranks (also used by FullGRNTransformer), so both models
        derive the identical causal order. See that function for the algorithm.
        """
        return topological_sort_ranks(mask, intervened=intervened)

    def forward(self, x, mask=None, intervened=None, bert_mask=None, context=None, top_sort=False):
        """
        ENCO-compatible forward pass with XLNet permutation language modelling.

        For each sample a random permutation of nodes is drawn. The content stream
        attends autoregressively (node i sees nodes ranked ≤ i in the permutation),
        while the query stream attends strictly to earlier nodes (ranked < i), preventing
        any self-content leakage for the predicted (masked) nodes.

        If intervened nodes are provided, they are placed first in the permutation so all nodes can attend to them.

        Args:
            x         (Tensor): Continuous input of shape (batch_size, num_vars).
            mask      (Tensor): Sampled adjacency matrix (batch_size, N, N) or (N, N);
                                1 = attention allowed, 0 = blocked.
            intervened(Tensor): Optional (batch_size,) indices of intervened nodes.
            bert_mask (Tensor): Argument not utilized in this model but included for compatability with other models
            context   (Tensor): Optional (batch_size,) context IDs. When provided and n_contexts > 0,
                                a learnable context embedding is broadcast-added to all streams.
            top_sort (boolean): Sort nodes by Kahn's pseudo-topological sort in permutation mask

        Returns:
            Tensor: (B, N, output_dim). Predictions for masked nodes come from g (query
                    stream); all other nodes from h (content stream).
        """
        x = x.to(dtype=self.dtype, device=self.device)
        B, N = x.shape[0], self.num_nodes

        pos_emb = self.pos_emb(torch.arange(N, device=x.device))       # (N, D)

        # Content stream h: position + observed value
        x_emb = self.value_mlp(x.unsqueeze(-1))                        # (B, N, D)
        h = pos_emb.unsqueeze(0).expand(B, -1, -1) + x_emb            # (B, N, D)

        # Query stream g: position + shared query vector (no observed value)
        g = pos_emb.unsqueeze(0).expand(B, -1, -1) + self.query_emb   # (B, N, D)

        # Inject exogenous context into both streams
        if context is not None and self.n_contexts > 0:
            ctx_emb = self.context_emb(context.to(self.device)).unsqueeze(1)  # (B, 1, D)
            h = h + ctx_emb
            g = g + ctx_emb

        # Base mask: adjacency + intervention, shape (B, N, N)
        attn_mask = self._build_attn_mask(x, mask, intervened)

        # Build per-sample permutation ranks (B, N): either a uniformly random
        # permutation (default XLNet) or one derived from a (pseudo-)topological
        # sort of the sampled graph, so the autoregressive order follows causality.
        use_top_sort = self.top_sort or top_sort
        if use_top_sort and mask is not None:
            # On-device, vectorised topological ranks (parents before children).
            # Stays on the GPU and processes the whole batch in a few tensor ops —
            # no host transfer / Python loop, unlike batch_pseudo_topological_sort
            # (kept for offline analysis). mask[i, j] = 1 means j is a parent of i.
            adj = mask if mask.dim() == 3 else mask.unsqueeze(0).expand(B, -1, -1)
            ranks = self._topo_sort_ranks(adj, intervened=intervened)
        else:
            ranks = self._sample_permutation(B, N, intervened=intervened, bert_mask=bert_mask, device=x.device)
        c_perm, q_perm = self._build_perm_masks(ranks, dtype = x.dtype, device = x.device)
   
        # Combine and expand to (B * num_heads, N, N) for TwoStreamAttention
        h_attn_mask = self._expand_to_heads(attn_mask + c_perm)
        g_attn_mask = self._expand_to_heads(attn_mask + q_perm)

        for attn, norm1h, norm1g, ff, norm2h, norm2g in zip(
                self.attn_layers, self.norm1h_layers, self.norm1g_layers,
                self.ff_layers,   self.norm2h_layers, self.norm2g_layers):
            h_out, g_out = attn(h, g, attn_mask_h=h_attn_mask, attn_mask_g=g_attn_mask)
            h = norm1h(h + h_out)
            g = norm1g(g + g_out)
            h = norm2h(h + ff(h))   # shared FF weights
            g = norm2g(g + ff(g))   # shared FF weights, separate norm

        # predict node values from query stream g
        out_emb = g 

        return self.output_proj(out_emb)                                # (B, N, output_dim)

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype


class ThreeStreamAttention(nn.Module):
    """
    Bidirectional XLNet-style three-stream self-attention.

    Three representations are maintained and updated in parallel:

      Content stream 1 (h1) — standard XLNet backward content stream.
          Attends to nodes ranked <= rank[i] (self open).  K and V come from h1.

      Content stream 2 (h2) — reverse XLNet forward content stream.
          Attends to nodes ranked >= rank[i] (self open).  K and V come from h2.

      Query stream (g) — prediction stream; never sees its own observed value.
          Uses a single softmax over all N positions, but splits the attention by
          rank relationship:
            * rank[j] < rank[i] (backward positions) : Q from g, K/V from h1.
            * rank[j] > rank[i] (forward  positions) : Q from g, K/V from h2.
            * j == i            (diagonal / self)    : Q from g, K/V from g.
          The diagonal self-score is always finite → no NaN from all-inf rows.

    All three streams are masked by the caller-supplied adjacency graph mask.
    Projection weights W_q, W_k, W_v, W_o are shared across all streams (XLNet design).
    """

    def __init__(self, d_model, n_heads, use_sigmoid=False):
        """
        use_sigmoid (bool): If True, every stream (h1, h2, and the unified query
            stream g) scores each edge with an independent sigmoid instead of a
            row-wise softmax -- same idea as MultiStreamAttention's use_sigmoid for
            FullGRNTransformer, extended to all three streams here. Note g's masked-out
            positions are already set to -inf via the caller's additive masks
            (attn_mask_q_back/fwd, self_gate below) -- sigmoid(-inf) == 0 exactly, so
            masking stays correct without softmax's need for at least one finite score
            per row. Default: False (softmax, original behavior).
        """
        super().__init__()
        self.n_heads = n_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_k = d_model // n_heads
        self.d_model = d_model
        self.use_sigmoid = use_sigmoid

        # Shared projections across all three streams (XLNet design)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def _normalize(self, scores):
        if self.use_sigmoid:
            return torch.sigmoid(scores)
        return torch.softmax(scores, dim=-1)

    def forward(self, h1, h2, g,
                attn_mask_h1, attn_mask_h2,
                attn_mask_q_back, attn_mask_q_fwd,
                below_diag, above_diag):
        """
        Args:
            h1              (Tensor): Content stream 1 (backward), shape (B, N, D).
            h2              (Tensor): Content stream 2 (forward),  shape (B, N, D).
            g               (Tensor): Query stream,                shape (B, N, D).
            attn_mask_h1    (Tensor): Additive mask for h1 (B*H, N, N); 0=allow, -inf=block.
                                      Diagonal open; blocks rank[j] > rank[i] via c1_perm.
            attn_mask_h2    (Tensor): Additive mask for h2 (B*H, N, N).
                                      Diagonal open; blocks rank[j] < rank[i] via c2_perm.
            attn_mask_q_back(Tensor): Additive mask for g backward component (B*H, N, N).
                                      Blocks rank[j] >= rank[i] (diagonal blocked via q1_perm).
            attn_mask_q_fwd (Tensor): Additive mask for g forward component (B*H, N, N).
                                      Blocks rank[j] <= rank[i] (diagonal blocked via q2_perm).
            below_diag      (Tensor): Boolean (B*H, N, N); True where rank[j] < rank[i].
            above_diag      (Tensor): Boolean (B*H, N, N); True where rank[j] > rank[i].
        Returns:
            h1_out (Tensor): Updated content stream 1, shape (B, N, D).
            h2_out (Tensor): Updated content stream 2, shape (B, N, D).
            g_out  (Tensor): Updated query stream,     shape (B, N, D).
        """
        B, N, D = h1.shape
        H = self.n_heads
        scale = self.d_k ** -0.5

        def proj(W, x):
            return W(x).view(B, N, H, self.d_k).transpose(1, 2)  # (B, H, N, dk)

        Q_h1, K_h1, V_h1 = proj(self.W_q, h1), proj(self.W_k, h1), proj(self.W_v, h1)
        Q_h2, K_h2, V_h2 = proj(self.W_q, h2), proj(self.W_k, h2), proj(self.W_v, h2)
        Q_g,  K_g,  V_g  = proj(self.W_q, g),  proj(self.W_k, g),  proj(self.W_v, g)

        def to_4d(mask):
            return mask.view(B, H, N, N)

        # --- Content stream 1 (backward): attends to rank[j] <= rank[i], self open ---
        scores_h1  = torch.matmul(Q_h1, K_h1.transpose(-2, -1)) * scale + to_4d(attn_mask_h1)
        weights_h1 = self._normalize(scores_h1)
        h1_out = self.W_o(
            torch.matmul(weights_h1, V_h1).transpose(1, 2).contiguous().view(B, N, D))

        # --- Content stream 2 (forward): attends to rank[j] >= rank[i], self open ---
        scores_h2  = torch.matmul(Q_h2, K_h2.transpose(-2, -1)) * scale + to_4d(attn_mask_h2)
        weights_h2 = self._normalize(scores_h2)
        h2_out = self.W_o(
            torch.matmul(weights_h2, V_h2).transpose(1, 2).contiguous().view(B, N, D))

        # --- Query stream: three-region single-softmax attention ---
        bd = to_4d(below_diag)  # (B, H, N, N) bool — rank[j] < rank[i]
        ad = to_4d(above_diag)  # (B, H, N, N) bool — rank[j] > rank[i]
        od = ~bd & ~ad          # diagonal (rank[j] == rank[i] iff j == i since ranks unique)

        # Region-specific scores; off-target positions are -inf from the caller masks
        mask_q_back_4d = to_4d(attn_mask_q_back)
        mask_q_fwd_4d = to_4d(attn_mask_q_fwd)
        scores_back = torch.matmul(Q_g, K_h1.transpose(-2, -1)) * scale + mask_q_back_4d
        scores_fwd  = torch.matmul(Q_g, K_h2.transpose(-2, -1)) * scale + mask_q_fwd_4d
        # Diagonal self-score: only enabled for rows where BOTH the backward and forward
        # regions are entirely masked out (the genuine all-inf-row / NaN-prevention case).
        # Unlike unconditionally including it for every row, this removes an always-
        # available shortcut that a deep stack can otherwise learn to collapse onto instead
        # of composing real cross-node information via h1/h2 -- see ThreeStreamAttention's
        # class docstring and the Transcormer paper (arXiv:2205.12986), whose query stream
        # never attends to itself at all, precisely because token sequences never leave an
        # interior position with zero valid before/after neighbors the way a sparse sampled
        # graph mask can.
        row_needs_self_fallback = (mask_q_back_4d <= -1e4).all(dim=-1) & (mask_q_fwd_4d <= -1e4).all(dim=-1)
        self_gate = torch.where(row_needs_self_fallback, 0.0, float('-inf')).unsqueeze(-1)
        scores_self = torch.matmul(Q_g, K_g.transpose(-2, -1)) * scale + self_gate

        # Combine into one unified score matrix (regions are mutually exclusive)
        scores_g = torch.where(bd, scores_back, torch.where(ad, scores_fwd, scores_self))
        weights_g = self._normalize(scores_g)

        # Values drawn from the matching stream for each region
        out_g = (torch.matmul(weights_g * bd, V_h1) +
                 torch.matmul(weights_g * ad, V_h2) +
                 torch.matmul(weights_g * od, V_g))
        g_out = self.W_o(out_g.transpose(1, 2).contiguous().view(B, N, D))

        return h1_out, h2_out, g_out


class BiDiXLNetGRNTransformer(XLNetGRNTransformer):
    """
    Bidirectional XLNet GRN Transformer for ENCO causal discovery.

    Extends XLNetGRNTransformer with a second content stream that traverses
    the permutation in the forward direction, giving the query stream access to
    both causal predecessors (via h1) and successors (via h2).

    Streams:
      h1 — backward content stream (standard XLNet): carries observed values;
           attends autoregressively to nodes ranked <= rank[i] in the permutation.
      h2 — forward content stream (reverse XLNet): carries observed values;
           attends to nodes ranked >= rank[i] in the permutation.
      g  — query stream: position-only initialisation (no observed value); attended
           masked by the adjacency graph; queries h1 for backward positions, h2 for
           forward positions, and itself (g) for self-attention at the diagonal.

    The permutation ("before i" / "after i") only ever decides which of h1/h2 carries a
    given key's information -- adjacency alone decides whether it's included at all (see
    ThreeStreamAttention). So fixed_order=True (rank[i] = i, the data's own column order)
    is a safe, zero-noise, zero-cost alternative to a random or topological permutation
    here specifically -- see __init__'s docstring.

    All three streams share projection weights W_q/W_k/W_v/W_o (XLNet design).
    FFN weights are shared across all three streams; LayerNorms are separate.
    Constructor and forward signatures are drop-in compatible with XLNetGRNTransformer.
    """

    def __init__(self, num_nodes, hidden_dim, output_dim, num_heads, num_layers,
                 lambda_sparse=0.0, top_sort=False, n_contexts=0, fixed_order=True,
                 sigmoid_attn=False, device=torch.device('cuda'), dtype=torch.float32):
        """
        Args (new relative to XLNetGRNTransformer):
            sigmoid_attn (bool): Score each edge in every stream (h1, h2, and the
                unified query stream g) with an independent sigmoid instead of a
                row-wise softmax -- see ThreeStreamAttention's use_sigmoid. Default:
                False (softmax, original behavior).
            fixed_order (bool): If True, uses a single fixed permutation -- rank[i] = i,
                the data's own column/feature order -- instead of a random permutation or
                a topological sort of the sampled graph. h1 (backward) handles nodes
                before i in that fixed order, h2 (forward) handles nodes after. Since
                both directions are always covered here (adjacency alone gates inclusion
                for the query stream -- see ThreeStreamAttention's docstring), fixing the
                order removes all permutation-induced sample-to-sample noise in the
                pos/neg graph-fitting contrast, with no directional blind spot. This is
                safe specifically because of that dual-direction coverage; the equivalent
                move on plain XLNetGRNTransformer (single direction) would permanently
                lose any true edge running against the fixed order. Takes precedence over
                top_sort when both are set. Default: True -- with sigmoid attention,
                verified both structurally and empirically (1 layer: mathematically exact
                permutation-invariance, output is bit-identical across random permutations;
                3 layers: real at initialization, but training against randomly-varying
                permutations drives the model to learn near permutation-invariant weights
                anyway, leaving a negligible final train/held-out NLL gap vs random order).
                Pass fixed_order=False to restore the original random-permutation behavior.
        """
        super().__init__(num_nodes, hidden_dim, output_dim, num_heads, num_layers,
                         lambda_sparse=lambda_sparse, top_sort=top_sort, n_contexts=n_contexts,
                         device=device, dtype=dtype)

        # Replace two-stream attention with three-stream attention
        self.attn_layers = nn.ModuleList(
            [ThreeStreamAttention(hidden_dim, num_heads, use_sigmoid=sigmoid_attn) for _ in range(num_layers)])

        # Additional LayerNorms for the second content stream (h1 norms reuse parent names)
        self.norm1h2_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.norm2h2_layers = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

        self.fixed_order = fixed_order

        self.to(device=device, dtype=dtype)

    # ------------------------------------------------------------------
    # New helpers
    # ------------------------------------------------------------------

    def _build_perm_masks_bidi(self, rank, dtype, device):
        """
        Build six permutation-derived tensors for the three-stream architecture.

        Args:
            rank (Tensor): (B, N) integer ranks; rank[b, i] = position of node i.

        Returns:
            c1_perm    (B, N, N) float — backward content stream mask (block rank[j] > rank[i]).
            c2_perm    (B, N, N) float — forward content stream mask (block rank[j] < rank[i]).
            q1_perm    (B, N, N) float — query backward component mask (block rank[j] >= rank[i]).
            q2_perm    (B, N, N) float — query forward component mask (block rank[j] <= rank[i]).
            below_diag (B, N, N) bool  — True where rank[j] < rank[i].
            above_diag (B, N, N) bool  — True where rank[j] > rank[i].
        """
        B, N = rank.shape
        rank_i = rank.unsqueeze(2)   # (B, N, 1) — query ranks
        rank_j = rank.unsqueeze(1)   # (B, 1, N) — key ranks

        zeros = torch.zeros(B, N, N, dtype=dtype, device=device)

        # Content stream permutation masks (diagonal stays 0: self-attention open)
        c1_perm = zeros.clone().masked_fill(rank_j >  rank_i, float('-inf'))
        c2_perm = zeros.clone().masked_fill(rank_j <  rank_i, float('-inf'))

        # Query stream permutation masks (diagonal is -inf: no self-content for prediction)
        q1_perm = zeros.clone().masked_fill(rank_j >= rank_i, float('-inf'))
        q2_perm = zeros.clone().masked_fill(rank_j <= rank_i, float('-inf'))

        # Boolean rank-relationship masks used inside ThreeStreamAttention
        below_diag = rank_j <  rank_i   # (B, N, N)
        above_diag = rank_j >  rank_i   # (B, N, N)

        return c1_perm, c2_perm, q1_perm, q2_perm, below_diag, above_diag

    def _expand_bool_to_heads(self, mask):
        """(B, N, N) bool → (B * num_heads, N, N) bool for ThreeStreamAttention."""
        B, N, _ = mask.shape
        return (mask.unsqueeze(1)
                    .expand(-1, self.num_heads, -1, -1)
                    .contiguous()
                    .reshape(B * self.num_heads, N, N))

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x, mask=None, intervened=None, bert_mask=None, context=None, top_sort=False):
        """
        ENCO-compatible forward pass with bidirectional XLNet permutation modelling.

        For each sample a permutation is drawn (random or topological). The backward
        content stream (h1) attends autoregressively (rank[j] <= rank[i]); the forward
        content stream (h2) attends in the opposite direction (rank[j] >= rank[i]).
        The query stream (g) draws on h1 for backward positions and h2 for forward
        positions, maintaining the XLNet invariant that no target node ever sees its
        own observed value.

        Args:
            x          (Tensor): Continuous input of shape (batch_size, num_vars).
            mask       (Tensor): Sampled adjacency matrix (batch_size, N, N) or (N, N);
                                 1 = attention allowed, 0 = blocked.
            intervened (Tensor): Optional (batch_size,) indices of intervened nodes.
            bert_mask  (Tensor): Included for API compatibility; unused in this model.
            context    (Tensor): Optional (batch_size,) context IDs. When provided and n_contexts > 0,
                                 a learnable context embedding is broadcast-added to all three streams.
            top_sort   (bool):   Override self.top_sort for this forward pass.
        Returns:
            Tensor: (B, N, output_dim). Query stream g predictions for all nodes.
        """
        x = x.to(dtype=self.dtype, device=self.device)
        B, N = x.shape[0], self.num_nodes

        pos_emb = self.pos_emb(torch.arange(N, device=x.device))   # (N, D)
        x_emb   = self.value_mlp(x.unsqueeze(-1))                  # (B, N, D)

        # Both content streams start with the same observed-value embedding;
        # they diverge through differently-masked attention layers.
        h1 = pos_emb.unsqueeze(0).expand(B, -1, -1) + x_emb       # (B, N, D)
        h2 = pos_emb.unsqueeze(0).expand(B, -1, -1) + x_emb       # (B, N, D)

        # Query stream: position + shared learnable vector, no observed value
        g  = pos_emb.unsqueeze(0).expand(B, -1, -1) + self.query_emb  # (B, N, D)

        # Inject exogenous context into all three streams
        if context is not None and self.n_contexts > 0:
            ctx_emb = self.context_emb(context.to(self.device)).unsqueeze(1)  # (B, 1, D)
            h1 = h1 + ctx_emb
            h2 = h2 + ctx_emb
            g  = g  + ctx_emb

        # Base mask: adjacency + intervention blocking, shape (B, N, N)
        attn_mask = self._build_attn_mask(x, mask, intervened)

        # Permutation ranks: fixed (data order), topological, or random. fixed_order takes
        # precedence -- see __init__'s docstring for why this is safe only because both
        # directions (h1/h2) are always covered here, unlike plain XLNetGRNTransformer.
        if self.fixed_order:
            ranks = torch.arange(N, dtype=torch.long, device=x.device).unsqueeze(0).expand(B, -1)
        else:
            use_top_sort = self.top_sort or top_sort
            if use_top_sort and mask is not None:
                adj   = mask if mask.dim() == 3 else mask.unsqueeze(0).expand(B, -1, -1)
                ranks = self._topo_sort_ranks(adj, intervened=intervened)
            else:
                ranks = self._sample_permutation(
                    B, N, intervened=intervened, bert_mask=bert_mask, device=x.device)

        c1_perm, c2_perm, q1_perm, q2_perm, below_diag, above_diag = \
            self._build_perm_masks_bidi(ranks, dtype=x.dtype, device=x.device)

        # Expand float masks to (B * num_heads, N, N) for ThreeStreamAttention
        h1_mask  = self._expand_to_heads(attn_mask + c1_perm)
        h2_mask  = self._expand_to_heads(attn_mask + c2_perm)
        q_back   = self._expand_to_heads(attn_mask + q1_perm)
        q_fwd    = self._expand_to_heads(attn_mask + q2_perm)

        # Expand boolean rank masks to (B * num_heads, N, N)
        below_h  = self._expand_bool_to_heads(below_diag)
        above_h  = self._expand_bool_to_heads(above_diag)

        for (attn, norm1h1, norm1h2, norm1g, ff, norm2h1, norm2h2, norm2g) in zip(
                self.attn_layers,
                self.norm1h_layers,   self.norm1h2_layers, self.norm1g_layers,
                self.ff_layers,
                self.norm2h_layers,   self.norm2h2_layers, self.norm2g_layers):
            h1_out, h2_out, g_out = attn(
                h1, h2, g, h1_mask, h2_mask, q_back, q_fwd, below_h, above_h)
            h1 = norm1h1(h1 + h1_out)
            h2 = norm1h2(h2 + h2_out)
            g  = norm1g(g  + g_out)
            h1 = norm2h1(h1 + ff(h1))
            h2 = norm2h2(h2 + ff(h2))
            g  = norm2g(g  + ff(g))

        return self.output_proj(g)                                   # (B, N, output_dim)
