"""
multivariable_flow.py

Implements the Deep Sigmoidal Flow and Gaussian MLP for continuous data prediction. Taken directly
from ENCO which takes from https://github.com/slachapelle/dcdi/tree/master/dcdi.
"""
import torch
from torch.autograd import Variable
from torch import nn
from torch.nn import functional as F
import numpy as np
from tqdm.auto import tqdm

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import (FullGRNTransformer, BERTTransformer, XLNetGRNTransformer,
                   BiDiXLNetGRNTransformer)
from multivariable_mlp import MultivarMLP, InputMask, get_activation_function
from utils import get_device

delta = 1e-6
c = - 0.5 * np.log(2 * np.pi)


def log(x):
    return torch.log(x * 1e2) - np.log(1e2)


def log_normal(x, mean, log_var, eps=0.00001):
    return - (x - mean) ** 2 / (2. * torch.exp(log_var) + eps) - log_var / 2. + c


def logsigmoid(x):
    return -softplus(-x)


def log_sum_exp(A, axis=-1, sum_op=torch.sum):
    def maximum(x):
        return x.max(axis)[0]

    A_max = oper(A, maximum, axis, True)

    def summation(x):
        return sum_op(torch.exp(x - A_max), axis)

    B = torch.log(oper(A, summation, axis, True)) + A_max
    return B


def oper(array, oper, axis=-1, keepdims=False):
    a_oper = oper(array)
    if keepdims:
        shape = []
        for s in array.size():
            shape.append(s)
        shape[axis] = -1
        a_oper = a_oper.view(*shape)
    return a_oper


def softplus(x):
    return F.softplus(x) + delta


def softmax(x, dim=-1):
    e_x = torch.exp(x - x.max(dim=dim, keepdim=True)[0])
    out = e_x / e_x.sum(dim=dim, keepdim=True)
    return out


class BaseFlow(torch.nn.Module):

    def sample(self, n=1, context=None, **kwargs):
        dim = self.dim
        if isinstance(self.dim, int):
            dim = [dim, ]

        spl = Variable(torch.FloatTensor(n, *dim).normal_())
        lgd = Variable(torch.from_numpy(
            np.zeros(n).astype('float32')))
        if context is None:
            context = Variable(torch.from_numpy(
                np.ones((n, self.context_dim)).astype('float32')))

        if hasattr(self, 'gpu'):
            if self.gpu:
                spl = spl.cuda()
                lgd = lgd.cuda()
                context = context.gpu()

        return self.forward((spl, lgd, context))

    def cuda(self):
        self.gpu = True
        return super(BaseFlow, self).cuda()


class SigmoidFlow(BaseFlow):
    """
    Layer used to build Deep sigmoidal flows

    Parameters:
    -----------
    num_ds_dim: uint
        The number of hidden units

    """

    def __init__(self, num_ds_dim=4):
        super(SigmoidFlow, self).__init__()
        self.num_ds_dim = num_ds_dim

    def act_a(self, x):
        return softplus(x)

    def act_b(self, x):
        return x

    def act_w(self, x):
        return softmax(x, dim=2)

    def forward(self, x, logdet, dsparams, mollify=0.0, delta=delta):
        ndim = self.num_ds_dim
        # Apply activation functions to the parameters produced by the hypernetwork
        a_ = self.act_a(dsparams[:, :, 0: 1 * ndim])
        b_ = self.act_b(dsparams[:, :, 1 * ndim: 2 * ndim])
        w = self.act_w(dsparams[:, :, 2 * ndim: 3 * ndim])

        a = a_ * (1 - mollify) + 1.0 * mollify
        b = b_ * (1 - mollify) + 0.0 * mollify

        pre_sigm = a * x[:, :, None] + b  # C
        sigm = torch.sigmoid(pre_sigm)
        x_pre = torch.sum(w * sigm, dim=2)  # D
        x_pre_clipped = x_pre * (1 - delta) + delta * 0.5
        x_ = log(x_pre_clipped) - log(1 - x_pre_clipped)  # Logit function (so H)
        xnew = x_

        logj = F.log_softmax(dsparams[:, :, 2 * ndim: 3 * ndim], dim=2) + \
               logsigmoid(pre_sigm) + \
               logsigmoid(-pre_sigm) + log(a)

        logj = log_sum_exp(logj, 2).sum(2)

        logdet_ = logj + np.log(1 - delta) - (log(x_pre_clipped) + log(-x_pre_clipped + 1))
        logdet += logdet_

        return xnew, logdet


class DeepSigmoidalFlowModel(nn.Module):

    def __init__(self, num_vars, hidden_dims, num_heads, num_layers,
                 model_type='full', no_obs=False, sigmoid_attn=False, n_contexts=0, top_sort=False,
                 fixed_order=True, device=None, dtype=torch.float32, flow_n_layers=1, flow_hid_dim=16,
                 sigmoid_logn_bias=False, sigmoid_qk_norm=False, pre_ln=False):
        """
        Deep Sigmoidal Flow conditional density model wrapping a transformer conditioner --
        the non-Gaussian analogue of GaussianNoiseModel, built the same way: model_type
        selects which conditioner architecture from _MODEL_REGISTRY (so 'full'/'transformer'/
        'bert'/'xlnet'/'bidi_xlnet'/'enco' all work here exactly as they do for the Gaussian
        model), context is passed through identically, device/dtype are forwarded identically.
        The only real difference is what the conditioner's output gets turned into: instead
        of a closed-form Gaussian (mean, log_var), the conditioner emits per-node Deep
        Sigmoidal Flow parameters, composed through `flow_n_layers` SigmoidFlow layers into a
        flexible, non-Gaussian density (Huang et al. 2018 / Brouillard et al.'s DCDI).

        Parameters
        ----------
        model_type, no_obs, sigmoid_attn, n_contexts, top_sort, fixed_order, device, dtype,
        sigmoid_logn_bias :
            Same meaning as GaussianNoiseModel's parameters of the same name (the -log(N) sigmoid
            normalization lives in the conditioner's attention, so it is independent of the head).
        flow_n_layers : int
            Number of stacked Deep Sigmoidal Flow layers. Default: 1.
        flow_hid_dim : int
            Hidden dimensionality within each flow layer (more = more flexible density,
            more parameters). Default: 16.
        """
        super().__init__()
        if model_type not in _MODEL_REGISTRY:
            raise ValueError(f"Unknown model_type {model_type!r}. Choose from {list(_MODEL_REGISTRY)}.")
        device = device if device is not None else get_device()

        self.num_vars = num_vars
        self.flow_n_layers = flow_n_layers
        self.flow_hid_dim = flow_hid_dim
        n_conditioned_params = flow_hid_dim * 3 * flow_n_layers  # per-node flow params the conditioner must emit
        self.flow_n_params_per_var = flow_hid_dim * 3 * flow_n_layers  # total params per node (conditioned + shared)
        self.flow_n_cond_params_per_var = n_conditioned_params
        self.flow_n_params_per_layer = flow_hid_dim * 3
        self.flow = SigmoidFlow(flow_hid_dim)

        self.condition_mlp = _MODEL_REGISTRY[model_type](
            num_vars, hidden_dims, num_heads, num_layers, no_obs, sigmoid_attn, n_contexts, top_sort,
            device, dtype, n_conditioned_params, fixed_order=fixed_order, sigmoid_logn_bias=sigmoid_logn_bias,
            sigmoid_qk_norm=sigmoid_qk_norm, pre_ln=pre_ln)
        self.n_contexts = n_contexts if model_type in ('full', 'xlnet', 'bidi_xlnet', 'transformer') else 0

        # Shared density parameters (the part of each flow layer's params NOT produced by
        # the conditioner -- same for every node/sample). Created directly on (device, dtype):
        # create_continuous_model has no trailing .to() call, so a CPU-created parameter would
        # stay on the CPU next to a CUDA conditioner.
        self.shared_density_params = nn.Parameter(
            torch.zeros(self.flow_n_params_per_var - self.flow_n_cond_params_per_var,
                        device=device, dtype=dtype))
        self.reset_params()

    def reset_params(self):
        # SigmoidFlow has no parameters of its own to reset -- its "parameters" are
        # supplied externally each forward() call (dsparams, produced by the conditioner),
        # not stored as nn.Parameters on the flow itself.
        self.shared_density_params.data.uniform_(-0.001, 0.001)

    def nll_from_output(self, y, x):
        """Per-node flow NLL from the conditioner output y (..., n_cond_params) and target x (...), for
        ANY leading shape (forward() requires (B, N); the edge-sensitivity estimators need
        (GB, N, Pc)). SigmoidFlow is hardwired to 3-D (B, N, .) inputs, so every leading dim is
        flattened into one batch of single-variable problems and the result reshaped back."""
        lead = x.shape
        M = x.numel()
        L = self.flow_n_layers
        conditional = y.reshape(M, 1, L, 3, -1)
        shared = self.shared_density_params.view(L, 3, -1)[None, None].expand(M, 1, -1, -1, -1)
        density_params = torch.cat((conditional, shared), -1).view(M, 1, -1)
        logdet = torch.zeros((M, 1), device=x.device, dtype=y.dtype)
        h = x.reshape(M, 1).to(y.dtype)
        for i in range(L):
            h, logdet = self.flow(h, logdet, density_params[:, :, i * self.flow_n_params_per_layer:
                                                            (i + 1) * self.flow_n_params_per_layer])
        zeros = torch.zeros_like(h)
        return (- log_normal(h, zeros, zeros + 1.0) - logdet).reshape(lead)

    def forward(self, x, mask, bert_mask=None, intervened=None, context=None, input_mask=None):
        """
        Compute the (pseudo, pre-DAG) per-node negative log-likelihood of x under the flow.

        :param x: torch.Tensor, shape=(batch_size, num_vars), the input for which to compute the likelihood.
        :param input_mask: optional (batch_size, num_vars) bool, nodes whose values the conditioner hides
                           (FullGRNTransformer only; passed through only when given).
        :return: nll, shape=(batch_size, num_vars), or shape=(num_masked,) if bert_mask is given.
        """
        extra = {} if input_mask is None else {'input_mask': input_mask}
        if self.n_contexts > 0:
            density_params = self.condition_mlp(x, mask, bert_mask=bert_mask, intervened=intervened, context=context,
                                                **extra)
        else:
            density_params = self.condition_mlp(x, mask, bert_mask=bert_mask, intervened=intervened, **extra)

        assert len(density_params.shape) == 3
        assert density_params.shape[0] == x.shape[0]
        assert density_params.shape[1] == self.num_vars
        assert density_params.shape[2] == self.flow_n_cond_params_per_var

        # Inject shared parameters here
        # Add the shared density parameters in each layer's parameter vectors
        # The shared parameters are different for each layer
        # All batch elements receive the same shared parameters
        conditional = density_params.view(density_params.shape[0], density_params.shape[1], self.flow_n_layers, 3, -1)
        shared = \
            self.shared_density_params.view(self.flow_n_layers, 3, -1)[None, None, :, :, :].repeat(conditional.shape[0],
                                                                                                   conditional.shape[1],
                                                                                                   1, 1, 1)
        density_params = torch.cat((conditional, shared), -1).view(conditional.shape[0], conditional.shape[1], -1)
        assert density_params.shape[2] == self.flow_n_params_per_var

        logdet = torch.zeros((x.shape[0], self.num_vars), device=x.device)
        h = x.view(x.size(0), -1)
        for i in range(self.flow_n_layers):
            # Extract params of the current flow layer. Shape is (batch_size, n_vars, self.flow_n_params_per_layer)
            params = density_params[:, :, i * self.flow_n_params_per_layer: (i + 1) * self.flow_n_params_per_layer]
            h, logdet = self.flow(h, logdet, params)

        assert x.shape[0] == h.shape[0]
        assert x.shape[1] == h.shape[1]
        zeros = torch.zeros(x.shape[0], self.num_vars, device=x.device)
        # Not the joint NLL until we have a DAG
        pseudo_joint_nll = - log_normal(h, zeros, zeros + 1.0) - logdet
        if bert_mask is not None:
            return pseudo_joint_nll[bert_mask]
        return pseudo_joint_nll

    @property
    def device(self):
        return self.condition_mlp.device


# Every entry accepts (num_vars, hidden_dims, num_heads, num_layers, no_obs, sigmoid_attn,
# n_contexts, top_sort, device, dtype, output_dim=2) and returns a conditioner already
# moved to (device, dtype) -- necessary because none of the underlying classes' own
# constructors move themselves off the cuda default (FullGRNTransformer/BERTTransformer/
# XLNetGRNTransformer) or off the default device (MultivarMLP), mirroring the fix already
# applied to joint_opt/causal_discovery/model.py's _build_enco_mlp. output_dim defaults to
# 2 (Gaussian mean/log_var, GaussianNoiseModel's convention) but is overridable -- e.g. by
# DeepSigmoidalFlowModel, whose conditioner needs to emit flow parameters per node instead.
_MODEL_REGISTRY = {
    'full':  lambda num_vars, hidden_dims, num_heads, num_layers, no_obs, sigmoid_attn, n_contexts, top_sort, device, dtype, output_dim=2, fixed_order=False, sigmoid_logn_bias=False, sigmoid_qk_norm=False, pre_ln=False: FullGRNTransformer(
                num_nodes=num_vars, hidden_dim=hidden_dims, output_dim=output_dim,
                num_heads=num_heads, num_layers=num_layers,
                no_obs_attn=no_obs, sigmoid_attn=sigmoid_attn, n_contexts=n_contexts, top_sort=top_sort,
                device=device, dtype=dtype, sigmoid_logn_bias=sigmoid_logn_bias,
                sigmoid_qk_norm=sigmoid_qk_norm, pre_ln=pre_ln),
    # Vanilla (graph-free) transformer: same architecture as 'full' but with full_attention=True,
    # so the sampled adjacency / topological order is ignored and every node attends to every
    # other node. Trained on the NLL like 'full'; there is no graph, hence no gamma.
    'transformer': lambda num_vars, hidden_dims, num_heads, num_layers, no_obs, sigmoid_attn, n_contexts, top_sort, device, dtype, output_dim=2, fixed_order=False, sigmoid_logn_bias=False, sigmoid_qk_norm=False, pre_ln=False: FullGRNTransformer(
                num_nodes=num_vars, hidden_dim=hidden_dims, output_dim=output_dim,
                num_heads=num_heads, num_layers=num_layers,
                no_obs_attn=no_obs, sigmoid_attn=sigmoid_attn, n_contexts=n_contexts,
                top_sort=False, full_attention=True,
                device=device, dtype=dtype, sigmoid_logn_bias=sigmoid_logn_bias, sigmoid_qk_norm=sigmoid_qk_norm,
                pre_ln=pre_ln),
    'bert':  lambda num_vars, hidden_dims, num_heads, num_layers, no_obs, sigmoid_attn, n_contexts, top_sort, device, dtype, output_dim=2, fixed_order=False, sigmoid_logn_bias=False, sigmoid_qk_norm=False, pre_ln=False: BERTTransformer(
                num_nodes=num_vars, hidden_dim=hidden_dims, output_dim=output_dim,
                num_heads=num_heads, num_layers=num_layers, no_obs_attn=no_obs,
                device=device, dtype=dtype),
    'xlnet': lambda num_vars, hidden_dims, num_heads, num_layers, no_obs, sigmoid_attn, n_contexts, top_sort, device, dtype, output_dim=2, fixed_order=False, sigmoid_logn_bias=False, sigmoid_qk_norm=False, pre_ln=False: XLNetGRNTransformer(
                num_nodes=num_vars, hidden_dim=hidden_dims, output_dim=output_dim,
                num_heads=num_heads, num_layers=num_layers, top_sort=top_sort, n_contexts=n_contexts,
                device=device, dtype=dtype),
    'bidi_xlnet': lambda num_vars, hidden_dims, num_heads, num_layers, no_obs, sigmoid_attn, n_contexts, top_sort, device, dtype, output_dim=2, fixed_order=True, sigmoid_logn_bias=False, sigmoid_qk_norm=False, pre_ln=False: BiDiXLNetGRNTransformer(
                num_nodes=num_vars, hidden_dim=hidden_dims, output_dim=output_dim,
                num_heads=num_heads, num_layers=num_layers, top_sort=top_sort, n_contexts=n_contexts,
                fixed_order=fixed_order, sigmoid_attn=sigmoid_attn, device=device, dtype=dtype),
    'enco':  lambda num_vars, hidden_dims, num_heads, num_layers, no_obs, sigmoid_attn, n_contexts, top_sort, device, dtype, output_dim=2, fixed_order=False, sigmoid_logn_bias=False, sigmoid_qk_norm=False, pre_ln=False: MultivarMLP(
                input_dims=num_vars * 2,
                hidden_dims=[h * 2 for h in (hidden_dims if isinstance(hidden_dims, list) else [hidden_dims])],
                output_dims=output_dim,
                extra_dims=[num_vars],
                actfn=get_activation_function(None),
                pre_layers=InputMask(None, concat_mask=True)
                ).to(device=device, dtype=dtype),
}


class GaussianNoiseModel(nn.Module):

    def __init__(self, num_vars, hidden_dims, num_heads, num_layers,
                 model_type='full', no_obs=False, sigmoid_attn=False, n_contexts=0, top_sort=False,
                 fixed_order=True, device=None, dtype=torch.float32, loss_type='nll',
                 sigmoid_logn_bias=False, sigmoid_qk_norm=False, pre_ln=False):
        """
        Gaussian conditional density model wrapping a transformer conditioner.

        Parameters
        ----------
        model_type : str
            Which conditioner to use: 'full' (GRNTransformer), 'bert' (BERTTransformer),
            or 'xlnet' (XLNetGRNTransformer). Default: 'full'.
            Note: no_obs is used by 'full' and 'bert'; sigmoid_attn is used by 'full' and
            'bidi_xlnet' (see ThreeStreamAttention.use_sigmoid), ignored elsewhere.
            Both parameters are silently ignored for 'xlnet' and 'enco'.
        n_contexts : int
            Number of exogenous contexts. Only used when model_type='full'. Default: 0.
        top_sort : bool
            Used by 'xlnet' (derive the permutation from a topological sort of the sampled
            graph instead of a random one) and 'full' (combine a topological-sort permutation
            mask with the adjacency attention mask). Ignored by 'bert'/'enco'. Default: False.
        fixed_order : bool
            Only used by 'bidi_xlnet': uses a single fixed permutation (rank[i] = i, the
            data's own column order) instead of a random or topological one. See
            BiDiXLNetGRNTransformer's docstring for why this is safe there specifically
            (both directions are always covered regardless of order). Takes precedence
            over top_sort when both are set. Ignored by every other model_type. Default:
            True (see BiDiXLNetGRNTransformer's __init__ docstring for the structural and
            empirical justification).
        device, dtype : target device/dtype for the underlying conditioner's parameters.
            device=None (default) resolves to get_device() (cuda if available, else cpu).
        loss_type : str
            'nll' (default): per-node Gaussian NLL with the learned log-variance.
            'mse': 0.5 * (x - mean)^2 -- the Gaussian NLL at fixed unit variance (up to a
            constant); the log-variance output is ignored. Returned in the same
            (batch, num_vars) shape, so every consumer of the NLL (Phase 1 loss, the
            ENCO gamma/theta REINFORCE scores) uses it unchanged.
        """
        super().__init__()
        if loss_type not in ('nll', 'mse'):
            raise ValueError(f"Unknown loss_type {loss_type!r}. Choose 'nll' or 'mse'.")
        self.loss_type = loss_type
        if model_type not in _MODEL_REGISTRY:
            raise ValueError(f"Unknown model_type {model_type!r}. Choose from {list(_MODEL_REGISTRY)}.")
        device = device if device is not None else get_device()
        self.condition_mlp = _MODEL_REGISTRY[model_type](
            num_vars, hidden_dims, num_heads, num_layers, no_obs, sigmoid_attn, n_contexts, top_sort,
            device, dtype, fixed_order=fixed_order, sigmoid_logn_bias=sigmoid_logn_bias,
            sigmoid_qk_norm=sigmoid_qk_norm, pre_ln=pre_ln)
        self.n_contexts = n_contexts if model_type in ('full', 'xlnet', 'bidi_xlnet', 'transformer') else 0

    def nll_from_output(self, y, x):
        """Per-node loss from the conditioner output y (..., 2) = (mean, log_var) and target x (...).
        The single definition of this model's loss: forward() uses it, and the edge-sensitivity
        estimators call it (via JointGraphFitting) so they score exactly the loss the model trains on."""
        mean, log_var = y[..., 0], y[..., 1]
        if self.loss_type == 'mse':
            return 0.5 * (x - mean) ** 2
        return -log_normal(x, mean, log_var)

    def forward(self, x, mask, bert_mask=None, intervened=None, context=None, input_mask=None):
        # input_mask: optional (B, N) bool, nodes whose values the conditioner hides (FullGRNTransformer only)
        extra = {} if input_mask is None else {'input_mask': input_mask}
        if self.n_contexts > 0:
            y = self.condition_mlp(x, mask, bert_mask=bert_mask, intervened=intervened, context=context, **extra)
        else:
            y = self.condition_mlp(x, mask, bert_mask=bert_mask, intervened=intervened, **extra)
        nll = self.nll_from_output(y, x)
        if bert_mask is not None:
            return nll[bert_mask]
        return nll

    @property
    def device(self):
        return self.condition_mlp.device


def create_continuous_model(num_vars, hidden_dims, num_heads, num_layers,
                             model_type='full', no_obs=False, sigmoid_attn=False,
                             use_flow_model=False, n_contexts=0, top_sort=False, fixed_order=True,
                             device=None, dtype=torch.float32, loss_type='nll', sigmoid_logn_bias=False,
                             sigmoid_qk_norm=False, pre_ln=False):
    """
    Factory function for the conditional density model used in ENCO.

    Parameters
    ----------
    model_type : str
        Conditioner architecture: 'full', 'transformer', 'bert', 'xlnet', 'bidi_xlnet', or
        'enco'. Used identically whether use_flow_model is True or False -- only the density
        head on top of the conditioner differs (Gaussian mean/log_var vs Deep Sigmoidal Flow
        parameters).
    n_contexts : int
        Number of exogenous contexts. Only used when model_type='full'. Default: 0.
    top_sort : bool
        Used by 'xlnet' (topological-sort permutation instead of random) and 'full'
        (topological-sort permutation mask combined with the adjacency mask). Default: False.
    fixed_order : bool
        Only used by 'bidi_xlnet' -- see GaussianNoiseModel's docstring. Default: True.
    device, dtype : target device/dtype for the underlying conditioner's parameters.
        device=None (default) resolves to get_device() (cuda if available, else cpu).
    loss_type : 'nll' (default) or 'mse'. Gaussian head only -- see GaussianNoiseModel.
    sigmoid_logn_bias : bool
        Only with sigmoid_attn=True and model_type 'full'/'transformer' (either head). Shifts the
        attention sigmoid's scores by -log(N) so the unnormalized weights sum to ~1 per row at init.
        See model_ENCO.MultiStreamAttention. Default: False.
    """
    if pre_ln and model_type not in ('full', 'transformer'):
        raise ValueError("pre_ln is only implemented for model_type 'full'/'transformer', "
                         f"got {model_type!r}.")
    if sigmoid_qk_norm and not sigmoid_attn:
        raise ValueError("sigmoid_qk_norm=True requires sigmoid_attn=True.")
    if sigmoid_qk_norm and model_type not in ('full', 'transformer'):
        raise ValueError("sigmoid_qk_norm is only implemented for model_type 'full'/'transformer', "
                         f"got {model_type!r}.")
    if sigmoid_logn_bias and not sigmoid_attn:
        raise ValueError("sigmoid_logn_bias=True requires sigmoid_attn=True.")
    if sigmoid_logn_bias and model_type not in ('full', 'transformer'):
        raise ValueError("sigmoid_logn_bias is only implemented for model_type 'full'/'transformer', "
                         f"got {model_type!r}.")
    if use_flow_model:
        if loss_type != 'nll':
            raise ValueError("loss_type='mse' is only supported for the Gaussian head (use_flow_model=False).")
        return DeepSigmoidalFlowModel(num_vars, hidden_dims, num_heads, num_layers, model_type, no_obs,
                                      sigmoid_attn, n_contexts, top_sort, fixed_order,
                                      device=device, dtype=dtype, sigmoid_logn_bias=sigmoid_logn_bias,
                                      sigmoid_qk_norm=sigmoid_qk_norm, pre_ln=pre_ln)
    return GaussianNoiseModel(num_vars, hidden_dims, num_heads, num_layers, model_type, no_obs, sigmoid_attn,
                              n_contexts, top_sort, fixed_order, device=device, dtype=dtype,
                              loss_type=loss_type, sigmoid_logn_bias=sigmoid_logn_bias,
                              sigmoid_qk_norm=sigmoid_qk_norm, pre_ln=pre_ln)
