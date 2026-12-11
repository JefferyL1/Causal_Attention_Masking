"""
gradient_estimators.py

Various gradient estimators for REINFORCE structure learning in JointGraphFitting. Produces 
a diff_gamma / diff_theta matrix of per-edge rewards. Two general kinds:

  'pos_neg'      -- Monte Carlo pos/neg split over K sampled graphs (needs higher K ~ 100).
  'sensitivity'  -- a per-edge NLL sensitivity function using edge_sensitivity.py
                    (needs sigmoid attention + num_layers=1; small K ~ 5 suffices).
"""
from dataclasses import dataclass
from typing import Callable, Optional

from edge_sensitivity import (compute_edge_sensitivity, compute_edge_sensitivity_gradient,
                              compute_edge_sensitivity_parameter)


@dataclass(frozen=True)
class EstimatorSpec:
    name: str
    kind: str                                  # 'pos_neg' | 'sensitivity'
    gamma_fn: Optional[Callable] = None
    theta_fn: Optional[Callable] = None
    correction_fn: Optional[Callable] = None
    needs_grad: bool = False
    compilable: bool = True
    default_num_graphs: int = 5
    description: str = ''

    @property
    def needs_sigmoid_1layer(self):
        return self.kind != 'pos_neg'


ESTIMATORS = {s.name: s for s in [
    EstimatorSpec('pos_neg', 'pos_neg', default_num_graphs=100,
                  description='Monte Carlo pos_grads-neg_grads split (gamma and theta).'),
    EstimatorSpec('exact', 'sensitivity', gamma_fn=compute_edge_sensitivity,
                  description='Exact per-edge NLL sensitivity (gamma and theta).'),
    EstimatorSpec('approx', 'sensitivity', gamma_fn=compute_edge_sensitivity_gradient,
                  needs_grad=True, compilable=False,
                  description='First-order (gradient) approximation (gamma and theta).'),
    EstimatorSpec('approx_exact_theta', 'sensitivity', gamma_fn=compute_edge_sensitivity_gradient,
                  theta_fn=compute_edge_sensitivity, needs_grad=True, compilable=False,
                  description='First-order approximation for gamma; exact one-row sensitivity for theta.'),
    EstimatorSpec('parameter_approx', 'sensitivity', gamma_fn=compute_edge_sensitivity_parameter,
                  needs_grad=True, compilable=False,
                  description='Linearise the predicted (mean, log_var) in the attention representation, '
                              'then evaluate the NLL exactly at the linearised outputs (gamma and theta).'),
    EstimatorSpec('parameter_approx_exact_theta', 'sensitivity', gamma_fn=compute_edge_sensitivity_parameter,
                  theta_fn=compute_edge_sensitivity, needs_grad=True, compilable=False,
                  description='parameter_approx for gamma; exact one-row sensitivity for theta.'),
    EstimatorSpec('approx_corrected', 'sensitivity', gamma_fn=compute_edge_sensitivity_gradient,
                  correction_fn=compute_edge_sensitivity, needs_grad=True, compilable=False,
                  description='approx + unbiased exact correction on k random parent rows per step '
                              '(gamma and theta both use the corrected delta).'),
    EstimatorSpec('approx_corrected_exact_theta', 'sensitivity', gamma_fn=compute_edge_sensitivity_gradient,
                  theta_fn=compute_edge_sensitivity, correction_fn=compute_edge_sensitivity,
                  needs_grad=True, compilable=False,
                  description='approx_corrected for gamma; exact one-row sensitivity for theta.'),
]}

# Deprecated (reward_mode, exact_theta) spelling -> estimator name.
_LEGACY_REWARD_MODE = {'pos_neg': 'pos_neg', 'exact_sensitivity': 'exact', 'gradient_approx': 'approx'}


def get_estimator(name):
    if name not in ESTIMATORS:
        raise ValueError("grad_estimator must be one of %s (got %r)" % (sorted(ESTIMATORS), name))
    return ESTIMATORS[name]


def legacy_to_estimator(reward_mode=None, exact_theta=False):
    """Map the deprecated --reward_mode / --exact_theta pair to an estimator name."""
    if reward_mode is None:
        reward_mode = 'pos_neg'
    if reward_mode not in _LEGACY_REWARD_MODE:
        raise ValueError("reward_mode must be one of %s (got %r)" % (sorted(_LEGACY_REWARD_MODE), reward_mode))
    if exact_theta:
        if reward_mode != 'gradient_approx':
            raise ValueError("exact_theta=True requires reward_mode='gradient_approx' (got %r)" % (reward_mode,))
        return 'approx_exact_theta'
    return _LEGACY_REWARD_MODE[reward_mode]


def resolve_estimator(grad_estimator=None, reward_mode=None, exact_theta=False):
    """The single place new-style and deprecated arguments are reconciled -> EstimatorSpec."""
    legacy_given = reward_mode is not None or exact_theta
    if grad_estimator is None:
        return get_estimator(legacy_to_estimator(reward_mode, exact_theta))
    if legacy_given and legacy_to_estimator(reward_mode, exact_theta) != grad_estimator:
        raise ValueError("grad_estimator=%r conflicts with deprecated reward_mode=%r / exact_theta=%r"
                         % (grad_estimator, reward_mode, exact_theta))
    return get_estimator(grad_estimator)


def validate_correction_k(spec, correction_k, num_vars):
    """Corrected estimators need 1 <= correction_k <= num_vars; others must not be given one."""
    if spec.correction_fn is None:
        if correction_k is not None:
            raise ValueError("correction_k is only valid with a corrected grad_estimator, not %r" % (spec.name,))
        return
    if correction_k is None:
        raise ValueError("grad_estimator=%r requires correction_k (number of parent rows to compute "
                         "exactly per step, 1 <= k <= num_vars)" % (spec.name,))
    if not (1 <= int(correction_k) <= num_vars):
        raise ValueError("correction_k must satisfy 1 <= k <= num_vars=%d (got %r)" % (num_vars, correction_k))
