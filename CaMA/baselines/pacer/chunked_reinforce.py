"""
Memory-saving drop-in for PACER's REINFORCE training loop (pacer.estimators.fit_reinforce): the n_mc_samples Monte
Carlo samples of each step are processed in chunks of `mc_chunk` instead of all at once (the analogue of ENCO's / CaMA's
graph stacking). The estimator is unchanged.

Why it is exact: upstream vmaps reinforce() over all n_mc_samples at once, which materializes one gradient of every
parameter PER SAMPLE -- for weight_premask that is [n_mc_samples, N, N, hdim] floats (200 x 500 x 500 x 64 = 11.9 GiB at
500 nodes, so PACER does not fit on a 24 GB GPU) -- and then only ever uses means over the samples:
    grads[param]       = mean_s grad_params_s
    logits_grad        = mean_s (fb_s - c) d_logp_logits_s           c = mean_s fb_s  (average control variate)
                       = mean_s fb_s d_logp_logits_s - c mean_s d_logp_logits_s
    bernoulli grad     = the same with d_logbp_bernoulli_logits_s
    train score        = mean_s fb_s (+ regularizer)
Each chunk returns the SUMS of those per-sample terms (reduced inside the jitted function, so only one chunk's
per-sample gradients exist at a time); the step combines them into the same means. The random draws (u, the Bernoulli
graph samples, the minibatch) are made exactly as upstream, from the same keys, before chunking. So the gradients and
the whole optimization are the upstream ones up to floating-point summation order.

Everything else (Adam, the regularizer, metric printing, validation and best-parameter selection) is copied verbatim from
pacer/estimators.py (github.com/mlbio-epfl/PACER, checked against commit ce2bf44). multigpu is not supported.
check_equivalence() compares it with the upstream function on a small problem.
"""
import functools
from collections import defaultdict

import numpy as np


def auto_chunk(n_vars, hdim, n_mc_samples, full_limit=8e9, chunk_target=3e9):
    """Chunk size for --mc_chunk auto: 0 (no chunking, the upstream path) when all samples' first-layer gradients
    ([n_mc_samples, N, N, hdim] float32) fit in full_limit bytes; otherwise the largest divisor of n_mc_samples whose
    chunk stays within chunk_target bytes (a divisor, so every chunk has the same shape and compiles once)."""
    per_sample = 4.0 * n_vars * n_vars * hdim
    if n_mc_samples * per_sample <= full_limit:
        return 0
    cap = max(1, int(chunk_target // per_sample))
    return max(d for d in range(1, n_mc_samples + 1) if n_mc_samples % d == 0 and d <= cap)


def make_fit_reinforce(mc_chunk):
    """fit_reinforce with the same signature as pacer.estimators.fit_reinforce, chunking the MC samples."""
    import jax
    import jax.numpy as jnp
    import optax
    from pacer import estimators as E

    def fit_reinforce(key, objective_value_and_grad_fn, objective_args, params, objective_args_val=None,
                      n_steps=10000, learning_rate=0.1, n_mc_samples=30, batch_size=64, average_control_variate=True,
                      sample_batch_fn=None,
                      optimize_params=['logits', 'weight_premask', 'bias_premask', 'layer_weights', 'layer_biases',
                                       'bernoulli_logits'],
                      dict_metric_fns=None, metrics_freq=200, density='gaussian', multigpu=False, lambd=0):
        if multigpu:
            raise NotImplementedError('chunked fit_reinforce: multigpu is not supported')
        C = mc_chunk
        if C <= 0 or C >= n_mc_samples:
            C = n_mc_samples
        if n_mc_samples % C:
            raise ValueError(f'mc_chunk {C} must divide n_mc_samples {n_mc_samples}')
        n_chunks = n_mc_samples // C

        dim = params['logits'].shape[-1]
        optimizer = optax.adam(learning_rate)
        opt_state = optimizer.init(params)

        scores = defaultdict(list)
        step_scores = []  # train scores
        best_score_val = np.nan
        best_params = None
        dtype = params['logits'].dtype
        eps = jnp.finfo(dtype).eps

        vmap_bernoulli_value = 0
        if 'bernoulli_logits' not in optimize_params:
            vmap_bernoulli_value = None
        reinforce_partial = functools.partial(E.reinforce, objective_value_and_grad_fn)
        vmapped = jax.vmap(reinforce_partial, in_axes=(0, vmap_bernoulli_value, None, None))

        @jax.jit
        def chunk_sums(u_c, bern_c, params, step_args):
            out = vmapped(u_c, bern_c, params, step_args)
            fb = out['fb']
            return {
                'fb': jnp.sum(fb),
                'fb_dl': jnp.sum(fb[..., None] * out['d_logp_logits'], axis=0),
                'dl': jnp.sum(out['d_logp_logits'], axis=0),
                'fb_db': jnp.sum(fb[..., None, None] * out['d_logbp_bernoulli_logits'], axis=0),
                'db': jnp.sum(out['d_logbp_bernoulli_logits'], axis=0),
                'grad_params': jax.tree.map(lambda x: jnp.sum(x, axis=0), out['grad_params']),
            }

        expected_adjacency_regularizer_fn = jax.value_and_grad(E.expected_adjacency_regularizer, argnums=0)

        for i in range(n_steps):
            # Batch sampling (as upstream)
            if sample_batch_fn is None:
                step_objective_args = objective_args
            else:
                key, subkey = jax.random.split(key)
                step_objective_args = sample_batch_fn(objective_args, subkey, batch_size=batch_size)

            # Random samples for permutation and bernoulli probabilities (as upstream: all n_mc_samples at once)
            key, u_key, bp_key = jax.random.split(key, num=3)
            if 'logits' in optimize_params:
                u = jax.random.uniform(u_key, (n_mc_samples, dim), minval=eps, maxval=1 - eps, dtype=dtype)
            else:
                u = jnp.ones((n_mc_samples, dim), dtype=dtype) * jnp.exp(-1)
            if 'bernoulli_logits' in optimize_params:
                bernoulli_samples = jax.random.bernoulli(bp_key, shape=(n_mc_samples, dim, dim),
                                                         p=jax.nn.sigmoid(params['bernoulli_logits'])).astype(dtype)
            else:
                bernoulli_samples = jnp.ones((dim, dim), dtype=dtype)

            # Per-chunk sums of the per-sample terms
            tot = None
            for c in range(n_chunks):
                sl = slice(c * C, (c + 1) * C)
                b_c = bernoulli_samples[sl] if vmap_bernoulli_value == 0 else bernoulli_samples
                s = chunk_sums(u[sl], b_c, params, step_objective_args)
                tot = s if tot is None else jax.tree.map(jnp.add, tot, s)
            n = float(n_mc_samples)
            mean_fb = tot['fb'] / n

            reg_term, reg_grad = expected_adjacency_regularizer_fn(params, lambd)

            # Same gradients as upstream, from the sums
            if average_control_variate:
                logits_grad = tot['fb_dl'] / n - mean_fb * tot['dl'] / n
                bernoulli_logits_grad = tot['fb_db'] / n - mean_fb * tot['db'] / n
            else:
                logits_grad = tot['fb_dl'] / n
                bernoulli_logits_grad = tot['fb_db'] / n

            grads = jax.tree.map(lambda x: x / n if x is not None else 0, tot['grad_params'])
            grads['logits'] = logits_grad + reg_grad['logits']
            grads['bernoulli_logits'] = bernoulli_logits_grad + reg_grad['bernoulli_logits']
            for k, param_grad in grads.items():
                if k not in optimize_params:
                    grads[k] = jax.tree.map(lambda x: jnp.zeros_like(x) if x is not None else 0, param_grad)

            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

            score = np.array(mean_fb + reg_term)
            step_scores.append(score)
            scores['score'].append(score)

            # Printing scores, validation, best params (verbatim upstream)
            if (i + 1) % metrics_freq == 0:
                score = np.array(step_scores).mean()
                print_str = f'Step {i}: Train {score:.3f}'
                if dict_metric_fns is not None:
                    metrics_str = ''
                    for k, v in dict_metric_fns.items():
                        scores[k].append(v(params))
                        metrics_str += f' | {k}: {scores[k][-1]:.3f}'
                    print_str += f'{metrics_str}'
                step_scores = []
                if objective_args_val is not None:
                    ills_out = E.calculate_interventional_loglikelihoods(params, objective_args_val, density)
                    ills = ills_out['unique_regimes_ills']
                    score_val = jnp.mean(-ills)
                    max_score = jnp.max(-ills)
                    scores['score_val'].append(score_val)
                    print_str += f' |  Validation {score_val:.3f}   Max: {max_score:.3f}'
                    if np.isnan(best_score_val) or score_val < best_score_val:
                        best_params = params.copy()
                        best_score_val = score_val
                print(print_str, flush=True)
        if best_params is None:
            best_params = params.copy()
        return {'params': params, 'scores': scores, 'best_params': best_params}

    return fit_reinforce


def install(mc_chunk):
    """Make pacer.PACER.PACER.fit use the chunked loop (PACER.py imports fit_reinforce by name)."""
    P = _pacer_module()
    P.fit_reinforce = make_fit_reinforce(mc_chunk)


def _pacer_module():
    """The pacer/PACER.py MODULE: pacer/__init__.py re-exports the class under the same name, so
    `import pacer.PACER as P` would give the class."""
    import importlib
    return importlib.import_module('pacer.PACER')


def check_equivalence(pacer_repo, n_vars=8, n_steps=60, mc_chunk=25, seed=0):
    """Fit the same small problem with the upstream loop and the chunked one; report the largest differences."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.abspath(pacer_repo), 'src'))
    P = _pacer_module()
    from pacer import estimators as E
    rng = np.random.RandomState(seed)
    W = np.triu(rng.uniform(0.5, 1.5, (n_vars, n_vars)) * (rng.rand(n_vars, n_vars) < 0.4), 1)
    x = rng.randn(2000, n_vars).astype(np.float32)
    for j in range(n_vars):
        x[:, j] += x @ W[:, j]
    masks = np.ones_like(x)
    regimes = np.zeros(len(x), dtype=np.int32)
    res = {}
    for name, fn in (('upstream', E.fit_reinforce), ('chunked', make_fit_reinforce(mc_chunk))):
        P.fit_reinforce = fn
        m = P.PACER(n_vars=n_vars, hdim=16, n_steps=n_steps, n_mc_samples=200, lambd=1.0, seed=seed)
        m.fit(x[:1600], masks[:1600], regimes[:1600], x_val=x[1600:], masks_val=masks[1600:], regimes_val=regimes[1600:])
        res[name] = (np.asarray(m.predict_proba()), np.asarray(m.predict()))
    P.fit_reinforce = E.fit_reinforce
    dp = float(np.max(np.abs(res['upstream'][0] - res['chunked'][0])))
    same_graph = bool(np.array_equal(res['upstream'][1], res['chunked'][1]))
    print(f'max |P(i->j) upstream - chunked| = {dp:.2e}; same thresholded graph: {same_graph}')
    return dp, same_graph


if __name__ == '__main__':
    import os
    import sys
    check_equivalence(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/projects/CaMA_ICLR/external/PACER'))
