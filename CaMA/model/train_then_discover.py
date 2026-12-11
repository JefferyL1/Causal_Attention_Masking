"""
train_then_discover.py

Main script to run model training and causal discovery on observational and interventional data. 
Inspired by gradient-based causal discovery from ENCO. 

Phase 1: Train a unconstrained predictor (e.g. transformer) to model the model the conditional 
distribution of each variable given the others, using both observational and interventional data.

Phase 2: Initialize and train the graph parameters (gamma, theta) on top of pretrained model. Alternate
steps between updating graph parameters using REINFORCE-style gradient estimators and updating conditional
model weights to current graph parameters. 
"""
import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
import wandb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# This folder is self-contained: every module imported below is a flat local copy,
# not the shared transformer_w_mask package, so no ancestor search is needed.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from datasets import ObservationalCategoricalData, InterventionalDataset
from multivariable_flow import create_continuous_model
from utils import get_device
from edge_prefilter import distance_correlation_candidate_mask, cache_path_for
from theta_optimizer import AdamTheta
from metrics import compute_directed_metrics

from graph_fitting import JointGraphFitting, continue_distribution_fitting_step, input_mask_kwargs
from gradient_estimators import ESTIMATORS, resolve_estimator, validate_correction_k


def detect_missing_intervention_nodes(data_int):
    """Indices of variables with no usable interventional data: an empty slice or a
    slice that is entirely NaN (the sentinel for a variable never actually intervened
    on in this dataset, e.g. a subset of proteins in Sachs). Reimplemented locally
    (identical to transformer_w_enco.enco's version) rather than imported across
    packages, keeping the dataset wrappers in datasets.py self-contained.

    Only valid for the RECTANGULAR [num_vars, dataset_size, num_vars] data_int
    convention -- see detect_missing_intervention_nodes_flat for the ragged
    (data_int_flat, data_int_regime) convention InterventionalDataset.from_flat uses."""
    missing = []
    for var_idx in range(data_int.shape[0]):
        samples = data_int[var_idx]
        if samples.shape[0] == 0 or np.all(np.isnan(samples)):
            missing.append(var_idx)
    return missing


def detect_missing_intervention_nodes_flat(regime_idx, num_vars):
    """Ragged-convention counterpart to detect_missing_intervention_nodes: indices
    of variables with zero rows in regime_idx (InterventionalDataset.from_flat's
    (data_interv_flat, regime_idx) input -- see causal_bench_code/to_enco_input.py).
    No NaN check is needed here (unlike the rectangular version) since a ragged
    variable either has real rows or doesn't appear at all -- there is no
    fixed-size slice to pad with NaN sentinels in the first place."""
    present = set(np.unique(regime_idx).tolist())
    return [v for v in range(num_vars) if v not in present]


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_DATASET_DIRNAME_RE = re.compile(r'^data_p(\d+)_e\d+_n\d+_(.+)$')

# Regimes per mixed interventional batch without observational data (with it: InterventionalDataset's default, 8)
MIXED_BATCH_REGIMES_INT_ONLY = 16


def wandb_tags_for(graph_file, dcor_prefilter, model_type, num_layers,
                   restrict_to_skeleton=False, init_skeleton_path=None,
                   neg_gamma_value=None, freeze_gamma_epochs=0):
    """
    Derives wandb tags from a --graph_file path of the form
    ".../data_p{P}_e{E}_n{N}_{mechanism}_{noise}/dag_{i}_data.npz":
      - "n{P}"                       node count
      - mechanism (e.g. "nn", "anm", "linear") -- the suffix's first token
      - "{noise}_noise"              the suffix's remaining token(s), e.g.
                                      "var_gaussian_noise", "nn_noise"
      - prior tag -- one of "dcor_prefilter", "hard_skeleton_prior",
        "soft_skeleton_prior", or "no_filter", based on which Phase-2 candidate/prior
        mechanism is actually active (checked in that priority order: --dcor_prefilter
        first, then --init_skeleton_path + --restrict_to_skeleton for "hard", then
        --init_skeleton_path + --neg_gamma_value for "soft", else "no_filter").
      - "{model_type}_{num_layers}layer"
      - "full_int"
      - "warm_start" (only when freeze_gamma_epochs > 0) -- gamma/theta optimizer
        .step() is skipped for the first freeze_gamma_epochs graph epochs while the
        conditioner keeps adapting, before gamma/theta start moving.
    Falls back to a reduced tag set if the path doesn't match the expected
    data_p*_e*_n*_{suffix} convention (e.g. an ad hoc dataset file).
    """
    dataset_dirname = os.path.basename(os.path.dirname(os.path.abspath(graph_file)))
    if dcor_prefilter:
        filter_tag = "dcor_prefilter"
    elif init_skeleton_path is not None and restrict_to_skeleton:
        filter_tag = "hard_skeleton_prior"
    elif init_skeleton_path is not None and neg_gamma_value is not None:
        filter_tag = "soft_skeleton_prior"
    else:
        filter_tag = "no_filter"
    model_tag = f"{model_type}_{num_layers}layer"
    warm_start_tags = ["warm_start"] if freeze_gamma_epochs > 0 else []
    m = _DATASET_DIRNAME_RE.match(dataset_dirname)
    if not m:
        return ["full_int", filter_tag, model_tag] + warm_start_tags
    num_nodes, suffix = m.groups()
    parts = suffix.split('_', 1)
    mechanism = parts[0]
    noise = parts[1] if len(parts) > 1 else "unknown"
    return ([f"n{num_nodes}", mechanism, f"{noise}_noise", filter_tag, model_tag, "full_int"]
           + warm_start_tags)


# --------------------------------------------------------------------------- #
# Phase 2: joint gamma+theta graph fitting (ENCO's classic estimator, gamma's
# reward from a mixed obs+interventional batch, theta's from the local
# intervention only -- see graph_fitting.py::JointGraphFitting).
# --------------------------------------------------------------------------- #
def init_graph_params(num_vars, lr_gamma, betas_gamma, lr_theta, betas_theta,
                      candidate_mask, device, init_skeleton_mask=None, init_gamma_value=2.0,
                      neg_gamma_value=None, cold_start_gamma=0.0,
                      resume_gamma=None, resume_theta=None):
    """
    init_skeleton_mask (bool tensor, shape [num_vars, num_vars], or None): a previously
    learned UNDIRECTED skeleton (e.g. from a prior undirected/run_enco.py run) to warm-
    start gamma from. Where True, BOTH gamma[i,j] and gamma[j,i] are set to
    init_gamma_value (a moderate, non-saturating positive logit -- NOT pinned -- so
    Phase 2 can still revise/prune it) instead of the usual cold-start 0.

    neg_gamma_value (float or None): if given (and init_skeleton_mask is given), every
    candidate pair NOT in the skeleton is ALSO biased -- set to this (typically negative)
    logit instead of the usual neutral cold-start 0. Still not pinned (unlike
    --restrict_to_skeleton's -9e15), so Phase 2 can still revise a non-skeleton pair
    upward if the data genuinely supports it; this only changes the starting point, not
    the ceiling. None (default) leaves non-skeleton pairs at neutral 0, unbiased either
    way -- the original warm-start-only behavior.

    cold_start_gamma (float): base logit every candidate pair starts at before any
    skeleton warm-start override is applied. Default 0.0 (50/50 sampled-graph density).
    A negative value lowers the cold-start sampled-graph density, which quadratically
    reduces the chance of multi-hop attention detours around any single masked-out
    candidate edge -- see graph_fitting depth-collapse diagnosis.
    """
    gamma = nn.Parameter(torch.full((num_vars, num_vars), cold_start_gamma, device=device))
    if init_skeleton_mask is not None:
        if neg_gamma_value is not None:
            non_skeleton_candidates = candidate_mask.to(device) & ~init_skeleton_mask
            gamma.data[non_skeleton_candidates] = neg_gamma_value
        gamma.data[init_skeleton_mask] = init_gamma_value
    if resume_gamma is not None:
        gamma.data = resume_gamma.to(device).clone()
    gamma.data[~candidate_mask] = -9e15
    gamma_optimizer = torch.optim.Adam([gamma], lr=lr_gamma, betas=betas_gamma)

    theta = nn.Parameter(torch.zeros(num_vars, num_vars, device=device))
    if resume_theta is not None:
        theta.data = resume_theta.to(device).clone()
    theta_optimizer = AdamTheta(theta, lr=lr_theta, beta1=betas_theta[0], beta2=betas_theta[1])

    return gamma, gamma_optimizer, theta, theta_optimizer


SKELETON_NOTE = ("Undirected skeleton: an unordered pair {i, j} is a discovered edge if gamma[i,j] > 0 and/or "
                 "gamma[j,i] > 0, and a true edge if i->j and/or j->i is in adj_matrix. TP = discovered and true, "
                 "FP = discovered but not true, FN = true but not discovered, SHD = FP + FN (each pair counted once; "
                 "direction is not evaluated).")


def print_graph_params(gamma, theta, candidate_mask, epoch, graph_epochs, gamma_only):
    """One Phase-2 line of gamma / theta statistics over the candidate pairs (printed only, nothing saved):
    p_gamma = sigmoid(gamma); theta > 0 orients i -> j; "untouched" = theta still exactly 0 (never updated, i.e.
    neither endpoint's regime has been visited yet); edge probability = sigmoid(gamma) * sigmoid(theta)."""
    cand = candidate_mask.to(gamma.device).bool()
    g = gamma[cand].float()
    p_gamma = torch.sigmoid(g)
    q = torch.quantile(p_gamma, torch.tensor([0.01, 0.5, 0.99], device=g.device)).tolist()
    line = (f"[graph epoch {epoch}/{graph_epochs}] gamma: mean {g.mean():.3f}, >0 {(g > 0).float().mean():.4f}, "
            f"p_gamma q01/q50/q99 {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}, max {p_gamma.max():.3f}")
    if gamma_only:
        edge_prob = p_gamma
    else:
        t = theta[cand].float()
        edge_prob = p_gamma * torch.sigmoid(t)
        line += (f" | theta: untouched {(t == 0).float().mean():.3f}, >0 {(t > 0).float().mean():.3f}, "
                 f"|theta| mean {t.abs().mean():.3f} max {t.abs().max():.2f}")
    line += (f" | edge prob: mean {edge_prob.mean():.3f}, max {edge_prob.max():.3f}, "
             f"#>0.5 {int((edge_prob > 0.5).sum())}, #>0.3 {int((edge_prob > 0.3).sum())}")
    print(line)


def compute_skeleton_metrics(gamma, true_adj_matrix):
    """Undirected-skeleton comparison for --gamma_only mode (no theta at all, so a
    directed (gamma>0)&(theta>0) prediction would always be empty). A pair counts as
    predicted-present if EITHER gamma[i,j]>0 or gamma[j,i]>0; ground truth is
    collapsed the same way (true_adj | true_adj.T). Mirrors undirected/enco.py's
    get_skeleton_report()."""
    binary_matrix = (gamma > 0.0).cpu()
    true_skeleton = true_adj_matrix.bool() | true_adj_matrix.bool().t()
    num_vars = gamma.shape[0]
    n_true = n_spurious = n_missed = 0
    for i in range(num_vars):
        for j in range(i + 1, num_vars):
            predicted = bool(binary_matrix[i, j]) or bool(binary_matrix[j, i])
            actual = bool(true_skeleton[i, j])
            if predicted and actual:
                n_true += 1
            elif predicted and not actual:
                n_spurious += 1
            elif actual and not predicted:
                n_missed += 1
    return {"evaluation": "undirected_skeleton",
            "n_true": n_true, "n_spurious": n_spurious, "n_missed": n_missed,
            "TP": n_true, "FP": n_spurious, "FN": n_missed,
            "precision": n_true / max(n_true + n_spurious, 1), "recall": n_true / max(n_true + n_missed, 1),
            "SHD": n_spurious + n_missed}


def run_graph_fitting(model, obs_loader, int_dataset, usable_vars, num_vars,
                      graph_epochs, graph_iters, num_graphs,
                      lambda_sparse, max_graph_stacking, obs_mask_k, int_mask_k,
                      obs_frac, model_type, lr_gamma, lr_theta, betas_theta,
                      phase2_lr_model, device, true_adj_matrix=None, candidate_mask=None,
                      init_skeleton_mask=None, init_gamma_value=2.0, neg_gamma_value=None,
                      gamma_only=False, cold_start_gamma=0.0, log_wandb=False,
                      resume_gamma=None, resume_theta=None, freeze_gamma_epochs=0,
                      rows_per_graph=None, dedupe_parent_sets=False, autocast_bf16=False,
                      grad_estimator=None, reward_mode=None, exact_theta=False,
                      compile_model=False, correction_k=None, mixed_batch_model_fitting=False):
    """
    Each epoch: graph_iters interleaved steps, each performing ONE continued-fine-tuning
    update (the conditioner keeps training under the current gamma/theta belief, see
    continue_distribution_fitting_step) immediately followed by ONE JointGraphFitting
    update (gamma via plain Adam, theta via AdamTheta) -- fine-tuning and graph-parameter
    learning happen together every step, rather than as two separate blocks per epoch.
    graph_iters is the number of interleaved steps per epoch.

    candidate_mask (bool tensor, shape [num_vars, num_vars], or None): pairs pinned to
    gamma=-9e15 (permanently excluded -- never sampled, never learned as an edge) both
    at init and throughout every candidate-graph draw in JointGraphFitting. None
    (default) excludes only the diagonal. Pass a --dcor_prefilter-derived mask to
    additionally exclude pairs judged marginally independent on observational data,
    before phase 2 (structure learning) ever starts.

    gamma_only (bool): ablation -- theta is not used at all. Graphs (both the ones
    JointGraphFitting scores and the ones the conditioner fine-tunes under) are sampled
    from sigmoid(gamma) directly, so gamma[i,j] and gamma[j,i] are independent edge
    probabilities and both directions of a pair can be present. gamma.grad has no
    sigmoid(theta) factor, theta's reward and gradient are never computed, and
    theta_optimizer.step() is never called, so theta stays at its zero-init.
    candidate_mask still restricts which pairs gamma may use (the diagonal always);
    compute_skeleton_metrics grades the undirected skeleton.

    mixed_batch_model_fitting (bool): the continued fine-tuning's interventional steps use mixed batches over several
    intervened variables (as in Phase 1) instead of one random variable's regime (see
    continue_distribution_fitting_step's mixed_batch).
    """
    t_phase2_start = time.perf_counter()
    if candidate_mask is None:
        candidate_mask = ~torch.eye(num_vars, dtype=torch.bool)
    gamma, gamma_optimizer, theta, theta_optimizer = init_graph_params(
        num_vars, lr_gamma, (0.9, 0.9), lr_theta, betas_theta, candidate_mask, device,
        init_skeleton_mask=init_skeleton_mask, init_gamma_value=init_gamma_value,
        neg_gamma_value=neg_gamma_value, cold_start_gamma=cold_start_gamma,
        resume_gamma=resume_gamma, resume_theta=resume_theta)

    joint_graph = JointGraphFitting(model=model, obs_data_loader=obs_loader,
                                    int_dataset=int_dataset, usable_vars=usable_vars,
                                    num_vars=num_vars, num_graphs=num_graphs,
                                    lambda_sparse=lambda_sparse,
                                    max_graph_stacking=max_graph_stacking,
                                    obs_bert_mask_num=obs_mask_k, int_bert_mask_num=int_mask_k,
                                    candidate_mask=candidate_mask,
                                    rows_per_graph=rows_per_graph,
                                    dedupe_parent_sets=dedupe_parent_sets,
                                    autocast_bf16=autocast_bf16,
                                    grad_estimator=grad_estimator, reward_mode=reward_mode,
                                    exact_theta=exact_theta, compile_model=compile_model,
                                    correction_k=correction_k, gamma_only=gamma_only)
    joint_graph.to(device)

    model_optimizer = torch.optim.Adam(model.parameters(), lr=phase2_lr_model)
    obs_iter_holder = [iter(obs_loader) if obs_loader is not None else None]

    metrics_log = []
    for epoch in range(graph_epochs):
        gamma_frozen = epoch < freeze_gamma_epochs
        dist_losses = []
        # Wall-clock split (synchronised) between the conditioner step and the graph
        # step, plus the estimator's own per-step work counters -- for the fine-tuning
        # efficiency benchmark (notes/finetune_efficiency.md).
        t_dist, t_graph, eval_graphs = 0.0, 0.0, []
        for _ in range(graph_iters):
            t0 = time.perf_counter()
            loss = continue_distribution_fitting_step(
                model, model_optimizer, obs_loader, obs_iter_holder, int_dataset,
                usable_vars, num_vars, gamma, theta, obs_mask_k, model_type, obs_frac, device,
                gamma_only=gamma_only, mixed_batch=mixed_batch_model_fitting)
            dist_losses.append(loss)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            gamma_optimizer.zero_grad()
            theta_optimizer.zero_grad()
            _, theta_mask = joint_graph.perform_update_step(gamma, theta)
            if not gamma_frozen:
                gamma_optimizer.step()
                if not gamma_only:
                    theta_optimizer.step(theta_mask)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t_dist += t1 - t0
            t_graph += time.perf_counter() - t1
            eval_graphs.append(joint_graph.last_stats.get('eval_graphs', num_graphs))
        timing = {"dist_step_seconds": t_dist / graph_iters, "graph_step_seconds": t_graph / graph_iters,
                  "eval_graphs_mean": float(np.mean(eval_graphs)),
                  "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else 0.0}
        print(f"[graph epoch {epoch + 1}/{graph_epochs}] timing: dist_step={timing['dist_step_seconds']:.4f}s "
              f"graph_step={timing['graph_step_seconds']:.4f}s eval_graphs={timing['eval_graphs_mean']:.1f} "
              f"peak_mem={timing['peak_mem_gb']:.2f}GB")

        dist_nll = np.mean(dist_losses) if dist_losses else float('nan')
        if gamma_only:
            if true_adj_matrix is not None:
                m = compute_skeleton_metrics(gamma.detach(), true_adj_matrix)
                m["dist_nll"] = float(dist_nll)
                m.update(timing)
                metrics_log.append(m)
                tag = "GAMMA_FROZEN" if gamma_frozen else "joint"
                print(f"[graph epoch {epoch + 1}/{graph_epochs}] ({tag}) dist_nll={dist_nll:.4f} "
                     f"skeleton: true={m['n_true']} spurious={m['n_spurious']} "
                     f"missed={m['n_missed']} SHD={m['SHD']}")
                if log_wandb:
                    wandb.log({"graph_epoch": epoch + 1, **{k: v for k, v in m.items() if not isinstance(v, str)}})
            else:
                n_edges = int((gamma.detach() > 0).sum().item())
                print(f"[graph epoch {epoch + 1}/{graph_epochs}] dist_nll={dist_nll:.4f} "
                     f"{n_edges} predicted directed pairs (gamma_only)")
        else:
            predicted_adj = (gamma.detach() > 0) & (theta.detach() > 0)
            n_edges = int(predicted_adj.sum().item())
            if true_adj_matrix is not None:
                m = {"evaluation": "directed", **compute_directed_metrics(predicted_adj.cpu(), true_adj_matrix)}
                m["dist_nll"] = float(dist_nll)
                m.update(timing)
                metrics_log.append(m)
                tag = "GAMMA_FROZEN" if gamma_frozen else "joint"
                print(f"[graph epoch {epoch + 1}/{graph_epochs}] ({tag}) dist_nll={dist_nll:.4f} "
                     f"TP={m['TP']} FP={m['FP']} FN={m['FN']} SHD={m['SHD']} "
                     f"reverse={m['reverse']} precision={m['precision']:.3f} recall={m['recall']:.3f}")
                if log_wandb:
                    wandb.log({"graph_epoch": epoch + 1, **{k: v for k, v in m.items() if not isinstance(v, str)}})
            else:
                print(f"[graph epoch {epoch + 1}/{graph_epochs}] dist_nll={dist_nll:.4f} "
                     f"{n_edges} predicted edges")
        print_graph_params(gamma.detach(), theta.detach(), candidate_mask, epoch + 1, graph_epochs, gamma_only)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    phase2_seconds = time.perf_counter() - t_phase2_start
    for m in metrics_log:
        m["phase2_total_seconds"] = phase2_seconds
    print(f"[graph fitting] total Phase-2 time: {phase2_seconds:.1f}s ({phase2_seconds / 60:.1f} min)")

    return gamma.detach(), theta.detach(), metrics_log


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #
def save_results(gamma, theta, true_adj_matrix, metrics_log, save_path, gamma_only=False):
    os.makedirs(save_path, exist_ok=True)
    gamma_np = gamma.cpu().numpy()
    theta_np = theta.cpu().numpy()
    with np.errstate(over='ignore'):  # diagonal is pinned to -9e15; exp() overflows before sigmoid -> 0
        edge_prob = 1 / (1 + np.exp(-gamma_np))
    # gamma_only: theta stays pinned at 0 forever, so (gamma>0)&(theta>0) would always
    # be empty -- grade the undirected skeleton (either direction) instead.
    binary_matrix = (gamma_np > 0.0) if gamma_only else ((gamma_np > 0.0) & (theta_np > 0.0))

    np.save(os.path.join(save_path, "gamma.npy"), gamma_np)
    np.save(os.path.join(save_path, "theta.npy"), theta_np)
    np.save(os.path.join(save_path, "edge_prob_matrix.npy"), edge_prob)
    np.save(os.path.join(save_path, "binary_adjacency.npy"), binary_matrix)
    if true_adj_matrix is not None:
        with open(os.path.join(save_path, "metrics_log.json"), "w") as f:
            json.dump(metrics_log, f, indent=4)

    fig, axes = plt.subplots(1, 2 if true_adj_matrix is None else 3, figsize=(15, 5))
    axes = np.atleast_1d(axes)
    im0 = axes[0].imshow(edge_prob, cmap="viridis", vmin=0, vmax=1)
    axes[0].set_title("Learned edge probability\nsigmoid(gamma)")
    axes[0].set_xlabel("j"); axes[0].set_ylabel("i")
    fig.colorbar(im0, ax=axes[0])

    axes[1].imshow(binary_matrix, cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("Binary adjacency prediction")
    axes[1].set_xlabel("j"); axes[1].set_ylabel("i")

    if true_adj_matrix is not None:
        axes[2].imshow(true_adj_matrix.cpu().numpy(), cmap="viridis", vmin=0, vmax=1)
        axes[2].set_title("Ground truth adjacency")
        axes[2].set_xlabel("j"); axes[2].set_ylabel("i")

    fig.tight_layout()
    fig.savefig(os.path.join(save_path, "graph_fitting_result.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Phase 1: regular-transformer pretraining, mask=None throughout (full attention,
# no gamma/graph structure yet) on a mix of observational and interventional batches.
# --------------------------------------------------------------------------- #
def make_obs_bert_mask(batch_size, num_vars, k, device):
    k = max(1, min(k, num_vars))
    rand_indices = torch.argsort(torch.rand(batch_size, num_vars, device=device), dim=1)[:, :k]
    bert_mask = torch.zeros(batch_size, num_vars, dtype=torch.bool, device=device)
    bert_mask.scatter_(1, rand_indices, True)
    return bert_mask


def pretrain_regular_transformer(model, model_type, obs_loader, int_dataset, num_vars,
                                 usable_vars, pretrain_epochs, pretrain_iters, obs_mask_k,
                                 obs_frac, lr, device, log_wandb=False, warmup_frac=0.1,
                                 compile_model=False, autocast_bf16=False, grad_clip=0.0,
                                 fixed_mask=None, epoch_end_fn=None):
    """
    Each step independently draws either an observational batch (probability obs_frac)
    or a MIXED interventional batch (probability 1 - obs_frac, only if
    int_dataset/usable_vars is non-empty): the batch is split evenly across
    min(len(usable_vars), int_dataset.mixed_batch_regimes) distinct, randomly-chosen intervened
    variables, so no single step's interventional loss is dominated by one variable's
    regime -- every interventional step already sees a random mix of regimes, rather
    than committing its entire batch to whichever single variable random.choice() picked.
    mask=None throughout --
    there's no learned graph yet, so attention is otherwise unrestricted; the only
    masking applied to interventional rows is the intervened= argument itself:

      - Attention: intervened=var_idx (already wired into every model_ENCO.py
        architecture's _build_attn_mask / intervention_mask logic) blocks that node's
        row from attending to any other node. A perfect intervention severs a node's
        dependence on its real parents, so it must not be allowed to use them (or
        anyone else) via attention -- it can still be attended TO by every other node,
        since its own (externally set) value is legitimate evidence for predicting them.
      - NLL: bert_mask is True everywhere except the intervened position, so
        nll[bert_mask] scores every OTHER node's prediction but never asks the model to
        predict a value it didn't generate.

    For model_type='bert' specifically, bert_mask also drives token-replacement value
    masking (x_emb[bert_mask] = mask_emb), so this same bert_mask additionally hides
    every non-intervened node's true value behind the [MASK] token during interventional
    steps -- the same self-copy-prevention reason obs_mask_k exists for observational
    'bert' training, and the standing convention this codebase already uses for 'bert' +
    interventional data elsewhere (see graph_fitting.py's evaluate_likelihoods).
    'full'/'xlnet' are structurally self-blind regardless of bert_mask's contents and are
    unaffected by this side effect -- for them bert_mask only ever selects which
    positions get scored.

    compile_model, autocast_bf16 : bool
        Same flags as main()'s --compile_model/--autocast_bf16, applied to THIS
        function's own forward calls. main() only ever compiles model.condition_mlp
        AFTER Phase 1 finishes (deliberately, so pretrained_model.pt's state_dict keeps
        plain, non-"_orig_mod."-prefixed keys) -- so without this, Phase 1 pretraining
        itself never got any compile/autocast benefit regardless of the flags. If
        compile_model, this function compiles model.condition_mlp for its own duration
        and unwraps it again before returning, so callers (and the pretrained_model.pt
        save right after, in main()) see the same plain module as before.

    fixed_mask : Tensor (num_vars, num_vars) or None
        Attention mask passed as mask= on every step instead of None (1 = query row may attend
        key column), e.g. a fixed causal graph for the transformer_ablation experiments. None
        (default) keeps full attention.
    epoch_end_fn : callable or None
        Called as epoch_end_fn(epoch, obs_nll, int_nll) after each epoch (epoch 1-based; the
        epoch's mean training losses, None when the epoch had no such batch), e.g. to evaluate
        held-out data. model.condition_mlp is still the compiled wrapper at that point.
    """
    if compile_model:
        model.condition_mlp = torch.compile(model.condition_mlp, dynamic=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Linear warmup over the first warmup_frac of total steps, then linear decay to 0
    # over the remainder -- matches the Transcormer paper's recipe (Adam, warmup then
    # linear decay), which this codebase's pretraining previously lacked entirely.
    total_steps = max(1, pretrain_epochs * pretrain_iters)
    warmup_steps = max(1, int(total_steps * warmup_frac))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    obs_iter = iter(obs_loader) if obs_loader is not None else None   # None: interventional-only (obs_frac 0)

    def next_obs_batch():
        nonlocal obs_iter
        try:
            return next(obs_iter)
        except StopIteration:
            obs_iter = iter(obs_loader)
            return next(obs_iter)

    can_intervene = bool(usable_vars) and int_dataset is not None
    MAX_INTERV_MIX_VARS = int_dataset.mixed_batch_regimes if can_intervene else None

    def next_mixed_interv_batch():
        """One interventional step's batch, split evenly across several randomly-chosen
        distinct intervened variables (see docstring above) instead of a single variable's
        regime dominating the whole batch."""
        n_groups = min(len(usable_vars), MAX_INTERV_MIX_VARS)
        group_vars = random.sample(usable_vars, n_groups)
        xs, intervened_list = [], []
        for var_idx in group_vars:
            x_v, _ = int_dataset.get_batch((var_idx,))
            group_size = max(1, x_v.shape[0] // n_groups)
            xs.append(x_v[:group_size])
            intervened_list.append(torch.full((xs[-1].shape[0],), var_idx, dtype=torch.long))
        x = torch.cat(xs, dim=0).to(device)
        intervened = torch.cat(intervened_list, dim=0).to(device)
        batch_size = x.shape[0]
        bert_mask = torch.ones(batch_size, num_vars, dtype=torch.bool, device=device)
        bert_mask[torch.arange(batch_size, device=device), intervened] = False
        return x, intervened, bert_mask

    def clip_step():
        """Clip the global grad norm to grad_clip (if > 0) and remember the PRE-clip norm so the
        epoch line can report how often clipping fired. Kept on-device (no per-step sync)."""
        if grad_clip and grad_clip > 0:
            clip_norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).detach())

    for epoch in range(pretrain_epochs):
        obs_losses, int_losses = [], []
        clip_norms = []
        for _ in range(pretrain_iters):
            optimizer.zero_grad()

            if can_intervene and random.random() >= obs_frac:
                x, intervened, bert_mask = next_mixed_interv_batch()

                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=autocast_bf16):
                    nll = model(x, mask=fixed_mask, bert_mask=bert_mask, intervened=intervened)
                loss = nll.float().mean()
                loss.backward()
                clip_step()
                optimizer.step()
                scheduler.step()
                int_losses.append(loss.item())
            else:
                items = next_obs_batch()
                x = items[0].to(device)
                batch_size = x.shape[0]
                if len(items) > 2:
                    bert_mask = items[2].to(device)  # mask provided with the data: predict/score only those nodes
                else:
                    bert_mask = (make_obs_bert_mask(batch_size, num_vars, obs_mask_k, device)
                                if model_type == 'bert' else None)

                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=autocast_bf16):
                    nll = model(x, mask=fixed_mask, bert_mask=bert_mask, intervened=None,
                                **input_mask_kwargs(model, bert_mask if len(items) > 2 else None))
                loss = nll.float().mean()
                loss.backward()
                clip_step()
                optimizer.step()
                scheduler.step()
                obs_losses.append(loss.item())

        obs_str = f"{np.mean(obs_losses):.4f}" if obs_losses else "n/a"
        int_str = f"{np.mean(int_losses):.4f}" if int_losses else "n/a"
        clip_str = ""
        if clip_norms:
            norms = torch.stack(clip_norms)
            clip_str = (f" | grad_clip={grad_clip:g} clipped {int((norms > grad_clip).sum().item())}/{len(norms)} steps,"
                        f" max_pre_clip_norm={norms.max().item():.2f}")
        print(f"[pretrain epoch {epoch + 1}/{pretrain_epochs}] obs_nll={obs_str} int_nll={int_str}{clip_str}")
        if log_wandb:
            wandb.log({"pretrain_epoch": epoch + 1,
                      "pretrain_obs_nll": np.mean(obs_losses) if obs_losses else None,
                      "pretrain_int_nll": np.mean(int_losses) if int_losses else None})
        if epoch_end_fn is not None:
            epoch_end_fn(epoch + 1, float(np.mean(obs_losses)) if obs_losses else None,
                         float(np.mean(int_losses)) if int_losses else None)

    if compile_model:
        model.condition_mlp = model.condition_mlp._orig_mod


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # base args
    parser.add_argument('--graph_file', type=str, required=True,
                        help="npz with 'data_obs' and/or interventional data ('data_int' or 'data_int_flat'+"
                             "'data_int_regime'); an error if it has neither. Without usable interventional data "
                             "--gamma_only is turned on automatically; without 'data_obs' training is "
                             "interventional-only (mixed interventional batches replace the observational ones, "
                             "--obs_frac is ignored). Optionally 'adj_matrix' (ground truth, used only for "
                             "metrics; if absent an empty N x N adjacency is used, N = number of variables, and no "
                             "ground-truth metrics are computed -- recorded in the log and output.json)")
    parser.add_argument('--save_path', type=str, required=True,
                        help="Directory to save training results")
    parser.add_argument('--model_type', type=str, default='full', choices=['bert', 'full', 'xlnet', 'bidi_xlnet'])
    parser.add_argument('--loss_type', type=str, default='nll', choices=['nll', 'mse'],
                        help="Conditional-density loss: 'nll' = NLL with the learned per-node conditional distribution," \
                        "'mse' = fixed unit variance.")
    parser.add_argument('--use_flow_model', action='store_true',
                        help="Use a Deep Sigmoidal Flow density head (non-Gaussian) instead of the Gaussian "
                        "mean/log_var head. Only with --loss_type nll and not the "
                        "parameter_approx* estimators (they linearise the Gaussian mean/log_var).")
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=1)
    parser.add_argument('--sigmoid_attn', action='store_true',
                        help="Sigmoid attention, only used by full model with 1-layer, and enables" \
                        "edge_sensitivity gradient estimation.")
    parser.add_argument('--sigmoid_logn_bias', action=argparse.BooleanOptionalAction, default=None,
                        help="Only with --sigmoid_attn; shift the pre-sigmoid attention scores by -log(N) " \
                        "so the unnormalized weights sum to ~1 per row at initialization like softmax. See" \
                        "'Theory, Analysis, and Best Practices for Sigmoid Self-Attention' for more info.")
    parser.add_argument('--sigmoid_qk_norm', action='store_true',
                        help="Only with --sigmoid_attn (model_type full/transformer): LayerNorm the per-head queries "
                        "and keys before the attention dot product ('QK norm'; Ramapuram et al. 2024, "
                        "arXiv:2409.04431). Adds parameters, so a checkpoint must be loaded with the same setting.")
    parser.add_argument('--pre_ln', action='store_true',
                        help="Pre-LN transformer block (model_type full/transformer) instead of the default post-LN one: "
                        "LayerNorm on each sublayer's input, raw residual stream, plus a final LayerNorm before the "
                        "output projection. Adds parameters (final_norm.*), so a checkpoint must be loaded with the same "
                        "setting. Not supported by the edge_sensitivity (gradient_approx / exact_theta) estimators.")
    parser.add_argument('--grad_clip', type=float, default=0.0,
                        help="Gradient clipping to limit gradient norm to maxmimum value during Phase 1" \
                        "pretraining to avoid noisy gradient bursts. 0 = off (default).")
    parser.add_argument('--fixed_order', action=argparse.BooleanOptionalAction, default=True,
                        help="Controls node ordering for bidi_xlnet: True = fixed original order (default), " \
                        "False = random order per batch.")
    parser.add_argument('--sample_size_obs', type=int, default=5000)
    parser.add_argument('--sample_size_inters', type=int, default=500,
                        help='Samples per intervened variable to use, if data_int is present.')
    parser.add_argument('--save_model', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--wandb', dest='use_wandb', action='store_true', default=True,
                        help="Log to wandb. On by default.")
    parser.add_argument('--no_wandb', dest='use_wandb', action='store_false',
                        help="Disable wandb logging.")
    parser.add_argument('--wandb_project', type=str, default='GRNTransformer')
    parser.add_argument('--wandb_group', type=str, default='full_interventional',
                        help="wandb group -- buckets every run from this sweep into one "
                             "named experiment within --wandb_project.")

    # Phase 1: Pretraining
    parser.add_argument('--pretrain_epochs', type=int, default=30)
    parser.add_argument('--pretrain_iters', type=int, default=100, help='Update steps per pretrain epoch.')
    parser.add_argument('--warmup_frac', type=float, default=0.1,
                        help='Fraction of total Phase-1 steps used for linear LR warmup; '
                             'LR then decays linearly to 0 over the remaining steps.')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=5e-3)
    parser.add_argument('--obs_mask_k', type=int, default=-1,
                        help="Nodes randomly token-masked per observational sample. >1 for BERT" \
                        "and -1 for full/xlnet (predicts all per-node conditionals)")
    parser.add_argument('--obs_frac', type=float, default=0.5,
                        help="Probability that a given phase-1 training step draws an "
                             "observational batch vs interventional one.")
    parser.add_argument('--mixed_batch_model_fitting_during_graph', action='store_true',
                        help="Phase 2's continued model fitting: an interventional step's batch is spread over several "
                             "randomly chosen intervened variables (get_mixed_batch, as in Phase 1) instead of one "
                             "random variable's regime. Interventional-only data always uses mixed batches.")
    parser.add_argument('--partial_interv_frac', type=float, default=1.0,
                        help="Fraction [0, 1] of usable_vars to actually keep interventional "
                             "data for, simulating an incomplete experimental design (fewer nodes"
                             "with available interventions). Default is 1, uses all the interventional"
                             "data. 0 removes every intervention, which turns on --gamma_only automatically.")

    # Phase 2: Graph Parameter Fitting
    parser.add_argument('--graph_epochs', type=int, default=5, help="Epochs of graph fitting.")
    parser.add_argument('--graph_iters', type=int, default=100,
                        help='Number of iterations per epoch: each iteration does one graph parameter' \
                        'update and one model update.')
    parser.add_argument('--phase2_lr_model', type=float, default=None,
                        help='Learning rate for model fine-tuning in phase 2. Default: --lr.')
    parser.add_argument('--num_graphs', type=int, default=100, 
                        help='Candidate graphs sampled per gamma/theta update.')
    parser.add_argument('--max_graph_stacking', type=int, default=200,
                        help = "Maximum number of candidate graphs to stack for a single forward pass. " \
                        "Reduces memory usage at the cost of more forward passes. Default 200.")
    parser.add_argument('--grad_estimator', type=str, default=None, choices=sorted(ESTIMATORS),
                        help="Phase-2 gamma/theta gradient estimator (default pos_neg). "
                             "'pos_neg': Monte Carlo pos_grads-neg_grads split (use --num_graphs ~100). "
                             "'exact': exact per-edge NLL sensitivity; 'approx': its cheaper "
                             "first-order approximation; 'approx_exact_theta': approx for gamma but "
                             "exact (one-row) sensitivity for theta. The sensitivity estimators need "
                             "far fewer graphs (--num_graphs ~5), require --model_type full "
                             "--sigmoid_attn --num_layers 1, and cannot be combined with "
                             "--dedupe_parent_sets. See gradient_estimators.py to add one.")
    parser.add_argument('--reward_mode', type=str, default=None,
                        choices=['pos_neg', 'exact_sensitivity', 'gradient_approx'],
                        help="DEPRECATED alias for --grad_estimator (pos_neg / exact_sensitivity=exact / "
                             "gradient_approx=approx).")
    parser.add_argument('--exact_theta', action='store_true',
                        help="DEPRECATED: with --reward_mode gradient_approx, same as "
                             "--grad_estimator approx_exact_theta.")
    parser.add_argument('--correction_k', type=int, default=None,
                        help="Only for 'approx_corrected' grad_estimator which randomly selects k parent nodes" \
                        "to compute exact sensitivity to correct all rows of estimation. Unbiased but increases" \
                        "variance.")
    parser.add_argument('--int_mask_k', type=int, default=-1,
                        help="Masking count for interventional rows in phase 2's "
                             "graph fitting, besides the always-excluded intervened node. "
                             "-1 masks every non-intervened node for prediction of all"
                             "per-node distributions.")
    parser.add_argument('--lambda_sparse', type=float, default=0.004)
    parser.add_argument('--lr_gamma', type=float, default=2e-2)
    parser.add_argument('--lr_theta', type=float, default=1e-1)
    parser.add_argument('--betas_theta', type=float, nargs=2, default=(0.9, 0.999))
    parser.add_argument('--freeze_gamma_epochs', type=int, default=0,
                        help="Number of INITIAL graph_epochs during which graph parameters" \
                        "are frozen to let Phase 1 model adapt to graph sampling. Default 0 = no freezing.")
    parser.add_argument('--cold_start_gamma', type=float, default=0.0,
                        help="Base gamma logit every candidate pair at beginning of training." \
                        "Controls initial sparsity of graph. Default = 0.0, 50/50 chance of sampling" \
                        "each edge.")
    parser.add_argument('--gamma_only', action='store_true',
                        help="Only learn gamma: graphs are sampled from sigmoid(gamma) directly (edges in "
                             "both directions of a pair are allowed), theta's gradient is not computed and "
                             "theta is never updated. Evaluated against the undirected skeleton via "
                             "compute_skeleton_metrics. Turned on automatically when there is no usable "
                             "interventional data (none in --graph_file, all NaN, or --partial_interv_frac 0).")
    
    # dcor / prior initialization
    parser.add_argument('--dcor_prefilter', action='store_true',
                        help="Before phase 2, permanently exclude (pin gamma=-9e15) any pair "
                             "that was prefiltered out. Structure learning never sees these pairs." \
                             "Recalculates dcor or loades from '*_prefilter_dcor.npy'")
    parser.add_argument('--dcor_epsilon', type=float, default=0.05,
                        help="Minimum distance correlation required to keep a pair as a "
                             "phase-2 candidate edge. Only used with --dcor_prefilter.")
    parser.add_argument('--dcor_max_samples', type=int, default=4000,
                        help="Subsample data_obs to at most this many rows before computing "
                             "distance correlation. Only used with --dcor_prefilter.")
    parser.add_argument('--init_skeleton_path', type=str, default=None,
                        help="Path to a previously learned UNDIRECTED skeleton (boolean .npy file)" \
                        "to initialize gamma parameters for Phase 2 (soft constraint).")
    parser.add_argument('--init_gamma_value', type=float, default=2.0,
                        help="Initial gamma logit for skeleton edges when --init_skeleton_path "
                             "is given. 2.0 -> sigmoid=0.88 (confident but not saturated).")
    parser.add_argument('--neg_gamma_value', type=float, default=None,
                        help="Every candidate pair NOT in the skeleton is ALSO biased to this "
                        "(typically negative) gamma logit instead of the neutral cold-start 0" \
                        "None (default): non-skeleton pairs stay neutral (plain warm-start).")
    parser.add_argument('--restrict_to_skeleton', action='store_true',
                        help="Requires --init_skeleton_path. Uses skeleton as hard prior. Overrides "
                             "--dcor_prefilter if both are given.")

    # efficiency parameters
    parser.add_argument('--rows_per_graph', type=int, default=None,
                        help="Evaluate each sampled graph on only this many rows." \
                        "Default None = every graph sees the whole batch.")
    parser.add_argument('--dedupe_parent_sets', action='store_true',
                        help="Exact speedup for --model_type full --num_layers 1: evaluate each "
                             "node's distinct sampled parent sets once instead of all --num_graphs "
                             "graphs (see graph_fitting.py::JointGraphFitting).")
    parser.add_argument('--autocast_bf16', action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate the sampled graphs under bfloat16 autocast (the graph step), AND "
                             "Phase 1 pretraining's own forward passes (see pretrain_regular_transformer). "
                             "Not bit-exact, but matched baseline SHD/TPR/FDR within seed noise in "
                             "the efficiency benchmark (notes/finetune_efficiency.md) and gives ~5x "
                             "combined with --compile_model, so it defaults on. Pass "
                             "--no-autocast_bf16 to disable.")
    parser.add_argument('--compile_model', action=argparse.BooleanOptionalAction, default=True,
                        help="Also compiles Phase 1 pretraining's own forward passes (see "
                             "pretrain_regular_transformer), independently of Phase 2. For "
                             "--reward_mode pos_neg (default): torch.compile the conditioner "
                             "(exact; fuses the mask/softmax/LayerNorm elementwise chains). For "
                             "--reward_mode exact_sensitivity/gradient_approx: torch.compile the "
                             "edge_sensitivity.py sensitivity functions instead (compiling the "
                             "conditioner is a no-op there -- see JointGraphFitting's compile_model "
                             "docstring). Both are bit-exact (fuses kernels, changes no math). Costs "
                             "~1 min of compilation per distinct input shape at the start of each "
                             "phase; defaults on since it is bit-exact and ~2x by itself. Pass "
                             "--no-compile_model to disable.")
    parser.add_argument('--tf32', action='store_true',
                        help="Allow TF32 tensor-core matmuls (torch default is full fp32).")
    parser.add_argument('--resume_from', type=str, default=None,
                        help="Path to a previous run's --save_path directory. Loads "
                             "post_graph_fitting_model.pt (falls back to "
                             "pretrained_model.pt if that's missing) as the model's "
                             "starting weights and gamma.npy/theta.npy as gamma/theta's "
                             "starting values (overriding cold-start/skeleton-warm-start), "
                             "then continues for --graph_epochs MORE epochs. Phase 1 "
                             "pretraining is skipped entirely when this is given.")
    parser.add_argument('--pretrained_model_path', type=str, default=None,
                        help="Path to a pretrained_model.pt checkpoint containing ONLY Phase 1 "
                             "weights (e.g. produced by run_pretrained_transformers_sweep.sh, "
                             "which runs --graph_epochs 0 -- no gamma/theta ever fit). If the "
                             "file exists, its weights are loaded and Phase 1 pretraining is "
                             "skipped entirely; Phase 2 still starts gamma/theta fresh (cold "
                             "start / --init_skeleton_path warm-start, as configured) since no "
                             "gamma.npy/theta.npy exist for such a checkpoint. If the file "
                             "doesn't exist, falls back to running Phase 1 pretraining from "
                             "scratch as usual (not an error). Ignored if --resume_from is set.")
    return parser


def check_checkpoint_sigmoid_norm(ckpt_path, args):
    """The -log(N) sigmoid normalization is a constant, not a parameter, so a state_dict loads
    fine under either setting -- but the weights were trained for only one of them, and loading
    them under the other silently scores a different function. Compare against the args.json
    the run that saved this checkpoint wrote next to it (a missing key means the checkpoint
    predates the option, i.e. unnormalized). Only relevant for sigmoid attention."""
    if not args.sigmoid_attn:
        return
    meta_path = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "args.json")
    if not os.path.exists(meta_path):
        print(f"[WARN] no args.json next to {ckpt_path!r}; cannot verify it was trained with "
              f"sigmoid_logn_bias={args.sigmoid_logn_bias}.")
        return
    saved = json.load(open(meta_path))
    if not saved.get("sigmoid_attn", False):
        raise ValueError(f"{ckpt_path!r} was trained with softmax attention but this run uses --sigmoid_attn.")
    if bool(saved.get("pre_ln", False)) != bool(args.pre_ln):
        raise ValueError(f"{ckpt_path!r} was trained with pre_ln={bool(saved.get('pre_ln', False))} "
                         f"but this run has pre_ln={bool(args.pre_ln)}.")
    if bool(saved.get("sigmoid_qk_norm", False)) != bool(args.sigmoid_qk_norm):
        raise ValueError(f"{ckpt_path!r} was trained with sigmoid_qk_norm={bool(saved.get('sigmoid_qk_norm', False))} "
                         f"but this run has sigmoid_qk_norm={bool(args.sigmoid_qk_norm)}.")
    trained_with = bool(saved.get("sigmoid_logn_bias", False))
    if trained_with != bool(args.sigmoid_logn_bias):
        raise ValueError(
            f"{ckpt_path!r} was trained with sigmoid_logn_bias={trained_with} but this run has "
            f"sigmoid_logn_bias={bool(args.sigmoid_logn_bias)}; loading would silently score a "
            f"different function. Pass --{'' if trained_with else 'no-'}sigmoid_logn_bias to match it.")


def main():
    args = get_parser().parse_args()
    # Resolve the sigmoid -log(N) normalization: on by default for the sigmoid full/transformer
    # model, off otherwise; an explicit --sigmoid_logn_bias with anything else is an error
    # (create_continuous_model also checks this, but failing here is earlier and clearer).
    sigmoid_capable = bool(args.sigmoid_attn and args.model_type in ('full', 'transformer'))
    if args.use_flow_model and args.loss_type != 'nll':
        raise ValueError("--use_flow_model requires --loss_type nll.")
    if args.sigmoid_logn_bias is None:
        args.sigmoid_logn_bias = sigmoid_capable
    elif args.sigmoid_logn_bias and not sigmoid_capable:
        raise ValueError("--sigmoid_logn_bias requires --sigmoid_attn with --model_type full/transformer.")
    if args.sigmoid_qk_norm and not sigmoid_capable:
        raise ValueError("--sigmoid_qk_norm requires --sigmoid_attn with --model_type full/transformer.")
    if args.pre_ln and args.model_type not in ('full', 'transformer'):
        raise ValueError("--pre_ln requires --model_type full/transformer.")
    # Fold deprecated --reward_mode/--exact_theta into --grad_estimator now, so a conflict
    # fails before Phase 1 instead of after it.
    args.grad_estimator = resolve_estimator(args.grad_estimator, args.reward_mode, args.exact_theta).name
    if args.use_flow_model and args.grad_estimator.startswith('parameter_approx'):
        raise ValueError(f"--use_flow_model does not support --grad_estimator {args.grad_estimator!r}: it "
                         f"linearises the Gaussian (mean, log_var) channels. Use pos_neg, exact, approx*.")
    set_seed(args.seed)
    device = get_device()
    os.makedirs(args.save_path, exist_ok=True)
    with open(os.path.join(args.save_path, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

    graph_arr = np.load(args.graph_file)
    data_obs = graph_arr['data_obs'] if 'data_obs' in graph_arr else None
    has_obs = data_obs is not None
    is_ragged = 'data_int_flat' in graph_arr and 'data_int_regime' in graph_arr
    has_int_input = is_ragged or 'data_int' in graph_arr
    if not has_obs and not has_int_input:
        raise ValueError(f"--graph_file {args.graph_file!r} has neither observational data ('data_obs') nor "
                         "interventional data ('data_int' or 'data_int_flat'+'data_int_regime'): nothing to learn from")
    # An all-NaN adj_matrix means "no ground-truth graph" (as a missing key does); .bool() would read NaN as True,
    # i.e. a complete graph.
    has_adj_matrix = 'adj_matrix' in graph_arr and not (
        np.issubdtype(graph_arr['adj_matrix'].dtype, np.floating) and np.isnan(graph_arr['adj_matrix']).all())
    if has_adj_matrix:
        adj_matrix = graph_arr['adj_matrix']
        num_vars = adj_matrix.shape[0]
        true_adj_matrix = torch.from_numpy(adj_matrix).bool()
    else:
        # No ground-truth graph in the input (e.g. data generated from a foundation model): use an EMPTY N x N
        # adjacency, with N = number of variables (columns) of data_obs (or of the interventional data when there
        # is no data_obs), and skip every ground-truth metric.
        num_vars = (data_obs.shape[1] if has_obs else
                    graph_arr['data_int_flat'].shape[1] if is_ragged else graph_arr['data_int'].shape[2])
        adj_matrix = np.zeros((num_vars, num_vars), dtype=np.int64)
        true_adj_matrix = None
        print(f"[WARN] --graph_file {args.graph_file!r} has no 'adj_matrix' (missing or all NaN): no ground-truth graph. Using an "
              f"empty {num_vars} x {num_vars} adjacency (N taken from the data's variable count); SHD / precision / "
              f"recall / skeleton metrics are NOT computed and metrics_log.json is not written.")
    validate_correction_k(ESTIMATORS[args.grad_estimator], args.correction_k, num_vars)  # fail before Phase 1

    # Optional per-entry 'mask' (e.g. experiments/scFM/scGPT/observational/generate_obs_data.py: True = value
    # predicted by the foundation model): it becomes the observational bert mask -- only those nodes are
    # predicted and scored. With 'split' + 'cell_index', keep only rows of cells that were in the foundation
    # model's fine-tuning train split (split == 0).
    if not has_obs and ('mask' in graph_arr or 'split' in graph_arr):
        raise ValueError("'mask' / 'split' in --graph_file describe 'data_obs' rows, but there is no 'data_obs'")
    obs_bert_mask = graph_arr['mask'].astype(bool) if 'mask' in graph_arr else None
    if obs_bert_mask is not None and obs_bert_mask.shape != data_obs.shape:
        raise ValueError(f"'mask' shape {obs_bert_mask.shape} does not match 'data_obs' shape {data_obs.shape}")
    obs_rows_in_file = int(data_obs.shape[0]) if has_obs else 0
    split_filter = None
    if 'split' in graph_arr:
        if 'cell_index' not in graph_arr:
            raise ValueError("'split' is per cell and needs 'cell_index' (row -> cell) to select rows")
        keep = graph_arr['split'][graph_arr['cell_index']] == 0
        if not keep.any():
            raise ValueError("No rows of cells with split == 0 (foundation-model training cells)")
        data_obs = data_obs[keep]
        obs_bert_mask = obs_bert_mask[keep] if obs_bert_mask is not None else None
        split_filter = {"kept_split": 0, "rows_kept": int(keep.sum()), "rows_in_file": obs_rows_in_file}
        print(f"[INFO] 'split' in --graph_file: keeping the {int(keep.sum())}/{obs_rows_in_file} data_obs rows of "
              f"cells with split == 0 (in the foundation model's training split).")
    if obs_bert_mask is not None:
        has_target = obs_bert_mask.any(axis=1)
        if not has_target.all():
            print(f"[INFO] Dropping {int((~has_target).sum())} data_obs rows with no masked entry (nothing to score).")
            data_obs, obs_bert_mask = data_obs[has_target], obs_bert_mask[has_target]
        print(f"[INFO] 'mask' in --graph_file: used as the observational bert mask ({obs_bert_mask.mean():.1%} of "
              f"entries); only masked nodes are predicted and contribute to the loss and the graph rewards"
              + (f" (overrides --obs_mask_k)." if args.model_type == 'bert' or args.obs_mask_k > 0 else "."))

    if has_obs and args.sample_size_obs < data_obs.shape[0]:
        perm = np.random.permutation(data_obs.shape[0])[:args.sample_size_obs]
        data_obs = data_obs[perm]
        obs_bert_mask = obs_bert_mask[perm] if obs_bert_mask is not None else None

    int_dataset, usable_vars, missing_vars = None, [], list(range(num_vars))
    gamma_only_auto, no_int_reason = False, None
    if has_int_input:
        if is_ragged:
            # Ragged convention (causal_bench_code/to_enco_input.py): a different
            # number of interventional rows per variable, kept exactly as given --
            # no --sample_size_inters truncation applies here (there is no single
            # rectangular array to subsample from; truncating per-regime would
            # mean re-implementing --sample_size_inters as a per-regime cap, which
            # this convention deliberately does not do, since the whole point of
            # using it is to keep every row as-is).
            print("[INFO] Ragged interventional input (data_int_flat/data_int_regime) -- "
                 "--sample_size_inters is ignored; every interventional row is kept as-is.")
            missing_vars = detect_missing_intervention_nodes_flat(graph_arr['data_int_regime'], num_vars)
        else:
            data_int = graph_arr['data_int']
            if args.sample_size_inters < data_int.shape[1]:
                data_int = data_int[:, np.random.permutation(data_int.shape[1])[:args.sample_size_inters], :]
            missing_vars = detect_missing_intervention_nodes(data_int)

        usable_vars = [v for v in range(num_vars) if v not in missing_vars]
        if missing_vars:
            print(f"[INFO] Skipping {len(missing_vars)}/{num_vars} variables with no usable "
                  f"interventional data: {missing_vars}")

        if args.partial_interv_frac < 1.0:
            # Seeded by the DATASET directory name (not --seed alone, and not per-dag/
            # per-model/per-prefilter-choice), so the same target-drop set is picked
            # identically across every dag in this dataset, every model_type, and
            # regardless of --dcor_prefilter -- as long as the dataset directory name
            # and --seed match. Drawn from the full [0, num_vars) universe rather than
            # usable_vars itself, so a dag with its own missing_vars quirks still targets
            # the same node indices as every other dag in the dataset.
            dataset_dirname = os.path.basename(os.path.dirname(os.path.abspath(args.graph_file)))
            n_drop = round(num_vars * (1 - args.partial_interv_frac))
            drop_set = set(random.Random(f"{args.seed}:{dataset_dirname}").sample(range(num_vars), n_drop))
            usable_vars = [v for v in usable_vars if v not in drop_set]
            print(f"[INFO] --partial_interv_frac={args.partial_interv_frac} (dataset={dataset_dirname!r}): "
                  f"keeping interventional data for {len(usable_vars)}/{num_vars} variables "
                  f"(targeted for removal: {sorted(drop_set)}).")

        with open(os.path.join(args.save_path, "usable_interv_vars.json"), "w") as f:
            json.dump({
                "num_vars": num_vars,
                "usable_vars": usable_vars,
                "missing_vars": sorted(missing_vars),
                "partial_interv_frac": args.partial_interv_frac,
            }, f, indent=4)

        if not usable_vars:
            if not has_obs:
                raise ValueError("No observational data ('data_obs') and no usable interventional data (the "
                                 "interventional data is empty / all NaN for every variable"
                                 + (f", or --partial_interv_frac={args.partial_interv_frac} removed every "
                                    "intervention" if args.partial_interv_frac < 1.0 else "") + "): nothing to learn from")
            pass  # every intervention is missing or dropped: observational-only (gamma_only), see below
        elif is_ragged:
            data_int_flat = graph_arr['data_int_flat']
            nan_mask = np.isnan(data_int_flat)
            if nan_mask.any():
                col_means = np.nanmean(data_obs if has_obs else data_int_flat, axis=0)
                data_int_flat = np.where(nan_mask, col_means[None, :], data_int_flat)
                print(f"[INFO] Mean-imputed {int(nan_mask.sum())} scattered NaN entries in data_int_flat.")
            int_dataset = InterventionalDataset.from_flat(
                data_int_flat, graph_arr['data_int_regime'], num_vars, args.batch_size,
                adj_matrix=adj_matrix if adj_matrix.any() else None)
        else:
            nan_mask = np.isnan(data_int)
            if nan_mask.any():
                col_means = np.nanmean(data_obs if has_obs else data_int.reshape(-1, num_vars), axis=0)
                data_int = np.where(nan_mask, col_means[None, None, :], data_int)
                print(f"[INFO] Mean-imputed {int(nan_mask.sum())} scattered NaN entries in data_int.")
            int_dataset = InterventionalDataset(data_int, args.batch_size, adj_matrix)

    if usable_vars:
        print(f"[INFO] Phase 1 will mix in interventional batches for {len(usable_vars)}/{num_vars} "
              f"variables (--obs_frac={args.obs_frac}). Phase 2's joint gamma+theta graph "
              f"fitting requires the same interventional data for theta's local-intervention "
              f"contrast.")
        if not has_obs:
            if args.obs_frac != 0.0:
                print(f"[INFO] No 'data_obs': --obs_frac {args.obs_frac} ignored (set to 0).")
            args.obs_frac = 0.0
            int_dataset.mixed_batch_regimes = MIXED_BATCH_REGIMES_INT_ONLY
            print("[INFO] Interventional-only: every training batch is a mixed interventional batch (rows spread "
                  f"over up to {MIXED_BATCH_REGIMES_INT_ONLY} randomly chosen intervened variables, each row's own "
                  "intervened node unscored). "
                  "Phase 2's gamma reward uses such a batch in place of the observational one, plus the current "
                  "regime's batch; theta's reward is unchanged (current regime only).")
    else:
        # No usable interventional data (none in the file, all-NaN / empty for every variable, or all dropped by
        # --partial_interv_frac): theta has no reward source, so learn gamma alone from observational data and
        # evaluate the undirected skeleton.
        if not has_int_input:
            no_int_reason = "no 'data_int' (or 'data_int_flat'+'data_int_regime') in --graph_file"
        elif len(missing_vars) == num_vars:
            no_int_reason = "the interventional data is empty or all NaN for every variable"
        else:
            no_int_reason = f"--partial_interv_frac={args.partial_interv_frac} removed every intervention"
        gamma_only_auto = not args.gamma_only
        args.gamma_only = True
        print(f"[WARN] No usable interventional data ({no_int_reason}): "
              + ("--gamma_only turned on automatically. " if gamma_only_auto else "")
              + "Training is observational-only: graphs are sampled from sigmoid(gamma), theta is not learned, "
                "and graph metrics are UNDIRECTED SKELETON metrics (a pair is an edge if gamma[i,j] > 0 and/or "
                "gamma[j,i] > 0).")

    with open(os.path.join(args.save_path, "output.json"), "w") as f:
        json.dump({"graph_file": args.graph_file, "adj_matrix_provided": has_adj_matrix, "num_vars": int(num_vars),
                   "data_obs_shape": list(data_obs.shape) if has_obs else None,
                   "interventional_only": not has_obs,
                   "ground_truth_metrics_computed": has_adj_matrix,
                   "note": None if has_adj_matrix else
                   f"No 'adj_matrix' in the input: an empty {num_vars} x {num_vars} adjacency was used, "
                   "no ground-truth metrics were computed, and metrics_log.json was not written.",
                   "interventional_vars_used": len(usable_vars),
                   "obs_rows_used": int(data_obs.shape[0]) if has_obs else 0,
                   "obs_bert_mask_from_data": obs_bert_mask is not None,
                   "obs_bert_mask_fraction": None if obs_bert_mask is None else float(obs_bert_mask.mean()),
                   "split_filter": split_filter,
                   "gamma_only": bool(args.gamma_only),
                   "gamma_only_auto_enabled": bool(gamma_only_auto),
                   "gamma_only_auto_reason": no_int_reason,
                   "evaluation": "undirected_skeleton" if args.gamma_only else "directed",
                   "evaluation_note": SKELETON_NOTE if args.gamma_only else
                   "Directed: an edge i->j is predicted if gamma[i,j] > 0 and theta[i,j] > 0."}, f, indent=4)

    obs_mask_k = args.obs_mask_k
    if args.model_type == 'bert' and obs_mask_k <= 0:
        obs_mask_k = max(1, num_vars // 4)
        print(f"[INFO] model_type='bert' requires obs_mask_k >= 1; defaulting to {obs_mask_k}.")

    obs_loader = None   # interventional-only: no observational loader (gamma's reference batch is interventional)
    if has_obs:
        obs_dataset = ObservationalCategoricalData(data_obs, adj_matrix, bert_mask=obs_bert_mask)
        obs_loader = data.DataLoader(obs_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    model = create_continuous_model(num_vars=num_vars, hidden_dims=args.hidden_size,
                                    num_heads=args.num_heads, num_layers=args.num_layers,
                                    model_type=args.model_type, device=device,
                                    fixed_order=args.fixed_order,
                                    sigmoid_attn=args.sigmoid_attn,
                                    loss_type=args.loss_type,
                                    use_flow_model=args.use_flow_model,
                                    sigmoid_logn_bias=args.sigmoid_logn_bias,
                                    sigmoid_qk_norm=args.sigmoid_qk_norm,
                                    pre_ln=args.pre_ln)
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if obs_bert_mask is not None:
        hides = args.model_type == 'bert' or bool(input_mask_kwargs(model, torch.ones(1, dtype=torch.bool)))
        print("[INFO] Masked input values are hidden from every node ("
              + ("mask token" if args.model_type == 'bert' else "input_mask") + ")." if hides else
              f"[WARN] model_type {args.model_type!r} has no input masking: masked values stay visible as "
              "inputs; only the scoring follows the mask.")

    if args.use_wandb:
        wandb.init(project=args.wandb_project,
                  group=args.wandb_group,
                  tags=wandb_tags_for(args.graph_file, args.dcor_prefilter,
                                      args.model_type, args.num_layers,
                                      restrict_to_skeleton=args.restrict_to_skeleton,
                                      init_skeleton_path=args.init_skeleton_path,
                                      neg_gamma_value=args.neg_gamma_value,
                                      freeze_gamma_epochs=args.freeze_gamma_epochs),
                  config=vars(args))

    resume_gamma, resume_theta = None, None
    if args.resume_from is not None:
        model_ckpt = os.path.join(args.resume_from, "post_graph_fitting_model.pt")
        if not os.path.exists(model_ckpt):
            model_ckpt = os.path.join(args.resume_from, "pretrained_model.pt")
        check_checkpoint_sigmoid_norm(model_ckpt, args)
        model.load_state_dict(torch.load(model_ckpt, map_location=device))
        resume_gamma = torch.from_numpy(np.load(os.path.join(args.resume_from, "gamma.npy"))).float()
        resume_theta = torch.from_numpy(np.load(os.path.join(args.resume_from, "theta.npy"))).float()
        print(f"[INFO] --resume_from {args.resume_from!r}: loaded model weights from "
              f"{os.path.basename(model_ckpt)}, gamma.npy, and theta.npy. Skipping Phase 1 "
              f"pretraining; continuing Phase 2 for {args.graph_epochs} more epochs.")
    elif args.pretrained_model_path is not None and os.path.exists(args.pretrained_model_path):
        check_checkpoint_sigmoid_norm(args.pretrained_model_path, args)
        model.load_state_dict(torch.load(args.pretrained_model_path, map_location=device))
        print(f"[INFO] --pretrained_model_path {args.pretrained_model_path!r}: found and loaded "
              f"-- skipping Phase 1 pretraining entirely. Gamma/theta still start fresh "
              f"(cold-start / --init_skeleton_path warm-start, as configured) since this "
              f"checkpoint only ever went through Phase 1 (see run_pretrained_transformers_sweep.sh, "
              f"--graph_epochs 0).")
    else:
        if args.pretrained_model_path is not None:
            print(f"[INFO] --pretrained_model_path {args.pretrained_model_path!r} not found; "
                  f"falling back to Phase 1 pretraining from scratch.")
        print(f"=== Phase 1: pretraining a regular {args.model_type} transformer "
              f"(mask=None -- full attention, no gamma; mixed obs/interventional batches) ===")
        pretrain_regular_transformer(model, args.model_type, obs_loader, int_dataset, num_vars,
                                     usable_vars, args.pretrain_epochs, args.pretrain_iters,
                                     obs_mask_k, args.obs_frac, args.lr, device,
                                     log_wandb=args.use_wandb, warmup_frac=args.warmup_frac,
                                     compile_model=args.compile_model, autocast_bf16=args.autocast_bf16,
                                     grad_clip=args.grad_clip)

    if args.save_model:
        torch.save(model.state_dict(), os.path.join(args.save_path, "pretrained_model.pt"))

    candidate_mask = None
    if args.dcor_prefilter:
        cache_path = cache_path_for(args.graph_file, method='dcor')
        keep_mask = None
        if os.path.exists(cache_path):
            cache = np.load(cache_path)
            if (float(cache['epsilon']) == args.dcor_epsilon
                    and int(cache['max_samples']) == args.dcor_max_samples):
                keep_mask = cache['mask']
                print(f"[INFO] --dcor_prefilter: loaded cached candidate mask from "
                      f"{cache_path!r} (epsilon={args.dcor_epsilon}, "
                      f"max_samples={args.dcor_max_samples}) -- skipping recomputation.")
            else:
                print(f"[INFO] --dcor_prefilter: cache at {cache_path!r} was computed with "
                      f"epsilon={float(cache['epsilon'])}/max_samples={int(cache['max_samples'])}, "
                      f"which doesn't match --dcor_epsilon {args.dcor_epsilon}/"
                      f"--dcor_max_samples {args.dcor_max_samples} -- recomputing.")
        if keep_mask is None:
            if not has_obs:
                raise ValueError("--dcor_prefilter needs observational data ('data_obs') to compute the mask; "
                                 "there is none in --graph_file and no cached mask at " + repr(cache_path))
            keep_mask, dcor_info = distance_correlation_candidate_mask(
                data_obs, args.dcor_epsilon, max_samples=args.dcor_max_samples)
        candidate_mask = torch.from_numpy(keep_mask & ~np.eye(num_vars, dtype=bool))
        n_total = num_vars * (num_vars - 1)
        n_kept = int(candidate_mask.sum().item())
        print(f"[INFO] --dcor_prefilter: keeping {n_kept}/{n_total} directed candidate pairs "
              f"({n_kept // 2}/{n_total // 2} unordered pairs) after excluding those with "
              f"distance correlation < {args.dcor_epsilon} on observational data.")
        np.save(os.path.join(args.save_path, "dcor_candidate_mask.npy"), keep_mask)

    init_skeleton_mask = None
    if args.init_skeleton_path is not None:
        skel = np.load(args.init_skeleton_path).astype(bool)
        skel = skel | skel.T
        np.fill_diagonal(skel, False)
        init_skeleton_mask = torch.from_numpy(skel).to(device)
        n_edges = int(skel.sum() // 2)
        print(f"[INFO] --init_skeleton_path: warm-starting gamma with {n_edges} undirected "
              f"edges from {args.init_skeleton_path!r} (gamma={args.init_gamma_value} on both "
              f"directions of each, not pinned).")

        if args.restrict_to_skeleton:
            candidate_mask = init_skeleton_mask.cpu()
            n_total = num_vars * (num_vars - 1)
            n_kept = int(candidate_mask.sum().item())
            print(f"[INFO] --restrict_to_skeleton: pinning every non-skeleton pair to "
                  f"gamma=-9e15 -- Phase 2 will only learn/orient the {n_kept}/{n_total} "
                  f"directed pairs ({n_edges} undirected edges) in the skeleton.")
    elif args.restrict_to_skeleton:
        raise ValueError("--restrict_to_skeleton requires --init_skeleton_path.")

    if args.compile_model:
        # Wrap only after Phase 1 / checkpoint loading so state_dict keys stay those of the
        # plain module (the wrapper adds an _orig_mod prefix); unwrapped again before saving.
        model.condition_mlp = torch.compile(model.condition_mlp, dynamic=False)

    phase2_lr_model = args.phase2_lr_model if args.phase2_lr_model is not None else args.lr
    param_desc = 'gamma-only' if args.gamma_only else 'joint gamma+theta'
    print(f"=== Phase 2: {param_desc} ENCO graph fitting, {args.graph_epochs} epochs x "
          f"{args.graph_iters} interleaved (fine-tune + graph-param) steps ===")
    gamma, theta, metrics_log = run_graph_fitting(
        model, obs_loader, int_dataset, usable_vars, num_vars,
        args.graph_epochs, args.graph_iters, args.num_graphs,
        args.lambda_sparse, args.max_graph_stacking, obs_mask_k, args.int_mask_k,
        args.obs_frac, args.model_type, args.lr_gamma, args.lr_theta, args.betas_theta,
        phase2_lr_model, device, true_adj_matrix=true_adj_matrix, candidate_mask=candidate_mask,
        init_skeleton_mask=init_skeleton_mask, init_gamma_value=args.init_gamma_value,
        neg_gamma_value=args.neg_gamma_value, gamma_only=args.gamma_only,
        cold_start_gamma=args.cold_start_gamma, log_wandb=args.use_wandb,
        resume_gamma=resume_gamma, resume_theta=resume_theta,
        freeze_gamma_epochs=args.freeze_gamma_epochs,
        rows_per_graph=args.rows_per_graph, dedupe_parent_sets=args.dedupe_parent_sets,
        autocast_bf16=args.autocast_bf16, grad_estimator=args.grad_estimator,
        compile_model=args.compile_model, correction_k=args.correction_k,
        mixed_batch_model_fitting=args.mixed_batch_model_fitting_during_graph)

    if args.compile_model:
        model.condition_mlp = model.condition_mlp._orig_mod
    if args.save_model:
        torch.save(model.state_dict(), os.path.join(args.save_path, "post_graph_fitting_model.pt"))

    save_results(gamma, theta, true_adj_matrix, metrics_log, args.save_path, gamma_only=args.gamma_only)
    print(f"Saved gamma, theta, edge-probability matrix, and plots to {args.save_path}")

    if args.use_wandb:
        if metrics_log:
            wandb.log({"final_" + k: v for k, v in metrics_log[-1].items() if not isinstance(v, str)})
        wandb.finish()


if __name__ == '__main__':
    main()
