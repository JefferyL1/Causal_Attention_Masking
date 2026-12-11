""" DAG Generator.

Generates a dataset out of an acyclic FCM.
Author : Olivier Goudet and Diviyan Kalainathan
Modified by Philippe Brouillard, June 25th 2019

.. MIT License
..
.. Copyright (c) 2018 Diviyan Kalainathan
..
.. Permission is hereby granted, free of charge, to any person obtaining a copy
.. of this software and associated documentation files (the "Software"), to deal
.. in the Software without restriction, including without limitation the rights
.. to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
.. copies of the Software, and to permit persons to whom the Software is
.. furnished to do so, subject to the following conditions:
..
.. The above copyright notice and this permission notice shall be included in all
.. copies or substantial portions of the Software.
..
.. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
.. IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
.. FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
.. AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
.. LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
.. OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
.. SOFTWARE.
"""

import os
import pickle
from sklearn.preprocessing import scale
import numpy as np
import pandas as pd
import networkx as nx
from causal_mechanisms import (LinearMechanism,
                               Polynomial_Mechanism,
                               SigmoidAM_Mechanism,
                               SigmoidMix_Mechanism,
                               GaussianProcessAdd_Mechanism,
                               GaussianProcessMix_Mechanism,
                               ANM_Mechanism,
                               NN_Mechanism,
                               NN_Mechanism_Add,
                               pnl_gp_mechanism,
                               pnl_mult_mechanism,
                               PostNonLinear_Mechanism,
                               Multimodal_X_Mechanism,
                               Multimodal_Circle_Mechanism,
                               Multimodal_ADN_Mechanism,
                               gmm_cause,
                               gaussian_cause,
                               variable_gaussian_cause,
                               uniform_cause,
                               uniform_cause_positive,
                               laplace_noise,
                               normal_noise,
                               uniform_noise,
                               nn_noise,
                               absolute_gaussian_noise,
                               variable_normal_noise,
                               VariableNormalNoise,
                               NormalCause,
                               UniformCause,
                               MixtureCause)


def _mean_var_to_cmp(mu, sigma2):
    """Convert (mean, variance) to CMP (lam, nu) using large-lambda approximation.

    nu > 1 yields under-dispersion (var < mean), nu < 1 over-dispersion.
    """
    if mu == 0:
        return 0, 1
    if sigma2 == 0:
        raise ValueError("Variance cannot be zero")
    nu = mu / sigma2
    lam = mu ** nu
    return lam, nu


def _cmp_sample(lam, nu, max_k=500):
    """Sample from Conway-Maxwell-Poisson(lam, nu)."""
    if lam == 0:
        return 0
    log_probs = np.zeros(max_k + 1)
    for k in range(1, max_k + 1):
        log_probs[k] = log_probs[k-1] + np.log(lam) - nu * np.log(k)
    log_probs -= np.max(log_probs)
    probs = np.exp(log_probs)
    probs /= probs.sum()
    return int(np.random.choice(max_k + 1, p=probs))


class DagGenerator:
    """Generate an DAG and data given a causal mechanism.

    Args:
        causal_mechanism (str): currently implemented mechanisms:
            ['linear', 'polynomial', 'sigmoid_add',
            'sigmoid_mix', 'gp_add', 'gp_mix', 'nn'].
        noise (str or function): type of noise to use in the generative process
            ('gaussian', 'uniform' or a custom noise function).
        noise_coeff (float): Proportion of noise in the mechanisms.
        initial_variable_generator (function): Function used to init variables
            of the graph, defaults to a Gaussian Mixture model.
        npoints (int): Number of data points to generate.
        nodes (int): Number of nodes in the graph to generate.
        expected_density (int): Expected number of edge per node. For dag_type='barabasi': the number of
            parents m each new node attaches to (total edges = m*nodes - m(m+1)/2).
        dag_type (str): 'erdos' (Erdos-Renyi), 'default', or 'barabasi' (Barabasi-Albert preferential
            attachment: nodes join in a random order and each new node gets min(m, #existing) parents among
            the nodes already present, chosen with probability proportional to out_degree^ba_power + 1;
            edges point from earlier to later nodes, so hubs are parents of many nodes).
        ba_power (float): dag_type='barabasi' only. Preferential-attachment power; 1 = classic
            Barabasi-Albert, > 1 more hub-dominated, 0 = uniform attachment.
        nn_noise_weight_std (float or None): only used when noise='nn'. Std of the N(0, std^2)
            init of the noise network g's weights; None keeps PyTorch's default init.
        nn_noise_standardize (bool): only used when noise='nn'. If True, g's output is rescaled
            to mean 0 / variance 1 (measured once at construction) before the variable scale
            and noise_coeff are applied. See causal_mechanisms.nn_noise.
        per_node_noise (bool): noise='variable_gaussian' or 'nn' only. If True (default), every mechanism
            gets its own noise object whose scale sqrt(1 + U) is drawn once, so each node keeps one noise
            scale across all regimes (and, for 'nn', its own noise network g). If False, the legacy
            behavior: one noise function shared by all nodes, with the scale redrawn on every call.
    """

    def __init__(self, causal_mechanism, noise='gaussian',
                 noise_coeff=.4,
                 cause=gaussian_cause,
                 npoints=500, nodes=8, expected_density=3,
                 dag_type='erdos', rescale=False, f1=None, f2=None,
                 nn_noise_weight_std=0.5, nn_noise_standardize=True, ba_power=1.0,
                 per_node_noise=True):
        super().__init__()
        self.mechanism = {'linear': LinearMechanism,
                          'polynomial': Polynomial_Mechanism,
                          'sigmoid_add': SigmoidAM_Mechanism,
                          'sigmoid_mix': SigmoidMix_Mechanism,
                          'gp_add': GaussianProcessAdd_Mechanism,
                          'gp_mix': GaussianProcessMix_Mechanism,
                          'anm': ANM_Mechanism,
                          'nn': NN_Mechanism,
                          'nn_add': NN_Mechanism_Add,
                          'pnl_gp_mechanism': pnl_gp_mechanism,
                          'pnl_mult_mechanism': pnl_mult_mechanism,
                          'x': Multimodal_X_Mechanism,
                          'circle': Multimodal_Circle_Mechanism,
                          'adn': Multimodal_ADN_Mechanism,
                          'post_nonlinear': PostNonLinear_Mechanism }[causal_mechanism]

        self.causal_mechanism = causal_mechanism
        self.positive = False
        self.rescale = rescale


        self.data = pd.DataFrame(None, columns=["V{}".format(i) for i in range(nodes)])
        self.nodes = nodes
        self.npoints = npoints

        try:
            self.initial_generator = {'gmm_cause': gmm_cause,
                                      'gaussian': gaussian_cause,
                                      'variable_gaussian': variable_gaussian_cause,
                                      'uniform': uniform_cause,
                                      'uniform_positive': uniform_cause_positive}[cause]
        except KeyError:
            print('This type of cause does not exist')
            self.initial_generator = cause

        try:
            if noise == 'nn':
                # legacy shared g (per_node_noise=False); with per_node_noise each mechanism builds its own
                self.noise = nn_noise(variable_normal_noise,
                                      weight_std=nn_noise_weight_std,
                                      standardize=nn_noise_standardize)
            else:
                self.noise = {'gaussian': normal_noise,
                              'variable_gaussian': variable_normal_noise,
                              'uniform': uniform_noise,
                              'laplace': laplace_noise,
                              'absolute_gaussian': absolute_gaussian_noise}[noise]
        except KeyError:
            print('This type of noise does not exist')
            self.noise = noise

        self.noise_name = noise if isinstance(noise, str) else None
        self.per_node_noise = per_node_noise
        self.nn_noise_weight_std = nn_noise_weight_std
        self.nn_noise_standardize = nn_noise_standardize
        self.noise_coeff = noise_coeff
        self.adjacency_matrix = np.zeros((nodes, nodes))
        self.expected_density = expected_density
        self.dag_type = dag_type
        self.ba_power = ba_power
        self.cfunctions = None
        self.g = None
        self.contexts = []
        self._saved_state = None
        self.f1 = f1
        self.f2 = f2
        self.endogenous_edges = {}

        # Constraints on PNL models to make sure they are identifiable
        if self.causal_mechanism == 'pnl_gp_mechanism':
            self.noise = laplace_noise
            self.noise_name = None
            print('Forcing noise to be laplacian')
        elif self.causal_mechanism == 'pnl_mult_mechanism':
            self.noise = absolute_gaussian_noise
            self.noise_name = None
            self.initial_generator = uniform_cause_positive
            self.positive = True
            print('Forcing noise to be an absolute Gaussian and cause to be uniform with positive support')


    def estimate_expected_density(self, n=100):
        """ Estimate the expected density(number of edge per node) of a
            graph generation by generating multiple graphes

            Args:
                n: number of graph generated to estimate the density
        """
        estimated_density = 0.

        for i in range(n):
            self.adjacency_matrix = np.zeros((self.nodes, self.nodes))
            self.generate_dag()
            estimated_density += np.sum(self.adjacency_matrix)

        return estimated_density/(n * self.nodes)


    def generate_dag(self):
        """ Create the structure of the graph """

        if self.dag_type not in ('erdos', 'default', 'barabasi'):
            raise ValueError(f"Unknown dag_type {self.dag_type!r} (erdos, default, barabasi)")

        if self.dag_type == 'erdos':
            nb_edges = self.expected_density * self.nodes
            self.prob_connection = 2 * nb_edges/(self.nodes**2 - self.nodes)
            self.causal_order = np.random.permutation(np.arange(self.nodes))

            for i in range(self.nodes - 1):
                node = self.causal_order[i]
                possible_parents = self.causal_order[(i+1):]
                num_parents = np.random.binomial(n=self.nodes - i - 1,
                                                 p=self.prob_connection)
                parents = np.random.choice(possible_parents, size=num_parents,
                                           replace=False)
                self.adjacency_matrix[parents,node] = 1

        elif self.dag_type == 'barabasi':
            # Preferential attachment. causal_order = order in which nodes join (random, so node indices
            # carry no information about it); each new node gets min(m, #existing) parents among the
            # nodes already present, P(parent) ∝ out_degree^ba_power + 1. Edges point old -> new: acyclic.
            m = max(1, int(round(self.expected_density)))
            self.causal_order = np.random.permutation(np.arange(self.nodes))
            for k in range(1, self.nodes):
                new, existing = self.causal_order[k], self.causal_order[:k]
                weights = self.adjacency_matrix[existing].sum(axis=1) ** self.ba_power + 1.0
                parents = np.random.choice(existing, size=min(m, k), replace=False,
                                           p=weights / weights.sum())
                self.adjacency_matrix[parents, new] = 1

        elif self.dag_type == 'default':
            for j in range(1, self.nodes):
                nb_parents = np.random.randint(0, min([self.parents_max, j])+1)
                for i in np.random.choice(range(0, j), nb_parents, replace=False):
                    self.adjacency_matrix[i, j] = 1

        try:
            self.g = nx.DiGraph(self.adjacency_matrix)
            assert not list(nx.simple_cycles(self.g))

        except AssertionError:
            self.generate_dag()
            return

        self.topo_order = list(nx.topological_sort(self.g))
        self.original_adjacency_matrix = np.copy(self.adjacency_matrix)

    def change_npoints(self, npoints):
        self.npoints = npoints
        self.reinitialize()
        for f in self.cfunctions:
            f.points = npoints
        for e in self.endogenous_edges.values():
            if e['fn_off'] is not None and hasattr(e['fn_off'], 'points'):
                e['fn_off'].points = npoints
        self.data = pd.DataFrame(None, columns=["V{}".format(i) for i in range(self.nodes)])


    def _new_noise(self):
        """Noise function for one new mechanism (i.e. one node). With per_node_noise, a fresh object
        with its own fixed scale (and own g for 'nn'); otherwise the shared legacy function."""
        # generators pickled before per_node_noise existed lack the attributes: keep their shared noise
        if not getattr(self, 'per_node_noise', False):
            return self.noise
        name = getattr(self, 'noise_name', None)
        if name == 'variable_gaussian':
            return VariableNormalNoise()
        if name == 'nn':
            return nn_noise(variable_normal_noise, weight_std=self.nn_noise_weight_std,
                            standardize=self.nn_noise_standardize, fixed_scale=True)
        return self.noise

    def _make_mechanism(self, n_parents):
        noise = self._new_noise()
        if self.mechanism is PostNonLinear_Mechanism:
            return self.mechanism(n_parents, self.npoints, noise, f1=self.f1, f2=self.f2, noise_coeff=self.noise_coeff)
        return self.mechanism(n_parents, self.npoints, noise, noise_coeff=self.noise_coeff)

    def gs(self, verbose=False):
        """Redefine the causes, mechanisms and the structure of the graph,
        called by ``self.generate()`` if never called.

        Args:
            verbose (bool): Verbosity
        """
        self.generate_dag()

        # Mechanisms
        self.original_cfunctions = []
        for i in range(self.nodes):
            if sum(self.adjacency_matrix[:, i]):
                self.original_cfunctions.append(self._make_mechanism(int(sum(self.adjacency_matrix[:, i]))))
            else:
                self.original_cfunctions.append(self.initial_generator)

        # = [self.mechanism(int(sum(self.adjacency_matrix[:, i])), self.npoints, self.noise, noise_coeff=self.noise_coeff) if sum(self.adjacency_matrix[:, i]) else self.initial_generator for i in range(self.nodes)]

        # increase nb_step in order to save the gaussian processes
        if self.causal_mechanism == 'gp_mix':
            for cfunction in self.original_cfunctions:
                if isinstance(cfunction, GaussianProcessMix_Mechanism):
                    cfunction.nb_step += 1
        self.cfunctions = self.original_cfunctions[:]


    def reinitialize(self):
        """ Reinitialize the adjacency matrix and the cfunctions """
        self.adjacency_matrix = np.copy(self.original_adjacency_matrix)
        # for parametric change:
        for i,c in enumerate(self.cfunctions):
            if isinstance(c, LinearMechanism) or isinstance(c, NN_Mechanism) or \
            isinstance(c, NN_Mechanism_Add) or isinstance(c, Multimodal_ADN_Mechanism) or \
            isinstance(c, Multimodal_X_Mechanism):
                c.reinit()
        self.cfunctions = self.original_cfunctions[:]


    def generate(self, npoints=None):
        """Generate data from an FCM defined in ``self.gs()``.

        Returns:
            tuple: (pandas.DataFrame, networkx.DiGraph), respectively the
            generated data and graph.
        """
        if npoints is None:
            npoints = self.npoints

        if self.cfunctions is None:
            self.gs()


        for i in self.topo_order:
            # Root cause
            if not sum(self.adjacency_matrix[:, i]):
                self.data['V{}'.format(i)] = self.cfunctions[i](npoints)
            # Endogenous edge: child value depends on whether parent exceeds threshold
            elif i in self.endogenous_edges:
                self.data['V{}'.format(i)] = self._generate_endogenous_node(i, npoints)
            # Standard causal generation
            else:
                self.data['V{}'.format(i)] = self.cfunctions[i](self.data.iloc[:, self.adjacency_matrix[:, i].nonzero()[0]].values)
            if self.rescale:
                self.data['V{}'.format(i)] = scale(self.data['V{}'.format(i)].values)
                if self.positive:
                    self.data['V{}'.format(i)] -= np.min(self.data['V{}'.format(i)].values) - 1e-8
        return self.data, self.g

    def _generate_endogenous_node(self, i, npoints):
        """Generate values for node i which has one endogenous parent edge.

        For linear mechanisms: zeros the endogenous parent column (same weights, parent contribution removed).
        For nonlinear mechanisms: uses fn_off with resampled parameters (entirely different regime).
        """
        e = self.endogenous_edges[i]
        all_parents = self.adjacency_matrix[:, i].nonzero()[0]
        non_endo_parents = [p for p in all_parents if p != e['parent']]

        gate_vals = self.data['V{}'.format(e['gate_node'])].values

        # Lazily compute threshold from percentile on first generation
        if e['threshold'] is None:
            p = e['threshold_percentile']
            if e['edge_exists_above']:
                e['threshold'] = float(np.percentile(gate_vals, (1 - p) * 100))
            else:
                e['threshold'] = float(np.percentile(gate_vals, p * 100))

        active_mask = (gate_vals > e['threshold']) == e['edge_exists_above']

        on_output = e['fn_on'](self.data.iloc[:, all_parents].values).flatten()

        if isinstance(e['fn_on'], LinearMechanism):
            parent_data_off = self.data.iloc[:, all_parents].values.copy()
            endo_idx = np.where(all_parents == e['parent'])[0][0]
            parent_data_off[:, endo_idx] = 0
            off_output = e['fn_on'](parent_data_off).flatten()
        else:
            if non_endo_parents:
                off_output = e['fn_off'](self.data.iloc[:, non_endo_parents].values).flatten()
            else:
                off_output = e['fn_off'](npoints).flatten()

        return np.where(active_mask, on_output, off_output)

    def _candidate_new_edges(self, adjacency_matrix, exclude_children=frozenset()):
        """All (parent, child) pairs consistent with self.topo_order, not already present
        in adjacency_matrix, and not targeting a child in exclude_children."""
        pos = {node: idx for idx, node in enumerate(self.topo_order)}
        return [(p, c) for p in self.topo_order for c in self.topo_order
                if pos[p] < pos[c] and not adjacency_matrix[p, c] and c not in exclude_children]

    def init_endogenous_context(self, mean_endogenize, var_endogenize,
                                 threshold_distr='uniform', threshold_above_p=0.5,
                                 candidate_edges=None, fixed_threshold=None,
                                 threshold_percentile=None):
        """Initialize endogenous edges where edge existence depends on a gate node's value vs threshold.

        For linear mechanisms: fn_off is None; zero the parent column in _generate_endogenous_node.
        For nonlinear mechanisms: fn_off is a new mechanism with resampled parameters.

        candidate_edges defaults to the union of existing base-graph edges and new,
        not-yet-existing edges consistent with self.topo_order. If a chosen edge is new,
        it is added to the graph structure and the child's mechanism is resampled.

        Each endogenized edge's existence is gated by a "gate node" k, sampled uniformly
        from the nodes preceding the child in self.topo_order (always includes the edge's
        own parent, since a parent necessarily precedes its child).

        Args:
            mean_endogenize (float): Expected proportion of candidate edges to endogenize (CMP mean)
            var_endogenize (float): Variance as proportion of candidate edges
            threshold_distr (str): Distribution for threshold sampling (currently: 'uniform')
            threshold_above_p (float): Probability that edge exists when gate node > threshold
            candidate_edges (list): Edge list to sample from; defaults to base edges + new
                order-consistent edges
            fixed_threshold (float or None): Fixed threshold value for all endogenous edges
            threshold_percentile (float or None): If set, threshold is chosen so the edge is active
                this fraction of the time, computed from the gate node's observational distribution.
                Overrides fixed_threshold. edge_exists_above is still sampled randomly.
        """
        if candidate_edges is None:
            base_edges = list(zip(*self.original_adjacency_matrix.nonzero()))
            candidate_edges = base_edges + self._candidate_new_edges(self.original_adjacency_matrix)
        n_edges = len(candidate_edges)
        if n_edges == 0:
            self.endogenous_edges = {}
            return

        mu = mean_endogenize * n_edges
        sigma2 = var_endogenize * n_edges
        lam, nu = _mean_var_to_cmp(mu, sigma2)
        n_endogenize = min(_cmp_sample(lam, nu), n_edges)

        self.endogenous_edges = {}
        if n_endogenize == 0:
            return

        pos = {node: idx for idx, node in enumerate(self.topo_order)}

        for parent, child in [candidate_edges[k] for k in
                               np.random.choice(n_edges, n_endogenize, replace=False)]:
            if child in self.endogenous_edges:
                continue

            if not self.adjacency_matrix[parent, child]:
                self.adjacency_matrix[parent, child] = 1
                self.original_adjacency_matrix[parent, child] = 1
                self.g = nx.DiGraph(self.adjacency_matrix)
                n_parents = int(sum(self.adjacency_matrix[:, child]))
                new_fn = self._make_mechanism(n_parents)
                self.cfunctions[child] = new_fn
                self.original_cfunctions[child] = new_fn

            edge_exists_above = bool(np.random.binomial(1, threshold_above_p))
            if threshold_percentile is not None:
                threshold = None  # computed lazily from gate node data on first generation
            elif fixed_threshold is not None:
                threshold = fixed_threshold
            else:
                threshold = np.random.uniform(-1, 1)
            fn_on = self.cfunctions[child]
            fn_off = None
            if not isinstance(fn_on, LinearMechanism):
                n_off = int(sum(self.adjacency_matrix[:, child])) - 1
                fn_off = self._make_mechanism(n_off) if n_off > 0 else self.initial_generator

            preceding = self.topo_order[:pos[child]]
            gate_node = np.random.choice(preceding)

            self.endogenous_edges[child] = {
                'parent': parent,
                'gate_node': int(gate_node),
                'threshold': threshold,
                'threshold_percentile': threshold_percentile,
                'edge_exists_above': edge_exists_above,
                'fn_on': fn_on,
                'fn_off': fn_off
            }

    def init_exogenous_context(self, nb_contexts,
                                    mean_edges_to_add=0.1, var_edges_to_add=0.1,
                                    keep_original=False):
        """Initializes nb_contexts context-specific graphs from a constant-base-plus-additions model.

        All base-graph edges are unconditionally present in every context. Each context
        independently adds a CMP-sampled number of new edges (consistent with
        self.topo_order) on top of the base, drawn from the same candidate pool.

        Args:
            nb_contexts (int): number of context graphs to create
            mean_edges_to_add (float): expected proportion of base-graph edges to add per
                context (CMP mean)
            var_edges_to_add (float): variance as proportion of base-graph edges
            keep_original (bool): if True, include the unmodified base graph as one context

        Stores results in self.contexts as a list of dicts with keys:
            'adjacency_matrix', 'cfunctions', 'graph'
        """
        assert self.cfunctions is not None, "Call gs() first"
        n_base = int(self.original_adjacency_matrix.sum())
        endo_children = set(self.endogenous_edges.keys())
        candidates = self._candidate_new_edges(self.original_adjacency_matrix,
                                                exclude_children=endo_children)
        n_candidates = len(candidates)
        self.contexts = []
        remaining = nb_contexts

        if keep_original:
            self.contexts.append({
                'adjacency_matrix': np.copy(self.original_adjacency_matrix),
                'cfunctions': list(self.original_cfunctions),
                'graph': nx.DiGraph(self.original_adjacency_matrix)
            })
            remaining -= 1

        for _ in range(remaining):
            ctx_adj = np.copy(self.original_adjacency_matrix)

            if n_candidates > 0 and n_base > 0:
                mu = mean_edges_to_add * n_base
                sigma2 = var_edges_to_add * n_base
                lam, nu = _mean_var_to_cmp(mu, sigma2)
                n_add = min(_cmp_sample(lam, nu), n_candidates)
                for k in np.random.choice(n_candidates, n_add, replace=False):
                    parent, child = candidates[k]
                    ctx_adj[parent, child] = 1

            ctx_cfunctions = list(self.original_cfunctions)
            for i in range(self.nodes):
                if not np.array_equal(ctx_adj[:, i], self.original_adjacency_matrix[:, i]):
                    n_parents = int(sum(ctx_adj[:, i]))
                    ctx_cfunctions[i] = (self._make_mechanism(n_parents)
                                          if n_parents > 0 else self.initial_generator)

            self.contexts.append({
                'adjacency_matrix': ctx_adj,
                'cfunctions': ctx_cfunctions,
                'graph': nx.DiGraph(ctx_adj)
            })
        return self.contexts

    def generate_context(self, ctx_idx, npoints=None):
        """Generate data from context ctx_idx using its subgraph and cfunctions."""
        ctx = self.contexts[ctx_idx]
        if npoints is None:
            npoints = self.npoints
        data = pd.DataFrame(None, columns=["V{}".format(i) for i in range(self.nodes)])
        for i in self.topo_order:
            if not sum(ctx['adjacency_matrix'][:, i]):
                data['V{}'.format(i)] = ctx['cfunctions'][i](npoints)
            else:
                data['V{}'.format(i)] = ctx['cfunctions'][i](data.iloc[:, ctx['adjacency_matrix'][:, i].nonzero()[0]].values)
            if self.rescale:
                data['V{}'.format(i)] = scale(data['V{}'.format(i)].values)
                if self.positive:
                    data['V{}'.format(i)] -= np.min(data['V{}'.format(i)].values) - 1e-8
        return data.values, ctx['graph']

    def _set_context(self, ctx_idx):
        """Swap generator state to context ctx_idx so existing generate/intervene/reinitialize calls operate on it."""
        ctx = self.contexts[ctx_idx]
        self._saved_state = {
            'adjacency_matrix': self.adjacency_matrix,
            'original_adjacency_matrix': self.original_adjacency_matrix,
            'cfunctions': self.cfunctions,
            'original_cfunctions': self.original_cfunctions,
            'g': self.g,
        }
        self.adjacency_matrix = np.copy(ctx['adjacency_matrix'])
        self.original_adjacency_matrix = ctx['adjacency_matrix']
        self.cfunctions = list(ctx['cfunctions'])
        self.original_cfunctions = list(ctx['cfunctions'])
        self.g = ctx['graph']
        # endogenous_edges intentionally not swapped — same across all contexts

    def _restore_global(self):
        """Restore generator state to the global graph."""
        for key, val in self._saved_state.items():
            setattr(self, key, val)
        self._saved_state = None

    def choose_randomly_intervention_nodes(self, num_nodes=1, on_child_only=True):
        """ Pick randomly nodes

        Args:
            num_nodes(int): number of nodes to intervene on
            on_child_only(boolean): if True, exclude root nodes from the
            selection

        Returns:
            list: contains the indices of the chosen nodes
        """
        assert self.cfunctions is not None, "You first need to create a graph"
        assert num_nodes <= self.nodes, "num_nodes has to been smaller or equal \
                                        to the total number of nodes"

        if on_child_only:
            num_parent = np.sum(self.adjacency_matrix, axis=0)
            self.avail_nodes = np.arange(self.nodes)[num_parent > 0]
        else:
            self.avail_nodes = np.arange(self.nodes)

        intervention_nodes = np.random.choice(self.avail_nodes, num_nodes, replace=False)

        return intervention_nodes


    def intervene(self, intervention_type="structural", intervention_nodes=None, npoints=None, target_distribution=None):
        """ change the probability distribution of the nodes in
        intervention_nodes and then generate data

        Args:
            intervention_nodes(list of int): sets of nodes to intervene on

        Returns:
            tuple: (pandas.DataFrame, networkx.DiGraph), respectively the
            generated data and graph.
        """
        assert self.cfunctions is not None, "You first need to create a graph"
        assert intervention_nodes is not None, "You must at least choose one node to do \
        an intervention on"

        if npoints is not None:
            self.change_npoints(npoints)

        if intervention_type == "structural":
            if target_distribution is None or target_distribution == "normal":
                target_distribution = NormalCause()
            elif target_distribution == "uniform":
                target_distribution = UniformCause()
            elif target_distribution == "shifted_normal":
                # target_distribution = NormalCause(1, 0.1)
                target_distribution = NormalCause(2)
            elif target_distribution == "small_uniform":
                target_distribution = UniformCause(-0.25, 0.25)
            elif target_distribution == "gaussian":
                target_distribution = NormalCause()
            elif target_distribution == "shifted_gaussian":
                target_distribution = NormalCause(3)
            elif target_distribution == "both":
                target_distribution = MixtureCause([NormalCause(), NormalCause(3)])

            for node in intervention_nodes:
                self.cfunctions[node] = target_distribution
                self.adjacency_matrix[:, node] = 0

        elif intervention_type == "parametric":
            for node in intervention_nodes:
                if isinstance(self.cfunctions[node], LinearMechanism) or \
                   isinstance(self.cfunctions[node], NN_Mechanism) or \
                   isinstance(self.cfunctions[node], NN_Mechanism_Add) or \
                   isinstance(self.cfunctions[node], Multimodal_X_Mechanism) or \
                   isinstance(self.cfunctions[node], Multimodal_ADN_Mechanism) :
                    self.cfunctions[node].unique_parametric_intervention()
                else:
                    target_distribution = NormalCause(2)
                    self.cfunctions[node] = target_distribution

        if npoints is not None:
            self.generate(npoints)
        else:
            self.generate()
        return self.data.values, self.g


    def to_csv(self, fname_radical, **kwargs):
        """
        Save the generated data to the csv format by default,
        in two separate files: data, and the adjacency matrix of the
        corresponding graph.

        Args:
            fname_radical (str): radical of the file names. Completed by
               ``_data.csv`` for the data file and ``_target.csv`` for the
               adjacency matrix of the generated graph.
            \**kwargs: Optional keyword arguments can be passed to pandas.
        """
        if self.data is not None:
            self.data.to_csv(fname_radical+'_data.csv', index=False, **kwargs)
            pd.DataFrame(self.adjacency_matrix).to_csv(fname_radical \
                                                       + '_target.csv',
                                                       index=False, **kwargs)

        else:
            raise ValueError("Graph has not yet been generated. \
                              Use self.generate() to do so.")


    def save_dag(self, folder):
        np.save(os.path.join(folder, 'DAG.npy'), self.adjacency_matrix)

    def save_context_dag(self, folder):
        for k, ctx in enumerate(self.contexts):
            path = os.path.join(folder, f'DAG_context{k+1}.npy')
            np.save(path, ctx['adjacency_matrix'])

    def save_endogenous_edges(self, folder):
        """Save endogenous edge metadata (parent, child, gate_node, threshold, edge_exists_above) to CSV.

        Mechanism weights are not saved — only the structural information needed to
        understand which edges are threshold-gated, by which gate node, and in which direction.
        """
        path = os.path.join(folder, 'endogenous.csv')
        rows = [
            {'parent': e['parent'], 'child': child, 'gate_node': e['gate_node'],
             'threshold': e['threshold'], 'edge_exists_above': e['edge_exists_above']}
            for child, e in self.endogenous_edges.items()
        ]
        pd.DataFrame(rows, columns=['parent', 'child', 'gate_node', 'threshold', 'edge_exists_above']).to_csv(
            path, index=False)

    def save_generator(self, path):
        """Pickle the full generator state (adjacency matrices, mechanisms, contexts,
        endogenous edges) so it can be reloaded later to generate more interventional data."""
        assert self._saved_state is None, "cannot save while a context is temporarily swapped in (_set_context)"
        state = dict(self.__dict__)
        state['data'] = None  # drop generated DataFrame; regenerable, avoid bloating the pickle
        # save the unintervened graph and mechanisms (an intervention swaps a node's mechanism / edges in place)
        if state.get('original_cfunctions') is not None:
            state['cfunctions'] = list(state['original_cfunctions'])
        if state.get('original_adjacency_matrix') is not None:
            state['adjacency_matrix'] = np.copy(state['original_adjacency_matrix'])
        with open(path, 'wb') as f:
            pickle.dump(state, f)

    @classmethod
    def load_generator(cls, path):
        """Load a generator previously saved with save_generator()."""
        with open(path, 'rb') as f:
            state = pickle.load(f)
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        obj.data = pd.DataFrame(None, columns=["V{}".format(i) for i in range(obj.nodes)])
        obj._saved_state = None
        return obj


    def get_weight_matrix(self, adj=None, cfunctions=None):
        """Combine adjacency structure with LinearMechanism coefficients into a float weight matrix.
        W[i, j] is the linear coefficient from node i to node j, or 1.0 for non-linear edges, 0.0 for no edge."""
        if adj is None:
            adj = self.adjacency_matrix
        if cfunctions is None:
            cfunctions = self.cfunctions

        W = np.zeros_like(adj, dtype=float)
        for i in range(self.nodes):
            parents = adj[:, i].nonzero()[0]
            if len(parents) == 0:
                continue
            fn = cfunctions[i]
            if isinstance(fn, LinearMechanism):
                for k, parent in enumerate(parents):
                    W[parent, i] = fn.coefflist[k]
            else:
                for parent in parents:
                    W[parent, i] = 1.0
        return W

    def print_weight_matrices(self):
        """Print the global weight matrix and each context weight matrix."""
        print("=== Global weight matrix ===")
        W = self.get_weight_matrix(self.original_adjacency_matrix, self.original_cfunctions)
        print(np.round(W, 3))

        for k, ctx in enumerate(self.contexts):
            print(f"\n=== Context {k+1} weight matrix ===")
            W_ctx = self.get_weight_matrix(ctx['adjacency_matrix'], ctx['cfunctions'])
            print(np.round(W_ctx, 3))

    def save_data(self, fname_radical, i_dataset):
        data_path = os.path.join(fname_radical, f'data{i_dataset}.npy')
        np.save(data_path, self.data)


    def to_npy(self, fname_radical, i_dataset):
        """
        Save the generated data to the npy format,
        in two separate files: data and the adjacency matrix of the
        corresponding graph.

        Args:
            fname_radical (str): radical of the file names.
            i_dataset (int): i-th dataset
        """
        if self.data is not None:
            self.save_dag_cpdag(fname_radical, i_dataset)
            self.save_data(fname_radical, i_dataset)
        else:
            raise ValueError("Graph has not yet been generated. \
                              Use self.generate() to do so.")
