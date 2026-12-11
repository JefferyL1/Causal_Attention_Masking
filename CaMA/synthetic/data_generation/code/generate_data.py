import os
import re
import sys
import json
import hashlib
import platform
import subprocess
import datetime
import argparse
import csv
import random
import numpy as np
import torch as th
import dag_generator as gen
from sklearn.preprocessing import StandardScaler


class dataset_generator:
    """ Generate datasets using dag_generator.py. `nb_dag` dags are sampled and
    then data are generated accordingly to the chosen parameters (e.g.
    mechanisms). Can generate dataset with 'hard stochastic' interventions """

    def __init__(self, mechanism, cause, intervention_type, struct_interv_distr, noise, noise_coeff,
                 nb_nodes, expected_degree, nb_points, suffix, rescale, obs_data=True, nb_interventions=10,
                 min_nb_target=1, max_nb_target=3, conservative=False, cover=False, intervene_all=False,
                 nb_contexts=(0,), exogenous_context=False, mean_edges_to_add=0.1, var_edges_to_add=0.1,
                 settings_likelihood=None, keep_original=False,
                 endogenous_context=False, threshold_distr='uniform', threshold_above_p=0.5,
                 mean_edges_to_endogenize=0.0, var_edges_to_endogenize=0.1,
                 fixed_threshold=None, threshold_percentile=None, verbose=True,
                 save=False, load_from=None, cli_args=None,
                 nn_noise_weight_std=0.5, nn_noise_standardize=True, standardize=False,
                 dag_type='erdos', ba_power=1.0, per_node_noise=True,
                 extra_struct_interv_distrs=(), folder=None):
        """
        Generate datasets with interventions and optional context-specific variations.
        Context-specific DAGs are built from a constant-base-plus-additions model: all
        edges of the globally-sampled base DAG are unconditionally present in every
        context, and each context independently adds a CMP-sampled number of new,
        order-consistent edges on top. Inspired by GIES (Characterization and greedy
        learning of interventional Markov equivalence classes of directed acyclic graphs).

        Args:
            mechanism (str): Causal mechanism type.
                One of: linear, polynomial, sigmoid_add, sigmoid_mix, gp_add, gp_mix,
                anm, nn, nn_add, pnl_gp_mechanism, pnl_mult_mechanism, post_nonlinear, x, circle, adn
            cause (str): Root variable distribution.
                One of: gmm_cause, gaussian, variable_gaussian, uniform, uniform_positive
            intervention_type (str): Type of intervention (structural or parametric)
            struct_interv_distr (str): Distribution for structural interventions.
                One of: gaussian, shifted_gaussian, normal, uniform, shifted_normal, small_uniform, both
                ("both" mixes gaussian and shifted_gaussian within the same intervention)
            noise (str): Noise distribution.
                One of: gaussian, variable_gaussian, uniform, laplace, absolute_gaussian, nn
            noise_coeff (float): Noise coefficient in [0,1]

            nb_nodes (int): Number of nodes in each DAG
            expected_degree (float): Expected number of edges per node
            nb_points (int): Number of data points per setting
            rescale (bool): Whether to rescale variables
            suffix (str): Folder name suffix
            standardize (bool): Z-score every variable of the saved data with the mean / std of that DAG's
                observational data (data.npy), applied identically to the observational and the interventional
                data (every regime, intervened variables included). The statistics are saved to
                <dag folder>/standardization.npz. Mutually exclusive with rescale.
            dag_type (str): Graph model: 'erdos' (default) or 'barabasi' (Barabasi-Albert preferential
                attachment; expected_degree is then the number of parents m per new node).
            ba_power (float): dag_type='barabasi' only. Preferential-attachment power (1 = classic BA).

            nb_interventions (int): Number of interventional settings
            obs_data (bool): If True, include observational (non-intervened) data
            min_nb_target (int): Minimum number of intervention targets per setting
            max_nb_target (int): Maximum number of intervention targets per setting
            conservative (bool): If True, ensure some node is not intervened in at least one setting
            cover (bool): If True, ensure all nodes are intervened in at least one setting
            intervene_all (bool): If True, overrides nb_interventions/min_nb_target/max_nb_target/cover
                and generates two separate interventional datasets per DAG: a single-node sweep
                (every node intervened on once) and a multi-node sweep (random 2-6 node targets,
                covering all nodes)

            nb_contexts (sequence of int): Number of context-specific graph variations (only used if
                exogenous_context=True). One value = fixed count for every DAG. Two values [lo, hi] =
                each DAG independently draws its context count from randint(lo, hi+1)
            exogenous_context (bool): If True, generate context-specific DAGs via the constant-base-plus-additions model
            mean_edges_to_add (float): Expected proportion of base-graph edges to add per context (CMP mean)
            var_edges_to_add (float): Variance as proportion of base-graph edges for per-context edge addition
            settings_likelihood (float or None): If set, one randomly chosen context setting (per DAG) gets
                this proportion of nb_points; the remaining proportion is split equally across the other
                context settings. Default (None): all context settings equally likely
            keep_original (bool): If True, use global (base) DAG as one context setting
            endogenous_context (bool): If True, endogenize edges from the base-graph-plus-new-edges pool
            threshold_distr (str): Distribution for threshold sampling ('uniform')
            threshold_above_p (float): Probability edge exists when parent value exceeds threshold
            mean_edges_to_endogenize (float): Expected proportion of constant edges to endogenize (CMP mean)
            var_edges_to_endogenize (float): Variance as proportion of constant edges for endogenization
            fixed_threshold (float or None): If set, all endogenous edges use this threshold instead of sampling
            threshold_percentile (float or None): If set, threshold is chosen so the edge is active this
                fraction of the time, based on the parent's observational distribution. Overrides fixed_threshold.
            nn_noise_weight_std (float or None): noise='nn' only. g's weights ~ N(0, std^2); None keeps
                PyTorch's default init (original DCDI)
            nn_noise_standardize (bool): noise='nn' only. Rescale g's output to mean 0 / variance 1
                (measured once per g) before the variable scale and noise_coeff are applied
            verbose (bool): If True, print progress and weight matrices
            save (bool): If True, pickle the DagGenerator into each dag_i folder as generator.pkl
            load_from (str or None): Path to a previous run's folder (containing dag_1/, dag_2/, ... each
                with a generator.pkl from save=True). Skips DAG sampling; generates additional
                interventional data into the same dag_i folders
            cli_args (dict or None): The CLI arguments used for this run, written as args.json into
                each dag_i folder
            per_node_noise (bool): noise='variable_gaussian'/'nn' only. One fixed noise scale (and, for 'nn',
                one noise network) per node, kept across regimes. False = legacy shared, per-call scale.
            extra_struct_interv_distrs (sequence of str): additional intervention distributions. For each,
                a second interventional dataset is generated on the SAME DAG and saved with that
                distribution's name as tag (data_interv_<name>.npy, intervention_<name>.csv, ...).
            folder (str or None): run folder; defaults to data_p{nodes}_e{nodes*degree}_n{points}_{suffix}
        """

        self.mechanism = mechanism
        self.cause = cause
        self.noise = noise
        self.noise_coeff = noise_coeff
        self.nb_nodes = nb_nodes
        self.expected_degree = expected_degree
        self.i_dataset = 0
        self.nb_points = nb_points
        self.suffix = suffix
        self.rescale = rescale
        self.folder = folder or f'data_p{nb_nodes}_e{nb_nodes * expected_degree}_n{nb_points}_{suffix}'
        self.verbose = verbose
        self.generator = None
        self.struct_interv_distr = struct_interv_distr
        self.intervention_type = intervention_type

        # attributes related to interventional data
        self.obs_data = obs_data
        self.nb_interventions = nb_interventions
        self.min_nb_target = min_nb_target
        self.max_nb_target = max_nb_target
        self.conservative = conservative
        self.cover = cover
        self.intervene_all = intervene_all

        # attributes related to context-dependent data
        self.context_settings_spec = list(nb_contexts)
        self.nb_contexts = self.context_settings_spec[0]
        self.exogenous_context = exogenous_context and min(self.context_settings_spec) > 0
        self.mean_edges_to_add = mean_edges_to_add
        self.var_edges_to_add = var_edges_to_add
        self.settings_likelihood = settings_likelihood
        self.max_likelihood_ctx_idx = None
        self.keep_original = keep_original
        self.endogenous_context = endogenous_context
        self.threshold_distr = threshold_distr
        self.threshold_above_p = threshold_above_p
        self.mean_edges_to_endogenize = mean_edges_to_endogenize
        self.var_edges_to_endogenize = var_edges_to_endogenize
        self.fixed_threshold = fixed_threshold
        self.threshold_percentile = threshold_percentile
        self.nn_noise_weight_std = nn_noise_weight_std
        self.nn_noise_standardize = nn_noise_standardize
        if standardize and rescale:
            raise ValueError("--standardize and --rescale are mutually exclusive: --rescale z-scores each "
                             "variable separately per regime (erasing intervention shifts), --standardize applies "
                             "one observational-statistics transform to every row.")
        self.standardize = standardize
        self.dag_type = dag_type
        self.ba_power = ba_power
        self.per_node_noise = per_node_noise
        self.extra_struct_interv_distrs = list(extra_struct_interv_distrs)
        self._std_mean = None      # per-DAG standardization statistics (set from the observational data)
        self._std_std = None
        self._std_dag = None       # i_dataset the statistics belong to

        # attributes related to saving/loading
        self.save = save
        self.load_from = load_from
        self.cli_args = cli_args
        self._current_load_tag = None

        # assert that the parameters
        self._checkup()
        if self.load_from is None:
            self._checkup_targets()
        self._create_folder()

    def _checkup(self):
        possible_mechanisms = ["linear","polynomial","sigmoid_add","sigmoid_mix","gp_add","gp_mix",
                               "anm","nn","nn_add","pnl_gp_mechanism","pnl_mult_mechanism","post_nonlinear","x","circle","adn"]
        possible_causes = ["gmm_cause","gaussian","variable_gaussian","uniform","uniform_positive"]
        possible_noises = ["gaussian","variable_gaussian","uniform","laplace","absolute_gaussian","nn"]
        possible_struct_interv_distrs = ["gaussian","shifted_gaussian","normal","uniform",
                                         "shifted_normal","small_uniform","both"]

        assert self.mechanism in possible_mechanisms, \
                f"mechanism doesn't exist. It has to be in {possible_mechanisms}"
        assert self.cause in possible_causes, \
                f"initial cause doesn't exist. It has to be in {possible_causes}"
        assert self.noise in possible_noises, \
                f"noise doesn't exist. It has to be in {possible_noises}"
        assert self.struct_interv_distr in possible_struct_interv_distrs, \
                f"struct_interv_distr doesn't exist. It has to be in {possible_struct_interv_distrs}"
        for d in self.extra_struct_interv_distrs:
            assert d in possible_struct_interv_distrs, \
                    f"extra struct_interv_distr {d!r} doesn't exist. It has to be in {possible_struct_interv_distrs}"
        assert self.struct_interv_distr not in self.extra_struct_interv_distrs, \
                "--extra-struct-interv-distr must differ from --struct-interv-distr"
        assert not (self.extra_struct_interv_distrs and self.intervene_all), \
                "--extra-struct-interv-distr is not supported together with --intervene-all"

        assert len(self.context_settings_spec) in (1, 2), \
                "--context-settings takes 1 or 2 ints"
        assert min(self.context_settings_spec) >= 0, \
                "context settings must be non-negative"
        if self.exogenous_context:
            assert self.mean_edges_to_add >= 0, "mean_edges_to_add must be non-negative"
            assert self.var_edges_to_add >= 0, "var_edges_to_add must be non-negative"
        if self.settings_likelihood is not None:
            assert 0 < self.settings_likelihood < 1, "settings_likelihood must be in (0, 1)"

    def _checkup_targets(self):
        """Validate nb_nodes-dependent intervention target parameters. Skipped at construction
        time when load_from is set (the real nb_nodes is only known after the pickle loads),
        and re-run from _initialize_dag() once nb_nodes is corrected."""
        if self.intervene_all:
            assert self.nb_nodes <= self.nb_points, \
                    "nb_nodes should be smaller or equal to nb_points (--intervene-all needs " \
                    "one point per node, per sweep)"
            return

        assert self.nb_interventions <= self.nb_points, \
                "nb_interventions should be smaller or equal to nb_points"
        assert self.min_nb_target <= self.max_nb_target, \
                "min_nb_target should be smaller or equal to max_nb_target"
        assert self.max_nb_target <= self.nb_nodes, \
                "max_nb_target should be smaller or equal to the total number of nodes (nb_nodes)"
        if self.cover:
            assert self.max_nb_target * self.nb_interventions >= self.nb_nodes, \
                    "In order to cover, there should be more interventions or a higher min_nb_target"
        if self.conservative and not self.obs_data:
            assert (self.nb_nodes - self.max_nb_target) * self.nb_interventions >= self.nb_nodes

    def _create_folder(self):
        """Create folders

        fname(str): path """
        if self.load_from:
            return
        try:
            os.makedirs(self.folder, exist_ok=True)
        except OSError:
            print(f"Cannot create the folder: {self.folder}")

    def _dag_folder(self, i_dataset=None):
        if i_dataset is None:
            i_dataset = self.i_dataset
        return os.path.join(self.folder, f'dag_{i_dataset + 1}')

    def _create_dag_folder(self, i_dataset):
        path = self._dag_folder(i_dataset)
        os.makedirs(path, exist_ok=True)
        return path

    def _write_args_json(self, dag_folder, tag=None):
        if self.cli_args is None:
            return
        name = f'args_{tag}.json' if tag else 'args.json'
        with open(os.path.join(dag_folder, name), 'w') as f:
            json.dump(self.cli_args, f, indent=2, default=str)

    def _next_load_tag(self, dag_folder):
        existing = [f for f in os.listdir(dag_folder) if f.startswith('data_interv_load')]
        nums = [int(f.replace('data_interv_load', '').split('_')[0].split('.')[0]) for f in existing]
        return f'load{(max(nums) + 1) if nums else 1}'

    def _resolve_nb_contexts(self):
        spec = self.context_settings_spec
        return spec[0] if len(spec) == 1 else np.random.randint(spec[0], spec[1] + 1)

    def _points_per_context(self, num):
        n = self.nb_contexts
        if self.settings_likelihood is None or n == 1:
            return [num // n + (1 if x < num % n else 0) for x in range(n)]

        weights = np.full(n, (1 - self.settings_likelihood) / (n - 1))
        weights[self.max_likelihood_ctx_idx] = self.settings_likelihood
        raw = weights * num
        counts = np.floor(raw).astype(int)
        remainder = num - counts.sum()
        order = np.argsort(-(raw - counts))
        for k in range(remainder):
            counts[order[k]] += 1
        return counts.tolist()

    def _initialize_dag(self):
        dag_folder = self._create_dag_folder(self.i_dataset)

        if self.load_from is not None:
            if self.verbose:
                print(f'Loading DAG from {self.load_from}, dag_{self.i_dataset + 1}')
            self.generator = gen.DagGenerator.load_generator(
                os.path.join(self.load_from, f'dag_{self.i_dataset + 1}', 'generator.pkl'))
            self.nb_nodes = self.generator.nodes
            self.exogenous_context = bool(self.generator.contexts)
            self.nb_contexts = len(self.generator.contexts) if self.exogenous_context else 0
            self.endogenous_context = bool(self.generator.endogenous_edges)
            self._checkup_targets()
            self._current_load_tag = self._next_load_tag(dag_folder)
            self._write_args_json(dag_folder, tag=self._current_load_tag)
            return

        if self.verbose:
            print(f'Sampling the DAG #{self.i_dataset}')
        self.generator = gen.DagGenerator(self.mechanism,
                                         noise=self.noise,
                                         noise_coeff=self.noise_coeff,
                                         cause=self.cause,
                                         npoints=self.nb_points,
                                         nodes=self.nb_nodes,
                                         expected_density=self.expected_degree,
                                         rescale=self.rescale,
                                         nn_noise_weight_std=self.nn_noise_weight_std,
                                         nn_noise_standardize=self.nn_noise_standardize,
                                         dag_type=self.dag_type,
                                         ba_power=self.ba_power,
                                         per_node_noise=self.per_node_noise)

        self.generator.gs()
        if self.endogenous_context:
            self.generator.init_endogenous_context(
                self.mean_edges_to_endogenize,
                self.var_edges_to_endogenize,
                threshold_distr=self.threshold_distr,
                threshold_above_p=self.threshold_above_p,
                fixed_threshold=self.fixed_threshold,
                threshold_percentile=self.threshold_percentile)
            if self.threshold_percentile is None:
                self.generator.save_endogenous_edges(dag_folder)
        self.generator.save_dag(dag_folder)
        if self.exogenous_context:
            self.nb_contexts = self._resolve_nb_contexts()
            if self.settings_likelihood is not None:
                self.max_likelihood_ctx_idx = np.random.randint(self.nb_contexts)
            self.generator.init_exogenous_context(
                self.nb_contexts,
                mean_edges_to_add=self.mean_edges_to_add,
                var_edges_to_add=self.var_edges_to_add,
                keep_original=self.keep_original)
            self.generator.save_context_dag(dag_folder)
            if self.verbose:
                self.generator.print_weight_matrices()

        self._write_args_json(dag_folder)
        if self.save:
            self.generator.save_generator(os.path.join(dag_folder, 'generator.pkl'))

    def _pick_targets(self, nb_max_iteration=100000):
        nodes = np.arange(self.nb_nodes)
        not_correct = True
        i = 0

        if(self.max_nb_target == 1):
            intervention = np.random.choice(self.nb_nodes, self.nb_interventions, replace=False)
            targets = [[i] for i in intervention]

        else:
            while(not_correct and i < nb_max_iteration):
                targets = []
                not_correct = False
                i += 1

                # pick targets randomly
                for _ in range(self.nb_interventions):
                    nb_targets = np.random.randint(self.min_nb_target, self.max_nb_target+1, 1)
                    intervention = np.random.choice(self.nb_nodes, nb_targets, replace=False)
                    targets.append(intervention)

                # apply rejection sampling
                if self.cover and not self._is_covering(nodes, targets):
                    not_correct = True
                if self.conservative and not self.obs_data and not self._is_conservative(nodes, targets):
                    not_correct = True

            if i == nb_max_iteration:
                raise ValueError("Could generate appropriate targets. \
                                 Exceeded the maximal number of iterations")

            for i, t in enumerate(targets):
                targets[i] = np.sort(t)

        return targets

    def _is_conservative(self, elements, lists):
        for e in elements:
            conservative = False

            for l in lists:
                if e not in l:
                    conservative = True
                    break
            if not conservative:
                return False
        return True

    def _is_covering(self, elements, lists):
        return set(elements) == self._union(lists)

    def _union(self, lists):
        union_set = set()

        for l in lists:
            union_set = union_set.union(set(l))
        return union_set

    # ---------------------------------------------------------------- --standardize
    STD_FILE = 'standardization.npz'

    def _fit_standardization(self, data_obs):
        """Per-variable mean / std of this DAG's observational data; saved beside the data."""
        data_obs = np.asarray(data_obs, dtype=np.float64)
        mean = data_obs.mean(axis=0)
        std = data_obs.std(axis=0)
        const = std < 1e-12
        if const.any():
            print(f"[WARN] --standardize: {int(const.sum())} constant variable(s) {np.flatnonzero(const).tolist()} "
                  f"in the observational data; their std is set to 1 (only centered).")
            std = np.where(const, 1.0, std)
        self._std_mean, self._std_std, self._std_dag = mean, std, self.i_dataset
        np.savez(os.path.join(self._dag_folder(self.i_dataset), self.STD_FILE), mean=mean, std=std)

    def _load_standardization(self):
        """--load-from: reuse the statistics the original run saved, so new data is in the same units."""
        path = os.path.join(self._dag_folder(self.i_dataset), self.STD_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"--standardize with --load-from needs {path} (written by the original run "
                                    f"with --standardize); without it the new data would be in different units.")
        with np.load(path) as f:
            self._std_mean, self._std_std = f['mean'], f['std']
        self._std_dag = self.i_dataset

    def _apply_standardization(self, data):
        if not self.standardize:
            return data
        if self._std_mean is None or self._std_dag != self.i_dataset:
            raise RuntimeError("--standardize: no observational statistics for this DAG yet (the observational "
                               "data must be generated first).")
        return (np.asarray(data, dtype=np.float64) - self._std_mean) / self._std_std

    def _save_data(self, i, data, regimes=None, mask=None, contexts=None, tag=None):
        dag_folder = self._dag_folder(i)
        suf = f'_{tag}' if tag else ''

        if mask is None:
            data_path = os.path.join(dag_folder, f'data{suf}.npy')
            np.save(data_path, data)
        else:
            data_path = os.path.join(dag_folder, f'data_interv{suf}.npy')
            np.save(data_path, data)

            data_path = os.path.join(dag_folder, f'intervention{suf}.csv')
            with open(data_path, 'w', newline="") as f:
                writer = csv.writer(f)
                writer.writerows(mask)

        if regimes is not None:
            regime_path = os.path.join(dag_folder, f'regime{suf}.csv')
            with open(regime_path, 'w', newline="") as f:
                writer = csv.writer(f)
                for regime in regimes:
                    writer.writerow([regime])

        if contexts is not None:
            kind = 'interv' if mask is not None else 'obs'
            context_path = os.path.join(dag_folder, f'context_{kind}{suf}.csv')
            with open(context_path, 'w', newline="") as f:
                writer = csv.writer(f)
                for ctx in contexts:
                    writer.writerow([ctx])

    def _generate_interventional_data(self):
        """One full interventional pass using the current self.nb_interventions/min_nb_target/
        max_nb_target/cover/obs_data. Returns (data, regimes, mask_intervention, context_labels)."""
        num = self.nb_points
        env_div = self.nb_interventions + (1 if self.obs_data else 0)

        data = np.zeros((self.nb_points, self.nb_nodes))
        mask_intervention = []
        regimes = []
        context_labels = []
        target_list = self._pick_targets()

        if self.exogenous_context:
            points_per_ctx = self._points_per_context(num)
            offset = 0
            for k in range(self.nb_contexts):
                ctx_pts = points_per_ctx[k]
                points_per_env = [ctx_pts // env_div + (1 if x < ctx_pts % env_div else 0) for x in range(env_div)]
                self.generator._set_context(k)

                for j in range(self.nb_interventions):
                    targets = target_list[j]
                    dataset, _ = self.generator.intervene(self.intervention_type, targets, points_per_env[j], self.struct_interv_distr)
                    self.generator.reinitialize()
                    data[offset:offset + points_per_env[j], :] = dataset
                    mask_intervention.extend([targets for i in range(points_per_env[j])])
                    regimes.extend([j+1 for i in range(points_per_env[j])])
                    context_labels.extend([k+1 for i in range(points_per_env[j])])
                    offset += points_per_env[j]

                # observational setting within this context
                if self.obs_data:
                    j = self.nb_interventions
                    self.generator.change_npoints(points_per_env[j])
                    dataset, _ = self.generator.generate()
                    data[offset:offset + points_per_env[j], :] = dataset.values
                    mask_intervention.extend([[] for i in range(points_per_env[j])])
                    regimes.extend([0 for i in range(points_per_env[j])])
                    context_labels.extend([k+1 for i in range(points_per_env[j])])
                    offset += points_per_env[j]

                self.generator._restore_global()

        else:
            points_per_interv = [num // env_div + (1 if x < num % env_div else 0) for x in range(env_div)]

            # perform interventions
            for j in range(self.nb_interventions):
                targets = target_list[j]
                dataset, _ = self.generator.intervene(self.intervention_type,
                                                      targets,
                                                      points_per_interv[j],
                                                      self.struct_interv_distr)
                self.generator.reinitialize()
                if j == 0:
                    start = 0
                else:
                    start = np.cumsum(points_per_interv[:j])[-1]
                end = start + points_per_interv[j]
                data[start:end, :] = dataset
                mask_intervention.extend([targets for i in range(points_per_interv[j])])
                regimes.extend([j+1 for i in range(points_per_interv[j])])

            # setting without interventions
            if self.obs_data:
                j = self.nb_interventions
                self.generator.change_npoints(points_per_interv[j])
                dataset, _ = self.generator.generate()
                targets = []
                if j == 0:
                    start = 0
                else:
                    start = np.cumsum(points_per_interv)[-2]
                data[start:, :] = dataset
                mask_intervention.extend([targets for i in range(points_per_interv[j])])
                regimes.extend([0 for i in range(points_per_interv[j])])

        if self.rescale:
            scaler = StandardScaler()
            data = scaler.fit_transform(data)
        # Every row and column (intervened variables included) gets the DAG's observational transform.
        data = self._apply_standardization(data)

        return data, regimes, mask_intervention, (context_labels if self.exogenous_context else None)

    def _generate_intervene_all(self):
        """Generate two separate interventional datasets: a single-node sweep (every node
        intervened on once) and a multi-node sweep (random 2-6 node targets, covering all
        nodes). Each sweep uses the full nb_points budget independently."""
        saved = (self.nb_interventions, self.min_nb_target, self.max_nb_target, self.cover)
        sweeps = [
            ('single', self.nb_nodes, 1, 1, True),
            ('multi', self.nb_nodes, min(2, self.nb_nodes), min(6, self.nb_nodes), True),
        ]
        for tag, nbi, mn, mx, cov in sweeps:
            self.nb_interventions, self.min_nb_target, self.max_nb_target, self.cover = nbi, mn, mx, cov
            data, regimes, mask, contexts = self._generate_interventional_data()
            full_tag = f'{self._current_load_tag}_{tag}' if self.load_from is not None else tag
            self._save_data(self.i_dataset, data, regimes, mask, contexts=contexts, tag=full_tag)
        self.nb_interventions, self.min_nb_target, self.max_nb_target, self.cover = saved

    def generate(self, intervention=False):
        if self.generator is None:
            self._initialize_dag()

        if intervention:
            if self.load_from is not None:
                std_path = os.path.join(self._dag_folder(self.i_dataset), self.STD_FILE)
                if self.standardize:
                    self._load_standardization()
                elif os.path.exists(std_path):
                    raise ValueError(f"{std_path} exists: the original run used --standardize, so pass "
                                     f"--standardize too (otherwise the new data would be in different units).")
            if self.intervene_all:
                self._generate_intervene_all()
                return

            data, regimes, mask_intervention, context_labels = self._generate_interventional_data()
            tag = self._current_load_tag if self.load_from is not None else None
            self._save_data(self.i_dataset, data, regimes, mask_intervention,
                            contexts=context_labels, tag=tag)

            # Additional intervention distributions on the same DAG (e.g. N(0,1) knockdown next to N(2,1)),
            # tagged by distribution name. Standardization uses the same observational statistics.
            primary = self.struct_interv_distr
            try:
                for distr in self.extra_struct_interv_distrs:
                    self.struct_interv_distr = distr
                    data, regimes, mask_intervention, context_labels = self._generate_interventional_data()
                    extra_tag = f'{tag}_{distr}' if tag else distr
                    self._save_data(self.i_dataset, data, regimes, mask_intervention,
                                    contexts=context_labels, tag=extra_tag)
            finally:
                self.struct_interv_distr = primary

        else:
            num = self.nb_points
            if self.exogenous_context:
                points_per_ctx = self._points_per_context(num)
                data = np.zeros((self.nb_points, self.nb_nodes))
                context_labels = []
                offset = 0
                for k in range(self.nb_contexts):
                    self.generator._set_context(k)
                    self.generator.change_npoints(points_per_ctx[k])
                    ctx_data, _ = self.generator.generate()
                    self.generator._restore_global()
                    data[offset:offset + points_per_ctx[k], :] = ctx_data.values
                    context_labels.extend([k+1 for i in range(points_per_ctx[k])])
                    offset += points_per_ctx[k]
                self.generator.change_npoints(self.nb_points)
            else:
                self.generator.change_npoints(self.nb_points)
                data, _ = self.generator.generate()
                context_labels = None

            if self.rescale:
                scaler = StandardScaler()
                data = scaler.fit_transform(data)
            if self.standardize:
                data = np.asarray(data, dtype=np.float64)   # generator.generate() returns a DataFrame
                self._fit_standardization(data)
                data = self._apply_standardization(data)
            self._save_data(self.i_dataset, data, contexts=context_labels)
            # Save endogenous edges after obs generation — thresholds are now computed from parent data
            if self.endogenous_context and self.threshold_percentile is not None:
                self.generator.save_endogenous_edges(self._dag_folder(self.i_dataset))


def rotate(point, angle):
    """
    Rotate a point counterclockwise by a given angle around a given origin.

    The angle should be given in degree.
    """

    theta = np.radians(angle)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array(((c, -s), (s, c)))
    rotated_point = np.dot(point, R)

    return rotated_point


def seed_everything_for_dag(seed, dag_number, load=False):
    """Seed numpy's global RNG, Python's `random` and torch for one DAG. The per-DAG seed is derived
    from (seed, dag_number[, load]) with SeedSequence, so DAG k gets the same data whether it is
    generated alone (--dag-start k --dag-end k) or after other DAGs in the same process, and different
    DAGs get independent streams. No-op when seed is None (unseeded, the old behavior)."""
    if seed is None:
        return None
    key = [seed, dag_number] + ([1] if load else [])
    dag_seed = int(np.random.SeedSequence(key).generate_state(1)[0])   # uint32, valid for all three
    np.random.seed(dag_seed)
    random.seed(dag_seed)
    th.manual_seed(dag_seed)
    return dag_seed


# ---------------------------------------------------------------- provenance
# Every finished dag_<k> folder gets a provenance.json recording everything needed to recompute it exactly:
# the exact command line, the base seed and the derived per-DAG seed, the generator code version (git commit +
# whether the checkout had local changes), library versions, BLAS thread settings, and a sha256 for every file.
# The sampled graph is DAG.npy and the sampled mechanisms (incl. each node's noise scale) are generator.pkl, both
# kept. The large raw arrays (data.npy, data_interv*.npy) may later be deleted ("pruned", see
# turn_into_enco_data.py --prune-raw); regenerate_dag.py recomputes them from this file and checks the hashes.
PROVENANCE_FILE = 'provenance.json'
RAW_ARRAY_PREFIXES = ('data.npy', 'data_interv')   # the large arrays that may be pruned


def is_raw_array(fn):
    return fn.endswith('.npy') and (fn == 'data.npy' or fn.startswith('data_interv'))


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def _code_version():
    here = os.path.dirname(os.path.abspath(__file__))
    def git(*a):
        try:
            return subprocess.run(['git', '-C', here, *a], capture_output=True, text=True, timeout=30).stdout
        except Exception:
            return ''
    return {'git_commit': git('rev-parse', 'HEAD').strip() or None,
            'git_branch': git('rev-parse', '--abbrev-ref', 'HEAD').strip() or None,
            # local, uncommitted changes to the generator code: the commit alone would not reproduce the data
            'git_dirty_files': [l[3:] for l in git('status', '--porcelain', '--', os.path.dirname(here)).splitlines()
                                if l.strip()],
            'generator_dir': here}


def _library_versions():
    import scipy, sklearn
    v = {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
         'sklearn': sklearn.__version__, 'torch': th.__version__}
    try:
        import pandas
        v['pandas'] = pandas.__version__
    except ImportError:
        pass
    return v


def load_provenance(dag_folder):
    path = os.path.join(dag_folder, PROVENANCE_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def write_provenance(dag_folder, arg, dag_number, dag_seed):
    files = {}
    for fn in sorted(os.listdir(dag_folder)):
        full = os.path.join(dag_folder, fn)
        if fn == PROVENANCE_FILE or not os.path.isfile(full):
            continue
        entry = {'sha256': sha256_file(full), 'bytes': os.path.getsize(full)}
        if fn.endswith('.npy'):
            a = np.load(full, mmap_mode='r')
            entry.update(shape=list(a.shape), dtype=str(a.dtype))
        files[fn] = entry
    prov = {
        'dag': dag_number,
        'seed': {'base_seed': arg.seed, 'dag_seed': dag_seed,
                 'derivation': 'dag_seed = int(numpy.random.SeedSequence([base_seed, dag]).generate_state(1)[0]); '
                               'numpy.random.seed, random.seed and torch.manual_seed are all set to dag_seed '
                               'before the DAG is sampled (generate_data.seed_everything_for_dag)'},
        # the exact invocation (argparse: a repeated option takes its last value, so overrides can be appended)
        'command': [os.path.basename(sys.argv[0])] + sys.argv[1:],
        'cwd': os.getcwd(),
        'code': _code_version(),
        'versions': _library_versions(),
        'threads': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                   'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')},
        'host': platform.node(),
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'files': files,
        'raw_pruned': [],   # raw arrays deleted after conversion (their hashes stay in 'files')
        'regenerate': f'python regenerate_dag.py {os.path.abspath(dag_folder)}',
    }
    with open(os.path.join(dag_folder, PROVENANCE_FILE), 'w') as f:
        json.dump(prov, f, indent=2)


def _expected_dag_files(arg):
    """Files a fully-completed dag_i folder must contain for the CLI options in `arg`
    (the parsed argparse Namespace for this run). Mirrors exactly what
    dataset_generator._initialize_dag/_save_data write for the non-load-from,
    non-intervene-all path used by generate_data.py's main per-dag loop."""
    files = ['args.json', 'DAG.npy', 'data.npy']
    if getattr(arg, 'standardize', False):
        files.append(dataset_generator.STD_FILE)
    if arg.exogenous_context:
        files.append('context_obs.csv')
    if arg.endogenous_context and arg.threshold_percentile is None:
        files.append('endogenous.csv')
    if arg.intervention:
        for suf in [''] + [f'_{d}' for d in getattr(arg, 'extra_struct_interv_distr', [])]:
            files += [f'data_interv{suf}.npy', f'intervention{suf}.csv', f'regime{suf}.csv']
            if arg.exogenous_context:
                files.append(f'context_interv{suf}.csv')
    return files


def _dag_already_done(dag_folder, current_cli_args, arg):
    """True iff dag_folder already has an args.json matching current_cli_args (this
    run's arguments, round-tripped through the same json.dump(..., default=str)
    dataset_generator._write_args_json used to save it, so type differences like
    tuple-vs-list don't cause false mismatches) AND every file _expected_dag_files
    says this run should produce is present. Prints why it's regenerating otherwise
    (missing folder entirely is treated as "not generated yet", not a mismatch)."""
    args_path = os.path.join(dag_folder, 'args.json')
    if not os.path.isdir(dag_folder) or not os.path.exists(args_path):
        return False

    with open(args_path) as f:
        saved_args = json.load(f)
    normalized_current = json.loads(json.dumps(current_cli_args, default=str))
    # nb_dag is a run-scope knob (how many dags THIS invocation asked for), not a
    # per-dag generation parameter -- it's expected to differ precisely when extending
    # an existing run (e.g. nb_dag 2 -> 3 to add one more dag), so it must be excluded
    # from the per-dag match check or every prior dag would spuriously "mismatch".
    saved_args.pop('nb_dag', None)
    normalized_current.pop('nb_dag', None)
    # Same for the DAG range: which DAGs THIS invocation handles, not how a DAG is generated.
    for k in ('dag_start', 'dag_end'):
        saved_args.pop(k, None)
        normalized_current.pop(k, None)
    # Runs saved before --seed existed were unseeded.
    saved_args.setdefault('seed', None)
    normalized_current.setdefault('seed', None)
    # The nn-noise options only affect --noise nn runs; ignore them otherwise so runs saved
    # before these flags existed still match. (Old --noise nn runs correctly mismatch: they
    # were generated with the unstandardized default-init g.)
    if normalized_current.get('noise') != 'nn':
        for k in ('nn_noise_weight_std', 'nn_noise_default_init', 'nn_noise_standardize'):
            saved_args.pop(k, None)
            normalized_current.pop(k, None)
    # --standardize defaults to off, and runs saved before it existed have no such key: treat missing as False
    # so those still match an unstandardized rerun (a --standardize run correctly mismatches them).
    saved_args.setdefault('standardize', False)
    normalized_current.setdefault('standardize', False)
    # Same for --dag-type / --ba-power (runs saved before them were all Erdos-Renyi). ba_power only affects
    # barabasi graphs, so it is ignored for erdos runs.
    for d in (saved_args, normalized_current):
        d.setdefault('dag_type', 'erdos')
        if d['dag_type'] != 'barabasi':
            d.pop('ba_power', None)
    # --folder only says where the run lives, not how it was generated; --force only says whether to redo it.
    for k in ('folder', 'force'):
        saved_args.pop(k, None)
        normalized_current.pop(k, None)
    # Runs saved before --extra-struct-interv-distr existed had none.
    saved_args.setdefault('extra_struct_interv_distr', [])
    normalized_current.setdefault('extra_struct_interv_distr', [])
    # Runs saved before --shared-noise existed used the shared, per-call noise scale (shared_noise=True),
    # so they correctly mismatch a default (per-node noise) rerun. Irrelevant for other noise types.
    saved_args.setdefault('shared_noise', True)
    normalized_current.setdefault('shared_noise', True)
    if normalized_current.get('noise') not in ('variable_gaussian', 'nn'):
        saved_args.pop('shared_noise', None)
        normalized_current.pop('shared_noise', None)

    if saved_args != normalized_current:
        print(f"[REGEN] {dag_folder}: existing args.json does not match this run's "
             f"arguments -- regenerating.")
        return False

    # raw arrays deliberately deleted after conversion (recorded in provenance.json) do not count as missing
    prov = load_provenance(dag_folder) or {}
    pruned = set(prov.get('raw_pruned', []))
    missing = [fn for fn in _expected_dag_files(arg)
               if fn not in pruned and not os.path.exists(os.path.join(dag_folder, fn))]
    if missing:
        print(f"[REGEN] {dag_folder}: arguments match but {len(missing)} expected file(s) "
             f"missing ({missing}) -- regenerating.")
        return False

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--mechanism', type=str, default='anm',
                        help='Type of mechanism use to generate the data ')
    parser.add_argument('--intervention-type', type=str, default='structural',
                        help='Type of intervention (structural or parametric)')
    parser.add_argument('--initial-cause', type=str, default='uniform',
                        help='Distribution of initial causes')
    parser.add_argument('--struct-interv-distr', type=str, default='gaussian',
                        help='Distribution of intervened node (gaussian, shifted_gaussian, normal, '
                             'uniform, shifted_normal, small_uniform, both). "both" mixes gaussian '
                             'and shifted_gaussian within the same intervention, so both a low and a '
                             'high regime are covered.')
    parser.add_argument('--noise', type=str, default='variable_gaussian',
                        help='Distribution of noises (gaussian, variable_gaussian, uniform, laplace, '
                             'absolute_gaussian, nn). "nn" passes Gaussian draws through a random '
                             '1 -> 20 (tanh) -> 1 network g shared by all nodes of a DAG; see '
                             '--nn-noise-weight-std and --no-nn-noise-standardize.')
    parser.add_argument('--shared-noise', action='store_true',
                        help='Legacy noise (--noise variable_gaussian / nn): one noise function shared by all '
                             'nodes whose scale sqrt(1 + U) is redrawn on every call, so a node\'s noise scale '
                             'changes between regimes. Default: each node draws its scale (and, for nn, its '
                             'own noise network) once and keeps it in every regime.')
    parser.add_argument('--noise-coeff', type=float, default=0.4,
                        help='Noise coefficient')
    parser.add_argument('--nn-noise-weight-std', type=float, default=0.5,
                        help='--noise nn only. Std of the N(0, std^2) init of the noise network g\'s '
                             'weights (biases keep PyTorch\'s default init). Default 0.5. Use '
                             '--nn-noise-default-init for PyTorch\'s default weight init (original DCDI).')
    parser.add_argument('--nn-noise-default-init', action='store_true',
                        help='--noise nn only. Keep PyTorch\'s default U(-1/sqrt(fan_in), 1/sqrt(fan_in)) '
                             'weight init for g instead of N(0, --nn-noise-weight-std^2) (original DCDI).')
    parser.add_argument('--no-nn-noise-standardize', dest='nn_noise_standardize', action='store_false',
                        help='--noise nn only. By default g is applied to eps ~ N(0, 1) and its output is '
                             'rescaled to mean 0 / variance 1 (mean and std measured once per g on '
                             '100k reference draws), then multiplied by sqrt(1 + U), U ~ U(0, 1), so the '
                             'noise has the same variance as --noise variable_gaussian and only its shape '
                             'differs; --noise-coeff is applied on top as usual. This flag disables that '
                             '(original DCDI: unscaled g(sqrt(1 + U) * eps), usually much smaller).')
    parser.add_argument('--nb-nodes', type=int, default=10,
                        help='Number of nodes in the DAGs')
    parser.add_argument('--expected-degree', type=float, default=1,
                        help='Expected number of edges per node (--dag-type barabasi: number of parents m each '
                             'new node attaches to, rounded; m=1 gives a tree)')
    parser.add_argument('--dag-type', type=str, default='erdos', choices=['erdos', 'barabasi'],
                        help='Graph model. erdos: Erdos-Renyi (default). barabasi: Barabasi-Albert preferential '
                             'attachment -- nodes join in random order, each new node gets m = --expected-degree '
                             'parents among existing nodes with P ∝ out_degree^--ba-power + 1; edges point from '
                             'earlier to later nodes, so hubs regulate many nodes.')
    parser.add_argument('--ba-power', type=float, default=1.0,
                        help='--dag-type barabasi only. Preferential-attachment power: 1 = classic Barabasi-Albert '
                             '(default), > 1 more hub-dominated, 0 = uniform attachment.')
    parser.add_argument('--nb-dag', type=int, default=10,
                        help='Number of DAGs to generate dataset from')
    parser.add_argument('--dag-start', type=int, default=1,
                        help='First DAG (1-based, inclusive) this invocation generates. With --dag-end, lets '
                             'the DAGs of one run folder be generated by separate parallel processes.')
    parser.add_argument('--dag-end', type=int, default=None,
                        help='Last DAG (1-based, inclusive) this invocation generates. Default: --nb-dag.')
    parser.add_argument('--force', action='store_true',
                        help='Regenerate the requested DAGs even if they are already complete (used by '
                             'regenerate_dag.py).')
    parser.add_argument('--seed', type=int, default=None,
                        help='Base random seed. DAG k is generated from a seed derived from (seed, k), so '
                             'results are reproducible and independent of --dag-start/--dag-end and of '
                             'process order. Default: unseeded.')
    parser.add_argument('--nb-points', type=int, default=1000,
                        help='Number of points per dataset')
    parser.add_argument('--rescale', action='store_true',
                        help='Rescale the variables (original DCDI: z-scores each variable as it is generated, '
                             'separately per regime, which erases intervention shifts; see --standardize)')
    parser.add_argument('--standardize', action='store_true',
                        help='Z-score every variable with the mean / std of the DAG\'s observational data '
                             '(data.npy), applied identically to the observational and interventional data -- every '
                             'regime, intervened variables included -- so all data is in one set of units. The '
                             'statistics are saved to dag_<k>/standardization.npz (and reused with --load-from). '
                             'Mutually exclusive with --rescale.')
    parser.add_argument('--folder', type=str, default=None,
                        help='Run folder to write dag_1/, dag_2/, ... into. Default: '
                             'data_p{nodes}_e{nodes*expected_degree}_n{points}_{suffix} in the current directory.')
    parser.add_argument('--suffix', type=str, default='GP',
                        help='Suffix that will be added at the \
                        end of the folder name')
    parser.add_argument('--verbose', action='store_true',
                        help='if True, print progress messages and weight matrices')
    parser.add_argument('--save', action='store_true',
                        help='If True, pickle the DagGenerator into each dag_i/generator.pkl for later '
                             '--load-from use.')
    parser.add_argument('--load-from', type=str, default=None,
                        help='Path to a prior run folder (containing dag_1/, dag_2/, ... each with a '
                             'generator.pkl from --save). Skips DAG sampling; generates additional '
                             'interventional data into the same dag_i folders, tagged load{N}.')

    # Arguments related to interventions
    parser.add_argument('--intervention', action='store_true',
                        help='if True, generate data with interventions')
    parser.add_argument('--extra-struct-interv-distr', type=str, nargs='+', default=[],
                        help='Additional intervention distribution(s), same choices as --struct-interv-distr. '
                             'Each generates another interventional dataset on the same DAG, saved as '
                             'data_interv_<name>.npy / intervention_<name>.csv / regime_<name>.csv.')
    parser.add_argument('--nb-interventions', type=int, default=3,
                        help='number of interventional settings')
    parser.add_argument('--obs-data', action='store_true',
                        help='if True, the first setting is generated without any interventions')
    parser.add_argument('--min-nb-target', type=int, default=1,
                        help='minimal number of targets per setting')
    parser.add_argument('--max-nb-target', type=int, default=3,
                        help='maximal number of targets per setting')
    parser.add_argument('--conservative', action='store_true',
                        help='if True, make sure that the intervention family is conservative: i.e. that all nodes have not been intervened in at least one setting.')
    parser.add_argument('--cover', action='store_true',
                        help='if True, make sure that all nodes have been intervened on at least in one setting.')
    parser.add_argument('--intervene-all', dest='intervene_all', action='store_true',
                        help='If True, overrides --min/max-nb-target, --nb-interventions, --cover, and '
                             'generates two separate interventional datasets per DAG: a single-node sweep '
                             '(every node intervened on once) and a multi-node sweep (random 2-6 node '
                             'targets, covering all nodes).')

    # Arguments related to exogenous context-dependent data
    parser.add_argument('--exogenous-context', action='store_true',
                        help="If True, generate exogenous context-dependent data with context-specific DAGs.")
    parser.add_argument('--context-settings', type=int, nargs='+', default=[0],
                        help="One int = fixed number of context settings for every DAG. Two ints 'lo hi' = "
                             "each DAG independently draws its context count from randint(lo, hi+1).")
    parser.add_argument('--mean-edges-to-add', type=float, default=0.1,
                        help="Expected proportion of base-graph edges to add per context (CMP mean).")
    parser.add_argument('--var-edges-to-add', type=float, default=0.1,
                        help="Variance as proportion of base-graph edges for per-context edge addition.")
    parser.add_argument('--settings-likelihood', type=float, default=None,
                        help="If set, one randomly chosen context setting (per DAG) gets this proportion "
                             "of nb_points; the remaining proportion is split equally across the other "
                             "context settings. Default: all context settings equally likely.")
    parser.add_argument('--keep-original', action='store_true',
                        help="Use global causal graph as one of the context settings (unmodified)")

    # Arguments related to endogenous context-dependent data
    parser.add_argument('--endogenous-context', action='store_true',
                        help="If True, endogenize edges from the constant (global DAG) edge set")
    parser.add_argument('--threshold-distr', type=str, default='uniform',
                        help="Distribution for threshold sampling in endogenous context generation")
    parser.add_argument('--threshold-above-p', type=float, default=0.5,
                        help="Probability edge exists when parent value exceeds threshold")
    parser.add_argument('--mean-edges-to-endogenize', type=float, default=0.1,
                        help="Expected proportion of constant edges to endogenize (CMP mean)")
    parser.add_argument('--var-edges-to-endogenize', type=float, default=0.1,
                        help="Variance as proportion of constant edges for endogenization")
    parser.add_argument('--fixed-threshold', type=float, default=None,
                        help="If set, all endogenous edges use this value as threshold instead of sampling")
    parser.add_argument('--threshold-percentile', type=float, default=None,
                        help="If set, threshold is chosen so the edge is active this fraction of the time "
                             "(e.g. 0.3 = active 30%% of the time). Overrides --fixed-threshold.")

    arg = parser.parse_args()
    explicit_dag_range = arg.dag_start != 1 or arg.dag_end is not None   # --load-from: filter only if asked
    if arg.dag_end is None:
        arg.dag_end = arg.nb_dag
    if not 1 <= arg.dag_start <= arg.dag_end:
        parser.error(f"need 1 <= --dag-start ({arg.dag_start}) <= --dag-end ({arg.dag_end})")

    if arg.intervene_all:
        overridden = (arg.min_nb_target != parser.get_default('min_nb_target') or
                      arg.max_nb_target != parser.get_default('max_nb_target') or
                      arg.nb_interventions != parser.get_default('nb_interventions') or
                      arg.cover != parser.get_default('cover'))
        if overridden:
            print("Note: --intervene-all overrides --min/max-nb-target, --nb-interventions, --cover; "
                  "explicit values ignored.")

    suffix = arg.suffix + '_context' if (arg.exogenous_context or arg.endogenous_context) else arg.suffix
    generator = dataset_generator(arg.mechanism, arg.initial_cause,
                                  arg.intervention_type, arg.struct_interv_distr, arg.noise, arg.noise_coeff, arg.nb_nodes,
                                  arg.expected_degree, arg.nb_points, suffix, arg.rescale,
                                  arg.obs_data, arg.nb_interventions, arg.min_nb_target, arg.max_nb_target,
                                  arg.conservative, arg.cover, arg.intervene_all,
                                  arg.context_settings, arg.exogenous_context,
                                  mean_edges_to_add=arg.mean_edges_to_add,
                                  var_edges_to_add=arg.var_edges_to_add,
                                  settings_likelihood=arg.settings_likelihood,
                                  keep_original=arg.keep_original,
                                  endogenous_context=arg.endogenous_context,
                                  threshold_distr=arg.threshold_distr,
                                  threshold_above_p=arg.threshold_above_p,
                                  mean_edges_to_endogenize=arg.mean_edges_to_endogenize,
                                  var_edges_to_endogenize=arg.var_edges_to_endogenize,
                                  fixed_threshold=arg.fixed_threshold,
                                  threshold_percentile=arg.threshold_percentile,
                                  verbose=arg.verbose,
                                  save=arg.save,
                                  load_from=arg.load_from,
                                  cli_args=vars(arg),
                                  nn_noise_weight_std=None if arg.nn_noise_default_init else arg.nn_noise_weight_std,
                                  nn_noise_standardize=arg.nn_noise_standardize,
                                  standardize=arg.standardize,
                                  dag_type=arg.dag_type,
                                  ba_power=arg.ba_power,
                                  per_node_noise=not arg.shared_noise,
                                  extra_struct_interv_distrs=arg.extra_struct_interv_distr,
                                  folder=arg.folder)

    if arg.load_from:
        generator.folder = arg.load_from
        # only the dag_<k>/ folders (not the dag_<k>_data.npz files the ENCO conversion writes next to them)
        dag_dirs = sorted((d for d in os.listdir(arg.load_from)
                           if re.fullmatch(r'dag_\d+', d) and os.path.isdir(os.path.join(arg.load_from, d))),
                          key=lambda d: int(d.split('_')[1]))
        for d in dag_dirs:
            generator.i_dataset = int(d.split('_')[1]) - 1
            if explicit_dag_range and not arg.dag_start <= generator.i_dataset + 1 <= arg.dag_end:
                continue
            generator.generator = None
            seed_everything_for_dag(arg.seed, generator.i_dataset + 1, load=True)
            print(f"Loading {d} and generating additional interventional data...")
            generator.generate(True)
    else:
        for i in range(arg.dag_start - 1, arg.dag_end):
            dag_folder = generator._dag_folder(i)
            if not arg.force and _dag_already_done(dag_folder, generator.cli_args, arg):
                print(f"[SKIP] {dag_folder}: existing args.json matches this run's arguments "
                     f"and all expected output files are present -- not regenerating.")
                continue

            generator.i_dataset = i
            generator.generator = None
            dag_seed = seed_everything_for_dag(arg.seed, i + 1)
            if dag_seed is not None:
                print(f"dag_{i + 1}: seed {dag_seed} (from --seed {arg.seed})")

            # first, generate the observational data
            print("Generating the observational data...")
            generator.generate(False)

            # then generate interventional data
            if arg.intervention:
                print("Generating the interventional data...")
                generator.generate(True)

            # Re-save the generator now that the data exists: some mechanisms are only fully determined by the first
            # data pass (the ANM draws its random function from the GP prior and fits the GP on the first call), so
            # the copy written when the DAG was sampled would not contain them.
            if arg.save:
                generator.generator.save_generator(os.path.join(dag_folder, 'generator.pkl'))

            write_provenance(dag_folder, arg, i + 1, dag_seed)
