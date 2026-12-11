"""Defining a set of classes that represent causal functions/ mechanisms.

Author: Diviyan Kalainathan
Modified by Philippe Brouillard, July 24th 2019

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

import random
import numpy as np
from scipy.stats import bernoulli
from sklearn.mixture import GaussianMixture as GMM
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
import torch as th
import copy


class LinearMechanism(object):
    """Linear mechanism, where Effect = alpha*Cause + Noise."""

    def __init__(self, ncauses, points, noise_function, d=4, noise_coeff=.4):
        """Init the mechanism."""
        super(LinearMechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.coefflist = []
        self.other_coefflist = []

        self.noise_coeff = noise_coeff
        self.noise_function = noise_function

        for i in range(ncauses):
            coeff = np.random.uniform(0.25, 1)
            if np.random.randint(2) == 0:
                coeff *= -1
            self.coefflist.append(coeff)

        self.old_coefflist = self.coefflist[:]

    def parametric_intervention(self):
        for i,c in enumerate(self.old_coefflist):
            change = np.random.uniform(0.5, 1)
            if c > 0:
                coeff = c + change
            else:
                coeff = c - change
            self.coefflist[i] = coeff

    def unique_parametric_intervention(self):
        if len(self.other_coefflist) == 0:
            for i,c in enumerate(self.old_coefflist):
                change = np.random.uniform(2, 5)
                if np.random.randint(2) == 0:
                    change *= -1
                if c > 0:
                    coeff = c + change
                else:
                    coeff = c - change

                self.other_coefflist.append(coeff)
        self.coefflist = self.other_coefflist[:]

    def reinit(self):
        self.coefflist = self.old_coefflist[:]

    def __call__(self, causes):
        """Run the mechanism."""
        # Additive only, for now
        effect = np.zeros((self.points, 1))
        self.noise = self.noise_coeff * self.noise_function(self.points)

        # Compute each cause's contribution
        for par in range(causes.shape[1]):
            effect[:, 0] = effect[:, 0] + self.coefflist[par]*causes[:, par]
        effect[:, 0] = effect[:, 0] + self.noise[:, 0]

        return effect


class SigmoidMix_Mechanism(object):
    def __init__(self, ncauses, points, noise_function, d=4, noise_coeff=.4):
        """Init the mechanism."""
        super(SigmoidMix_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points

        self.a = np.random.exponential(1/4) + 1
        ber = bernoulli.rvs(0.5)
        self.b = ber * np.random.uniform(-2, -0.5) + (1-ber)*np.random.uniform(0.5, 2)
        self.c = np.random.uniform(-2, 2)
        self.noise_coeff = noise_coeff
        self.noise_function = noise_function

        self.old_b = self.b
        self.old_c = self.c
        self.other_b = None
        self.other_c = None

    def parametric_intervention(self):
        change = np.random.uniform(0.5, 1)
        if self.b <= -0.5:
            self.b -= change
        else:
            self.b += change

        change = np.random.uniform(-1, 1)
        self.c += change

    def unique_parametric_intervention(self):
        if self.other_b is None and self.other_c is None:
            self.parametric_intervention()
            self.other_b = self.b
            self.other_c = self.c
        self.b = self.other_b
        self.c = self.other_c

    def reinit(self):
        self.b = self.old_b
        self.c = self.old_c

    def mechanism(self, causes):
        """Mechanism function."""
        self.noise = self.noise_coeff * self.noise_function(self.points)

        result = np.zeros((self.points, 1))
        for i in range(self.points):
            pre_add_effect = 0
            for c in range(causes.shape[1]):
                pre_add_effect += causes[i, c]
            pre_add_effect += self.noise[i]

            result[i, 0] = self.a * self.b * \
                (pre_add_effect + self.c)/(1 + abs(self.b*(pre_add_effect + self.c)))

        return result

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        # Compute each cause's contribution

        effect[:, 0] = self.mechanism(causes)[:, 0]
        return effect


class SigmoidAM_Mechanism(object):
    def __init__(self, ncauses, points, noise_function, d=4, noise_coeff=.4):
        """Init the mechanism."""
        super(SigmoidAM_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points

        self.a = np.random.exponential(1/4) + 1
        ber = bernoulli.rvs(0.5)
        self.b = ber * np.random.uniform(-2, -0.5) + (1-ber)*np.random.uniform(0.5, 2)
        self.c = np.random.uniform(-2, 2)
        self.noise_coeff = noise_coeff
        self.noise_function = noise_function

        self.old_b = self.b
        self.old_c = self.c
        self.other_b = None
        self.other_c = None

    def mechanism(self, x):
        """Mechanism function."""

        result = np.zeros((self.points, 1))
        for i in range(self.points):
            result[i, 0] = self.a * self.b * (x[i] + self.c) / (1 + abs(self.b * (x[i] + self.c)))

        return result

    def __call__(self, causes):
        """Run the mechanism."""
        # Additive only
        self.noise = self.noise_coeff * self.noise_function(self.points)
        effect = np.zeros((self.points, 1))
        # Compute each cause's contribution
        for par in range(causes.shape[1]):
            effect[:, 0] = effect[:, 0] + self.mechanism(causes[:, par])[:, 0]

        effect[:, 0] = effect[:, 0] + self.noise[:, 0]

        return effect


ANM_MAX_FIT_POINTS = 500  # cap for the one-time GP fit; .predict() extends cheaply to any batch size


class ANM_Mechanism(object):
    def __init__(self, ncauses, points, noise_function, noise_coeff=.4):
        """Init the mechanism."""
        super(ANM_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.noise_function = noise_function
        self.noise_coeff = noise_coeff
        self.nb_step = 0

    def mechanism(self, x):
        """Mechanism function."""
        self.nb_step += 1
        x = np.reshape(x, (x.shape[0], x.shape[1]))

        if(self.nb_step == 1):
            # Fit the GP on a bounded subsample: the "true" function is just one arbitrary
            # draw from the GP prior, not something meaningfully fit to real structure, so
            # fitting on all `points` samples buys nothing statistically and costs O(n^3).
            n_fit = min(x.shape[0], ANM_MAX_FIT_POINTS)
            fit_idx = (np.random.choice(x.shape[0], n_fit, replace=False)
                       if n_fit < x.shape[0] else np.arange(x.shape[0]))
            x_fit = x[fit_idx]
            cov = computeGaussKernel(x_fit)
            mean = np.zeros(n_fit)
            y_fit = np.random.multivariate_normal(mean, cov)
            # Fixed kernel matching computeGaussKernel (RBF, length_scale=1) with
            # optimizer=None: skips sklearn's default hyperparameter search, which would
            # otherwise re-derive settings the data was already drawn from. `alpha` is a
            # small nugget term to keep the Gram matrix well-conditioned.
            self.gpr = GaussianProcessRegressor(kernel=RBF(length_scale=1.0), optimizer=None, alpha=1e-6)
            self.gpr.fit(x_fit, y_fit)
            y = self._gp_mean(x)
        else:
            y = self._gp_mean(x)

        return y

    def _gp_mean(self, x):
        """Same posterior mean as self.gpr.predict(x) (bitwise), computed the way sklearn does it
        (K(X, X_train) @ alpha, then undo y normalization) but without the triangular solve that
        sklearn's predict() always runs and only needs for return_std / return_cov."""
        gpr = self.gpr
        y = gpr.kernel_(np.asarray(x, dtype=np.float64), gpr.X_train_) @ gpr.alpha_
        y = gpr._y_train_std * y + gpr._y_train_mean
        if y.ndim > 1 and y.shape[1] == 1:
            y = np.squeeze(y, axis=1)
        return y

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        self.noise = self.noise_coeff * self.noise_function(self.points)

        # Compute each cause's contribution
        if(causes.shape[1] > 0):
            effect[:, 0] = self.mechanism(causes)
        else:
            effect[:, 0] = self.mechanism(self.noise)

        effect[:, 0] = effect[:, 0] + self.noise[:, 0]

        return effect


class NN_Mechanism_Add(object):
    def __init__(self, ncauses, points, noise_function, nh=10, noise_coeff=.4):
        """Init the mechanism."""
        super(NN_Mechanism_Add, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.noise_coeff = noise_coeff
        self.noise_function = noise_function
        self.nb_step = 0
        self.nh = nh
        self.layers = self.initialize()
        self.old_layers = copy.deepcopy(self.layers)
        self.other_layers = None

    def weight_init(self, model):
        if isinstance(model, th.nn.modules.Linear):
            th.nn.init.normal_(model.weight.data, mean=0., std=1)

    def initialize(self):
        """Mechanism function."""
        layers = []

        layers.append(th.nn.modules.Linear(self.n_causes, self.nh))
        layers.append(th.nn.PReLU())
        layers.append(th.nn.modules.Linear(self.nh, 1))

        layers = th.nn.Sequential(*layers)
        layers.apply(self.weight_init)

        return layers

    def parametric_intervention(self):
        for i,layer in enumerate(self.layers):
            if isinstance(layer, th.nn.modules.Linear):
                with th.no_grad():
                    layer.weight += th.empty_like(layer.weight).normal_(mean=0, std=.1)
        self._layers_modified = True

    def unique_parametric_intervention(self):
        if self.other_layers is None:
            self.other_layers = copy.deepcopy(self.layers)
            for i,layer in enumerate(self.other_layers):
                if isinstance(layer, th.nn.modules.Linear) and i > 0:
                    with th.no_grad():
                        layer.weight += th.empty_like(layer.weight).normal_(mean=0, std=1)
        self.layers = copy.deepcopy(self.other_layers)
        self._layers_modified = True

    def reinit(self):
        # Deep-copying every network on every regime is costly and pointless when no parametric
        # intervention touched self.layers (structural interventions never do). Objects without the
        # flag (built or pickled before it existed) are treated as modified: always restore.
        if getattr(self, '_layers_modified', True):
            self.layers = copy.deepcopy(self.old_layers)
            self._layers_modified = False

    def apply_nn(self, x):
        data = x.astype('float32')
        data = th.from_numpy(data)

        return np.reshape(self.layers(data).data, (x.shape[0],))

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        self.noise = self.noise_coeff * self.noise_function(self.points)

        # Compute each cause's contribution
        if (causes.shape[1] > 0):
            effect[:, 0] = self.apply_nn(causes)
        else:
            print("abnormal")
        effect[:, 0] = effect[:, 0] + self.noise[:, 0]

        return effect


class NN_Mechanism(object):
    def __init__(self, ncauses, points, noise_function, nh=20, noise_coeff=.4):
        """Init the mechanism."""
        super(NN_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.noise_coeff = noise_coeff
        self.noise_function = noise_function
        self.nb_step = 0
        self.nh = nh
        self.layers = self.initialize()
        self.old_layers = copy.deepcopy(self.layers)
        self.other_layers = None

    def weight_init(self, model):
        if isinstance(model, th.nn.modules.Linear):
            th.nn.init.normal_(model.weight.data, mean=0., std=1)

    def initialize(self):
        """Mechanism function."""
        layers = []

        layers.append(th.nn.modules.Linear(self.n_causes+1, self.nh))
        layers.append(th.nn.Tanh())
        layers.append(th.nn.modules.Linear(self.nh, 1))

        layers = th.nn.Sequential(*layers)
        layers.apply(self.weight_init)

        return layers

    def parametric_intervention(self):
        for i,layer in enumerate(self.layers):
            if isinstance(layer, th.nn.modules.Linear):
                with th.no_grad():
                    layer.weight += th.empty_like(layer.weight).normal_(mean=0, std=.1)
        self._layers_modified = True

    def unique_parametric_intervention(self):
        if self.other_layers is None:
            self.other_layers = copy.deepcopy(self.layers)
            for i,layer in enumerate(self.other_layers):
                if isinstance(layer, th.nn.modules.Linear) and i > 0:
                    with th.no_grad():
                        layer.weight += th.empty_like(layer.weight).normal_(mean=0, std=1)
        self.layers = copy.deepcopy(self.other_layers)
        self._layers_modified = True

    def reinit(self):
        # Deep-copying every network on every regime is costly and pointless when no parametric
        # intervention touched self.layers (structural interventions never do). Objects without the
        # flag (built or pickled before it existed) are treated as modified: always restore.
        if getattr(self, '_layers_modified', True):
            self.layers = copy.deepcopy(self.old_layers)
            self._layers_modified = False

    def apply_nn(self, x):
        data = x.astype('float32')
        data = th.from_numpy(data)

        return np.reshape(self.layers(data).data, (x.shape[0],))

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        self.noise = self.noise_coeff * self.noise_function(self.points)
        # Compute each cause's contribution
        if (causes.shape[1] > 0):
            mix = np.hstack((causes, self.noise))
            effect[:, 0] = self.apply_nn(mix)
        else:
            effect[:, 0] = self.apply_nn(self.noise)

        return effect


# === Multimodal Mechanisms ===
class Multimodal_X_Mechanism(object):
    """Mecanism with multimodal distribution: usually a combination of multiple
    functions"""

    def __init__(self, ncauses, points, noise_function, d=4, noise_coeff=.4):
        """Init the mechanism."""
        super(Multimodal_X_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.coefflist = []
        self.other_coefflist = []

        self.noise_coeff = noise_coeff
        self.noise_function = noise_function

        for i in range(ncauses):
            coeff = np.random.uniform(0.5, 1)
            if np.random.randint(2) == 0:
                coeff *= -1
            self.coefflist.append(coeff)

        self.old_coefflist = self.coefflist[:]

    def parametric_intervention(self):
        for i,c in enumerate(self.old_coefflist):
            change = np.random.uniform(0.5, 1)
            if c > 0:
                coeff = c + change
            else:
                coeff = c - change
            self.coefflist[i] = coeff

    def unique_parametric_intervention(self):
        if len(self.other_coefflist) == 0:
            for i,c in enumerate(self.old_coefflist):
                change = np.random.uniform(0.5, 1)
                if c > 0:
                    coeff = c + change
                else:
                    coeff = c - change
                self.other_coefflist.append(coeff)
        self.coefflist = self.other_coefflist[:]

    def reinit(self):
        self.coefflist = self.old_coefflist[:]

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        self.noise = self.noise_coeff * self.noise_function(self.points)

        selector = np.random.choice([-1,1], size=self.points)

        # Compute each cause's contribution
        for par in range(causes.shape[1]):
            for i, sel in enumerate(selector):
                effect[i, 0] = effect[i, 0] + sel*self.coefflist[par]*causes[i, par]
        effect[:, 0] = effect[:, 0] + self.noise[:, 0]

        return effect


class Multimodal_Circle_Mechanism(object):
    def __init__(self, ncauses, points, noise_function, d=4, noise_coeff=.4):
        """Init the mechanism."""
        super(Multimodal_Circle_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.noise_coeff = noise_coeff
        self.noise_function = noise_function

        self.sin_scale = np.random.uniform(0.5, 1.5) #1
        self.period = np.random.uniform(0.5, 1.5) #1
        self.phase_shift = np.pi/2

        # make copy of initial parameters
        self.old_sin_scale = self.sin_scale
        self.old_period = self.period
        self.old_phase_shift = self.phase_shift
        self.other_sin_scale = None
        self.other_period = None
        self.other_phase_shift = None

    def parametric_intervention(self):
        change = np.random.uniform(0.5, 1.5)
        self.sin_scale = self.old_phase_shift
        self.period = np.random.uniform(0.5, 1.5) #1
        self.phase_shift = np.pi/2

    def unique_parametric_intervention(self):
        if self.other_sin_scale is None:
            self.parametric_intervention()
            self.other_sin_scale = self.sin_scale
            self.other_period = self.period
            self.other_phase_shift = self.phase_shift
        self.sin_scale = self.other_sin_scale
        self.period = self.other_period
        self.phase_shift = self.other_phase_shift

    def reinit(self):
        self.sin_scale = self.old_sin_scale
        self.period = self.old_period
        self.phase_shift = self.old_phase_shift

    def mechanism(self, sel, x):
        if sel:
            sin_scale = -self.sin_scale
        else:
            sin_scale = self.sin_scale
        return sin_scale * np.sin(self.period * (x + self.phase_shift))

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        self.noise = self.noise_coeff * self.noise_function(self.points)

        selector = np.random.choice([0,1], size=self.points)

        # Compute each cause's contribution
        for par in range(causes.shape[1]):
            for i, sel in enumerate(selector):
                effect[i, 0] = effect[i, 0] + self.mechanism(sel, causes[i, par])
        effect[:, 0] = effect[:, 0] + self.noise[:, 0]

        return effect

class Multimodal_ADN_Mechanism(object):
    def __init__(self, ncauses, points, noise_function, d=4, noise_coeff=.4):
        """Init the mechanism."""
        super(Multimodal_ADN_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.noise_coeff = noise_coeff
        self.noise_function = noise_function

        self.sin_scale = np.random.uniform(0.5, 1.5) #1
        self.period = np.random.uniform(1, 2) #1
        self.phase_shift = np.pi/2

        # make copy of initial parameters
        self.old_sin_scale = self.sin_scale
        self.old_period = self.period
        self.old_phase_shift = self.phase_shift
        self.other_sin_scale = None
        self.other_period = None
        self.other_phase_shift = None

    def parametric_intervention(self):
        # change = np.random.uniform(1, 2)
        self.sin_scale = self.old_phase_shift
        change = np.random.uniform(1, 2)
        self.period = self.old_period + change
        self.phase_shift = np.pi/2

    def unique_parametric_intervention(self):
        if self.other_sin_scale is None:
            self.parametric_intervention()
            self.other_sin_scale = self.sin_scale
            self.other_period = self.period
            self.other_phase_shift = self.phase_shift
        self.sin_scale = self.other_sin_scale
        self.period = self.other_period
        self.phase_shift = self.other_phase_shift

    def reinit(self):
        self.sin_scale = self.old_sin_scale
        self.period = self.old_period
        self.phase_shift = self.old_phase_shift

    def mechanism(self, sel, x):
        if sel:
            sin_scale = -self.sin_scale
        else:
            sin_scale = self.sin_scale
        return sin_scale * np.sin(self.period * (x + self.phase_shift))

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        self.noise = self.noise_coeff * self.noise_function(self.points)

        selector = np.random.choice([0,1], size=self.points)

        # Compute each cause's contribution
        for par in range(causes.shape[1]):
            for i, sel in enumerate(selector):
                effect[i, 0] = effect[i, 0] + self.mechanism(sel, causes[i, par])
        effect[:, 0] = effect[:, 0] + self.noise[:, 0]

        return effect

class Function_Template:
    def __init__(self, sign, slope, intercept, sin_scale, period, phase_shift):
        self.sign = sign
        self.slope = slope
        self.intercept = intercept
        self.sin_scale = sin_scale
        self.period = period
        self.phase_shift = phase_shift

    def __call__(self, x):
        return self.sign*self.slope*x + self.intercept \
            + self.sin_scale*np.sin(self.period*(x + self.phase_shift))


# ====================================

class Polynomial_Mechanism(object):
    def __init__(self, ncauses, points, noise_function, d=2, noise_coeff=.4):
        """Init the mechanism."""
        super(Polynomial_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.d = d
        self.polycause = []

        for c in range(ncauses):
            self.coefflist = []
            for j in range(self.d + 1):
                self.coefflist.append(random.random())
            self.polycause.append(self.coefflist)

        self.ber = bernoulli.rvs(0.5)
        self.noise = noise_coeff * noise_function(points)

    def mechanism(self, x, par):
        """Mechanism function."""
        list_coeff = self.polycause[par]
        result = np.zeros((self.points, 1))
        for i in range(self.points):
            for j in range(self.d+1):
                result[i, 0] += list_coeff[j]*np.power(x[i], j)
            result[i, 0] = min(result[i, 0], 1)
            result[i, 0] = max(result[i, 0], -1)

        return result

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        # Compute each cause's contribution
        for par in range(causes.shape[1]):
            effect[:, 0] = effect[:, 0] + self.mechanism(causes[:, par], par)[:, 0]

        if(self.ber > 0 and causes.shape[1] > 0):
            effect[:, 0] = effect[:, 0] * self.noise[:, 0]
        else:
            effect[:, 0] = effect[:, 0] + self.noise[:, 0]

        return effect


def computeGaussKernel(x):
    """Compute the gaussian kernel on a 1D vector."""
    xnorm = np.power(euclidean_distances(x, x), 2)
    return np.exp(-xnorm / (2.0))


class GaussianProcessAdd_Mechanism(object):

    def __init__(self, ncauses, points, noise_function, noise_coeff=.4):
        """Init the mechanism."""
        super(GaussianProcessAdd_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points

        self.noise = noise_coeff * noise_function(points)
        self.nb_step = 0

    def mechanism(self, x):
        """Mechanism function."""
        self.nb_step += 1
        x = np.reshape(x, (x.shape[0], 1))

        cov = computeGaussKernel(x)
        mean = np.zeros((1, self.points))[0, :]
        y = np.random.multivariate_normal(mean, cov)

        # if(self.nb_step < 5):
        #     cov = computeGaussKernel(x)
        #     mean = np.zeros((1, self.points))[0, :]
        #     y = np.random.multivariate_normal(mean, cov)
        # elif(self.nb_step == 5):
        #     cov = computeGaussKernel(x)
        #     mean = np.zeros((1, self.points))[0, :]
        #     y = np.random.multivariate_normal(mean, cov)
        #     self.gpr = GaussianProcessRegressor()
        #     self.gpr.fit(x, y)
        #     y = self.gpr.predict(x)
        # else:
        #     y = self.gpr.predict(x)

        return y

    def __call__(self, causes):
        """Run the mechanism."""
        # Additive only
        effect = np.zeros((self.points, 1))
        # Compute each cause's contribution
        for par in range(causes.shape[1]):
            effect[:, 0] = effect[:, 0] + self.mechanism(causes[:, par])

        effect[:, 0] = effect[:, 0] + self.noise[:, 0]

        return effect


class GaussianProcessMix_Mechanism(object):

    def __init__(self, ncauses, points, noise_function, noise_coeff=.4):
        """Init the mechanism."""
        super(GaussianProcessMix_Mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.noise = noise_coeff * noise_function(points)
        self.nb_step = 0

    def mechanism(self, x):
        """Mechanism function."""
        self.nb_step += 1
        x = np.reshape(x, (x.shape[0], x.shape[1]))

        if(self.nb_step < 2):
            cov = computeGaussKernel(x)
            mean = np.zeros((1, self.points))[0, :]
            y = np.random.multivariate_normal(mean, cov)
        elif(self.nb_step == 2):
            cov = computeGaussKernel(x)
            mean = np.zeros((1, self.points))[0, :]
            y = np.random.multivariate_normal(mean, cov)
            self.gpr = GaussianProcessRegressor()
            self.gpr.fit(x, y)
            y = self.gpr.predict(x)
        else:
            y = self.gpr.predict(x)

        return y

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        # Compute each cause's contribution
        if(causes.shape[1] > 0):
            mix = np.hstack((causes, self.noise))
            effect[:, 0] = self.mechanism(mix)
        else:
            effect[:, 0] = self.mechanism(self.noise)

        return effect




class pnl_gp_mechanism(object):
    """ Post-Nonlinear model using a GP with additive noise. The
    second non-linearity is a sigmoid """

    def __init__(self, ncauses, points, noise_function, noise_coeff=.4):
        """Init the mechanism."""
        super(pnl_gp_mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.noise = noise_coeff * noise_function(points)
        self.nb_step = 0
        self.f2 = lambda x: 1 / (1 + np.exp(-x))

    def mechanism(self, x):
        """Mechanism function."""
        self.nb_step += 1
        x = np.reshape(x, (x.shape[0], x.shape[1]))

        if(self.nb_step == 1):
            cov = computeGaussKernel(x)
            mean = np.zeros((1, self.points))[0, :]
            y = np.random.multivariate_normal(mean, cov)
            self.gpr = GaussianProcessRegressor()
            self.gpr.fit(x, y)
            y = self.gpr.predict(x)
        else:
            y = self.gpr.predict(x)

        return y

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        # Compute each cause's contribution
        if(causes.shape[1] > 0):
            effect[:, 0] = self.mechanism(causes)
            effect[:, 0] = effect[:, 0] + self.noise[:, 0]
        else:
            effect[:, 0] = self.mechanism(self.noise)
        effect[:, 0] = self.f2(effect[:, 0])

        return effect


class pnl_mult_mechanism(object):
    """ Post-Nonlinear model using a exp and log as the non-linearities.
    This results in a multiplicative model. """

    def __init__(self, ncauses, points, noise_function, noise_coeff=.4):
        """Init the mechanism."""
        super(pnl_mult_mechanism, self).__init__()
        self.n_causes = ncauses
        self.points = points
        self.noise_function = noise_function
        self.noise_coeff = noise_coeff

        self.f1 = lambda x: np.log(np.sum(x, axis=1))
        self.f2 = lambda x: np.exp(x)

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        self.noise = self.noise_coeff * self.noise_function(self.points)

        # Compute each cause's contribution
        if(causes.shape[1] > 0):
            effect[:, 0] = self.f1(causes) #[:, 0]
        else:
            effect[:, 0] = self.f1(self.noise)

        effect[:, 0] = effect[:, 0] + self.noise[:, 0]
        effect[:, 0] = self.f2(effect[:, 0])

        return effect



class PostNonLinear_Mechanism:
    def __init__(self, ncauses, points, noise_function, f1=None, f2=None, noise_coeff=.4):
        self.gp = GaussianProcessAdd_Mechanism(ncauses, points, noise_function,
                                               noise_coeff=0)
        self.points = points
        self.noise = noise_coeff * noise_function(points)
        self.f1 = f1
        self.f2 = f2

        if f1 is None and f2 is None:
            raise ValueError("f1 and f2 have to de defined!")
        elif f1 is None and f2 is not None:
            self.f1 = self.gp

    def __call__(self, causes):
        """Run the mechanism."""
        effect = np.zeros((self.points, 1))
        # Compute each cause's contribution
        if(causes.shape[1] > 0):
            effect[:, 0] = self.f1(causes)[:,0] # mult [:, 0]
        else:
            effect[:, 0] = self.f1(self.noise)

        effect[:, 0] = effect[:, 0] + self.noise[:, 0]
        effect[:, 0] = self.f2(effect[:, 0])

        return effect


def gmm_cause(points, k=4, p1=2, p2=2):
    """Init a root cause with a Gaussian Mixture Model w/ a spherical covariance type."""
    g = GMM(k, covariance_type="spherical")
    g.fit(np.random.randn(300, 1))

    g.means_ = p1 * np.random.randn(k, 1)
    g.covars_ = np.power(abs(p2 * np.random.randn(k, 1) + 1), 2)
    g.weights_ = abs(np.random.rand(k))
    g.weights_ = g.weights_ / sum(g.weights_)
    return g.sample(points)[0].reshape(-1)

def gaussian_cause(points):
    """Init a root cause with a Gaussian."""
    return np.random.randn(points, 1)[:, 0]

def variable_gaussian_cause(points):
    """Init a root cause with a Gaussian. Similar to gaussian_cause
    but have variable variance. Identical to J.Peters with default value (set noise_coeff=0.2)"""
    # + np.random.rand(points, 1)[:, 0] - 1
    return np.sqrt(np.random.rand(1) + 1) * np.random.randn(points, 1)[:, 0]

def uniform_cause(points):
    """Init a root cause with a uniform."""
    return np.random.rand(points, 1)[:, 0] * 2 - 1

def uniform_cause_positive(points):
    """Init a root cause with a uniform."""
    return np.random.rand(points, 1)[:, 0] * 2

def normal_noise(points):
    """Init a normal noise variable."""
    return np.random.rand(1) * np.random.randn(points, 1) \
        + random.sample([2, -2], 1)

def variable_normal_noise(points):
    """Init a normal noise variable. Similar to normal_noise
    but make sure to have at least a std of 1. Identical to
    J.Peters with default value (set noise_coeff=0.2)"""
    return np.sqrt(np.random.rand(1) + 1) * np.random.randn(points, 1)


class VariableNormalNoise(object):
    """Per-node version of variable_normal_noise: the scale sqrt(1 + U), U ~ U(0, 1), is drawn ONCE
    at construction, so a node keeps the same noise scale in every regime (observational, each
    intervention, each context). variable_normal_noise redraws the scale on every call, which made
    non-intervened nodes change distribution between regimes."""

    def __init__(self):
        self.scale = float(np.sqrt(np.random.rand() + 1))

    def __call__(self, points):
        return self.scale * np.random.randn(points, 1)


def absolute_gaussian_noise(points):
    """Init an absolute normal noise variable."""
    return np.abs(np.random.rand(points, 1) * np.random.rand(1))

def laplace_noise(points):
    """Init a Laplace noise variable."""
    lambda_ = np.random.rand(1)
    return np.random.laplace(0, lambda_, (points, 1))

def uniform_noise(points):
    """Init a uniform noise variable."""
    return np.random.rand(1) * np.random.uniform(size=(points, 1)) \
        + random.sample([2, -2], 1)

class NormalCause(object):
    def __init__(self, mean=0, std=1, std_min=None, std_max=None):
        self.mean = mean
        if std_min is None and std_max is None:
            self.std = std
        else:
            self.std = np.random.uniform(std_min, std_max)

    def __call__(self, points):
        return np.random.normal(self.mean, self.std, \
                                size=(points))

class UniformCause(object):
    def __init__(self, _min=-1, _max=1):
        self._min = _min
        self._max = _max

    def __call__(self, points):
        return np.random.uniform(self._min, self._max, size=(points))

class MixtureCause(object):
    """Combine several cause distributions into one intervention, splitting points
    evenly across them (e.g. gaussian + shifted_gaussian, so a single intervention
    covers both a low and a high regime)."""

    def __init__(self, causes):
        self.causes = causes

    def __call__(self, points):
        splits = np.array_split(np.arange(points), len(self.causes))
        out = np.zeros(points)
        for split, cause in zip(splits, self.causes):
            out[split] = cause(len(split))
        np.random.shuffle(out)
        return out


NN_NOISE_STANDARDIZE_REF_POINTS = 100000  # reference draws used once to measure g's output mean/std


class nn_noise(object):
    """Non-Gaussian noise: a random 1 -> n_hidden (tanh) -> 1 network g applied to Gaussian draws.

    Defaults (weight_std=0.5, standardize=True):
      - g's Linear weights ~ N(0, weight_std^2); biases keep PyTorch's default
        U(-1/sqrt(fan_in), 1/sqrt(fan_in)). weight_std=None keeps PyTorch's default
        init for the weights too (original DCDI behavior).
      - standardize=True: g is applied to eps ~ N(0, 1) and its output is rescaled to
        mean 0 / variance 1, using a mean and std measured ONCE at construction on
        NN_NOISE_STANDARDIZE_REF_POINTS reference draws (not per call, so g stays a fixed
        function). The result is then multiplied by sqrt(1 + U), U ~ U(0, 1), the same
        scale variable_normal_noise uses, so Var = 1 + U as for 'variable_gaussian' and
        only the shape differs. The mechanism then multiplies by noise_coeff as usual.
      - standardize=False: original DCDI behavior, g(self.noise(points)) with no rescaling
        (output scale is set by g's random weights, typically much smaller than 1).
    """

    def __init__(self, noise=variable_normal_noise, n_hidden=20, weight_std=0.5, standardize=True,
                 fixed_scale=False):
        """Init the mechanism.

        fixed_scale (bool): standardize=True only. If True, the sqrt(1 + U) scale is drawn once here
            (one g and one scale per node when the generator builds one nn_noise per node); if False
            it is redrawn on every call (legacy behavior).
        """
        super(nn_noise, self).__init__()
        self.noise = noise
        self.n_hidden = n_hidden
        self.weight_std = weight_std
        self.standardize = standardize
        self.scale = float(np.sqrt(np.random.rand() + 1)) if fixed_scale else None
        self.initialize_nn()

    def initialize_nn(self):
        layers = []

        layers.append(th.nn.modules.Linear(1, self.n_hidden))
        layers.append(th.nn.Tanh())
        layers.append(th.nn.modules.Linear(self.n_hidden, 1))

        self.layers = th.nn.Sequential(*layers)
        if self.weight_std is not None:
            self.layers.apply(self.weight_init)

        self.out_mean, self.out_std = 0., 1.
        if self.standardize:
            ref = self._apply_g(np.random.randn(NN_NOISE_STANDARDIZE_REF_POINTS, 1))
            self.out_mean, self.out_std = float(ref.mean()), float(ref.std())
            if self.out_std < 1e-8:
                # degenerate (near-constant) g: cannot be rescaled to unit variance, redraw it
                self.initialize_nn()

    def weight_init(self, model):
        if isinstance(model, th.nn.modules.Linear):
            th.nn.init.normal_(model.weight.data, mean=0., std=self.weight_std)

    def _apply_g(self, x):
        data = th.from_numpy(x.astype('float32'))
        with th.no_grad():
            return self.layers(data).numpy()

    def __call__(self, points):
        # generators pickled before standardization existed lack the attribute: keep their old behavior
        if not getattr(self, 'standardize', False):
            return self._apply_g(self.noise(points))
        g_std = (self._apply_g(np.random.randn(points, 1)) - self.out_mean) / self.out_std
        scale = getattr(self, 'scale', None)   # None: legacy per-call scale (also old pickles)
        if scale is None:
            scale = np.sqrt(np.random.rand(1) + 1)
        return scale * g_std


# ---------------------------------------------------------------- pickling (generator.pkl)
# What a mechanism needs to be reused is its parameters: the linear coefficients, the NN weights, the ANM's
# fitted GP (training inputs X_train_, dual weights alpha_, kernel, target normalization) and its noise object
# (incl. the per-node noise scale). Leave out what is transient or recomputable, which at 500 nodes x 500k
# samples would otherwise add 1-2 GB per generator.pkl:
#   noise        the last call's noise draw (one value per sample), redrawn on every call
#   gpr.L_       the 500 x 500 Cholesky factor of the GP's training Gram matrix: only used by sklearn for
#                predictive std / sampling, never by _gp_mean, and recomputable exactly from X_train_
_TRANSIENT_MECHANISM_ATTRS = ('noise',)


def _mechanism_getstate(self):
    state = {k: v for k, v in self.__dict__.items() if k not in _TRANSIENT_MECHANISM_ATTRS}
    gpr = state.get('gpr')
    if gpr is not None and hasattr(gpr, 'L_'):
        gpr = copy.copy(gpr)
        del gpr.L_
        state['gpr'] = gpr
    return state


for _cls in list(globals().values()):
    if isinstance(_cls, type) and _cls.__module__ == __name__ and _cls.__name__.lower().endswith('mechanism'):
        _cls.__getstate__ = _mechanism_getstate
del _cls
