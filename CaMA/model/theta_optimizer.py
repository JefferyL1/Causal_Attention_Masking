"""
theta_optimizer.py

Defines custom Adam optimizer for the orientation (theta) parameter of ENCO. Taken from ENCO.

"""
import torch


class OptimizerTemplate:

    def __init__(self, params, lr):
        """
        Optimizer template for a single parameter tensor.

        Parameters
        ----------
        params : nn.Parameter / torch.Tensor with grads
                 The parameters that should be optimized
        lr : float
             Basic learning rate for the optimizer.
        """
        self.params = params
        self.lr = lr

    def zero_grad(self):
        # Set gradients of all parameters to zero
        if self.params.grad is not None:
            self.params.grad.detach_()
            self.params.grad.zero_()


class AdamTheta(OptimizerTemplate):

    def __init__(self, params, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        """
        Adam optimizer for the theta parameters. The difference to standard Adam is that not all
        parameters are optimized in every step, but many are masked out. Hence, only a part of the
        parameters are updated, including their first- and second-order momentum.

        Parameters
        ----------
        params : nn.Parameter / torch.Tensor with grads
                 The parameters that should be optimized, here representing theta of ENCO.
        lr : float
             Basic learning rate of Adam.
        beta1 : float
                beta-1 hyperparameter of Adam.
        beta2 : float
                beta-2 hyperparameter of Adam.
        eps : float
              Epsilon hyperparameter of Adam.
        """
        super().__init__(params, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.param_step = torch.zeros_like(self.params.data)  # Remembers "t" for each parameter for bias correction
        self.param_momentum = torch.zeros_like(self.params.data)
        self.param_2nd_momentum = torch.zeros_like(self.params.data)

    @torch.no_grad()
    def step(self, mask):
        """
        Standard Adam update step, except that only a subset of the parameters is updated.
        The subset is determined by the given mask.

        Parameters
        ----------
        mask : torch.FloatTensor, shape equal to self.params
               A mask with values being 0 or 1. If the value at position (i,j) is 1, the
               parameter self.params[i,j] will be updated in this step. Otherwise, it is
               not changed.
        """
        if self.params.grad is None:
            return

        self.param_step.add_((mask > 0.0).float())

        new_momentum = (1 - self.beta1) * self.params.grad + self.beta1 * self.param_momentum
        new_2nd_momentum = (1 - self.beta2) * (self.params.grad)**2 + self.beta2 * self.param_2nd_momentum
        self.param_momentum = torch.where(mask > 0.0, new_momentum, self.param_momentum)
        self.param_2nd_momentum = torch.where(mask > 0.0, new_2nd_momentum, self.param_2nd_momentum)

        bias_correction_1 = 1 - self.beta1 ** self.param_step
        bias_correction_2 = 1 - self.beta2 ** self.param_step
        bias_correction_1.masked_fill_(bias_correction_1 == 0.0, 1.0)
        bias_correction_2.masked_fill_(bias_correction_2 == 0.0, 1.0)

        p_2nd_mom = self.param_2nd_momentum / bias_correction_2
        p_mom = self.param_momentum / bias_correction_1
        p_lr = self.lr / (torch.sqrt(p_2nd_mom) + self.eps)
        p_update = -p_lr * p_mom
        p_update = mask * p_update

        self.params.add_(p_update)

    @torch.no_grad()
    def to(self, device):
        self.param_step = self.param_step.to(device)
        self.param_momentum = self.param_momentum.to(device)
        self.param_2nd_momentum = self.param_2nd_momentum.to(device)
