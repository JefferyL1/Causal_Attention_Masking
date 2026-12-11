"""
Runs DCDI's main.py (github.com/slachapelle/dcdi) unchanged, with compatibility patches for our environment (none
changes what DCDI fits):

  * cdt.metrics.SID and cdt.metrics.SHD_CPDAG -> NaN. DCDI computes them for its own final report; both call R,
    which is not installed here. Our metrics come from common.py.
  * DataManagerFile.initialize_interv_matrix: with --gpu, DCDI makes CUDA its default tensor type and this function
    writes a CUDA tensor into a NumPy array, which PyTorch refuses. It only builds the ground-truth intervention
    matrix (bookkeeping, used for the unknown-target setting's report); the patch copies to the CPU first.
  * dcdi.plot functions -> no-ops (diagnostic images only; they call savefig with an argument current matplotlib
    rejects).

Optional wall-clock budget (environment variable DCDI_TIME_BUDGET = seconds of training; unset / 0 = none, DCDI runs
to its own convergence). DCDI only writes its graph after its own stopping criteria, so a killed or iteration-capped
run leaves nothing. With a budget, DCDI's train() is wrapped (the function itself is unchanged): if training is still
running when the budget expires, it is stopped and DCDI's own final thresholding step is applied to the current model
-- edges with probability > 0.5 kept (log_alpha set to +-100, adjacency fixed), as train.py does at its "second
stop" -- raising the threshold only if that graph has a cycle, until it is acyclic. The model (model.pkl) and graph
(DAG.npy) are then saved where DCDI saves them (<exp_path>/train/), with train/time_limited.json recording the
budget, the iteration reached and the threshold used; the process exits 0. DCDI's subsequent fine-tuning of the
fixed graph is the part that is skipped. Runs that converge within the budget are untouched.

Usage (run_dcdi.py does this): python dcdi_launcher.py <dcdi_repo>/main.py <main.py arguments...>, cwd = dcdi_repo
"""
import json
import os
import runpy
import signal
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[1])))
import cdt.metrics  # noqa: E402
from dcdi import data as dcdi_data  # noqa: E402

cdt.metrics.SID = cdt.metrics.SHD_CPDAG = lambda *a, **k: float('nan')


def initialize_interv_matrix(self):
    if self.intervention:
        interv_matrix = np.zeros((self.dataset.shape[1], self.num_regimes))
        for i, regime in enumerate(np.sort(np.unique(self.regimes))):
            mask_idx = np.where(self.regimes == regime)[0][0]
            interv_matrix[:, i] = self.convert_masks(np.array([mask_idx])).cpu().numpy()
        self.gt_interv = 1 - interv_matrix
    else:
        self.gt_interv = None


dcdi_data.DataManagerFile.initialize_interv_matrix = initialize_interv_matrix

# DCDI's diagnostic plots pass savefig(padding=...), which current matplotlib rejects; they are only progress
# images, so every plot_* function its training code imported becomes a no-op.
from dcdi import main as dcdi_main, train as dcdi_train  # noqa: E402
for _mod in (dcdi_main, dcdi_train):
    for _name in dir(_mod):
        if _name.startswith('plot_'):
            setattr(_mod, _name, lambda *a, **k: None)


class TimeBudgetReached(BaseException):
    """Raised by SIGALRM inside DCDI's training loop (BaseException: no `except Exception` in DCDI can swallow it)."""


def _threshold_to_dag(w_adj):
    """DCDI's final step (keep p > 0.5); if that graph has a cycle, the smallest higher threshold that removes it."""
    from dcdi.dag_optim import is_acyclic
    thr = 0.5
    adj = (w_adj > thr).astype(np.float64)
    for t in np.unique(w_adj[w_adj > 0.5]):   # ascending; each step drops the weakest remaining edge(s)
        if is_acyclic(adj):
            break
        thr = float(t)
        adj = (w_adj > thr).astype(np.float64)
    return adj, thr


def _save_time_limited(model, opt, budget, started, it_reached):
    import torch
    from dcdi.dag_optim import is_acyclic
    from dcdi.utils.save import dump
    save_path = os.path.join(opt.exp_path, "train")
    os.makedirs(save_path, exist_ok=True)
    with torch.no_grad():
        w_adj = model.get_w_adj().detach().cpu().numpy()
        adj, thr = _threshold_to_dag(w_adj)
        higher = torch.as_tensor(adj).type_as(model.adjacency)
        model.gumbel_adjacency.log_alpha.copy_(higher * 100 + (1 - higher) * -100)
        model.gumbel_adjacency.log_alpha.requires_grad = False
        model.adjacency.copy_(higher)
    np.save(os.path.join(save_path, "w_adj_at_time_limit.npy"), w_adj)
    dump(model, save_path, 'model')
    dump(opt.__dict__, save_path, 'opt')
    np.save(os.path.join(save_path, "DAG"), model.adjacency.detach().cpu().numpy())
    info = dict(time_limited=True, budget_seconds=budget, trained_seconds=round(time.time() - started, 1),
                iteration_reached=it_reached, time_limit_threshold=thr, acyclic_at_0_5=bool(is_acyclic((w_adj > 0.5).astype(float))),
                acyclic=bool(is_acyclic(adj)), edges=int(adj.sum()),
                note="DCDI stopped at the time budget; DCDI's final thresholding applied to the current model "
                     "(fine-tuning of the fixed graph skipped)")
    with open(os.path.join(save_path, "time_limited.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[time budget] DCDI stopped after {info['trained_seconds']}s (budget {budget}s, iteration "
          f"{it_reached}); threshold {thr:g}, {info['edges']} edges, acyclic={info['acyclic']}", flush=True)


BUDGET = float(os.environ.get('DCDI_TIME_BUDGET', '0') or 0)
if BUDGET > 0:
    _orig_train = dcdi_main.train

    def _train_with_budget(model, gt_adjacency, gt_interv, train_data, test_data, opt, *args, **kwargs):
        def _on_alarm(signum, frame):
            raise TimeBudgetReached()
        started = time.time()
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, BUDGET)
        try:
            return _orig_train(model, gt_adjacency, gt_interv, train_data, test_data, opt, *args, **kwargs)
        except TimeBudgetReached as exc:
            it_reached = None
            tb = exc.__traceback__
            while tb is not None:   # the iteration DCDI's loop had reached (its local `iter`)
                if tb.tb_frame.f_code is _orig_train.__code__:
                    it_reached = tb.tb_frame.f_locals.get('iter')
                tb = tb.tb_next
            _save_time_limited(model, opt, BUDGET, started, it_reached)
            sys.stdout.flush()
            raise SystemExit(0)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)   # converged in time: no alarm during DCDI's own saving / report

    dcdi_main.train = _train_with_budget

sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
