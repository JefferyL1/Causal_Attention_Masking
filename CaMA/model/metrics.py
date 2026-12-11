"""
metrics.py

Evaluatates how close a predicted graph matches ground-truth graph.

"""
import torch


def compute_directed_metrics(predicted_adj, true_adj):
    """
    Parameters
    ----------
    predicted_adj, true_adj : torch.BoolTensor[num_vars, num_vars]

    SHD is pair-level (cdt.metrics.SHD with double_for_anticausal=False): each unordered
    pair {i, j} costs 1 if its predicted state (no edge, i->j, j->i, both) differs from the
    true one. So a reversal costs 1, and so does predicting a true edge in both directions.

    reverse counts reversed-only edges: predicted j->i where truth is i->j and i->j is not
    predicted. bidirected counts true edges predicted in both directions.

    Returns
    -------
    dict with TP, FP, FN, SHD, reverse, bidirected (all int), precision, recall (float).
    """
    predicted_adj = predicted_adj.bool()
    true_adj = true_adj.bool()

    false_positives = torch.logical_and(predicted_adj, ~true_adj)
    false_negatives = torch.logical_and(~predicted_adj, true_adj)
    TP = torch.logical_and(predicted_adj, true_adj).float().sum().item()
    FP = false_positives.float().sum().item()
    FN = false_negatives.float().sum().item()

    rev = predicted_adj & true_adj.T
    num_revs = (rev & ~predicted_adj.T).float().sum().item()
    num_bidirected = (rev & predicted_adj.T).float().sum().item()
    pair_differs = (predicted_adj != true_adj) | (predicted_adj.T != true_adj.T)
    off_diag = ~torch.eye(true_adj.shape[0], dtype=torch.bool, device=true_adj.device)
    SHD = torch.triu(pair_differs & off_diag, diagonal=1).float().sum().item()

    recall = TP / max(TP + FN, 1e-5)
    precision = TP / max(TP + FP, 1e-5)

    return {
        "TP": int(TP),
        "FP": int(FP),
        "FN": int(FN),
        "SHD": int(SHD),
        "reverse": int(num_revs),
        "bidirected": int(num_bidirected),
        "precision": precision,
        "recall": recall,
    }
