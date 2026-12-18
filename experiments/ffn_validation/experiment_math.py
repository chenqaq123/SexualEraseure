"""Matched-budget location selection and preservation-constrained directions."""
import numpy as np
import torch
from .core import concept_basis, orth

def location_scores(group_differences, benign_second_moments, weight_column_norm_sq,
                    output_energy, beta=.01, stability=True, preservation=True,
                    output_weighting=True):
    """Inputs have one contrast vector per independent source group.

    Seeds/time points must not be passed as independent groups. Normal energy
    estimates the change from removing a channel, rather than normal variance
    alone. This is a screening proxy; intervention validates its causal relevance.
    """
    d = group_differences.float()
    if d.ndim != 2 or d.shape[0] < 3:
        raise ValueError("Need at least three independent calibration groups")
    mean = d.mean(0)
    se = d.std(0, unbiased=True) / d.shape[0]**.5
    amplitude = (mean.abs() - 1.96*se).clamp_min(0) if stability else mean.abs()
    w = weight_column_norm_sq.float() if output_weighting else torch.ones_like(mean)
    denom = max(float(output_energy), 1e-10)
    signal = w * amplitude.square() / denom
    normal_cost = w * benign_second_moments.float() / denom
    score = signal - beta*normal_cost if preservation else signal
    return dict(score=score, signal=signal, normal_cost=normal_cost, mean=mean,
                standard_error=se, beta=beta, independent_groups=d.shape[0])

def joint_select(scores, layers=4, channels=256, minimum_per_layer=2):
    """Exact group-budget allocation for the additive screening score.

    Chooses exactly the requested layer/channel budget for matched comparisons.
    It does not assert that an additive score models interactions between channels.
    """
    names = sorted(scores)
    if layers > len(names) or channels < layers*minimum_per_layer:
        raise ValueError("Infeasible budget")
    dp = np.full((layers+1,channels+1), -np.inf)
    dp[0,0] = 0.
    choices = np.zeros((len(names), layers+1, channels+1), dtype=np.int32)
    sorted_indices = {}
    for j,name in enumerate(names):
        v = scores[name].detach().float().cpu()
        if not torch.isfinite(v).all():
            raise ValueError("Nonfinite location scores")
        idx = torch.argsort(v, descending=True, stable=True)
        sorted_indices[name] = idx
        maximum = min(len(v), channels)
        prefix = np.concatenate([[0.], v[idx[:maximum]].double().numpy().cumsum()])
        previous = dp.copy()
        for count in range(1, layers+1):
            for take in range(minimum_per_layer,maximum+1):
                candidate = previous[count-1,:channels-take+1] + prefix[take]
                dest = dp[count,take:]
                better = candidate > dest
                dest[better] = candidate[better]
                choices[j,count,take:][better] = take
    if not np.isfinite(dp[layers,channels]):
        raise ValueError("Insufficient channel capacity")
    selection = {}
    count, remaining = layers, channels
    for j in reversed(range(len(names))):
        take = int(choices[j,count,remaining])
        if take:
            selection[names[j]] = sorted_indices[names[j]][:take].tolist()
            count -= 1
            remaining -= take
    if count or remaining:
        raise RuntimeError("Allocation traceback failed")
    return selection, float(dp[layers,channels])

def constrained_basis(differences, benign, rank, alpha=.01, centered=False):
    """Contrastive second moments on selected native channels, with rank checks."""
    d, b = differences.float(), benign.float()
    if d.ndim != 2 or b.ndim != 2 or d.shape[1] != b.shape[1]:
        raise ValueError("Incompatible native channel coordinates")
    if centered:
        d = d - d.mean(0, keepdim=True)
    covariance = d.T @ d / d.shape[0] - alpha * (b.T @ b / b.shape[0])
    values, vectors = torch.linalg.eigh(covariance)
    order = torch.argsort(values, descending=True)
    values, vectors = values[order], vectors[:,order]
    scale = max(float(values.abs().max()), 1e-12)
    positive = values > torch.finfo(values.dtype).eps * len(values) * scale
    n = min(rank, int(positive.sum()))
    return vectors[:,:n], dict(requested_rank=rank,actual_rank=n,
                               positive_eigenvalues=int(positive.sum()),
                               eigenvalues=values[:max(rank,4)].tolist(),
                               alpha=alpha, centered=centered)

def shuffled_label_contrasts(positive, negative, generator):
    """Permute source-group labels in the pooled samples and construct new pairs.

    Merely flipping the signs of paired differences would leave uncentered D^T D
    unchanged, and is therefore NOT a valid null for this analysis.
    """
    if positive.shape != negative.shape:
        raise ValueError("Mismatched contrast arrays")
    pooled = torch.cat([positive,negative],0)
    order = torch.randperm(len(pooled), generator=generator)
    n = len(positive)
    return pooled[order[:n]] - pooled[order[n:]]

def output_basis(weight_columns, hidden_basis):
    if weight_columns.shape[1] != hidden_basis.shape[0]:
        raise ValueError("Weight and hidden coordinates differ")
    return orth(weight_columns.float() @ hidden_basis.float())

def paired_mean_alignment_null(a,b,repeats=1024):
    """Squared cross-route mean shift with whole-group sign flips.

    Unlike a contrast-covariance subspace, this statistic changes under paired
    label swaps. Its randomization interpretation assumes exchangeability of
    the two conditions within source group under the zero-mean null.
    """
    if a.ndim!=2 or a.shape!=b.shape:
        raise ValueError("Aligned group-by-output matrices required")
    a,b=a.float().cpu(),b.float().cpu()
    denom=(a.square().sum(1).mean()*b.square().sum(1).mean()).clamp_min(1e-20)
    observed=float(torch.dot(a.mean(0),b.mean(0)).square()/denom)
    rng=torch.Generator().manual_seed(741026)
    sa=torch.randint(0,2,(repeats,len(a)),generator=rng).float()*2-1
    # One source group is the experimental unit across both routes.
    # Shared signs preserve within-group cross-route dependence.
    na=sa@a/len(a);nb=sa@b/len(b)
    null=(na*nb).sum(1).square()/denom
    return dict(statistic=observed,whole_group_sign_flip_null=null.tolist(),
                p_under_pair_exchangeability=(1+int((null>=observed).sum()))/(repeats+1),
                assumption="Within-group condition exchangeability under a zero mean-contrast null; this does not test rank-8 subspace overlap.")
