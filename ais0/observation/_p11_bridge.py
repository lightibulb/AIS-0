"""ORACLE-ONLY bridge from P1.1 datasets to P1.2 observation models.

Every function here reads ``dataset.ground_truth``. They are for DATA GENERATION
and ORACLE SCORING only. An estimator (P1.7+) must never receive their output:
scoring a detector with ``log_prob(y, latent_stack(ds))`` reads the answer key.

Nothing here mutates a P1.1 dataset; all returned arrays are fresh copies.
"""
import numpy as np

from .gaussian import additive_H


def latent_stack(dataset, allow_p11_noise=False):
    """(T, 4d) stacked [theta, b, u, c]. ORACLE ONLY. Fresh writeable array.

    P1.1's ``noise_sigma`` and P1.2's ``R`` model the SAME physical quantity.
    Feeding a dataset generated with noise_sigma > 0 into a P1.2 model
    double-counts measurement noise (effective variance R + sigma^2 I), so it is
    rejected unless explicitly overridden (C1).
    """
    sigma = float(dataset.metadata.get("noise_sigma", 0.0))
    if sigma != 0.0 and not allow_p11_noise:
        raise ValueError(
            "P1.1 dataset already contains measurement noise (noise_sigma={}). "
            "Generate it with noise_sigma=0.0 so P1.2's R is the only noise model, "
            "or pass allow_p11_noise=True to accept the double-counting.".format(sigma))
    gt = dataset.ground_truth
    shapes = (gt.theta.shape, gt.b.shape, gt.u.shape, gt.c.shape)
    if not all(s == shapes[0] for s in shapes):
        raise ValueError("P1.1 ground-truth component shapes disagree")
    return np.concatenate([gt.theta, gt.b, gt.u, gt.c], axis=1)


def true_mean(dataset):
    """ORACLE ONLY. theta + b + u + c = y_pre_mask - epsilon. Fresh array."""
    gt = dataset.ground_truth
    return gt.theta + gt.b + gt.u + gt.c


def fully_observed(dataset):
    """(T,) bool: rows where every feature dimension is valid. Fresh array."""
    return np.all(dataset.valid_mask, axis=1)


def observation_matrix(dataset):
    """(d, 4d) additive H. Delegates to additive_H so the layout cannot drift."""
    return additive_H(dataset.ground_truth.theta.shape[1])
