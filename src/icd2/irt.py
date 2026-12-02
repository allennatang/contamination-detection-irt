"""Item response theory calculations for the 2PL model."""

from fluid_benchmarking import estimators, irt_utils 
import numpy as np

def prob(theta, a, b):
    p = irt_utils.sigmoid_stable(a * (theta - b))
    return p


def theta_of(y, a, b, method="map"):
    """Estimate ability (theta) from a binary response vector.

    Item parameters are prefit and never refit; only theta is estimated.
    y, a, b are (n_items,) and aligned elementwise. Returns a scalar.
    """
    y, a, b = (np.asarray(v, dtype=float) for v in (y, a, b))
    if y.ndim != 1 or a.shape != y.shape or b.shape != y.shape:
        raise ValueError(f"shape mismatch: y{y.shape} a{a.shape} b{b.shape}")
    if np.isnan(y).any():
        raise ValueError(f"{int(np.isnan(y).sum())} of {y.size} responses are NaN")
    return estimators.ability_estimate(y, np.column_stack([a, b]), method=method)


def residual(y, theta, a, b):
    """Return observed correctness minus expected correctness."""
    return y - prob(theta, a, b)


def se_theta(theta, a, b):
    """Estimate theta's standard error from total Fisher information."""
    return 1.0 / np.sqrt(np.sum(irt_utils.fisher_information(theta, a, b)))
