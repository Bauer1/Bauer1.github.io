import numpy as np
from scipy.stats import norm

from .validation import check_alpha, counts, positive_size


def wald_ci(s_a, s_b, n_a, n_b, alpha=0.05):
    """Wald confidence interval for p_b - p_a."""

    check_alpha(alpha)
    p_a = counts(s_a, n_a) / n_a
    p_b = counts(s_b, n_b) / n_b

    delta = p_b - p_a
    z = norm.isf(alpha / 2)

    se = np.sqrt(
        p_a * (1 - p_a) / n_a
        + p_b * (1 - p_b) / n_b
    )

    return delta - z * se, delta + z * se


def wilson_ci(s, n, alpha=0.05):
    """Wilson score confidence interval."""

    check_alpha(alpha)
    p = counts(s, n) / n
    z = norm.isf(alpha / 2)

    denominator = 1 + z**2 / n

    center = (
        p + z**2 / (2 * n)
    ) / denominator

    radius = (
        z * np.sqrt(
            p * (1 - p) / n
            + z**2 / (4 * n**2)
        )
    ) / denominator

    return np.where(p == 0, 0., center - radius), np.where(p == 1, 1., center + radius)


def newcombe_ci(s_a, s_b, n_a, n_b, alpha=0.05):
    """Newcombe confidence interval for p_b - p_a."""

    check_alpha(alpha)
    p_a = counts(s_a, n_a) / n_a
    p_b = counts(s_b, n_b) / n_b

    delta = p_b - p_a

    l_a, u_a = wilson_ci(s_a, n_a, alpha)
    l_b, u_b = wilson_ci(s_b, n_b, alpha)

    lower = delta - np.sqrt(
        (p_b - l_b)**2
        + (u_a - p_a)**2
    )

    upper = delta + np.sqrt(
        (u_b - p_b)**2
        + (p_a - l_a)**2
    )

    return lower, upper


def bootstrap_ci(
    s_a,
    s_b,
    n_a,
    n_b,
    alpha=0.05,
    n_bootstrap=2000,
    seed=42,
    rng=None
):
    """Nonparametric percentile bootstrap interval
    for independent binary samples."""

    check_alpha(alpha)
    positive_size(n_bootstrap)
    if rng is None:
        rng = np.random.default_rng(seed)

    p_a, p_b = np.broadcast_arrays(counts(s_a, n_a) / n_a, counts(s_b, n_b) / n_b)
    shape = (n_bootstrap,) + p_a.shape

    bootstrap_a = rng.binomial(
        n_a, p_a, shape
    ) / n_a

    bootstrap_b = rng.binomial(
        n_b, p_b, shape
    ) / n_b

    bootstrap_delta = bootstrap_b - bootstrap_a

    return np.quantile(
        bootstrap_delta,
        [alpha / 2, 1 - alpha / 2], axis=0
    )
