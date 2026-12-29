import numpy as np
from scipy.stats import norm

from .validation import check_alpha, check_arm, counts, positive_size


def two_proportion_z_test(s_a, s_b, n_a, n_b):
    """Two-sided Z-test for independent proportions.

    Supports scalar and NumPy array inputs.
    """

    s_a = counts(s_a, n_a)
    s_b = counts(s_b, n_b)

    p_a = s_a / n_a
    p_b = s_b / n_b

    p_pool = (s_a + s_b) / (n_a + n_b)

    se = np.sqrt(
        p_pool * (1 - p_pool)
        * (1 / n_a + 1 / n_b)
    )

    # Identical constant arms provide no evidence against equality.
    z = np.divide(
        p_b - p_a,
        se,
        out=np.zeros_like(se),
        where=se > 0
    )

    p_value = 2 * norm.sf(np.abs(z))

    return z, p_value


def simulate_rejection_rate(
    p_a,
    p_b,
    n_a,
    n_b,
    alpha=0.05,
    n_simulations=10_000,
    seed=42
):
    """Estimate the rejection probability via Monte Carlo."""

    check_arm(p_a, n_a)
    check_arm(p_b, n_b)
    check_alpha(alpha)
    positive_size(n_simulations)
    rng = np.random.default_rng(seed)

    s_a = rng.binomial(n_a, p_a, n_simulations)
    s_b = rng.binomial(n_b, p_b, n_simulations)

    _, p_values = two_proportion_z_test(
        s_a, s_b, n_a, n_b
    )

    return np.mean(p_values < alpha)
