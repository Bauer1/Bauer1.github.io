import numpy as np
from scipy.stats import norm

def required_sample_size(
        p_a: float,
        p_b: float,
        alpha: float = 0.05,
        power: float = 0.80
) -> int:
    """Approximate sample size per group for a 
    two-sided two-proportion Z-test."""

    if not 0 < p_a < 1 or not 0 < p_b < 1:
        raise ValueError("Probabilities must be in (0, 1).")

    if p_a == p_b:
        raise ValueError("Treatment effect must be nonzero.")

    if not 0 < alpha < power < 1:
        raise ValueError("Require 0 < alpha < power < 1.")

    p_mean = (p_a + p_b) / 2

    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(power)

    term_null = z_alpha * np.sqrt(
        2 * p_mean * (1 - p_mean)
    )
    term_alternative = z_beta * np.sqrt(
        p_a * (1 - p_a) + p_b * (1 - p_b)
    )

    effect = p_b - p_a 

    n = (
        (term_null + term_alternative) ** 2 / effect ** 2
    )

    return int(np.ceil(n))

if __name__ == "__main__":
    n = required_sample_size(0.20, 0.22)

    print(f"Sample size per group: {n}")
    print(f"Total sample size: {2 * n}")