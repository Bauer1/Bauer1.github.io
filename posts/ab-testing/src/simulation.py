import numpy as np

from .validation import check_arm, positive_size


def simulate_experiments(
    p_a: float,
    p_b: float,
    n_a: int,
    n_b: int,
    n_simulations: int = 10_000,
    seed: int = 42
) -> np.ndarray:
    """Simulate independent A/B experiments."""

    check_arm(p_a, n_a)
    check_arm(p_b, n_b)
    positive_size(n_simulations)
    rng = np.random.default_rng(seed)

    s_a = rng.binomial(n_a, p_a, n_simulations)
    s_b = rng.binomial(n_b, p_b, n_simulations)

    p_a_hat = s_a / n_a
    p_b_hat = s_b / n_b

    return p_b_hat - p_a_hat


def theoretical_variance(
    p_a: float,
    p_b: float,
    n_a: int,
    n_b: int
) -> float:

    check_arm(p_a, n_a)
    check_arm(p_b, n_b)
    return (
        p_a * (1 - p_a) / n_a
        + p_b * (1 - p_b) / n_b
    )
