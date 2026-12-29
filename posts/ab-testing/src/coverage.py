import numpy as np
import pandas as pd

from .validation import check_alpha, check_arm, positive_size

from .confidence_intervals import (
    wald_ci,
    newcombe_ci,
    bootstrap_ci
)


def coverage_experiment(
    p_a,
    p_b,
    n_a,
    n_b,
    repetitions=2000,
    n_bootstrap=2000,
    alpha=0.05,
    seed=42
):
    """Compare empirical coverage and interval width."""

    check_arm(p_a, n_a)
    check_arm(p_b, n_b)
    check_alpha(alpha)
    positive_size(repetitions)
    positive_size(n_bootstrap)
    rng = np.random.default_rng(seed)

    true_effect = p_b - p_a

    s_a = rng.binomial(n_a, p_a, repetitions)
    s_b = rng.binomial(n_b, p_b, repetitions)

    intervals = {
        "Wald": wald_ci(
            s_a, s_b, n_a, n_b, alpha
        ),
        "Newcombe": newcombe_ci(
            s_a, s_b, n_a, n_b, alpha
        )
    }

    bootstrap_intervals = np.array([
        bootstrap_ci(
            a, b, n_a, n_b,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            rng=rng
        )
        for a, b in zip(s_a, s_b)
    ])

    intervals["Bootstrap"] = (
        bootstrap_intervals[:, 0],
        bootstrap_intervals[:, 1]
    )

    results = []

    for method, (lower, upper) in intervals.items():

        # Allow for rounding in differences of proportions at tied endpoints.
        tolerance = 8 * np.finfo(float).eps
        covered = (
            (lower <= true_effect + tolerance)
            & (true_effect <= upper + tolerance)
        )

        coverage = covered.mean()

        mc_se = np.sqrt(
            coverage * (1 - coverage) / repetitions
        )

        results.append({
            "Method": method,
            "Coverage": coverage,
            "Mean width": np.mean(upper - lower),
            "MC standard error": mc_se,
            "Sample size": n_a,
            "Treatment size": n_b,
            "Baseline": p_a,
            "True effect": true_effect
        })

    return pd.DataFrame(results)
