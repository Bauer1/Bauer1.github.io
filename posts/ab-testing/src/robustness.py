from itertools import product

import numpy as np
import pandas as pd

from .validation import check_alpha, check_arm, positive_size

from .hypothesis_testing import two_proportion_z_test


def robustness_experiment(
    baselines=(0.01, 0.05, 0.20, 0.50),
    sample_sizes=(30, 100, 500, 1000, 6510),
    allocation_ratios=(1, 2, 4),
    significance_levels=(0.01, 0.05, 0.10),
    effect=0.02,
    repetitions=10_000,
    seed=42
):
    """Evaluate Type I error and power across
    different experimental configurations."""

    positive_size(repetitions)
    rng = np.random.default_rng(seed)

    results = []

    configurations = product(
        baselines,
        sample_sizes,
        allocation_ratios,
        significance_levels
    )

    for p_a, n_a, ratio, alpha in configurations:

        check_arm(p_a, n_a)
        check_alpha(alpha)
        if ratio <= 0 or not float(n_a * ratio).is_integer():
            raise ValueError("The ratio must yield a positive integer treatment size.")
        n_b = int(n_a * ratio)
        p_b = p_a + effect
        check_arm(p_b, n_b)

        # Simulation under H0

        s_a_null = rng.binomial(
            n_a, p_a, repetitions
        )

        s_b_null = rng.binomial(
            n_b, p_a, repetitions
        )

        _, pvalues_null = two_proportion_z_test(
            s_a_null,
            s_b_null,
            n_a,
            n_b
        )

        type1_error = np.mean(
            pvalues_null < alpha
        )

        # Simulation under H1

        s_a_alt = rng.binomial(
            n_a, p_a, repetitions
        )

        s_b_alt = rng.binomial(
            n_b, p_b, repetitions
        )

        _, pvalues_alt = two_proportion_z_test(
            s_a_alt,
            s_b_alt,
            n_a,
            n_b
        )

        power = np.mean(
            pvalues_alt < alpha
        )

        results.append({
            "Baseline": p_a,
            "Treatment": p_b,
            "Control size": n_a,
            "Treatment size": n_b,
            "Total sample": n_a + n_b,
            "Allocation ratio": ratio,
            "Alpha": alpha,
            "Type I error": type1_error,
            "Calibration error": type1_error - alpha,
            "Power": power,
            "Type I MC SE": np.sqrt(
                type1_error * (1 - type1_error)
                / repetitions
            ),
            "Power MC SE": np.sqrt(
                power * (1 - power)
                / repetitions
            )
        })

    return pd.DataFrame(results)
