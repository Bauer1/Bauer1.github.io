"""Input checks shared by the independent binomial experiments."""

import numpy as np


def positive_size(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("Sample and replication counts must be positive integers.")


def check_alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError("Require 0 < alpha < 1.")


def check_arm(p, n):
    positive_size(n)
    if not 0 <= p <= 1:
        raise ValueError("A conversion probability must lie in [0, 1].")


def counts(s, n):
    positive_size(n)
    values = np.asarray(s, dtype=float)
    if not np.all((values >= 0) & (values <= n) & (values == np.floor(values))):
        raise ValueError("Success counts must be integers between zero and sample size.")
    return values
