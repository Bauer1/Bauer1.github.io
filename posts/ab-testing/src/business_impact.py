import numpy as np


def incremental_customers(delta, population):
    """Expected number of additional active customers."""
    return population * np.asarray(delta)


def incremental_profit(
    delta,
    population,
    margin,
    cost
):
    """Incremental campaign profit."""
    return population * margin * np.asarray(delta) - cost


def incremental_roi(
    delta,
    population,
    margin,
    cost
):
    """Incremental return on investment."""
    if not np.isfinite(cost) or cost <= 0:
        raise ValueError("ROI requires a positive finite cost.")
    return incremental_profit(
        delta, population, margin, cost
    ) / cost


def break_even_effect(population, margin, cost):
    """Minimum uplift required to break even."""
    if not np.isfinite(population * margin) or population <= 0 or margin <= 0:
        raise ValueError("Population and margin must be positive and finite.")
    return cost / (population * margin)


def profit_confidence_interval(
    lower,
    upper,
    population,
    margin,
    cost
):
    """Transform a treatment-effect confidence interval
    into a profit confidence interval."""

    if np.any(np.asarray(lower) > np.asarray(upper)):
        raise ValueError("Interval endpoints are reversed.")
    if not np.isfinite(population * margin) or population <= 0 or margin <= 0:
        raise ValueError("Population and margin must be positive and finite.")
    return (
        incremental_profit(
            lower, population, margin, cost
        ),
        incremental_profit(
            upper, population, margin, cost
        )
    )
