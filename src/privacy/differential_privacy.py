import numpy as np


def dp_count(
    value: float,
    epsilon: float,
    sensitivity: float,
    rng: np.random.Generator,
) -> float:
    """
    Apply Laplace noise to a count metric.
    """
    scale = sensitivity / max(epsilon, 1e-12)
    noisy = value + rng.laplace(0.0, scale)
    return max(0.0, float(noisy))


def dp_rate(
    numerator: float,
    denominator: float,
    epsilon: float,
    rng: np.random.Generator,
) -> float:
    """
    Differentially private rate computation.
    """
    n = dp_count(numerator, epsilon / 2, 1.0, rng)
    d = dp_count(denominator, epsilon / 2, 1.0, rng)
    return (n / d) if d > 0 else 0.0
