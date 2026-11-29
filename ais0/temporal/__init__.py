"""AIS-0 P1.3 -- AR(1) temporal noise and correlated observations."""
from ._numerics import lyapunov_solve, require_stable
from .scalar import ScalarAR1
from .multivariate import MultivariateAR1
from .diagnostics import (
    innovation_autocorrelation, innovation_covariance, innovation_summary,
)
from ._p12_bridge import AR1GaussianObservation

__all__ = [
    "require_stable", "lyapunov_solve",
    "ScalarAR1", "MultivariateAR1",
    "innovation_autocorrelation", "innovation_covariance", "innovation_summary",
    "AR1GaussianObservation",
]
