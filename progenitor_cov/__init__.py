"""ProgenitorCov: context-conditioned gene covariance for perturbation response prediction.

The project tests one hypothesis: the context-specific component of a perturbation response —
which current state-of-the-art models largely fail to predict — is recoverable from the target
context's baseline gene-gene covariance, estimated from unperturbed control cells alone.

See PLAN.md for the full technical plan.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
