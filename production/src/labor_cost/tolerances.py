"""Model-level numerical tolerances for monetary reconciliation."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class CostTolerances:
    """Absolute and relative bounds for elementwise cost comparisons."""

    rtol: float = 1e-10
    atol: float = 1e-6

    def __post_init__(self):
        """Require finite nonnegative numbers and normalize them for JSON."""
        for name in ("rtol", "atol"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or value < 0):
                raise ValueError(f"{name} must be a finite nonnegative number")
            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(f"{name} exceeds float range") from exc
            if not isfinite(value):
                raise ValueError(f"{name} must be a finite nonnegative number")
            object.__setattr__(self, name, value or 0.0)

    def check(self, name, actual, expected):
        """Assert monetary agreement and record the maximum absolute error."""
        np.testing.assert_allclose(
            actual, expected, rtol=self.rtol, atol=self.atol, err_msg=name
        )
        error = np.abs(np.asarray(actual) - np.asarray(expected))
        return {
            "check": name,
            "maximum_absolute_error": float(np.max(error, initial=0)),
            "passed": True,
        }


DEFAULT_TOLERANCES = CostTolerances()
