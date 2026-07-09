"""Shape, dtype, and value guards used throughout the model."""

from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray


def assert_shape(arr: NDArray[Any], expected: Sequence[int], name: str = "array") -> None:
    if arr.shape != tuple(expected):
        raise ValueError(f"{name}: expected shape {tuple(expected)}, got {arr.shape}")


def assert_positive(value: float, name: str = "value") -> None:
    if value <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")


def assert_finite(arr: NDArray[np.float64], name: str = "array") -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
