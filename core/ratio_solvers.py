"""Closed-form ratio recovery of one record from the first-layer gradient."""
from __future__ import annotations

import numpy as np


def finite(value, label):
    if not np.isfinite(value).all():
        raise FloatingPointError("nonfinite " + label)


def ratio_record(weight_gradient, bias_gradient):
    weights = np.asarray(weight_gradient, dtype=np.float64)
    bias = np.asarray(bias_gradient, dtype=np.float64)
    if weights.ndim != 2 or bias.ndim != 1 or weights.shape[0] != bias.size or not bias.size:
        raise ValueError("invalid first-layer gradient pair")
    finite(weights, "weight gradient")
    finite(bias, "bias gradient")
    row = int(np.argmax(np.abs(bias)))
    if bias[row] == 0:
        raise ArithmeticError("unresolved zero bias gradient; no clamp or target replacement")
    recovered = weights[row] / bias[row]
    finite(recovered, "ratio output")
    return recovered, dict(selected_row=row, observed_denominator=float(bias[row]))
