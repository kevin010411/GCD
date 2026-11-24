from __future__ import annotations

from enum import Enum

import numpy as np


class OpacityMode(str, Enum):
    SOURCE_VALUES = "source_values"
    MULTIPLY = "multiply"
    NORMALIZED_SUM = "normalized_sum"


def volume_array(data) -> np.ndarray:
    if hasattr(data, "detach"):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def minmax_opacity(data) -> np.ndarray:
    values = volume_array(data)
    alpha = np.zeros(values.shape, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return alpha
    valid = values if finite.all() else values[finite]
    minimum, maximum = float(valid.min()), float(valid.max())
    if maximum <= minimum:
        return alpha
    span = maximum - minimum
    limits = np.finfo(np.float32)
    if limits.tiny <= span <= limits.max:
        np.subtract(values, minimum, out=alpha, where=finite, dtype=np.float64)
        np.divide(alpha, span, out=alpha, dtype=np.float64)
    else:
        scale = max(abs(minimum), abs(maximum))
        alpha[finite] = (valid.astype(np.float64).ravel() / scale - minimum / scale) / (
            maximum / scale - minimum / scale
        )
    np.clip(alpha, 0.0, 1.0, out=alpha)
    return alpha


def combine_opacity(
    target, target_points, source, source_points, mode: OpacityMode
) -> np.ndarray:
    if mode is OpacityMode.SOURCE_VALUES:
        return minmax_opacity(source)

    target = volume_array(target)
    source = volume_array(source)
    valid = np.isfinite(target) & np.isfinite(source)
    # vtkPiecewiseFunction replaces duplicate knots with the last added value.
    target_x, target_y = zip(*sorted(dict(target_points).items()))
    source_x, source_y = zip(*sorted(dict(source_points).items()))
    alpha = np.interp(target, target_x, target_y).astype(np.float32)
    other_alpha = np.interp(source, source_x, source_y).astype(np.float32)
    if mode is OpacityMode.MULTIPLY:
        np.multiply(alpha, other_alpha, out=alpha)
        alpha[~valid] = 0
        return alpha
    np.add(alpha, other_alpha, out=alpha)
    alpha[~valid] = np.nan
    return minmax_opacity(alpha)
