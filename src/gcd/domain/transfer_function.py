from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class DataRange:
    min_value: float
    max_value: float

    def __post_init__(self) -> None:
        if self.max_value == self.min_value:
            object.__setattr__(self, "max_value", self.min_value + 1e-6)

    def clamp_position(self, position: float) -> float:
        return max(0.0, min(float(position), 1.0))

    def value_at(self, position: float) -> float:
        position = self.clamp_position(position)
        return self.min_value + position * (self.max_value - self.min_value)

    def position_for(self, value: float) -> float:
        return self.clamp_position(
            (float(value) - self.min_value) / (self.max_value - self.min_value)
        )

    @classmethod
    def from_data(
        cls,
        arrays: Iterable[object],
        method: str = "percentile",
        low_q: float = 1.0,
        high_q: float = 99.0,
        *,
        expand_unit_interval: bool = False,
    ) -> "DataRange":
        flat = []
        for array in arrays:
            if array is None:
                continue
            flat.append(np.ravel(np.asarray(array)))
        if not flat:
            return cls(0.0, 1.0)

        data = np.concatenate(flat)
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            return cls(0.0, 1.0)

        if method == "minmax":
            minimum, maximum = float(finite.min()), float(finite.max())
            if expand_unit_interval and 0.0 <= minimum <= maximum <= 1.0:
                return cls(0.0, 1.0)
            return cls(minimum, maximum)
        return cls(
            float(np.nanpercentile(finite, low_q)),
            float(np.nanpercentile(finite, high_q)),
        )


@dataclass(frozen=True)
class ControlPoint:
    position: float
    color: str
    opacity: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", max(0.0, min(float(self.position), 1.0)))
        object.__setattr__(self, "opacity", max(0.0, min(float(self.opacity), 1.0)))


@dataclass(frozen=True)
class TransferFunction:
    control_points: tuple[ControlPoint, ...]

    def __post_init__(self) -> None:
        points = list(sorted(self.control_points, key=lambda point: point.position))
        if not points:
            raise ValueError("TransferFunction requires at least one control point.")
        if len(points) == 1:
            points[0] = ControlPoint(0.0, points[0].color, points[0].opacity)
        else:
            points[0] = ControlPoint(0.0, points[0].color, points[0].opacity)
            points[-1] = ControlPoint(1.0, points[-1].color, points[-1].opacity)
        object.__setattr__(self, "control_points", tuple(points))

    @classmethod
    def from_iterable(
        cls, control_points: Iterable[ControlPoint]
    ) -> "TransferFunction":
        return cls(tuple(control_points))

    @classmethod
    def base_preset(cls) -> "TransferFunction":
        return cls.from_iterable(
            [
                ControlPoint(0, "#9D5B2F", 0.0),
                ControlPoint(0.3, "#D24D21", 0.0),
                ControlPoint(0.35, "#E19A4A", 0.65),
                ControlPoint(0.4, "#FFFFFF", 0.7),
                ControlPoint(0.5, "#FFFFFF", 0.8),
                ControlPoint(0.65, "#FFFFFF", 0.8),
                ControlPoint(0.875, "#FFEFF4", 0.0),
                ControlPoint(1, "#FFEFF4", 0.0),
            ]
        )

    @classmethod
    def heatmap_preset(cls) -> "TransferFunction":
        return cls.from_iterable(
            [
                ControlPoint(0, "#00008F", 0.0),
                ControlPoint(0.075, "#00008F", 0.602),
                ControlPoint(0.1, "#00C3FF", 0.654),
                ControlPoint(0.4, "#FCFF03", 0.762),
                ControlPoint(0.7, "#FF7F00", 0.918),
                ControlPoint(1, "#FF2800", 1.0),
            ]
        )

    @classmethod
    def label_preset(cls) -> "TransferFunction":
        return cls.from_iterable(
            [
                ControlPoint(0.0, "#000000", 0.0),
                ControlPoint(0.01, "#22C55E", 0.7),
                ControlPoint(0.34, "#38BDF8", 0.75),
                ControlPoint(0.67, "#F59E0B", 0.8),
                ControlPoint(1.0, "#E879F9", 0.85),
            ]
        )

    @classmethod
    def difference_preset(cls) -> "TransferFunction":
        # Values are 0=unchanged background, 1=shared target, 2=lost, 3=added.
        return cls.from_iterable(
            [
                ControlPoint(0.0, "#000000", 0.0),
                ControlPoint(0.32, "#22C55E", 0.0),
                ControlPoint(1.0 / 3.0, "#22C55E", 0.75),
                ControlPoint(0.65, "#EF4444", 0.75),
                ControlPoint(2.0 / 3.0, "#EF4444", 0.85),
                ControlPoint(0.98, "#3B82F6", 0.85),
                ControlPoint(1.0, "#3B82F6", 0.9),
            ]
        )

    def with_points(self, control_points: Iterable[ControlPoint]) -> "TransferFunction":
        return TransferFunction.from_iterable(control_points)

    def add_point(self, point: ControlPoint) -> "TransferFunction":
        return self.with_points([*self.control_points, point])

    def update_point(self, index: int, point: ControlPoint) -> "TransferFunction":
        points = list(self.control_points)
        points[index] = point
        return self.with_points(points)

    def remove_point(self, index: int) -> "TransferFunction":
        if len(self.control_points) == 1:
            return self
        points = list(self.control_points)
        del points[index]
        return self.with_points(points)

    def renderer_points(
        self, data_range: DataRange
    ) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float]]]:
        colors = []
        opacities = []
        for point in self.control_points:
            value = data_range.value_at(point.position)
            color = point.color.lstrip("#")
            r = int(color[0:2], 16) / 255.0
            g = int(color[2:4], 16) / 255.0
            b = int(color[4:6], 16) / 255.0
            colors.append((value, r, g, b))
            opacities.append((value, point.opacity))
        return colors, opacities

    def rgba_samples(self, sample_count: int) -> np.ndarray:
        rgb = self.rgb_samples(sample_count).astype(np.uint8)
        alpha = np.rint(self.opacity_samples(sample_count) * 255.0).astype(np.uint8)
        return np.column_stack([rgb, alpha])

    def rgb_samples(self, sample_count: int) -> np.ndarray:
        if sample_count < 2:
            raise ValueError("Transfer function sampling requires at least 2 samples.")

        positions = np.array(
            [point.position for point in self.control_points], dtype=np.float32
        )
        colors = np.array(
            [self._rgb_u8(point.color) for point in self.control_points],
            dtype=np.float32,
        )
        sample_positions = np.linspace(0.0, 1.0, int(sample_count), dtype=np.float32)
        channels = [
            np.interp(sample_positions, positions, colors[:, channel])
            for channel in range(3)
        ]
        rgb = np.stack(channels, axis=1)
        return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

    def opacity_samples(self, sample_count: int) -> np.ndarray:
        if sample_count < 2:
            raise ValueError("Transfer function sampling requires at least 2 samples.")

        positions = np.array(
            [point.position for point in self.control_points], dtype=np.float32
        )
        opacities = np.array(
            [point.opacity for point in self.control_points], dtype=np.float32
        )
        sample_positions = np.linspace(0.0, 1.0, int(sample_count), dtype=np.float32)
        samples = np.interp(sample_positions, positions, opacities)
        return np.clip(samples, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _rgb_u8(color: str) -> tuple[int, int, int]:
        value = color.strip().lstrip("#")
        return (
            int(value[0:2], 16),
            int(value[2:4], 16),
            int(value[4:6], 16),
        )
