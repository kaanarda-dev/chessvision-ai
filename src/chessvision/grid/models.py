"""Snapshot models. A board owns its pixels and its squares are read-only views."""

from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray

from chessvision.processing.image_converter import Image

type Box = tuple[int, int, int, int]
type Point = tuple[float, float]


class Orientation(StrEnum):
    WHITE_BOTTOM = "white"
    BLACK_BOTTOM = "black"


@dataclass(frozen=True)
class GridConfig:
    enabled: bool = False
    orientation: Orientation = Orientation.WHITE_BOTTOM
    labels: bool = True
    size: int = 64
    inner_margin: int = 0
    export_standardized: bool = True
    directory: str = "data/exports"

    @classmethod
    def from_mapping(cls, data: dict) -> Self:
        if not isinstance(data, dict) or set(data) - cls.__dataclass_fields__.keys():
            raise ValueError("Unknown or malformed grid settings")
        return cls(**data)

    def __post_init__(self) -> None:
        if any(
            type(v) is not bool
            for v in (self.enabled, self.labels, self.export_standardized)
        ):
            raise ValueError("Grid toggles must be booleans")
        object.__setattr__(self, "orientation", Orientation(self.orientation))
        if type(self.size) is not int or self.size not in (32, 48, 64, 96, 128):
            raise ValueError("grid.size must be 32, 48, 64, 96 or 128")
        if type(self.inner_margin) is not int or self.inner_margin < 0:
            raise ValueError("grid.inner_margin must be nonnegative whole pixels")
        if (
            not isinstance(self.directory, str)
            or not self.directory.strip()
            or "\0" in self.directory
        ):
            raise ValueError("Invalid grid.directory")


@dataclass(frozen=True, slots=True)
class Geometry:
    box: Box
    xs: tuple[int, ...]
    ys: tuple[int, ...]
    cells: tuple[Box, ...]


@dataclass(frozen=True, eq=False)
class Square:
    row: int
    column: int
    index: int
    algebraic: str
    board_box: Box
    frame_box: Box
    screen_box: Box | None
    orientation: Orientation
    frame_id: str
    image: Image = field(repr=False)
    config: GridConfig = field(repr=False)

    @property
    def width(self) -> int:
        return self.board_box[2]

    @property
    def height(self) -> int:
        return self.board_box[3]

    @property
    def center(self) -> Point:
        """Center in original frame edge coordinates."""
        return self.frame_box[0] + self.width / 2, self.frame_box[1] + self.height / 2

    @cached_property
    def statistics(self) -> dict:
        """Compute grayscale population deviation and means only on demand."""
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        mean, std = cv2.meanStdDev(gray)
        return dict(
            mean_bgr=cv2.mean(self.image)[:3],
            mean_gray=float(mean[0, 0]),
            std_gray=float(std[0, 0]),
        )

    @cached_property
    def normalized(self) -> NDArray[np.float32]:
        """Lazy RGB float32 HWC tensor, independent of the board pixels."""
        from .square_processor import process

        return process(self.image, self.config, mode="normalized")

    def metadata(self) -> dict:
        return dict(
            row=self.row,
            column=self.column,
            index=self.index,
            algebraic=self.algebraic,
            board_box=self.board_box,
            frame_box=self.frame_box,
            screen_box=self.screen_box,
            center_frame=self.center,
            width=self.width,
            height=self.height,
            orientation=self.orientation.name,
            frame_id=self.frame_id,
            **self.statistics,
        )


@dataclass(frozen=True, slots=True, eq=False)
class Grid:
    geometry: Geometry
    board: Image = field(repr=False)
    squares: tuple[Square, ...]
    config: GridConfig
    frame_id: str
    screen_origin: tuple[int, int] | None
    confidence: float | None
    extraction_ms: float
