# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Type aliases for the adsorpy library."""

from __future__ import annotations  # This allows for delayed hinting of classes.

from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np  # For vectorised computations (performed in C).
from numpydantic.ndarray import NDArray
from shapely import Polygon

if TYPE_CHECKING:
    from shapely.prepared import PreparedGeometry

# Definition of some frequently-used types. Not used by the compiler, just for the user, mypy, and pyright. Hello user!
BoolArray: TypeAlias = NDArray[tuple[int], np.bool_]  # Flat Boolean array.
"""1D array of bools."""
Bools2D: TypeAlias = NDArray[tuple[int, int], np.bool_]
"""2D array of bools."""
BufferArray: TypeAlias = NDArray[tuple[int, int], Polygon]  # pyright: ignore[reportInvalidTypeArguments]
"""2D array of Polygons. Used for molecules with (different) buffer radii."""
CoordPair: TypeAlias = NDArray[tuple[Literal[2], Literal[1]], np.float64]  # 2x1 array of coordinates
"""2x1 array of a single coordinate pair."""
CoordsArray: TypeAlias = NDArray[tuple[Literal[2], int], np.float64]  # 2xN array of coords.
"""2xn array of coordinates."""
CoordsArray3D = NDArray[tuple[Literal[3], int], np.float64]  # 2 or 3 x N array of coords.
"""3xn array of floats. 3D coordinates."""
DistArray: TypeAlias = NDArray[tuple[int], np.float64]
"""1D array of floats. Often used to denote distances, so usually positive."""
FloatArray: TypeAlias = NDArray[tuple[int, ...], np.float64]
"""Array of floats. No dimensions given."""
GeoArray: TypeAlias = NDArray[tuple[int], Polygon]  # pyright: ignore[reportInvalidTypeArguments]
"""1D array of Polygons."""
IdxArray: TypeAlias = NDArray[tuple[int], np.int64]  # Flat index aray of integers.
"""1D array of ints, used for indices."""
InDict: TypeAlias = dict[str, str | float | list[str] | Path | None]
"""A dictionary and the values that can be found in it."""
PrepGeoArray: TypeAlias = "NDArray[tuple[int], PreparedGeometry[Polygon]]"  # pyright: ignore[reportInvalidTypeArguments]
"""1D array of PreparedGeometry[Polygon]s, used for fast vectorised evaluation of overlap and coordinates."""
RotMatrix: TypeAlias = NDArray[tuple[Literal[3], Literal[3]], np.float64]
"""3x3 array of floats, used as a rotation matrix."""
StrArray: TypeAlias = NDArray[tuple[int], np.str_]
"""1D array of strings. Used for e.g. names and colours."""
SurfaceStrs: TypeAlias = Literal["triangular", "square", "honeycomb", "custom"]
"""Allowed surface types. Defined in ``types.py`` as a single source of truth."""
DosingSchemeStrs: TypeAlias = Literal["sequential", "codosing", "cascade"]
"""Allowed dosing schemes. Defined in ``types.py`` as a single source of truth."""
BoundaryConditionStrs: TypeAlias = Literal["soft", "hard", "periodic"]
"""Allowed boundary conditions. Defined in ``types.py`` as a single source of truth."""
