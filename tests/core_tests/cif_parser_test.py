# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Test the `cif_parser.py` module."""

from pathlib import Path
from typing import TypeAlias, cast

import numpy as np
import pytest
from pydantic import ValidationError
from shapely.geometry import Polygon

from adsorpy import cif_parser

BaseCif: TypeAlias = tuple[
    Path,
    tuple[
        Polygon,
        list[dict[str, str | float | tuple[int, int, int]]],
        dict[str, str | float | tuple[int, int, int] | None],
    ],
]


@pytest.fixture
def base_cif() -> BaseCif:
    """Generate base CIF file for testing."""
    test_file = Path(__file__).parents[1] / "test_data" / "SiO2_mp-7000.cif"
    return test_file, cif_parser.parse_cif_supercell(test_file)


def test_parse_cif_baseline(base_cif: BaseCif) -> None:
    """Verify return types, metadata, and site dictionary schema on a (1, 1, 1) cell."""
    _, (polygon, sites, metadata) = base_cif

    assert isinstance(polygon, Polygon)
    assert polygon.area > 0
    assert len(sites) > 0

    # Check site schema and types
    sample_site = sites[0]
    assert set(sample_site.keys()) == {"label", "element", "x", "y", "z", "occ", "cell_index"}
    assert sample_site["cell_index"] == (0, 0, 0)

    # Check metadata extraction
    assert isinstance(metadata["supercell"], tuple)
    assert metadata["supercell"] == (1, 1, 1)
    assert isinstance(metadata["volume_A3"], float)
    assert metadata["volume_A3"] > 0
    assert "formula" in metadata


def test_parse_cif_supercell_scaling(base_cif: BaseCif) -> None:
    """Verify site count, volume, and 2D polygon area scale with supercell dimensions."""
    test_file, (base_poly, base_sites, base_meta) = base_cif
    supercell = (2, 3, 2)

    poly, sites, meta = cif_parser.parse_cif_supercell(test_file, supercell=supercell)

    assert len(sites) == len(base_sites) * (2 * 3 * 2)
    assert meta["supercell"] == supercell
    assert isinstance(supercell, tuple)
    assert isinstance(base_meta["volume_A3"], float)
    assert meta["volume_A3"] == pytest.approx(base_meta["volume_A3"] * 12, rel=1e-3)
    # 2D projection area scales by nx * ny (assuming orthogonal or standard c-axis alignment)
    assert poly.area == pytest.approx(base_poly.area * (2 * 3), rel=1e-3)
    assert {s["cell_index"] for s in sites} == {(ix, iy, iz) for ix in range(2) for iy in range(3) for iz in range(2)}


@pytest.mark.parametrize("delete_arg", ["O", ["O"]])
def test_parse_cif_delete_atoms(base_cif: BaseCif, delete_arg: str | list[str]) -> None:
    """Verify both str and list[str] inputs remove target elements."""
    test_file, (_, base_sites, _) = base_cif

    _, sites, _ = cif_parser.parse_cif_supercell(test_file, delete_atoms=delete_arg)

    assert 0 < len(sites) < len(base_sites)
    assert all(s["element"] != "O" for s in sites)


def test_parse_cif_surface_thickness(base_cif: BaseCif) -> None:
    """Verify only atoms within `surface_thickness` of z_max are retained."""
    test_file, (_, base_sites, _) = base_cif
    thickness = 1.5

    _, sites, _ = cif_parser.parse_cif_supercell(test_file, surface_thickness=thickness)

    base_zvals = [s["z"] for s in base_sites]
    assert isinstance(base_zvals, list)
    assert all(isinstance(x, float) for x in base_zvals), "Must be a list of floats."
    z_max = max(base_zvals)
    assert isinstance(z_max, float)

    zvals = [s["z"] for s in sites]
    assert isinstance(zvals, list)
    assert all(isinstance(x, float) for x in zvals), "Must be a list of floats."
    assert 0 < len(sites) < len(base_sites)

    assert all(cast("float", zval) >= (z_max - thickness) for zval in zvals)


def test_parse_cif_validation_errors(base_cif: BaseCif, tmp_path: Path) -> None:
    """Verify Pydantic @validate_call rejects invalid inputs."""
    test_file, _ = base_cif

    # Non-positive supercell integers
    with pytest.raises(ValidationError):
        cif_parser.parse_cif_supercell(test_file, supercell=(0, 1, 1))

    # Non-existent file
    with pytest.raises(ValidationError):
        cif_parser.parse_cif_supercell(tmp_path / "non_existent.cif")


def test_make_unitcell_rectangular_baseline(base_cif: BaseCif) -> None:
    """Verify return types, bounding box dimensions, and coordinate bounds."""
    test_file, (polygon_2d, base_sites, _) = base_cif

    floating_point_error = 1e-6

    x_coords, y_coords, x_max, y_max = cif_parser.make_unitcell_rectangular(test_file)

    # Check return types and lengths
    assert isinstance(x_coords, list)
    assert isinstance(y_coords, list)
    assert len(x_coords) == len(y_coords) == len(base_sites)
    assert x_max > 0
    assert y_max > 0

    # Area preservation: rectangular bounding box area should match original 2D polygon area
    assert (x_max * y_max) == pytest.approx(polygon_2d.area, rel=1e-3)

    # All transformed points should fall inside [0, x_max] x [0, y_max] (with floating-point tolerance)
    assert np.all(np.array(x_coords) >= -floating_point_error)
    assert np.all(np.array(x_coords) <= x_max + floating_point_error)
    assert np.all(np.array(y_coords) >= -floating_point_error)
    assert np.all(np.array(y_coords) <= y_max + floating_point_error)


def test_make_unitcell_rectangular_supercell_scaling(base_cif: BaseCif) -> None:
    """Verify supercell scaling doubles/triples the rectangular bounding box."""
    test_file, _ = base_cif
    _, _, base_xmax, base_ymax = cif_parser.make_unitcell_rectangular(test_file, supercell=(1, 1, 1))

    x_coords, y_coords, x_max, y_max = cif_parser.make_unitcell_rectangular(test_file, supercell=(2, 3, 1))

    assert x_max == pytest.approx(base_xmax * 2, rel=1e-3)
    assert y_max == pytest.approx(base_ymax * 3, rel=1e-3)
    assert len(x_coords) == len(y_coords)


def test_make_unitcell_rectangular_filtering(base_cif: BaseCif) -> None:
    """Verify delete_atoms and surface_thickness reduce transformed coordinates without altering cell bounds."""
    test_file, _ = base_cif
    base_x, _, base_xmax, base_ymax = cif_parser.make_unitcell_rectangular(test_file)

    x_coords, y_coords, x_max, y_max = cif_parser.make_unitcell_rectangular(
        test_file,
        delete_atoms="O",
        surface_thickness=2.0,
    )

    assert 0 < len(x_coords) < len(base_x), "List should be reduced in length when sites are removed."
    assert len(x_coords) == len(y_coords)
    # Deleting atoms or slicing surface thickness should not shrink the unit cell bounding box
    assert x_max == pytest.approx(base_xmax, rel=1e-3)
    assert y_max == pytest.approx(base_ymax, rel=1e-3)
