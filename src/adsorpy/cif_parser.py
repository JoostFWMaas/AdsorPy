# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""CIF surface importer and parser."""

from typing import cast

import gemmi
import numpy as np
from pydantic import FilePath, PositiveInt, validate_call
from shapely import get_coordinates
from shapely.geometry import MultiPoint, Polygon

from adsorpy.schrodinger_interface import ParallelogramSurfaceTransformer


@validate_call
def parse_cif_supercell(
    filepath: FilePath,
    supercell: tuple[PositiveInt, PositiveInt, PositiveInt] = (1, 1, 1),
    delete_atoms: list[str] | str | None = None,
    surface_thickness: float | None = None,
) -> tuple[
    Polygon,
    list[dict[str, str | float | tuple[int, int, int]]],
    dict[str, str | float | tuple[int, int, int] | None],
]:
    """Parse a CIF file to extract cell and site information.

    :param filepath: CIF file path.
    :param supercell: Supercell tuple.
    :param delete_atoms: List of atoms to delete.
    :param surface_thickness: Thickness of the surface layer (delete all sites below it). Use all cells if None.
    :return: Parsed CIF data:
      1. The 2D flattened supercell polygon (XY plane).
      2. All symmetry-expanded and supercell-tiled atomic sites.
      3. Common crystallographic metadata from the CIF header.
    """
    filestr = str(filepath)
    nx, ny, nz = supercell

    # Read CIF metadata directly from tags
    doc = gemmi.cif.read_file(filestr)
    block = doc.sole_block()

    def get_str(tag: str) -> str | None:
        val = cast("str | None", block.find_value(tag))
        if val is None or gemmi.cif.is_null(val):
            return None
        return gemmi.cif.as_string(val)

    metadata: dict[str, str | float | tuple[int, int, int] | None] = {
        "block_name": block.name,
        "formula": get_str("_chemical_formula_sum"),
        "chemical_name": get_str("_chemical_name_systematic") or get_str("_chemical_name_common"),
        "space_group": get_str("_symmetry_space_group_name_H-M") or get_str("_space_group_name_H-M_alt"),
        "supercell": supercell,
    }

    # Load SmallStructure for symmetry expansion
    small = gemmi.read_small_structure(filestr)
    cell = small.cell
    metadata["volume_A3"] = round(cell.volume * nx * ny * nz, 3)

    # Build 2D supercell polygon (scaled by nx, ny, nz).
    frac_corners = [gemmi.Fractional(x * nx, y * ny, z * nz) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    corners_2d = [(cell.orthogonalize(f).x, cell.orthogonalize(f).y) for f in frac_corners]
    supercell_polygon_2d = cast("Polygon", MultiPoint(corners_2d).convex_hull)

    # Expand symmetry and tile across the supercell.
    unit_sites = small.get_all_unit_cell_sites()
    sites: list[dict[str, str | float | tuple[int, int, int]]] = []

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for site in unit_sites:
                    shifted_frac = gemmi.Fractional(
                        site.fract.x + ix,
                        site.fract.y + iy,
                        site.fract.z + iz,
                    )
                    pos = cell.orthogonalize(shifted_frac)
                    sites.append(
                        {
                            "label": site.label,
                            "element": site.element.name,
                            "x": pos.x,
                            "y": pos.y,
                            "z": pos.z,
                            "occ": site.occ,
                            "cell_index": (ix, iy, iz),
                        },
                    )

    if delete_atoms is not None:
        if isinstance(delete_atoms, str):
            delete_atoms = [delete_atoms]
        sites = [s for s in sites if s["element"] not in delete_atoms]

    if surface_thickness is not None:
        z_max = cast("float", max(s["z"] for s in sites))
        sites = [s for s in sites if cast("float", s["z"]) >= (z_max - surface_thickness)]

    return supercell_polygon_2d, sites, metadata


def make_unitcell_rectangular(
    filepath: FilePath,
    supercell: tuple[int, int, int] = (1, 1, 1),
    delete_atoms: list[str] | str | None = None,
    surface_thickness: float | None = None,
) -> tuple[list[float], list[float], float, float]:
    """Make the unit cell rectangular, transpose all sites within.

    :param filepath: Path to CIF file.
    :param supercell: Supercell tuple.
    :param delete_atoms: List of atoms to delete.
    :param surface_thickness: Surface thickness.
    :returns: tuple:
        1) x coordinates.
        2) y coordinates.
        3) x bounding box.
        4) y bounding box.
    """
    polygon_2d, sites, _ = parse_cif_supercell(filepath, supercell, delete_atoms, surface_thickness)
    xs = [s["x"] for s in sites]
    ys = [s["y"] for s in sites]
    surf = ParallelogramSurfaceTransformer(polygon_2d)
    allsites = MultiPoint(np.column_stack((xs, ys)))
    unit, sites = surf.forward_points(allsites)
    _, _, x_max, y_max = unit.bounds
    x_coords, y_coords = get_coordinates(sites).T
    return x_coords.tolist(), y_coords.tolist(), x_max, y_max
