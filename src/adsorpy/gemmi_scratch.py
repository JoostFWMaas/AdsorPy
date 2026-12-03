import numpy as np
from pydantic import FilePath, PositiveInt, validate_call
import gemmi
from shapely.geometry import MultiPoint, Polygon
import matplotlib.pyplot as plt
from shapely.plotting import plot_polygon, plot_points

@validate_call
def parse_cif_supercell(
    filepath: FilePath,
    supercell: tuple[PositiveInt, PositiveInt, PositiveInt] = (1, 1, 1),
    delete_atoms: list[str] | str | None = None,
) -> tuple[Polygon, list[dict], dict]:
    """Parses a CIF file to extract cell and site information.

    :param filepath: CIF file path.
    :param supercell: Supercell tuple.
    :param delete_atoms: List of atoms to delete.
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
        val = block.find_value(tag)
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
    frac_corners = [
        gemmi.Fractional(x * nx, y * ny, z * nz)
        for x in (0, 1) for y in (0, 1) for z in (0, 1)
    ]
    corners_2d = [
        (cell.orthogonalize(f).x, cell.orthogonalize(f).y)
        for f in frac_corners
    ]
    supercell_polygon_2d = MultiPoint(corners_2d).convex_hull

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
                    sites.append({
                        "label": site.label,
                        "element": site.element.name,
                        "x": pos.x,
                        "y": pos.y,
                        "z": pos.z,
                        "occ": site.occ,
                        "cell_index": (ix, iy, iz),
                    })

    if delete_atoms is not None:
        if isinstance(delete_atoms, str):
            delete_atoms = [delete_atoms]
        sites = [s for s in sites if s["element"] not in delete_atoms]

    return supercell_polygon_2d, sites, metadata





polygon_2d, sites, _ = parse_cif_supercell(r"SomeFile.cif", (5, 5, 1), "O")

print(f"2D Cell Area: {polygon_2d.area:.2f} Å²")
print(f"Total Atoms in Unit Cell: {len(sites)}")

z_max = max(s["z"] for s in sites)
# surface_sites = [s for s in sites if s["z"] >= (z_max - 2.5)]
surface_sites = sites

fig, ax = plt.subplots(figsize=(7, 7))
plot_polygon(polygon_2d, ax=ax, add_points=False, facecolor="lightblue", edgecolor="navy", alpha=0.3)

xs = [s["x"] for s in surface_sites]
ys = [s["y"] for s in surface_sites]
zs = [s["z"] for s in surface_sites]

scatter = ax.scatter(xs, ys, c=zs, cmap="viridis", s=80, edgecolors="black", zorder=3)
for s in surface_sites:
    ax.annotate(s["label"], (s["x"], s["y"]), xytext=(4, 4), textcoords="offset points", fontsize=8)

plt.colorbar(scatter, ax=ax, label="Z Height (Å)")
ax.set_xlabel("X (Å)")
ax.set_ylabel("Y (Å)")
ax.set_aspect("equal")
plt.tight_layout()
plt.show()

from adsorpy.scripts.schrodinger_interface import ParallelogramSurfaceTransformer

surf = ParallelogramSurfaceTransformer(polygon_2d)
allsites = MultiPoint(np.column_stack((xs, ys)))
unit, sites = surf.forward_points(allsites)

plot_polygon(unit, add_points=False)
plot_points(sites)
plt.show()
