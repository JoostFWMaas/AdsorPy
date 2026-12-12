# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Test the `randomsequentialadsorption.py` module."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from pathlib import Path

import numpy as np  # For vectorised computations (performed in C).
import pytest
from _pytest.monkeypatch import MonkeyPatch
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from hypothesis.strategies import SearchStrategy
from numpy.random import PCG64DXSM, Generator  # New random generator.
from shapely import Polygon, box

# from scipy.spatial.distance import cdist
import adsorpy.molecule_lib as mol  # Homebrew lib of molecules.
import adsorpy.randomsequentialadsorption as rsarun
from adsorpy.randomsequentialadsorption import VirtualMolecules
from adsorpy.rsa_calculator import squared_cdist
from adsorpy.rsa_config import RsaConfig  # Config of the simulation.
from adsorpy.types import BoundaryConditionStrs, CoordsArray, DistArray, GeoArray, SurfaceStrs


class ExampleSimulation:
    """Test class for the simulation. Stops step by step for verification of inialisation steps."""

    __test__ = False

    def __init__(self, seed: int) -> None:
        """Initialise the example simulation class.

        :param seed: The RNG seed.
        """
        self.seed: int = seed
        self.configname: str = ""
        self.rsa_config: RsaConfig | None = None
        self.surf: rsarun.Surface | None = None
        self.molecules: list[rsarun.MoleculeGroup] = []
        self.sim: rsarun.Simulator | None = None
        self.rng: Generator | None = None

    def set_configname(self, configname: str) -> None:
        """Set the name of the config file for this run.

        :param configname: The name of the config file.
        """
        self.configname = configname


@dataclass
class AbstractExampleSimulation:
    """Abstract class for data types."""

    __test__ = False
    seed: int
    configname: str
    rsa_config: RsaConfig
    surf: rsarun.Surface
    molecules: list[rsarun.MoleculeGroup]
    sim: rsarun.Simulator
    rng: Generator

    def set_configname(self, configname: str) -> None:
        """Set the name of the config file for this run.

        :param configname: The name of the config file.
        """
        self.configname = configname


config_shortname: list[BoundaryConditionStrs] = [
    "soft",
    "hard",
    "periodic",
]
molgr_count = [1, 2, 3]
surf_type: list[SurfaceStrs] = ["triangular", "square", "honeycomb"]

# parameters: list[tuple[str, int, str]] = list(product(config_shortname, molgr_count, surf_type))
# """A Cartesian product of the three parameter lists. Example: [A, B] x [1, 2] --> [(A, 1), (B, 2), (A, 2), (B, 2)]"""
# A parametrised test runs over the provided parameters. The parameters are split between the comma-delimited names.


# @pytest.mark.parametrize("configname,molgr_count,surf_type", parameters, scope="class")
@pytest.mark.parametrize("surf_type", surf_type, scope="class")
@pytest.mark.parametrize("molgr_count", molgr_count, scope="class")
@pytest.mark.parametrize("configname", config_shortname, scope="class")
class TestWithParameters:
    """Tests the RSA simulation using various parameters. Can be expanded by making new test configs."""

    # A fixture sets up the testing environment/provides test data in a test suite.
    @pytest.fixture(scope="class")
    @classmethod
    def simulator(cls) -> ExampleSimulation:
        """Fixture for the test simulation class."""
        return ExampleSimulation(123123)

    def test_load_config(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """The config is loaded correctly."""
        simulator.set_configname(f"config_test_{configname}.json")
        simulator.rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / simulator.configname)
        assert simulator.rsa_config is not None

    def test_create_surface(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """The surface is created correctly."""
        simulator.rng = Generator(PCG64DXSM(simulator.seed))

        simulator.surf = rsarun.Surface(simulator.rsa_config, lattice_type=surf_type)
        simulator.surf.generate_grid()
        assert simulator.surf is not None
        assert simulator.surf.x_max > 0.0
        assert simulator.surf.y_max > 0.0  # 0. by default, larger if successful.

    def test_create_molecules(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """Are the molecules created correctly? Divergent branches for the parametrised test."""
        simulator.molecules = []
        if molgr_count == 1:
            rot_syms = [2]
            rot_cnts = [360]
            mirror_syms = [True]
            mol_list = [mol.discorectangle(4.1, 3.1)]
        elif molgr_count == 2:  # noqa: PLR2004
            rot_syms = [2, 1]
            rot_cnts = [360, 360]
            mirror_syms = [True, False]
            mol_list = [mol.discorectangle(4.1, 3.1), mol.discorectangle(3.1, 2.1, 1)]
        elif molgr_count == 3:  # noqa: PLR2004
            rot_syms = [2, 1, 0]
            rot_cnts = [360, 360, 360]
            mirror_syms = [True, False, True]
            mol_list = [mol.discorectangle(4.1, 3.1), mol.discorectangle(3.1, 2.1, 1), mol.circulium(2.05)]
        else:
            errmsg = f"The number of molecules provided ({molgr_count}) is not valid."
            raise ValueError(errmsg)
        mgc = count()
        for idx, pp in enumerate(mol_list):
            simulator.molecules.append(
                rsarun.MoleculeGroup(
                    simulator.rsa_config,
                    pp,
                    rot_syms[idx],
                    mirror_syms[idx],
                    simulator.surf.all_site_count,
                    mgc,
                    rot_cnts[idx],
                ),
            )

        assert len(simulator.molecules) == molgr_count
        assert all(cule is not None for cule in simulator.molecules)

    def test_boundaryparameters_creation(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """The boundary parameters initialises correctly."""
        dbl_max_rad = 2.0 * max(ii.max_radius for ii in simulator.molecules)
        simulator.surf.bp.biggest_diameter = dbl_max_rad
        simulator.surf.bp.generate_boundary_conditions(simulator.surf)
        for molec in simulator.molecules:
            molec.bp.biggest_diameter = dbl_max_rad
            molec.bp.generate_boundary_conditions(simulator.surf, molec)
            molec.generate_rotated_molecules(molec.bp, simulator.molecules)

        sb = simulator.surf.bp
        assert np.count_nonzero([sb.periodic_flag, sb.hard_flag, sb.soft_flag]) == 1

    def test_generate_simulation(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """The simulation generates correctly."""
        flux_flag: bool = False
        simulator.sim = rsarun.Simulator(
            simulator.rsa_config,
            flux_flag,
            simulator.surf,
            simulator.molecules,
            simulator.rng,
        )
        assert simulator.sim is not None

    def test_place_fist_molecule(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """The first molecule is placed correctly."""
        succ, *_ = simulator.sim.attempt_place_molecule(simulator.surf, simulator.molecules[0])
        any_test_performed = False
        if (
            succ or not simulator.sim.bp.hard_flag
        ):  # Adsorption cannot be guaranteed on the first step for a hard surface.
            any_test_performed = True
            assert (
                np.count_nonzero(simulator.sim.mol_data.stored_data["exists"]) == 1
            )  # One molecule exists on the surf!

        if simulator.sim.bp.periodic_flag:
            any_test_performed = True
            assert np.count_nonzero(simulator.sim.mol_data.stored_mirr_data["exists"]) >= 1
            assert (
                np.count_nonzero(simulator.sim.mol_data.stored_mirr_data["exists"])
                == simulator.sim.molgroups[0].bp.mirror_counter
            )
        if not any_test_performed:
            pytest.skip("Neither test condition was met.")

    def test_buffer_trimming(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """Multiple sites are removed during the buffer trimming (r neighbourhood clearance) step."""
        if simulator.sim.total_molecule_counter > 0:
            assert simulator.sim.surf.all_site_count - np.count_nonzero(simulator.sim.molgroups[0].vacant) > 1
        else:
            pytest.skip("No molecule was placed.")

    def test_random_placement(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """Placement works for the codosing scheme."""
        probabilities = np.identity(simulator.sim.molgrcount)
        for probability in probabilities:
            simulator.sim.attempt_random_placement(simulator.surf, *simulator.molecules, weights=probability)

    def test_try_placement(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """Cascade placement works."""
        simulator.sim.attempt_cascading_placement(simulator.surf, *simulator.molecules)

    def test_run_simulation(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """The simulation runs correctly until saturated and no sites are vacant."""
        while np.any(simulator.sim.molgroups[0].vacant):
            simulator.sim.attempt_place_molecule(simulator.surf, simulator.molecules[0])

        coverage = simulator.sim.coverage
        fraction_of_covered_area = simulator.sim.fraction_of_covered_area

        assert not np.any(simulator.sim.molgroups[0].vacant)
        assert np.sum(coverage > 0), "Total coverage > 0."
        assert np.sum(fraction_of_covered_area > 0), "Total fraction_of_covered_area > 0."
        assert np.sum(coverage < 1), "Total coverage < 1."
        assert np.sum(fraction_of_covered_area < 1), "Total fraction_of_covered_area < 1."

    def test_no_overlap(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """Test whether none of the molecules overlap.

        Test periodic molecules as well for periodic boundary conditions.
        """
        assert not simulator.sim.check_if_overlap()

    def test_no_large_gaps(
        self,
        simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """Test whether there are sites with gaps larger than the molecule's circumradius.

        If gaps are larger, a molecule should be able to fit, and the simulation terminated before saturation.
        """
        gaps = simulator.sim.analyse_gap_size(simulator.sim.surf)
        circumradius = simulator.sim.molgroups[0].max_radius
        assert np.all(gaps <= circumradius)

    @pytest.fixture(scope="class")
    @classmethod
    def alt_simulator(cls) -> ExampleSimulation:
        """Fixture for the test simulation class, seed differs by 1."""
        return ExampleSimulation(123124)

    def test_run_alt(
        self,
        simulator: AbstractExampleSimulation,
        alt_simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
        subtests: pytest.Subtests,
    ) -> None:
        """Run the aforementioned tests for the alternative simulation as well."""
        arguments = (configname, molgr_count, surf_type)
        for alt_test in [
            self.test_load_config,
            self.test_create_surface,
            self.test_create_molecules,
            self.test_boundaryparameters_creation,
            self.test_generate_simulation,
            self.test_place_fist_molecule,
            self.test_buffer_trimming,
            self.test_random_placement,
            self.test_try_placement,
            self.test_run_simulation,
            self.test_no_overlap,
            self.test_no_large_gaps,
        ]:
            with subtests.test(f"{alt_test.__name__}"):
                alt_test(alt_simulator, *arguments)

    def test_randomness_comparison(
        self,
        simulator: AbstractExampleSimulation,
        alt_simulator: AbstractExampleSimulation,
        configname: str,
        molgr_count: int,
        surf_type: str,
    ) -> None:
        """Test whether the two simulations are different.

        :param simulator: The first Simulator.
        :param alt_simulator: The second Simulator.
        :param configname: The name of the configuration file.
        :param molgr_count: The number of molecules in the simulation.
        :param surf_type: The type of the surface.
        """
        existing_sim_mols = simulator.sim.mol_data.stored_data[simulator.sim.mol_data.stored_data["exists"]]
        existing_altsim_mols = alt_simulator.sim.mol_data.stored_data[alt_simulator.sim.mol_data.stored_data["exists"]]

        assert not np.array_equal(existing_sim_mols, existing_altsim_mols)


def test_surfacetype_invalid_input() -> None:
    """An error is raised when the lattice type is incorrect."""
    bad_type: str = "Dogbonium"
    with pytest.raises(ValueError, match=f"Unsupported lattice: {bad_type}."):
        rsarun.Surface(
            RsaConfig(Path(__file__).parents[1] / "test_data" / "config_test_soft.json"),
            bad_type,
        ).generate_grid()


def test_molecules_invalid_input() -> None:
    """An error is raised for invalid input of the molecules."""
    sim = ExampleSimulation(13579)
    sim.set_configname("config_test_soft.json")
    sim.rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / sim.configname)
    with pytest.raises(ValueError, match=r"No molecules have been provided."):
        rsarun.Simulator(sim.rsa_config, None, None, [], None)  # pyright: ignore[reportArgumentType]


@pytest.fixture(scope="class")
def simple_simulator() -> ExampleSimulation:
    """Use class for some simple simulation tests.

    :returns: Simulation class.
    """
    sim = ExampleSimulation(123321)
    sim.set_configname("config_test_soft.json")
    sim.rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / sim.configname)
    sim.rng = Generator(PCG64DXSM(sim.seed))
    sim.surf = rsarun.Surface(sim.rsa_config)
    sim.surf.generate_grid()
    sim.molecules = []
    rot_syms = [2]
    rot_cnts = [360]
    mirror_syms = [True]
    mol_list = [mol.discorectangle(4.1, 3.1)]
    flux_flag = False
    mgc = count()
    for idx, pp in enumerate(mol_list):
        sim.molecules.append(
            rsarun.MoleculeGroup(
                sim.rsa_config,
                pp,
                rot_syms[idx],
                mirror_syms[idx],
                sim.surf.all_site_count,
                mgc,
                rot_cnts[idx],
            ),
        )

    dbl_max_rad = 2.0 * max([ii.max_radius for ii in sim.molecules])
    sim.surf.bp.biggest_diameter = dbl_max_rad
    sim.surf.bp.generate_boundary_conditions(sim.surf)
    for molec in sim.molecules:
        molec.bp.biggest_diameter = dbl_max_rad
        molec.bp.generate_boundary_conditions(sim.surf, molec)
        molec.generate_rotated_molecules(molec.bp, sim.molecules)

    sim.sim = rsarun.Simulator(
        sim.rsa_config,
        flux_flag,
        sim.surf,
        sim.molecules,
        sim.rng,
    )
    sim.sim.mol_data.max_array_length = 10
    sim.sim.mol_data.__post_init__()

    return sim


class TestMiscSettings:
    """For the testing of miscellaneous settings."""

    def test_adsorption_chance(self, simple_simulator: AbstractExampleSimulation) -> None:
        """The adsorption fails when the sticking probability is 0."""
        simple_simulator.molecules[0].sticking_probability = 0
        success: bool
        success, *_ = simple_simulator.sim.attempt_place_molecule(simple_simulator.surf, simple_simulator.molecules[0])
        simple_simulator.molecules[0].sticking_probability = 1

        assert not success

    def test_placement_with_first_angle_and_grid_index(self, simple_simulator: AbstractExampleSimulation) -> None:
        """The simulation places a molecule when the grid index and rotation index have been provided.

        :param simple_simulator: The simulation class.
        """
        _, _, _, pos, rot, _ = simple_simulator.sim.attempt_place_molecule(
            simple_simulator.surf,
            simple_simulator.molecules[0],
            0,
            0,
        )
        assert pos == 0
        assert rot == 0

    def test_run_simulation_with_first_angle(self, simple_simulator: AbstractExampleSimulation) -> None:
        """The simulation places a molecule when the first rotation index has been provided.

        :param simple_simulator: the simulation class.
        """
        while np.any(simple_simulator.sim.molgroups[0].vacant):
            simple_simulator.sim.attempt_place_molecule(simple_simulator.surf, simple_simulator.molecules[0], None, 0)
        simple_simulator.sim.attempt_place_molecule(simple_simulator.surf, simple_simulator.molecules[0], None, 0)

        assert not np.any(simple_simulator.sim.molgroups[0].vacant)

    def test_no_overlap(self, simple_simulator: AbstractExampleSimulation) -> None:
        """Tests whether none of the molecules overlap.

        Tests periodic molecules as well for periodic boundary conditions.

        :param simple_simulator: The simulation class.
        """
        polygons: GeoArray
        if simple_simulator.sim.bp.periodic_flag:
            existing = simple_simulator.sim.mol_data.stored_mirr_data["exists"]
            polygons = simple_simulator.sim.mol_data.stored_mirr_data["polygon"][existing]
        else:
            existing = simple_simulator.sim.mol_data.stored_data["exists"]
            polygons = simple_simulator.sim.mol_data.stored_data["polygon"][existing]

        ii: Polygon
        jj: Polygon
        overlap = False
        for idx, ii in enumerate(polygons):
            for jj in polygons[idx + 1 :]:
                overlap = ii.intersects(jj)
                if overlap:  # If it fails, do not check any other molecules. Just break.
                    break
            if overlap:
                break

        assert not overlap

    def test_no_large_gaps(self, simple_simulator: AbstractExampleSimulation) -> None:
        """Tests whether there are sites with gaps larger than the molecule's circumradius.

        In that case, a molecule should be able to fit, and the simulation terminated before saturation.

        :param simple_simulator: The simulation class.
        """
        gaps = simple_simulator.sim.analyse_gap_size(simple_simulator.sim.surf)
        circumradius = simple_simulator.sim.molgroups[0].max_radius
        assert np.all(gaps <= circumradius)


@pytest.mark.filterwarnings(r"ignore:.*overflow.*:RuntimeWarning")
@settings(deadline=None)
@given(
    arr1=arrays(
        dtype=np.double,
        shape=st.tuples(st.just(2), st.integers(min_value=1, max_value=2000)),
        elements=st.floats(allow_infinity=False, allow_nan=False),
    ),
    arr2=arrays(
        dtype=np.double,
        shape=st.tuples(st.just(2), st.integers(min_value=1, max_value=2000)),
        elements=st.floats(allow_infinity=False, allow_nan=False),
    ),
)
def test_cython_vs_cdist(arr1: CoordsArray, arr2: CoordsArray) -> None:
    """Compute the squared Euclidean distances using the faster homemade method and the preprogrammed method."""
    cython_result = squared_cdist(arr1, arr2)
    # cdist_result = cdist(arr1.T, arr2.T, metric="sqeuclidean")

    prep_arr1 = arr1.T[:, np.newaxis, :]
    prep_arr2 = arr2.T[np.newaxis, :, :]

    cdist_result = np.sum((prep_arr1 - prep_arr2) ** 2, axis=-1)

    np.testing.assert_allclose(cython_result, cdist_result)


@pytest.fixture(scope="class")
def gapsim() -> ExampleSimulation:
    """Use Simulation class for the gap size distribution test.

    :returns: The example simulation.
    """
    sim = ExampleSimulation(123321)
    sim.set_configname("config_test_periodic.json")
    sim.rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / sim.configname)
    sim.rng = Generator(PCG64DXSM(sim.seed))
    sim.surf = rsarun.Surface(sim.rsa_config)
    sim.surf.generate_grid()

    return sim


def idx_radius_strategy() -> SearchStrategy[tuple[int, float]]:
    """Define an index on the surface and a radius for the molecule.

    Max idx is sites * sites * 2 - 1.
    Max radius is sites * lattice_a.

    :return: The strategy used to test the hypothesis.
    """
    sitecount: int = 10
    lattice_a: float = 4.0
    return st.tuples(
        st.integers(min_value=0, max_value=sitecount * sitecount * 2 - 1),
        st.floats(min_value=0.1 * lattice_a, max_value=sitecount * lattice_a),
    )


@settings(max_examples=100, deadline=None)
@given(idx_radius_strategy())
def test_gapsize_analysis(gapsim: AbstractExampleSimulation, idx_radius: tuple[int, float]) -> None:
    """Prove that the gap size distribution yields the correct values for circular molecules.

    The distance from the edge of a disk to a point can be derived analytically. This makes it a suitable test case.
    Because the gap size distribution is an integral part of the script and is used to test correctness of output,
    proving that the gap size distribution is correct is important. The test is performed for disks of random sizes.

    :param gapsim: Test class for the gap size distribution.
    :param idx_radius: Index and radius of the test molecule, randomly generated.
    """
    tolerance: float = 1e-12
    "A very small tolerance for the distance function test."
    simrad = gapsim
    index: int
    radius: float
    flux_flag = False
    index, radius = idx_radius
    simrad.molecules = []
    rot_syms = [0]
    rot_cnts = [1]
    mirror_syms = [True]
    mol_list = [mol.circulium(radius)]
    mgc = count()
    for idx, pp in enumerate(mol_list):
        simrad.molecules.append(
            rsarun.MoleculeGroup(
                simrad.rsa_config,
                pp,
                rot_syms[idx],
                mirror_syms[idx],
                simrad.surf.all_site_count,
                mgc,
                rot_cnts[idx],
            ),
        )

    dbl_max_rad = 2.0 * max([ii.max_radius for ii in simrad.molecules])
    simrad.surf.bp.biggest_diameter = dbl_max_rad
    simrad.surf.bp.generate_boundary_conditions(simrad.surf)
    for molec in simrad.molecules:
        molec.bp.biggest_diameter = dbl_max_rad
        molec.bp.generate_boundary_conditions(simrad.surf, molec)
        molec.generate_rotated_molecules(molec.bp, simrad.molecules)

    simrad.sim = rsarun.Simulator(
        simrad.rsa_config,
        flux_flag,
        simrad.surf,
        simrad.molecules,
        simrad.rng,
    )

    simrad.sim.attempt_place_molecule(simrad.surf, simrad.molecules[0], grid_idx=index)
    gaps = simrad.sim.analyse_gap_size(simrad.surf, keepzero=True)

    array1 = simrad.sim.mol_data.mirror_coords[:, simrad.sim.mol_data.stored_mirr_data["exists"]].T
    array2 = simrad.surf.grid_coordinates.T

    # my_gaps = cdist(array1, array2)

    my_gaps = np.sqrt(np.sum((array1[:, np.newaxis, :] - array2[np.newaxis, :, :]) ** 2, axis=-1))
    my_gaps = np.min(my_gaps, axis=0)

    in_gaps = my_gaps - simrad.sim.molgroups[0].min_radius
    in_gaps[in_gaps < 0.0] = 0.0

    out_gaps = my_gaps - simrad.sim.molgroups[0].max_radius
    out_gaps[out_gaps < 0.0] = 0.0

    assert simrad.sim.total_molecule_counter == 1, "Only 1 molecule may be present."

    np.testing.assert_array_less(out_gaps, gaps + tolerance, "The circumradius gaps do not fall within tolerance.")
    np.testing.assert_array_less(gaps, in_gaps + tolerance, "The inradius gaps do not fall within tolerance.")


@pytest.fixture
def mock_simulator() -> rsarun.Simulator:
    """Make fixture to initialise a minimal instance of the class."""
    # Create a dummy instance without running a heavy __init__
    obj = object.__new__(rsarun.Simulator)

    # Mock basic attributes required to bypass initial attribute errors
    obj.bp = type("MockBP", (), {"periodic_flag": False})()  # pyright: ignore[reportAttributeAccessIssue]
    obj.mol_data = type("MockMolData", (), {"stored_data": {}})()  # pyright: ignore[reportAttributeAccessIssue]
    return obj


def test_check_if_overlap_succeeds_no_overlap(mock_simulator: rsarun.Simulator, monkeypatch: MonkeyPatch) -> None:
    """Test that check_if_overlap returns False when polygons are completely disjoint."""
    # Create two separate, non-overlapping squares
    poly1 = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])
    poly2 = Polygon([(2, 2), (2, 3), (3, 3), (3, 2)])

    mock_polygons = [poly1, poly2]

    monkeypatch.setitem(mock_simulator.mol_data.stored_data, "exists", slice(None))  # pyright: ignore[reportArgumentType]
    monkeypatch.setitem(mock_simulator.mol_data.stored_data, "polygon", mock_polygons)  # pyright: ignore[reportArgumentType]

    result = mock_simulator.check_if_overlap()

    assert result is False


def test_check_if_overlap_fails_with_overlap(mock_simulator: rsarun.Simulator, monkeypatch: MonkeyPatch) -> None:
    """Test that check_if_overlap returns True when polygons intersect/overlap."""
    poly1 = Polygon([(0, 0), (0, 2), (2, 2), (2, 0)])
    poly2 = Polygon([(1, 1), (1, 3), (3, 3), (3, 1)])  # Overlaps poly1 at (1,1) to (2,2)

    mock_polygons = [poly1, poly2]

    monkeypatch.setitem(mock_simulator.mol_data.stored_data, "exists", slice(None))  # pyright: ignore[reportArgumentType]
    monkeypatch.setitem(mock_simulator.mol_data.stored_data, "polygon", mock_polygons)  # pyright: ignore[reportArgumentType]

    result = mock_simulator.check_if_overlap()

    assert result is True


def test_check_virtualmolecules_generation(subtests: pytest.Subtests) -> None:
    """Check whether VirtualMolecules creates molecules correctly.

    :param subtests: pytest subtests fixture.
    """
    base_molecule: GeoArray = np.array([box(-2, -2, 2, 2)])
    buffers: DistArray = np.linspace(-1, 1, 5)

    comparison: Callable[[float, float], bool]

    for buffer in buffers:
        if buffer < 0:
            comparison = np.less
        elif buffer > 0:
            comparison = np.greater
        else:
            comparison = np.equal

        with subtests.test(buffer=buffer):
            vir_mol = VirtualMolecules(buffer, base_molecule)
            assert comparison(vir_mol.fit[0].area, vir_mol.orig[0].area)
