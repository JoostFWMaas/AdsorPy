# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Test the `run_simulation()` function."""

import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from hypothesis.strategies import SearchStrategy
from numpydantic.ndarray import NDArray
from pydantic import ValidationError
from shapely import Polygon, box
from shapely.ops import orient

from adsorpy.randomsequentialadsorption import Simulator
from adsorpy.rsa_config import RsaConfig
from adsorpy.run_simulation import MoleculeInputValidator, _select_and_run, _turn_into_list, run_simulation
from adsorpy.types import BoundaryConditionStrs, DistArray, SurfaceStrs

SEED = 123654789


@pytest.fixture
def rsa_config() -> RsaConfig:
    """Fixture for a basic RsaConfig object."""
    config_path = Path(__file__).parents[1] / "test_data" / "config_test_periodic.json"
    return RsaConfig(config_path)


@pytest.fixture
def default_polygon() -> Polygon:
    """Fixture for a default polygon.

    :returns: A default polygon shaped like a 10x10 square.
    """
    return box(-5, -5, 5, 5)


def overlap_tester(simulator: Simulator) -> Literal[0]:
    """Test whether none of the molecules overlap. Solely for periodic boundary conditions."""
    assert not simulator.check_if_overlap()

    return 0


def gapsize_tester(simulator: Simulator) -> Literal[0]:
    """Test whether there are sites with gaps larger than the largest molecule's circumradius.

    If gaps are larger, a molecule should be able to fit, and the simulation terminated before saturation.

    :param simulator: Simulator object.
    :returns: 0.
    """
    gaps = simulator.analyse_gap_size(simulator.surf)
    circumradius = max(molgr.max_radius for molgr in simulator.molgroups)
    assert np.all(gaps <= circumradius)

    return 0


def simulation_end_tester(simulator: Simulator, subtests: pytest.Subtests) -> Literal[0]:
    """Test the overlap and gap size after a simulation is done.

    :param simulator: Simulator object.
    :param subtests: Subtests object used to distinguish between overlap and gap size test results.

    :returns: 0.
    """
    test_functions = (overlap_tester, gapsize_tester)
    for t_func in test_functions:
        with subtests.test(f"{t_func.__name__}"):
            t_func(simulator)

    return 0


def test_run_simulation_default_params(
    rsa_config: RsaConfig,
    default_polygon: Polygon,
    subtests: pytest.Subtests,
) -> None:
    """Test the simulation with default parameter return types."""
    results_len: int = 6
    results = run_simulation(rsa_config)
    assert isinstance(results, tuple)
    assert len(results) == results_len
    assert isinstance(results[0], list)
    assert isinstance(results[1], np.ndarray)
    assert isinstance(results[2], int)
    assert isinstance(results[3], tuple)
    assert isinstance(results[4], np.ndarray)
    assert isinstance(results[5], Simulator)
    simulation_end_tester(results[5], subtests)


def test_run_simulation_with_molecule(
    rsa_config: RsaConfig,
    default_polygon: Polygon,
    subtests: pytest.Subtests,
) -> None:
    """Test the simulation with a provided molecule."""
    results = run_simulation(rsa_config, seed=SEED, molecules_list=default_polygon)
    assert len(results[0]) == 1
    simulation_end_tester(results[5], subtests)


def test_run_simulation_invalid_simulation_type(rsa_config: RsaConfig, default_polygon: Polygon) -> None:
    """Test that an invalid simulation type raises a ValueError."""
    with pytest.raises(ValueError, match="The simulation type must be either"):
        run_simulation(rsa_config, simulation_type="invalid_type")


def test_run_simulation_invalid_boundary_condition(rsa_config: RsaConfig, default_polygon: Polygon) -> None:
    """Test that an invalid boundary condition raises a ValueError."""
    with pytest.raises(ValueError, match="Boundary condition must be either"):
        run_simulation(rsa_config, boundary_condition="invalid_condition")


def test_run_simulation_mismatch_lengths(rsa_config: RsaConfig, default_polygon: Polygon) -> None:
    """Test that mismatched list lengths raise a ValueError."""
    with pytest.raises(ValidationError, match="Value error, Input lengths must match"):
        run_simulation(
            rsa_config,
            molecules_list=[default_polygon],
            rotation_symmetries=[1, 2],
            reflection_symmetries=[True],
            rotation_counts=[360],
        )


def test_run_simulation_codosing_mismatch_distribution(rsa_config: RsaConfig, default_polygon: Polygon) -> None:
    """Test that mismatched dosing distribution raises a ValueError."""
    with pytest.raises(ValidationError, match="Value error, Input lengths must match"):
        run_simulation(
            rsa_config,
            molecules_list=[default_polygon, default_polygon],
            simulation_type="codosing",
            dosing_distribution=[0.5],
        )


def test_run_simulation_sequential(rsa_config: RsaConfig, default_polygon: Polygon, subtests: pytest.Subtests) -> None:
    """Test the sequential simulation."""
    results = run_simulation(rsa_config, seed=SEED, molecules_list=[default_polygon], simulation_type="sequential")
    assert len(results[0]) == 1
    simulation_end_tester(results[5], subtests)


def test_run_simulation_codosing(rsa_config: RsaConfig, default_polygon: Polygon, subtests: pytest.Subtests) -> None:
    """Test the codosing simulation."""
    new_mol_count: int = 2
    results = run_simulation(
        rsa_config,
        seed=SEED,
        molecules_list=[default_polygon, default_polygon],
        simulation_type="codosing",
        dosing_distribution=[0.5, 0.5],
    )
    assert len(results[0]) == new_mol_count
    simulation_end_tester(results[5], subtests)


def test_run_simulation_cascade(rsa_config: RsaConfig, default_polygon: Polygon, subtests: pytest.Subtests) -> None:
    """Test the cascade simulation."""
    results = run_simulation(rsa_config, seed=SEED, molecules_list=[default_polygon], simulation_type="cascade")
    assert len(results[0]) == 1
    simulation_end_tester(results[5], subtests)


def test_run_simulation_boundary_conditions(rsa_config: RsaConfig, default_polygon: Polygon) -> None:
    """Test different boundary conditions."""
    for boundary in ["soft", "hard", "periodic"]:
        results = run_simulation(rsa_config, seed=SEED, molecules_list=[default_polygon], boundary_condition=boundary)
        assert len(results[0]) == 1


def test_run_simulation_sticking_probability(
    rsa_config: RsaConfig,
    default_polygon: Polygon,
    subtests: pytest.Subtests,
) -> None:
    """Test different sticking probability types."""
    for stck in (0.5, [0.5], np.array([0.5])):
        with subtests.test(f"Sticking type {type(stck).__name__}"):
            results = run_simulation(rsa_config, seed=SEED, molecules_list=[default_polygon], sticking_probability=stck)
            assert len(results[0]) == 1


def test_run_simulation_randomness(
    rsa_config: RsaConfig,
    default_polygon: Polygon,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test the randomness based on datetime seed."""
    fixed_datetime = datetime(2023, 1, 1, 0, 0, 0, 1, tzinfo=UTC)
    monkeypatch.setattr("adsorpy.run_simulation.datetime", fixed_datetime)

    results_1 = run_simulation(rsa_config, include_rejected_flux=True, molecules_list=[default_polygon])

    # Move time forward by 1 second to ensure a different seed.
    monkeypatch.setattr("adsorpy.run_simulation.datetime", fixed_datetime + timedelta(seconds=1))

    results_2 = run_simulation(rsa_config, include_rejected_flux=True, molecules_list=[default_polygon])

    assert results_1[2] != results_2[2], "Seeds should be different."
    assert not np.array_equal(results_1[3], results_2[3]), "The dose timestamps are virtually guaranteed to be unequal."


def test_run_simulation_determinism(rsa_config: RsaConfig, default_polygon: Polygon, subtests: pytest.Subtests) -> None:
    """Test determinism of the pseudorandomness by repeating with the same seed."""
    kwargs = {
        "calculate_gap_size": True,
        "include_rejected_flux": True,
        "molecules_list": [default_polygon],
        "seed": 42,
    }
    results_1 = run_simulation(rsa_config, **kwargs)[:-1]  # pyright: ignore[reportArgumentType]
    results_2 = run_simulation(rsa_config, **kwargs)[:-1]  # pyright: ignore[reportArgumentType]
    comparison_test_names = ("Mol count", "Gap size", "Seed", "Flux/dose", "ASF")
    for comparison_test_name, output_1, output_2 in zip(comparison_test_names, results_1, results_2, strict=True):
        with subtests.test(f"{comparison_test_name} equivalence"):
            assert np.array_equal(output_1, output_2)  # pyright: ignore[reportArgumentType]


@st.composite
def non_degenerate_polygon(
    draw: Callable[[SearchStrategy[list[tuple[float, float]]]], list[tuple[float, float]]],
    min_area: float = 0.01,
) -> Polygon:
    """Generate a non-degenerate polygon with an area greater than min_area."""
    # Generate a list of points ensuring unique coordinates and valid minimum area
    vertices: int = 3
    points = draw(
        st.lists(
            st.tuples(st.floats(-2, 2), st.floats(-2, 2)),
            min_size=vertices,
            max_size=vertices,
            unique_by=lambda x: (round(x[0], 5), round(x[1], 5)),
        ).filter(lambda pts: len(pts) == vertices and Polygon(pts).area > min_area),
    )
    # Create the polygon and ensure it has a valid orientation (clockwise)
    polygon = Polygon(points)
    return orient(polygon)  # Ensure the polygon is oriented correctly


@settings(deadline=None, max_examples=100)
@given(
    site_count=st.integers(1, 20) | st.none(),
    lattice_a=st.floats(0.1, 10) | st.none(),
    boundary_condition=st.sampled_from(["soft", "hard", "periodic"]) | st.none(),
    molecules_list=st.lists(non_degenerate_polygon(min_area=0.01), min_size=1, max_size=4),
    rotation_symmetries=st.lists(st.integers(0, 10), min_size=1, max_size=4) | st.none(),
    reflection_symmetries=st.lists(st.booleans(), min_size=1, max_size=4) | st.none(),
    rotation_counts=st.lists(st.integers(1, 360), min_size=1, max_size=4) | st.none(),
)
def test_run_simulation_property_test(
    site_count: int | None,
    lattice_a: float | None,
    boundary_condition: str | None,
    molecules_list: list[Polygon],
    rotation_symmetries: list[int] | None,
    reflection_symmetries: list[bool] | None,
    rotation_counts: list[int] | None,
) -> None:
    """Test that run_simulation handles random valid inputs correctly.

    In this test, all inputs are varied, and even the molecules are randomly shaped. This is a property test.
    If the length of the lists is not equivalent (or equal to 1), a ValueError test is expected.
    Otherwise, the output is tested.
    """
    rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / "config_test_periodic.json")
    seed = 123123

    num_mols = len(molecules_list)

    if (
        (rotation_symmetries is None or len(rotation_symmetries) in {1, num_mols})
        and (reflection_symmetries is None or len(reflection_symmetries) in {1, num_mols})
        and (rotation_counts is None or len(rotation_counts) in {1, num_mols})
    ):
        results = run_simulation(
            rsa_config,
            molecules_list=molecules_list,
            rotation_symmetries=rotation_symmetries,
            reflection_symmetries=reflection_symmetries,
            rotation_counts=rotation_counts,
            site_count=site_count,
            lattice_a=lattice_a,
            boundary_condition=boundary_condition,
            seed=seed,
        )
        molecule_counters, gap_sizes, seed_out, *_ = results

        assert len(molecule_counters) == len(molecules_list)
        assert all(count >= 0 for count in molecule_counters)
        assert isinstance(gap_sizes, np.ndarray)
        assert not gap_sizes.size or gap_sizes.min()
        assert seed == seed_out
    else:
        with pytest.raises(ValidationError, match="Value error, Input lengths must match"):
            run_simulation(
                rsa_config,
                molecules_list=molecules_list,
                rotation_symmetries=rotation_symmetries,
                reflection_symmetries=reflection_symmetries,
                rotation_counts=rotation_counts,
                site_count=site_count,
                lattice_a=lattice_a,
                boundary_condition=boundary_condition,
            )


class TestCustomGrid:
    """Class to test errors related to custom grid generation."""

    def test_bad_custom_grid(self) -> None:
        """Custom grid raises an error when either x or y (not both) is missing."""
        rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / "config_test_periodic.json")
        with pytest.raises(
            ValueError,
            match=r"A custom grid will only be generated if 'site_x_coords', 'site_y_coords',*",
        ):
            run_simulation(rsa_config=rsa_config, site_x_coords=[1.1])  # pyright: ignore[reportArgumentType]

    def test_bad_xcoords(self) -> None:
        """Raise an error when the x coordinates are negative. Same effect as the y coordinates."""
        rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / "config_test_periodic.json")
        with pytest.raises(ValueError, match=r"Site x coordinates must be positive.*"):
            run_simulation(
                rsa_config=rsa_config,
                site_x_coords=[-1.1],  # pyright: ignore[reportArgumentType]
                site_y_coords=[-2.0, 1.1],  # pyright: ignore[reportArgumentType]
                bounding_x_coord=-10,
                bounding_y_coord=-10,
            )

    def test_good_custom_grid(self) -> None:
        """Custom grid generates correctly without errors."""
        sim: Simulator
        rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / "config_test_periodic.json")
        *_, sim = run_simulation(
            rsa_config=rsa_config,
            seed=SEED,
            lattice_type="custom",
            site_x_coords=0.9 * np.repeat(np.arange(10, dtype=np.float64), 10),
            site_y_coords=0.9 * np.tile(np.arange(10, dtype=np.float64), 10),
            bounding_x_coord=10,
            bounding_y_coord=10,
        )

        overlap_tester(sim)
        gapsize_tester(sim)

    @pytest.mark.parametrize(
        ("x_all", "y_all", "x_bbox", "y_bbox", "lattice_type"),
        [
            ((np.linspace(0, 1)), np.linspace(0, 2), None, None, "square"),
            (None, None, 1.0, 2.0, "custom"),
        ],
        ids=["coords", "bbox"],
    )
    @pytest.mark.parametrize("boundary_condition", ["periodic", "soft"])
    def test_grid_set_xy_max(
        self,
        x_all: DistArray | None,
        y_all: DistArray | None,
        x_bbox: float | None,
        y_bbox: float | None,
        lattice_type: SurfaceStrs,
        boundary_condition: BoundaryConditionStrs,
    ) -> None:
        """Grid sets max x and y without errors."""
        sim: Simulator
        rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / "config_test_periodic.json")
        *_, sim = run_simulation(
            rsa_config=rsa_config,
            seed=SEED,
            boundary_condition=boundary_condition,
        )

        initial_area = sim.surf.area

        sim.surf.lattice_type = lattice_type  # pyright: ignore[reportAttributeAccessIssue]
        sim.surf._set_xy_max(x_all=x_all, y_all=y_all, x_bbox=x_bbox, y_bbox=y_bbox)

        output_area = sim.surf.area

        assert initial_area != output_area, "The area must have changed with the new settings."

    @pytest.mark.parametrize(
        ("x_all", "y_all", "x_bbox", "y_bbox", "lattice_type", "errmsg"),
        [
            ((np.linspace(0, 1)), np.linspace(0, 2), None, None, "custom", "lattice_type cannot be 'custom'"),
            (None, None, 1.0, 2.0, "square", "lattice_type must be 'custom'."),
            (None, None, None, None, "square", "XOR"),
            (np.linspace(0, 1), np.linspace(0, 2), 1.0, 2.0, "square", "XOR"),
            (np.linspace(0, 1), None, None, None, "square", "Invalid argument combination"),
        ],
        ids=["Cannot be custom", "Must be custom", "XOR (neither)", "XOR (all)", "Invalid combination"],
    )
    def test_grid_set_xy_max_bad(
        self,
        x_all: DistArray | None,
        y_all: DistArray | None,
        x_bbox: float | None,
        y_bbox: float | None,
        lattice_type: SurfaceStrs,
        errmsg: str,
    ) -> None:
        """Grid fails to set max x and y with errors."""
        sim: Simulator
        rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / "config_test_periodic.json")
        *_, sim = run_simulation(
            rsa_config=rsa_config,
            seed=SEED,
        )

        sim.surf.lattice_type = lattice_type  # pyright: ignore[reportAttributeAccessIssue]
        with pytest.raises(ValueError, match=errmsg):
            sim.surf._set_xy_max(x_all=x_all, y_all=y_all, x_bbox=x_bbox, y_bbox=y_bbox)


def test_sequential_fluxreject() -> None:
    """Handle flux-based simulation correctly."""
    rsa_config = RsaConfig(Path(__file__).parents[1] / "test_data" / "config_test_periodic.json")
    flux = run_simulation(rsa_config=rsa_config, seed=SEED, simulation_type="sequential", include_rejected_flux=True)[3]
    assert flux is not None  # The flux return value has to exist.
    assert isinstance(flux, tuple)  # It should be a numpy array.
    assert isinstance(flux[0], np.ndarray)
    assert flux[0].size  # The numpy array should not be empty.


def test_select_and_run() -> None:
    """When a bad simulation type/dosing scheme is selected, an error should be raised."""
    bad_simulation_type = "potato"
    flux = True
    with pytest.raises(
        ValueError,
        match=f"Simulation type {bad_simulation_type!r}, rejected_flux = {flux!r} are unsupported.",
    ):
        _select_and_run(None, None, None, bad_simulation_type, flux, None, None)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("target_type", "expected_dtype", "element_strategy"),
    [
        (bool, np.bool_, st.booleans()),
        (np.bool_, np.bool_, st.booleans()),
        (int, np.int64, st.integers(min_value=-(2**63), max_value=2**63 - 1)),
        (np.int_, np.int64, st.integers(min_value=-(2**63), max_value=2**63 - 1)),
        (float, np.float64, st.floats(allow_nan=False)),
        # TypeAdapter list[float] fails on literal NaN/Inf strings in some configs
        (np.float64, np.float64, st.floats(allow_nan=False)),
        (str, np.str_, st.text()),
        (np.str_, np.str_, st.text()),
        (int, np.int64, st.none()),
    ],
)
def test_turn_into_list_properties(
    target_type: type,
    expected_dtype: type,
    element_strategy: SearchStrategy[str | bool | float | None],
) -> None:
    """Dynamically test scalars, lists, and numpy arrays using generated data.

    :param target_type: Type to compare against.
    :param expected_dtype: Dtype to compare assertion against.
    :param element_strategy: Strategy to use for comparing elements.
    """
    # Define nested strategies based on the primitive type
    list_strategy = st.lists(element_strategy, min_size=0, max_size=100)
    ndarray_strategy: SearchStrategy[NDArray[tuple[int], type]] = arrays(
        dtype=expected_dtype,
        shape=st.integers(min_value=0, max_value=100),
    )

    @given(st.one_of(element_strategy, list_strategy, ndarray_strategy))
    def run_property_test(val_or_list_or_array: object) -> None:
        """Run the property test to check whether value/list/array handling works.

        :param val_or_list_or_array: Value, list, or array to test.
        """
        if isinstance(val_or_list_or_array, list | np.ndarray):
            if not len(val_or_list_or_array):
                with pytest.raises(ValueError, match=r"List is not allowed to be empty."):
                    _turn_into_list(val_or_list_or_array, target_type)  # pyright: ignore[reportCallIssue]
            elif val_or_list_or_array[0] is None:
                with pytest.raises(ValidationError):
                    _turn_into_list(val_or_list_or_array, target_type)  # pyright: ignore[reportCallIssue]

        elif val_or_list_or_array is None:
            with pytest.raises(
                TypeError,
                match=r"The target_type does not match the scalar or value within the list/array.",
            ):
                _turn_into_list(val_or_list_or_array, target_type)  # pyright: ignore[reportCallIssue]

        else:
            result = _turn_into_list(val_or_list_or_array, target_type)  # pyright: ignore[reportCallIssue]

            assert isinstance(result, np.ndarray)
            assert result.dtype.type is expected_dtype

            # Verify the length matches the structural input depth
            if isinstance(val_or_list_or_array, (list, np.ndarray)):
                assert len(result) == len(val_or_list_or_array)
            else:
                assert len(result) == 1

    run_property_test()


def test_type_error_on_mismatched_scalar() -> None:
    """Property testing isn't ideal for checking a specific fallback error text; use direct assertion."""
    with pytest.raises(TypeError, match="The target_type does not match the scalar"):
        _turn_into_list("string_value", int)  # pyright: ignore[reportCallIssue]


def test_unsupported_target_type() -> None:
    """Test whether unsupported target_type raises an error."""
    with pytest.raises(TypeError, match="Unsupported target type"):
        _turn_into_list({"a": 1}, dict)  # pyright: ignore[reportCallIssue]


def test_codosing_requires_dosing_distribution() -> None:
    """Test codosing without dosing_distribution."""
    with pytest.raises(ValidationError, match="'dosing_scheme' is required"):
        MoleculeInputValidator(
            molecules_list=[Polygon([(0, 0), (1, 0), (0, 1)])],
            rotation_symmetries=[1],
            reflection_symmetries=[False],
            rotation_counts=[1],
            virtual_buffers=[0.0],
            simulation_type="codosing",
            dosing_distribution=None,
        )


def test_rejects_multidimensional_array() -> None:
    """Test field passed as a 2D numpy array when 1D is required."""
    with pytest.raises(
        ValidationError,
        match=re.escape("Value error, Invalid shape! expected shape (<class 'int'>,), got shape (2, 1)"),
    ):
        MoleculeInputValidator(
            molecules_list=[Polygon([(0, 0), (1, 0), (0, 1)])],
            rotation_symmetries=np.array([[1], [2]]),
            reflection_symmetries=[False],
            rotation_counts=[1],
            virtual_buffers=[0.0],
            simulation_type="sequential",
        )
