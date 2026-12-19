# Change Log
All important changes to ``adsorpy`` will be documented in this file.

This format is based on [Keep a Changelog](http://keepachangelog.com/). This project adheres to [Semantic Versioning](http://semver.org/).

## [unreleased]
### Added
### Changed
### Fixed
### Removed

## 1.4.1 - 2026-12-18
### Added
- Virtual buffers: molecules can now be larger/smaller until they are placed. After that, their size will be regular again.
Example use: place molecules in the best positions first, then place molecules with a tiny overlap. TODO: compute fraction of covered area such that double covered area is not counted doubly.
### Changed
- The SLSA provenance is now proper, the build job is now its own reusable workflow, and the Python helper scripts are split into their own folder while being subject to strict linting as well.
### Fixed
### Removed

## 1.4.0 - 2026-12-09
### Added
- SLSA provenance for PyPI upload.
### Changed
- Bump minor version because the change introduced in 1.3.6 was large enough to warrant it.
- SHA versions of CI action runners are no longer pinned in yml, but are stored in `actions.lock`. The project now requires this lock file.
### Fixed
### Removed

## 1.3.6 - 2026-12-04
### Added
- Add Schrödinger interface to turn parallelogram surfaces into rectangular surfaces, preserving relative coordinates of sites.
- Add CIF parser. Custom surfaces are now supported when loaded as CIF file.
### Changed
### Fixed
### Removed

## 1.3.5 - 2026-11-25
### Added
### Changed
- Change dependencies of `test`, `lint`, `docs`, to be handled as dependency groups instead of optional dependencies.
### Fixed
### Removed
- Drop support for Python 3.10 because of vulnerabilities in outdated matplotlib versions.

## 1.3.4 - 2026-10-04
### Added
- Sbomify attestation upload (signing and provenance).
### Changed
### Fixed
### Removed

## 1.3.3 - 2026-09-29
### Added
### Changed
### Fixed
- Fixed bloat of wheels. All wheels contained the ``.c`` file and the compiled files of all previous Python versions.
### Removed
- Wheels for pyodine (they would not have worked, Pyside6 has no pyodine support).

## 1.3.2 - 2026-09-25
### Added
- Add angstrom (Å) scale indicator to gap size distribution plot of GUI.
- Add tests to ``molecule_lib.py``. More detailed tests to be added later.
### Changed
- Molecule footprints are now shown automatically in the GUI (if valid).
- Make ``rsa_config.py`` safe with ``Pydantic`` and add tests.
### Fixed
- Rotation, reflection, and counts are now shown correctly when looking at added molecules in GUI.
- Make ``mypy`` function correctly (more strictly) by fixing the ``pyproject.toml``.
### Removed
- Remove show molecule button from GUI. Molecule is now shown automatically when valid.

## 1.3.1 - 2026-08-22
### Added
### Changed
- Switch from ``numba`` to ``cython`` to make a GUI executable easier in the future. This changed the wheels significantly. Please open a ticket if this causes issues for you, and indicate which OS, architecture, and Python version you are using.
### Fixed
- Fix orientation of xz plot of the molecule orientation widget.
### Removed
- Add molecule button without functionality. Another add molecule button was already in use.

## 1.3.0 - 2026-08-12
### Added
- Add ``adsorpy.gui`` as a visual layer on top of the ``adsorpy.run_simulation.run_simulation`` function using ``PySide6``.
- Add custom ``SVG`` generation script to store saturated RSA plot data with template shapes and rotation/translation/reflection references. Significant improvement in plot speed, plots no longer appear to crash the visualiser.
- Add Pyside6 function for molecule footprint generation. The new GUI is significantly faster than the interactive ``matplotlib`` implementation.
### Changed
- Change ``VdW_Radii.csv`` into ``vdw_radii.json`` with stricter pydantic checking.
- Change function signature of ``molecule_lib.discorectangle``: first argument was ``list[float, float]`` for radius and distance, is now 2 arguments of radius and distance.
- Change from native Python types to Pydantic types where applicable. All molecule generation functions now take Pydantic types as input to ensure validity, e.g., radius has to be a positive float. Validity is checked when the function is called.
### Fixed
- Fix broken HTML colour code for Pd. Leading 00 was missing.
- Fix bug that rarely triggered: if a smaller molecule was placed close to the edge with periodic boundary conditions, a larger molecule could overlap with it from the other side of the periodic boundary. The molecule did not register as close to the boundary. This has been amended: closeness to the boundary is now registered as the sum of the circumradius of the molecule itself and the circumradius of the largest molecule in the simulation.
### Removed

## 1.2.2 - 2026-05-22
### Added
- Add attestation to PyPI.
- Add ``.xyz`` input validation
- Add tests with fuzzer for input validation.
- Add SBOM to PyPI CI.
- Add uv to CI.
### Changed
- Change ``typing.py`` to ``types.py`` to prevent name clash.
### Fixed
- Tighten permissions for CI
### Removed
- Remove explicit token minting in PyPI CI. This is now implicit.
- Remove pip upgrading from CI. Runners are up to date.
- Remove unnecessary info from the `.tar.gz` file.

## 1.2.1 - 2026-05-08
### Added
- Add ``tach`` for internal dependency sanitation.
- Add ``slotscheck`` to ensure correct use of slots in dataclasses.
- Add ``pydantic`` to ensure correctness of ``config.json``.
- Add intersphinx mapping for ``pydantic``, ``shapely``, ``numba``, ``matplotlib``, and ``rtree``.
### Changed
- Change lint checking version of Python from 3.13 to 3.14.
### Fixed
- Reduce the complexity of the ``tests-ci.yml`` and ``tox.toml``.
### Removed

## 1.2.0 - 2026-05-06
### Added
- Add ``pyright`` linting in strict mode.
- Add ``typing.py``.
### Changed
- Move all ``TypeAlias`` to the new ``typing.py``.
### Fixed
- Fix flux: was an ``np.ndarray``, is now a tuple of arrays. Beware: this changes the type of that return value of ``run_simulation()``.
### Removed

## 1.1.5 - 2026-05-04
### Added
- Installation can now use ``[test]``, ``[lint]``, and ``[docs]`` as optional dependencies.
- Add final ``ci-success`` step to the ``tests-ci.yml``.
- Add ``dependabot.yml`` with permission for minor/patch update pull requests.
- Add ``CODE_OF_CONDUCT.md``.
- Add ``CONTRIBUTING.md``.
- Add ``SECURITY.md``.
### Changed
- Change ``test-ci.yml`` order: first on pull_requests, then push. Change push filter from paths to paths-ignore. Now ignores all ``.md`` files and everything in docs. Tests run whenever anything else is changed. Also puts ``main`` on ignore for push. Direct pushing to ``main`` is not allowed, and not ignoring ``main`` would result in duplicate tests.
- Lower ``test_gapsize_analysis()`` in ``rsa_test.py`` to 100.
- Change parametrised tests in ``rsa_tests.py`` to improve readability of code and test results.
- Move from ``tox.ini`` to ``tox.toml``.
### Fixed
- Fix potential vulnerabilities in the CI by reducing the scope of permissions.
- All tests are now ``mypy`` and ``ruff`` compliant.
- Fix the link to the adsorpy image. The image can now be seen on PyPI.
### Removed
- ``requirements.txt``
- ``requirements_dev.txt``
- ``requirements_lint.txt``
- ``requirements_docs.txt``

## 1.1.4 - 2026-04-28
### Added
### Changed
### Fixed
- Fix default symmetry settings: no reflection symmetry, no rotation symmetry.
### Removed

## 1.1.3 - 2026-04-28
### Added
- Add ``__version__``, ``__name__``, ``__author__``, and ``__author_email__`` to ``__init__.py``.
### Changed
### Fixed
- Update ``pyproject.toml`` to have the appropriate keywords and classifiers. The project does not show up on the PyPI index but can be installed from it.
### Removed

## 1.1.2 - 2026-04-27
### Added
### Changed
### Fixed
- Turn relative imports into absolute imports to make the package pip-installable.
- Fix the type hints that broke as a result of this.
### Removed

## 1.1.1 - 2026-04-27
### Added
### Changed
- Update dependency versions.
### Fixed
- Fix ``pyproject.toml``: ``"AdsorPy" = ["py.typed"]`` (from ``rsa-mc``, the old internal project name.)
### Removed

## 1.1.0 - 2026-04-24

### Added
- Add the ``Simulator`` class as 6th return value of ``run_simulation()``.
- Add overlap and gap size subtests to the dosing scheme tests of ``run_simulation_test``.
### Changed
- Update CI action/deploy-pages to v5. Update CI action/upload-artifact to v7.
- Move overlap and gap size test for alt simulation to subtests.
### Fixed
### Removed


## 1.0.2 - 2026-04-23

### Added

### Changed
- Update CI actions to move from ``node.js`` 20 to 24.

### Fixed

### Removed
- Remove unnecessary type casts.

## 1.0.1 - 2026-04-23

### Added
- Implement subtests for the test_run_alt (a test for the RSA simulator on an alternative seed).
- Add a determinism test to show identical outcome for identical seeds.
- In ``tool.ruff.lint``: use ``future-annotations = true``, this correctly checks ``__future__`` annotation.
### Changed
- Update version dependencies.
- Strengthen seed comparison test.
- Vectorise (remove a for-loop) from overlap test.

### Fixed

### Removed

## 1.0.0 - 2025-11-29
- Full release
