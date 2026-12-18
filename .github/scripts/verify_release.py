# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Verify wheel RECORD hashes, PEP 770 SBOM presence, and package version against Git tag."""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

from installer.sources import WheelFile
from packaging.version import Version


def normalize_tag(raw_tag: str) -> Version:
    """Convert a Git release tag (e.g. v1.4.1-alpha.9+meta) into a PEP 440 Version."""
    clean = re.sub(r"^v", "", raw_tag.strip())
    clean = clean.replace("-alpha.", "a").replace("-beta.", "b").replace("-rc.", "rc")
    clean = re.sub(r"\+.*$", "", clean)
    return Version(clean)


def verify_wheels(dist_dir: Path, *, require_sbom: bool) -> None:
    """Validate RECORD integrity and optional PEP 770 SBOM inclusion for all wheels."""
    wheels = sorted(dist_dir.glob("*.whl"))
    if not wheels:
        msg = f"No .whl files found in {dist_dir}"
        raise FileNotFoundError(msg)

    for whl in wheels:
        with WheelFile.open(whl) as source:
            source.validate_record()

        if require_sbom:
            with zipfile.ZipFile(whl) as zf:
                sbom_entries = [n for n in zf.namelist() if n.endswith(".dist-info/sboms/sbom.cdx.json")]
                if not sbom_entries:
                    msg = f"Missing PEP 770 SBOM (.dist-info/sboms/sbom.cdx.json) in {whl.name}"
                    raise RuntimeError(msg)

        print(f"Verified RECORD and packaging integrity: {whl.name}")


def verify_version(raw_tag: str) -> None:
    """Verify that installed adsorpy.__version__ matches the expected release tag."""
    import adsorpy  # noqa: PLC0415

    expected = normalize_tag(raw_tag)
    actual_raw: str = adsorpy.__version__
    actual = Version(re.sub(r"\+.*$", "", actual_raw))

    if actual != expected:
        msg = f"Version mismatch: installed={actual} (raw: {actual_raw}), tag={expected} (raw: {raw_tag})"
        raise RuntimeError(msg)

    print(f"Verified package version {actual_raw} matches tag {raw_tag}")


def main() -> int:
    """Parse CLI arguments and run release verification checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"), help="Directory containing built wheels.")
    parser.add_argument("--tag", required=True, help="Git release tag (e.g. v1.4.1-alpha.9).")
    parser.add_argument(
        "--require-sbom",
        action="store_true",
        help="Fail if .dist-info/sboms/sbom.cdx.json is not present inside every wheel.",
    )
    parser.add_argument(
        "--skip-version-check",
        action="store_true",
        help="Skip importing adsorpy to verify __version__.",
    )
    args = parser.parse_args()

    verify_wheels(args.dist_dir, require_sbom=args.require_sbom)
    if not args.skip_version_check:
        verify_version(args.tag)

    return 0


if __name__ == "__main__":
    sys.exit(main())
