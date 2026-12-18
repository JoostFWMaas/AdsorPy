# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Convert Sigstore JSON bundles into PEP 740 PyPI attestation files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pypi_attestations import Attestation
from sigstore.models import Bundle


def convert_bundle(artifact_path: Path, bundle_path: Path, output_dir: Path) -> Path:
    """Convert a single-subject Sigstore bundle into a PEP 740 attestation."""
    if not artifact_path.is_file():
        msg = f"Distribution artifact not found: {artifact_path}"
        raise FileNotFoundError(msg)
    if not bundle_path.is_file():
        msg = f"Sigstore bundle not found: {bundle_path}"
        raise FileNotFoundError(msg)

    bundle = Bundle.from_json(bundle_path.read_text(encoding="utf-8"))
    attestation = Attestation.from_bundle(bundle)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{artifact_path.name}.slsa.attestation"
    out_file.write_text(attestation.model_dump_json(), encoding="utf-8")
    return out_file


def main() -> int:
    """Parse CLI arguments and convert all provided artifact/bundle pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("attestations"),
        help="Directory where .slsa.attestation files will be written.",
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        metavar=("ARTIFACT_PATH", "BUNDLE_PATH"),
        required=True,
        help="Pair of distribution file path and Sigstore bundle path. May be repeated.",
    )
    args = parser.parse_args()

    for artifact_str, bundle_str in args.pair:
        out_path = convert_bundle(Path(artifact_str), Path(bundle_str), args.output_dir)
        print(f"Converted PEP 740 SLSA attestation: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
