# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Embed a CycloneDX JSF ES256 signature into a CycloneDX JSON SBOM."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import TypeAlias

import rfc8785
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

JsonValue: TypeAlias = dict[str, "JsonValue"] | list["JsonValue"] | str | int | float | bool | None

def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def sign_sbom(sbom_path: Path, pem_key: str) -> None:
    """Canonicalise the SBOM JSON and attach an ES256 JSF signature object."""
    loaded_key = serialization.load_pem_private_key(pem_key.strip().encode("utf-8"), password=None)
    if not isinstance(loaded_key, ec.EllipticCurvePrivateKey):
        msg = "SBOM_SIGNING_PRIVATE_KEY must be an EC (P-256) private key."
        raise TypeError(msg)

    pub_nums = loaded_key.public_key().public_numbers()

    sbom: dict[str, JsonValue] = json.loads(sbom_path.read_text(encoding="utf-8"))
    sbom.pop("signature", None)

    canonical_bytes: bytes = rfc8785.dumps(sbom)
    der_sig = loaded_key.sign(canonical_bytes, ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")

    sbom["signature"] = {
        "algorithm": "ES256",
        "publicKey": {
            "kty": "EC",
            "crv": "P-256",
            "x": _b64url(pub_nums.x.to_bytes(32, "big")),
            "y": _b64url(pub_nums.y.to_bytes(32, "big")),
        },
        "value": _b64url(raw_sig),
    }

    sbom_path.write_text(json.dumps(sbom, indent=2), encoding="utf-8")


def main() -> int:
    """Parse CLI arguments, load key from environment, and sign the SBOM."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sbom", type=Path, required=True, help="Path to sbom.cdx.json.")
    parser.add_argument(
        "--key-env",
        default="SBOM_SIGNING_PRIVATE_KEY",
        help="Environment variable holding the PEM-encoded P-256 private key.",
    )
    args = parser.parse_args()

    pem_key = os.environ.get(args.key_env, "").strip()
    if not pem_key:
        print(f"Error: Environment variable {args.key_env} is missing or empty.", file=sys.stderr)
        return 1

    sign_sbom(args.sbom, pem_key)
    print(f"Embedded CycloneDX JSF ES256 signature block into {args.sbom}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
