# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Enrich a CycloneDX SBOM with sdist hashes, PyPI source URIs, and valid license refs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import TypeAlias
from urllib.parse import urlparse

JsonValue: TypeAlias = dict[str, "JsonValue"] | list["JsonValue"] | str | int | float | bool | None

PYPI_BASE = "https://pypi.org"

VCS_HOSTS: tuple[str, ...] = (
    "github.com",
    "gitlab.com",
    "bitbucket.org",
    "codeberg.org",
    "launchpad.net",
    "git.sr.ht",
    "hg.sr.ht",
    "sourceforge.net",
    "dev.azure.com",
    "visualstudio.com",
)


def is_vcs_url(url: str) -> bool:
    """Return True if the URL points to a known HTTPS version control host."""
    if not url.startswith("https://"):
        return False
    host = (urlparse(url).hostname or "").lower()
    return any(host == vcs or host.endswith(f".{vcs}") for vcs in VCS_HOSTS)


def resolve_source_ref(name: str, version: str | None, repo_url: str) -> dict[str, str] | None:  # NOQA: PLR0911
    """Resolve a VCS or source-distribution externalReference from PyPI metadata."""
    if name.lower() == "adsorpy":
        return {"type": "vcs", "url": repo_url}

    url = f"{PYPI_BASE}/pypi/{name}/{version}/json" if version else f"{PYPI_BASE}/pypi/{name}/json"
    req = urllib.request.Request(url, headers={"User-Agent": "adsorpy-sbom-enricher"})  # noqa: S310

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310
            loaded: object = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: Could not resolve source URI for {name}=={version}: {exc}")
        return None

    if not isinstance(loaded, dict):
        return None
    data: dict[str, JsonValue] = loaded

    info_raw = data.get("info")
    info: dict[str, JsonValue] = info_raw if isinstance(info_raw, dict) else {}

    proj_raw = info.get("project_urls")
    proj_urls: dict[str, str] = {}
    if isinstance(proj_raw, dict):
        proj_urls = {k.lower(): v.strip() for k, v in proj_raw.items() if isinstance(v, str) and v.strip()}

    for key in ("source", "source code", "repository", "code", "github", "gitlab", "homepage"):
        candidate = proj_urls.get(key, "")
        if candidate.startswith(("https://", "git+")):
            return {"type": "vcs", "url": candidate}

    home_raw = info.get("home_page")
    home = home_raw.strip() if isinstance(home_raw, str) else ""
    if is_vcs_url(home):
        return {"type": "vcs", "url": home}

    urls_raw = data.get("urls")
    if isinstance(urls_raw, list):
        for file_info in urls_raw:
            if not isinstance(file_info, dict):
                continue
            sdist_raw = file_info.get("url")
            sdist_url = sdist_raw.strip() if isinstance(sdist_raw, str) else ""
            if file_info.get("packagetype") == "sdist" and sdist_url.startswith("https://"):
                return {"type": "source-distribution", "url": sdist_url}

    return None


def enrich_sbom(sbom_path: Path, sdist_path: Path, repo_url: str) -> None:
    """Mutate and write the enriched CycloneDX SBOM in place."""
    sdist_hash = hashlib.sha256(sdist_path.read_bytes()).hexdigest()
    hash_entry: list[JsonValue] = [{"alg": "SHA-256", "content": sdist_hash}]

    loaded: object = json.loads(sbom_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        msg = f"Expected JSON object in {sbom_path}"
        raise TypeError(msg)
    sbom: dict[str, JsonValue] = loaded

    metadata = sbom.setdefault("metadata", {})
    if isinstance(metadata, dict):
        root_comp = metadata.setdefault("component", {})
        if isinstance(root_comp, dict):
            root_comp["hashes"] = hash_entry
            root_refs = root_comp.setdefault("externalReferences", [])
            if isinstance(root_refs, list) and not any(
                isinstance(r, dict) and r.get("type") in ("vcs", "source-distribution") for r in root_refs
            ):
                root_refs.append({"type": "vcs", "url": repo_url})

    components = sbom.get("components")
    if not isinstance(components, list):
        sbom_path.write_text(json.dumps(sbom, indent=2), encoding="utf-8")
        return

    for comp in components:
        if not isinstance(comp, dict):
            continue
        name_raw = comp.get("name")
        name = name_raw if isinstance(name_raw, str) else ""
        ver_raw = comp.get("version")
        version = ver_raw if isinstance(ver_raw, str) else None

        if name.lower() == "adsorpy":
            comp["hashes"] = hash_entry

        mfg = comp.setdefault("manufacturer", {})
        if isinstance(mfg, dict):
            contacts = mfg.get("contact")
            has_email = isinstance(contacts, list) and any(
                isinstance(c, dict) and bool(c.get("email")) for c in contacts
            )
            if not has_email and not mfg.get("url"):
                mfg.setdefault("name", f"{name} Maintainers")
                mfg["url"] = [f"{PYPI_BASE}/project/{name}/"]

        ext_refs = comp.setdefault("externalReferences", [])
        if isinstance(ext_refs, list):
            has_source = any(
                isinstance(r, dict) and r.get("type") in ("vcs", "source-distribution") for r in ext_refs
            )
            if not has_source and name:
                ref = resolve_source_ref(name, version, repo_url)
                if ref is not None:
                    ext_refs.append({"type": ref["type"], "url": ref["url"]})

        licenses = comp.get("licenses")
        if isinstance(licenses, list):
            for lic in licenses:
                if not isinstance(lic, dict):
                    continue
                l_obj = lic.get("license")
                if isinstance(l_obj, dict) and l_obj.get("id") in ("non-standard", "PSFL", "BSD License"):
                    sanitized = re.sub(r"[^A-Za-z0-9.-]", "-", str(l_obj.pop("id")))
                    l_obj["name"] = f"LicenseRef-{sanitized}"

    sbom_path.write_text(json.dumps(sbom, indent=2), encoding="utf-8")


def main() -> int:
    """Parse CLI arguments and enrich the target SBOM."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sbom", type=Path, required=True, help="Path to sbom.cdx.json.")
    parser.add_argument("--sdist", type=Path, required=True, help="Path to built .tar.gz sdist.")
    parser.add_argument("--repo-url", required=True, help="Canonical repository URL for the root component.")
    args = parser.parse_args()

    enrich_sbom(args.sbom, args.sdist, args.repo_url)
    print(f"Enriched SBOM: {args.sbom}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
