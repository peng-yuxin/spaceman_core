"""Add role-aware satellite metadata without renaming existing asset IDs.

The migration is intentionally compatibility-preserving: every existing
satellite ID initially represents a shared geometry variant that can both host
a manipulator and be grasped. Pair IDs and URDF paths remain unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
ROLE_BLOCK_TEMPLATE = (
    "family_id: {asset_id}\n"
    "variant_id: {asset_id}\n"
    "capabilities:\n"
    "  can_be_grasped: true\n"
    "  can_host_manipulator: true\n"
)


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def _migrate_satellite_yaml(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    asset_id = str(raw["id"])
    role_keys = {"family_id", "variant_id", "capabilities"}
    present = role_keys.intersection(raw)
    if present:
        if present != role_keys:
            raise ValueError(f"Partially migrated satellite role metadata: {path}")
    lines = text.splitlines(keepends=True)
    if not present:
        kind_index = next(
            index
            for index, line in enumerate(lines)
            if line.rstrip() == "kind: satellite"
        )
        lines.insert(
            kind_index + 1,
            ROLE_BLOCK_TEMPLATE.format(asset_id=asset_id),
        )
    lines = [
        line.replace("    satellite:", "    variant:", 1)
        if line.startswith("    satellite:")
        else line
        for line in lines
    ]
    migrated = "".join(lines)
    yaml.safe_load(migrated)
    return migrated


def _migrate_pair_yaml(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    in_components = False
    changed = False
    for index, line in enumerate(lines):
        if line.rstrip() == "components:":
            in_components = True
            continue
        if in_components and line and not line[0].isspace():
            in_components = False
        if in_components and line.startswith("  satellite:"):
            lines[index] = line.replace("  satellite:", "  carrier:", 1)
            changed = True
        elif line.startswith("    satellite:"):
            lines[index] = line.replace("    satellite:", "    carrier:", 1)
            changed = True
    migrated = "".join(lines)
    raw = yaml.safe_load(migrated)
    components = raw.get("components", {})
    if components and "carrier" not in components:
        raise ValueError(f"Pair has no canonical carrier component: {path}")
    return migrated if changed else path.read_text(encoding="utf-8")


def build_migration(root: Path) -> dict[Path, str]:
    root = root.resolve()
    config_root = root / "src/configs/assets"
    library = root / "src/assets/registered_library"
    updates: dict[Path, str] = {}

    for path in sorted((config_root / "satellites").glob("*.yaml")):
        updates[path] = _migrate_satellite_yaml(path)

    for path in sorted((config_root / "satellite_manipulators").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw.get("components"):
            updates[path] = _migrate_pair_yaml(path)

    registry_path = library / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry["schema_version"] = max(int(registry.get("schema_version", 1)), 3)
    for satellite in registry["satellites"]:
        asset_id = satellite["satellite_id"]
        satellite.setdefault("family_id", asset_id)
        satellite.setdefault("variant_id", asset_id)
        satellite.setdefault(
            "capabilities",
            {"can_be_grasped": True, "can_host_manipulator": True},
        )
    for pair in registry["pairs"]:
        pair.setdefault("carrier_variant_id", pair["satellite_id"])
    updates[registry_path] = _json_text(registry)

    catalog_path = library / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog["schema_version"] = max(int(catalog.get("schema_version", 1)), 2)
    for asset_id, satellite in catalog["satellites"].items():
        satellite.setdefault("family_id", asset_id)
        satellite.setdefault("variant_id", asset_id)
        satellite.setdefault(
            "capabilities",
            {"can_be_grasped": True, "can_host_manipulator": True},
        )
    for pair in catalog["pairs"].values():
        pair.setdefault("carrier_variant", pair["satellite"])
    updates[catalog_path] = _json_text(catalog)
    return updates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    updates = build_migration(args.root)
    changed = {
        path: text
        for path, text in updates.items()
        if path.read_text(encoding="utf-8") != text
    }
    if args.apply:
        for path, text in changed.items():
            path.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "applied" if args.apply else "dry_run",
                "changed_files": len(changed),
                "satellite_default": {
                    "can_be_grasped": True,
                    "can_host_manipulator": True,
                },
                "renamed_asset_ids": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
