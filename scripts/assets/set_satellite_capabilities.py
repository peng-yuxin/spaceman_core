"""Synchronize one satellite variant's target/carrier capability switches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[2]


def _boolean(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise argparse.ArgumentTypeError("expected true or false")
    return normalized == "true"


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def _replace_yaml_switch(text: str, key: str, value: bool) -> str:
    replacement = f"  {key}: {'true' if value else 'false'}"
    pattern = rf"(?m)^  {re.escape(key)}: (?:true|false)$"
    migrated, count = re.subn(pattern, replacement, text)
    if count != 1:
        raise ValueError(f"Expected exactly one capabilities.{key} entry")
    return migrated


def build_updates(
    root: Path,
    satellite_id: str,
    *,
    can_be_grasped: bool | None,
    can_host_manipulator: bool | None,
) -> tuple[dict[Path, str], dict[str, bool]]:
    root = root.resolve()
    yaml_path = root / "src/configs/assets/satellites" / f"{satellite_id}.yaml"
    registry_path = root / "src/assets/registered_library/registry.json"
    catalog_path = root / "src/assets/registered_library/catalog.json"
    if not yaml_path.is_file():
        raise ValueError(f"Unknown registered satellite variant: {satellite_id}")

    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_raw = yaml.safe_load(yaml_text)
    capabilities = dict(yaml_raw.get("capabilities", {}))
    requested = {
        "can_be_grasped": can_be_grasped,
        "can_host_manipulator": can_host_manipulator,
    }
    for key, value in requested.items():
        if value is not None:
            capabilities[key] = value
            yaml_text = _replace_yaml_switch(yaml_text, key, value)

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry_row = next(
        (
            row
            for row in registry["satellites"]
            if row["variant_id"] == satellite_id
        ),
        None,
    )
    if registry_row is not None:
        registry_row["capabilities"] = dict(capabilities)

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if satellite_id in catalog["satellites"]:
        catalog["satellites"][satellite_id]["capabilities"] = dict(capabilities)

    updates = {yaml_path: yaml_text}
    if registry_row is not None:
        updates[registry_path] = _json_text(registry)
    if satellite_id in catalog["satellites"]:
        updates[catalog_path] = _json_text(catalog)
    return updates, capabilities


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--satellite", required=True)
    parser.add_argument("--can-be-grasped", type=_boolean)
    parser.add_argument("--can-host-manipulator", type=_boolean)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.can_be_grasped is None and args.can_host_manipulator is None:
        parser.error("set at least one capability")
    updates, capabilities = build_updates(
        args.root,
        args.satellite,
        can_be_grasped=args.can_be_grasped,
        can_host_manipulator=args.can_host_manipulator,
    )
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
                "satellite": args.satellite,
                "capabilities": capabilities,
                "changed_files": len(changed),
                "stale_pair_files_preserved": not capabilities[
                    "can_host_manipulator"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
