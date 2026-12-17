# Asset configuration layout

- `satellites/`: standalone satellite geometry variants. Each file declares a
  physical `family_id`, a `variant_id`, and independent `can_be_grasped` /
  `can_host_manipulator` capabilities. A graspable variant owns `grasp_sites`;
  a carrier variant owns `mount_site`. The initial migration marks every
  existing variant as dual-use except families that have since been split by
  role.
- `manipulators/`: standalone arm mechanics, controls, PID, reference poses,
  TCP, and arm-mounted cameras.
- `satellite_manipulators/`: assembled URDFs and assembly-specific overrides.
- `_profiles/`: reusable YAML defaults loaded through `extends`; profile files
  are not registered as assets.

Combination files identify their physical components with `components`; the
satellite component is named `carrier` (legacy `satellite` remains readable).
The
registry resolves those IDs across the subdirectories and copies the
manipulator-owned configuration into the assembled asset. Values written in a
combination file override the component values recursively, which is useful for
combined-URDF link names such as the satellite-root base-camera mount.

`extends` is generic YAML default inheritance. It is separate from physical
component composition and should only be used when two configs intentionally
share the same defaults.

Most IDs serve as both family and variant IDs. The `station` family is split
into `station_target` and `station_carrier`; only the carrier has arm-pair
files, and only the target is eligible for target selection. When another
physical satellite needs different geometry by role, add two variants with a
shared `family_id`, then point pair files only at the carrier variant.

To change an existing variant without editing three registries by hand, run a
dry-run and then apply it:

```bash
python scripts/assets/set_satellite_capabilities.py \
  --satellite gps --can-host-manipulator false
python scripts/assets/set_satellite_capabilities.py \
  --satellite gps --can-host-manipulator false --apply
```

Disabling a role preserves its old grasp/mount metadata and derived pair files,
but role-aware scene selection, composition and mount maintenance reject their
use. This makes the switch reversible while variants are classified.
