"""Rebuild a registered satellite's derived files after geometry/mount edits.

Dry-run by default. Use a disposable checkout and inspect the diff before --apply.
No simulator, network, training or collision-validation claim is involved.
"""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml
from compose_satellite_arm import compose_satellite_arm

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def matrix(origin):
    t = np.eye(4)
    if origin is not None:
        t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        t[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
    return t


def bounds(path):
    """Exact zero-joint visual bounds for this library's binary STL/box URDFs."""
    tree = ET.parse(path).getroot()
    joints = list(tree.findall('joint'))
    roots = {x.get('name') for x in tree.findall('link')} - {x.find('child').get('link') for x in joints}
    if len(roots) != 1:
        raise ValueError('URDF must have exactly one root')
    frames = {roots.pop(): np.eye(4)}
    while joints:
        old = len(joints)
        for j in joints[:]:
            parent = j.find('parent').get('link')
            if parent in frames:
                frames[j.find('child').get('link')] = frames[parent] @ matrix(j.find('origin'))
                joints.remove(j)
        if len(joints) == old:
            raise ValueError('Disconnected or cyclic URDF')
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for link in tree.findall('link'):
        for visual in link.findall('visual'):
            geom = visual.find('geometry'); mesh = geom.find('mesh'); box = geom.find('box')
            if mesh is not None:
                f = (path.parent / mesh.get('filename')).resolve()
                with f.open('rb') as stream:
                    header = stream.read(84)
                count = int.from_bytes(header[80:84], 'little')
                if f.stat().st_size != 84 + count * 50:
                    raise ValueError(f'Expected binary STL, convert new geometry first: {f}')
                data = np.memmap(f, dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]), mode='r', offset=84, shape=(count,))
                scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                t = frames[link.get('name')] @ matrix(visual.find('origin'))
                for start in range(0, count, 100000):
                    points = np.asarray(data['v'][start:start+100000], dtype=float).reshape(-1,3) * scale
                    points = points @ t[:3,:3].T + t[:3,3]
                    lo = np.minimum(lo, points.min(0)); hi = np.maximum(hi, points.max(0))
                del data
            elif box is not None:
                import itertools
                size = np.fromstring(box.get('size'), sep=' ')
                points = np.array(list(itertools.product([-.5,.5], repeat=3))) * size
                t = frames[link.get('name')] @ matrix(visual.find('origin'))
                points = points @ t[:3,:3].T + t[:3,3]
                lo = np.minimum(lo, points.min(0)); hi = np.maximum(hi, points.max(0))
            else:
                raise ValueError('New visual primitive unsupported; add explicit bounds support')
    if not np.isfinite([lo, hi]).all():
        raise ValueError('No finite visual geometry')
    return [lo.tolist(), hi.tolist()]


def _scale_vector_attribute(element, attribute, factor, default=None):
    value = element.get(attribute, default)
    if value is None:
        return
    vector = np.fromstring(value, sep=' ')
    if vector.size != 3 or not np.isfinite(vector).all():
        raise ValueError(f'Expected three finite values in {element.tag}.{attribute}')
    element.set(attribute, ' '.join(map(str, vector * factor)))


def scale_root_geometry(tree, factor):
    """Uniformly scale the satellite body while leaving mount hardware unscaled."""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Geometry scale must be positive and finite')
    joints = list(tree.findall('joint'))
    child_links = {joint.find('child').get('link') for joint in joints}
    roots = [link for link in tree.findall('link') if link.get('name') not in child_links]
    if len(roots) != 1:
        raise ValueError('URDF must have exactly one root link')
    root = roots[0]
    for container in [*root.findall('visual'), *root.findall('collision')]:
        origin = container.find('origin')
        if origin is not None:
            _scale_vector_attribute(origin, 'xyz', factor, '0 0 0')
        geometry = container.find('geometry')
        mesh = geometry.find('mesh') if geometry is not None else None
        box = geometry.find('box') if geometry is not None else None
        if mesh is not None:
            _scale_vector_attribute(mesh, 'scale', factor, '1 1 1')
        elif box is not None:
            _scale_vector_attribute(box, 'size', factor)
        else:
            raise ValueError('Root geometry must be a mesh or box')
    inertial = root.find('inertial')
    if inertial is not None and inertial.find('origin') is not None:
        _scale_vector_attribute(inertial.find('origin'), 'xyz', factor, '0 0 0')
    return root.get('name')


def _scale_grasp_sites(sites, factor, root_link):
    for site in sites or []:
        if site.get('link', root_link) == root_link and 'position' in site:
            position = np.asarray(site['position'], dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError('Grasp position must contain three finite values')
            site['position'] = (position * factor).tolist()


def rebuild(root, satellite, xyz=None, rpy=None, apply=False,
            normalize_max_extent=None, runtime_scale=None):
    root = Path(root).resolve(); lib = root/'src/assets/registered_library'
    registry = load(lib/'registry.json'); catalog = load(lib/'catalog.json')
    sat = next(s for s in registry['satellites'] if s['satellite_id'] == satellite)
    if not sat.get('capabilities',{}).get('can_host_manipulator',True):
        raise ValueError(f'Satellite variant {satellite!r} cannot host a manipulator')
    cfg = load(lib/sat['mount_config'])
    file = lib/sat['satellite_urdf']
    source_bounds = bounds(file)
    source_extent = np.ptp(np.asarray(source_bounds, dtype=float), axis=0)
    geometry_scale = 1.0
    if normalize_max_extent is not None:
        target = float(normalize_max_extent)
        if not np.isfinite(target) or target <= 0:
            raise ValueError('normalize_max_extent must be positive and finite')
        geometry_scale = target / float(source_extent.max())
        cfg['mount_xyz_m'] = (np.asarray(cfg['mount_xyz_m'], dtype=float) * geometry_scale).tolist()
    for key, value in [('mount_xyz_m',xyz), ('mount_rpy_rad',rpy)]:
        if value is not None:
            if len(value) != 3 or not np.isfinite(value).all():
                raise ValueError('Expected three finite coordinates')
            cfg[key] = list(map(float, value))
    pairs = [p for p in registry['pairs']
             if p.get('carrier_variant_id',p.get('satellite_id')) == satellite]
    if not apply:
        return {'dry_run':True,'satellite':satellite,'mount':cfg,'pairs':[p['assembly'] for p in pairs],
                'source_bounds_m':source_bounds,'geometry_scale':geometry_scale,
                'normalize_max_extent_m':normalize_max_extent,
                'effect':'scale root geometry and body-space grasp sites when requested; rewrite mount joint; regenerate assemblies/bounds/YAML; invalidate prior checks'}
    config_root = root/'src/configs/assets'
    satellite_config = config_root/'satellites'/(satellite+'.yaml')
    pair_configs = [
        config_root/'satellite_manipulators'/(satellite+'__'+p['arm_id']+'.yaml')
        for p in pairs
    ]
    files = [lib/'registry.json',lib/'catalog.json',lib/sat['mount_config'],lib/sat['satellite_urdf']]
    files += [lib/p['assembly'] for p in pairs]
    files += [satellite_config, *pair_configs]
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = root/'.asset_backups'/stamp
    for f in files:
        target = backup/f.relative_to(root); target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(f,target)
    try:
        tree = ET.parse(file)
        root_link = None
        if normalize_max_extent is not None:
            root_link = scale_root_geometry(tree, geometry_scale)
        joint = next(j for j in tree.findall('joint') if j.find('child').get('link') == cfg['mount_frame'])
        origin = joint.find('origin')
        if origin is None: origin = ET.SubElement(joint,'origin')
        origin.set('xyz',' '.join(map(str,cfg['mount_xyz_m']))); origin.set('rpy',' '.join(map(str,cfg['mount_rpy_rad'])))
        ET.indent(tree); tree.write(file,encoding='utf-8',xml_declaration=True)
        cfg['status'] = 'edited_needs_surface_support_and_reach_validation'; cfg['dynamics_ready'] = False
        if normalize_max_extent is not None:
            cfg['geometry_normalization'] = {
                'basis':'zero_joint_visual_aabb_max_extent',
                'target_m':float(normalize_max_extent),
                'applied_scale':geometry_scale,
                'source_bounds_m':source_bounds,
            }
            cfg['scale_status'] = f'normalized root geometry to {float(normalize_max_extent):g} m maximum visual AABB extent'
        cfg['surface_fit'] = {'status':'invalidated_by_rebuild','previous':cfg.get('surface_fit')}
        write(lib/sat['mount_config'],cfg)
        meta = catalog['satellites'][satellite]
        if normalize_max_extent is not None:
            _scale_grasp_sites(meta.get('grasp_sites'), geometry_scale, root_link)
            sat['scale_status'] = cfg['scale_status']
        meta.update(mount_frame=cfg['mount_frame'],mount_xyz_m=cfg['mount_xyz_m'],mount_rpy_rad=cfg['mount_rpy_rad'],bounds_m=bounds(file),task_ready=False)
        if normalize_max_extent is not None:
            final_extent = np.ptp(np.asarray(meta['bounds_m'], dtype=float), axis=0)
            if not np.isclose(final_extent.max(), float(normalize_max_extent), rtol=0, atol=1e-5):
                raise ValueError(f'Normalized maximum extent is {final_extent.max()}, expected {normalize_max_extent}')
        for pair in pairs:
            for key in list(pair):
                if 'check' in key or key == 'orientation_selection': pair.pop(key)
            pair['status'] = 'edited_requires_validation'
        write(lib/'registry.json',registry)
        for pair in pairs:
            dest = lib/pair['assembly']
            compose_satellite_arm(satellite,pair['arm_id'],dest,lib,portable=False)
            entry = catalog['pairs'][satellite+'__'+pair['arm_id']]
            entry.update(bounds_m=bounds(dest),status='edited_requires_validation',
                         mount_to_arm_root_xyz_m=pair['mount_to_arm_root_xyz_m'],mount_to_arm_root_rpy_rad=pair['mount_to_arm_root_rpy_rad'])
        for f in files:
            if f.suffix != '.yaml': continue
            conf = yaml.safe_load(f.read_text(encoding='utf-8'))
            if f == satellite_config:
                conf['mount_site'] = {'link':cfg['mount_frame'],'position':[0,0,0],'euler':[0,0,0]}
                if normalize_max_extent is not None:
                    _scale_grasp_sites(conf.get('grasp_sites'), geometry_scale, root_link)
            if runtime_scale is not None:
                conf.setdefault('morph', {})['scale'] = float(runtime_scale)
            conf.setdefault('parameters',{}).update(task_ready=False,geometry_revision=stamp,
                calibration={'status':'edited_requires_validation','pending':['surface_support','collision','task_reachability','grasp_site','tcp','dynamics']})
            f.write_text(yaml.safe_dump(conf,sort_keys=False),encoding='utf-8')
        catalog.setdefault('revisions',[]).append({'id':stamp,'satellite':satellite,'validation':'invalidated','historical_reports_do_not_apply':True})
        write(lib/'catalog.json',catalog)
    except Exception:
        for f in files: shutil.copy2(backup/f.relative_to(root),f)
        raise
    return {'satellite':satellite,'backup':str(backup),'status':'rebuilt_requires_validation','pairs':len(pairs),
            'geometry_scale':geometry_scale,'bounds_m':catalog['satellites'][satellite]['bounds_m']}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--satellite',required=True)
    p.add_argument('--xyz',nargs=3,type=float);p.add_argument('--rpy',nargs=3,type=float);p.add_argument('--apply',action='store_true')
    p.add_argument('--normalize-max-extent',type=float)
    p.add_argument('--runtime-scale',type=float)
    a=p.parse_args(); print(json.dumps(rebuild(a.root,a.satellite,a.xyz,a.rpy,a.apply,
        a.normalize_max_extent,a.runtime_scale),ensure_ascii=False,indent=2))
