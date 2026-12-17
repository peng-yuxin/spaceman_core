import copy,sys,math,xml.etree.ElementTree as ET
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import asset_pair_api
from asset_pair_api import catalog,make_scene_plan,resolve_specs
from configs.registry import registry


def test_normalized_asset_scale_contract():
 c=catalog()
 for satellite,row in c['satellites'].items():
  assert row['variant_id']==satellite
  assert row['family_id']==('station' if satellite.startswith('station_') else satellite)
  expected={
   'station_carrier':{'can_be_grasped':False,'can_host_manipulator':True},
   'station_target':{'can_be_grasped':True,'can_host_manipulator':False},
  }.get(satellite,{'can_be_grasped':True,'can_host_manipulator':True})
  assert row['capabilities']==expected
  bounds=row['bounds_m'];extent=[bounds[1][i]-bounds[0][i] for i in range(3)]
  assert math.isclose(max(extent),8.0,rel_tol=0,abs_tol=1e-5),satellite
  assert registry.get(satellite).morph.scale==1.0
 for pair in c['pairs']:
  assert registry.get(pair).morph.scale==1.0

def test_all_54_combinations():
 c=catalog();assert len(c['satellites'])==28 and len(c['pairs'])==54
 for pair,row in c['pairs'].items():
  assert row['carrier_variant']==row['satellite']
  p=make_scene_plan(row['carrier_variant'],row['arm'],'gps',allow_partial=True);t,s=resolve_specs(p);tree=ET.parse(s.urdf)
  joints={e.get('name'):e for e in tree.findall('joint')};links={e.get('name') for e in tree.findall('link')}
  expected_gripper_joints=7 if row['arm']=='starlink_sldasm9' else 4
  assert len(s.control.initial_dofs)==6+expected_gripper_joints
  assert len(s.arm_joint_names)==6 and len(s.gripper.joint_names)==expected_gripper_joints
  assert s.tcp.link in links and all(g.link in links for g in s.grasp_sites)
  for name,q in p['initial_joints'].items():
   limit=joints[name].find('limit');assert float(limit.get('lower'))<=q<=float(limit.get('upper'))
  for mesh in tree.findall('.//mesh'):assert (s.urdf.parent/mesh.get('filename')).is_file()

def test_seed_and_coordinates():
 assert make_scene_plan(seed=42)==make_scene_plan(seed=42)
 p=make_scene_plan('satellite_17','airbus_vispa','gps',target_position=[-50,1,2],target_euler_deg=[0,0,90])
 site=p['target_grasp_sites'][0];x,y,z=site['position'];expected=[-50-y,1+x,2+z]
 assert all(abs(a-b)<1e-8 for a,b in zip(site['world_position_m'],expected))

def test_guards():
 for kw in [{'carrier':'bad'},{'carrier':'satellite_6'},{'purpose':'training'},{'carrier_position':[0,0,0],'target_position':[0,0,0]},{'initial_joints':{'bad':0}}]:
  try:make_scene_plan('gps' if 'carrier' not in kw else kw.pop('carrier'),'airbus_vispa','gps',**kw)
  except ValueError:pass
  else:raise AssertionError('Invalid request was accepted')

def test_role_incompatible_satellites_are_rejected(monkeypatch):
 c=copy.deepcopy(catalog())
 c['satellites']['gps']['capabilities']['can_host_manipulator']=False
 c['satellites']['satellite_17']['capabilities']['can_be_grasped']=False
 monkeypatch.setattr(asset_pair_api,'catalog',lambda:c)
 with pytest.raises(ValueError,match='cannot host'):
  make_scene_plan('gps','airbus_vispa','gps',allow_partial=True)
 with pytest.raises(ValueError,match='cannot be grasped'):
  make_scene_plan('satellite_17','airbus_vispa','satellite_17',allow_partial=True)

if __name__=='__main__':
 test_all_54_combinations();test_seed_and_coordinates();test_guards();print('STATIC_CHECKS_PASSED: 28 variants, 54 carrier-arm pairs, seeded selection, transformed coordinates, readiness guards')
