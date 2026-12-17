"""One opening input drives a reduced CAD-derived three-finger linkage.
opening=1 is source CAD pose, opening=0 is provisionally closed (-0.85 rad).
This is kinematic coupling, not a simulation of lead-screw forces.
"""
import json,math
from pathlib import Path
import numpy as np
def rotate(v,u,q):return v*math.cos(q)+np.cross(u,v)*math.sin(q)+u*np.dot(u,v)*(1-math.cos(q))
def commands(opening):
 if not math.isfinite(opening) or not 0<=opening<=1:raise ValueError('opening must be 0..1')
 meta=json.loads((Path(__file__).parent/'kinematics.json').read_text());q=meta.get('finger_closed_angle_rad',-.85)*(1-opening);cmd={};shifts=[]
 for i,j in enumerate(meta['jaws'],1):
  P,B,Q,u=[np.array(j[k]) for k in ['P','B','Q','axis']];b=P+rotate(B-P,u,q);L=j['length'];rad=L*L-sum((b[:2]-Q[:2])**2)
  if rad<0:raise ValueError('linkage beyond geometric range')
  shift=b[2]+math.copysign(math.sqrt(rad),Q[2]-B[2])-Q[2];shifts.append(shift);target=Q+np.array([0,0,shift]);v0=Q-B;v=target-b
  # Axis component does not affect angle; project to the hinge-normal plane.
  v0=v0-u*np.dot(v0,u);v=v-u*np.dot(v,u)
  rod=math.atan2(np.dot(u,np.cross(v0,v)),np.dot(v0,v))
  cmd[f'three_finger_joint_{i}']=q;cmd[f'three_rod_joint_{i}']=rod-q
 if max(shifts)-min(shifts)>meta.get('max_slider_mismatch_m',.0001):raise ValueError('asymmetric slider solution')
 cmd['three_slider_joint']=float(np.mean(shifts));return cmd
if __name__=='__main__':
 for o in [1,.75,.5,.25,0]:print(o,commands(o))
