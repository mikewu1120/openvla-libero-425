import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import run_libero_4080 as base
import numpy as np
from libero.libero.envs import OffScreenRenderEnv
import scene

OBJECTS=['plate_1','akita_black_bowl_1']
def make_env():
 return OffScreenRenderEnv(bddl_file_name=str(ROOT/'cleanup.bddl'),camera_heights=256,camera_widths=256,hard_reset=False,horizon=1200,ignore_done=True)

def reset(env,seed):
 env.seed(seed)
 obs=env.reset()
 for _ in range(25):obs,*_=env.step([0,0,0,0,0,0,-1])
 return obs

def outcome(env):
 states=env.env.object_states_dict
 region=states['basket_1_contain_region']
 result={}
 for obj in OBJECTS:
  contained=bool(region.check_contain(states[obj]))
  held=bool(env.env._check_grasp(env.env.robots[0].gripper,env.env.get_object(obj)))
  body=env.env.obj_body_id[obj]
  speed=float(np.linalg.norm(env.sim.data.get_body_xvelp(env.sim.model.body_id2name(body))))
  result[obj]={'contained':contained,'held':held,'speed':speed}
 result['complete']=all(v['contained'] and not v['held'] and v['speed']<.03 for v in result.values())
 return result

def rgb(obs):return np.ascontiguousarray(obs['agentview_image'][::-1,::-1])
