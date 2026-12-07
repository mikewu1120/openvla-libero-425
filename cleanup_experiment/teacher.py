"""Privileged state controller for demonstration collection, never model evaluation."""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_libero_4080 as base
import numpy as np
import imageio.v2 as imageio
from PIL import Image
from libero.libero.envs import OffScreenRenderEnv
import scene

ROOT=Path(__file__).resolve().parent

def run(seed=17, offset=.045, height=.012):
 env=OffScreenRenderEnv(bddl_file_name=str(ROOT/'cleanup.bddl'),camera_heights=256,camera_widths=256)
 env.seed(seed)
 out=ROOT/f'pilot_{seed}_{offset}_{height}';out.mkdir(exist_ok=True)
 writer=imageio.get_writer(str(out/'teacher.mp4'),fps=20)
 try:
  obs=env.reset()
  def step(a):
   nonlocal obs
   writer.append_data(np.ascontiguousarray(obs['agentview_image'][::-1,::-1]))
   obs,*_=env.step(a)
  for _ in range(25):step([0,0,0,0,0,0,-1])
  def move(target,grip,steps=45):
   for _ in range(steps):
    delta=np.clip((target-obs['robot0_eef_pos'])*12,-.7,.7)
    step([*delta,0,0,0,grip])
  for obj in ['plate_1','akita_black_bowl_1']:
   pos=obs[obj+'_pos'].copy(); basket=obs['basket_1_pos'].copy()
   grasp=pos+np.array([0,offset,height])
   move(grasp+[0,0,.23],-1)
   move(grasp,-1,60)
   move(grasp,1,30)
   move(grasp+[0,0,.28],1,60)
   print(obj,'after lift',obs[obj+'_pos'].tolist(),'eef',obs['robot0_eef_pos'].tolist(),'grip',obs['robot0_gripper_qpos'].tolist(),flush=True)
   move(basket+[0,offset,.40],1,60)
   move(basket+[0,offset,.29],1,40)
   move(basket+[0,offset,.29],-1,35)
   move(basket+[0,offset,.43],-1,30)
  move(np.array([-.20,0,1.23]),-1,45)
  print('final',json.dumps({o:obs[o+'_pos'].tolist() for o in ['plate_1','akita_black_bowl_1','basket_1']}),'success',env.check_success(),flush=True)
  Image.fromarray(np.ascontiguousarray(obs['agentview_image'][::-1,::-1])).save(out/'final.png')
 finally:writer.close();env.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=17);p.add_argument('--offset',type=float,default=.045);p.add_argument('--height',type=float,default=.012);a=p.parse_args();run(a.seed,a.offset,a.height)

