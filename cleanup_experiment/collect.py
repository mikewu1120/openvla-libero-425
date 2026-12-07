"""Record actual physics trajectories and accept only sustained successful demonstrations."""
import json, hashlib, argparse
import numpy as np
from PIL import Image
import imageio.v2 as imageio
from common import ROOT,base,make_env,reset,outcome,rgb,OBJECTS

def main():
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['training','validation'],required=True);p.add_argument('--seed',type=int,required=True);args=p.parse_args()
 dest=ROOT/'data';dest.mkdir(exist_ok=True)
 target=dest/f'{args.split}_{args.seed}.npz'
 if target.exists():raise RuntimeError('Refusing to overwrite collected episode')
 env=make_env();images=[];actions=[];stable=0;step_index=0
 writer=imageio.get_writer(str(dest/f'{args.split}_{args.seed}.mp4'),fps=20)
 try:
  obs=reset(env,args.seed);initial=env.get_sim_state().copy()
  Image.fromarray(rgb(obs)).save(dest/f'{args.split}_{args.seed}_initial.png')
  def step(a):
   nonlocal obs,stable,step_index
   a=np.asarray(a,dtype=float)
   writer.append_data(rgb(obs))
   # Moving frames plus sparse holds; recorded target is the actual executed action.
   if np.linalg.norm(a[:6])>.03 or step_index%5==0:
    images.append(np.asarray(base.preprocess(obs)))
    raw=a.copy();raw[-1]=(a[-1]+1)/2
    actions.append(raw)
   obs,*_=env.step(a.tolist());step_index+=1
   score=outcome(env);stable=stable+1 if score['complete'] else 0
  def move(target,grip,n=45):
   for _ in range(n):step([*np.clip((target-obs['robot0_eef_pos'])*12,[-.7,-.65,-.7],[.7,.7,.7]),0,0,0,grip])
  for obj in OBJECTS:
   pos=obs[obj+'_pos'].copy();basket=obs['basket_1_pos'].copy();offset=.045
   grasp=pos+[0,offset,.012]
   move(grasp+[0,0,.23],-1)
   move(grasp,-1,60);move(grasp,1,30);move(grasp+[0,0,.28],1,60)
   move(basket+[0,offset,.40],1,60);move(basket+[0,offset,.29],1,40)
   move(basket+[0,offset,.29],-1,35);move(basket+[0,offset,.43],-1,30)
  move(np.array([-.20,0,1.23]),-1,45)
  final=outcome(env);accepted=stable>=20
  if accepted:np.savez_compressed(target,images=np.array(images),actions=np.array(actions,dtype=np.float32),initial_state=initial)
  Image.fromarray(rgb(obs)).save(dest/f'{args.split}_{args.seed}_final.png')
  result={'seed':args.seed,'split':args.split,'accepted':accepted,'steps':step_index,'training_frames':len(images),'stable_steps':stable,'final':final,'teacher':'privileged scripted OSC, not OpenVLA','file':target.name if accepted else None}
  (dest/f'{args.split}_{args.seed}.json').write_text(json.dumps(result,indent=2))
  print(json.dumps(result),flush=True)
 finally:writer.close();env.close()

if __name__=='__main__':main()
