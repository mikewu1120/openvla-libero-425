"""Closed-loop evaluation. Only RGB and instruction are passed to OpenVLA."""
import argparse, json, hashlib, time
import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image
from common import ROOT,base,make_env,reset,outcome,rgb

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['base','trained'],required=True);a=p.parse_args()
 protocol=json.loads((ROOT/'protocol.json').read_text());torch.set_num_threads(1)
 torch.manual_seed(7);np.random.seed(7)
 model,processor=base.load_model()
 if a.model=='trained':
  from peft import PeftModel
  model=PeftModel.from_pretrained(model,ROOT/'training/adapter',is_trainable=False)
 model.eval();dest=ROOT/'evaluation';dest.mkdir(exist_ok=True)
 env=make_env()
 try:
  for seed in protocol['evaluation_seeds']:
   for variant,prompt in protocol['evaluation_prompts'].items():
    out=dest/f'{a.model}_{seed}_{variant}';out.mkdir(exist_ok=True)
    if (out/'result.json').exists():continue
    obs=reset(env,seed);state=env.get_sim_state().copy();state_hash=hashlib.sha256(state.tobytes()).hexdigest()
    np.save(out/'initial_state.npy',state)
    Image.fromarray(rgb(obs)).save(out/'initial.png')
    initial_image_hash=hashlib.sha256(rgb(obs).tobytes()).hexdigest()
    stable=0;success=False;actions=[];scores=[];start=time.perf_counter()
    bird=env.sim.model.camera_name2id('birdview')
    env.sim.model.cam_pos[bird]=[-.02,.06,1.85]
    def video_frame():
     frames=[np.ascontiguousarray(env.sim.render(width=720,height=720,camera_name=c)[::-1,::-1]) for c in ['agentview','birdview']]
     return np.concatenate(frames,axis=1)
    with imageio.get_writer(str(out/'video.mp4'),fps=20) as writer:
     for step in range(protocol['max_policy_actions']):
      writer.append_data(video_frame())
      image=base.preprocess(obs)
      inputs=processor(f'In: What action should the robot take to {prompt}?\nOut:',image).to('cuda:0',dtype=torch.bfloat16)
      with torch.inference_mode():raw=model.predict_action(**inputs,unnorm_key='libero_spatial',do_sample=False)
      if raw.shape!=(7,) or not np.isfinite(raw).all():raise ValueError('Invalid policy action')
      action=raw.copy();action[-1]=-np.sign(2*action[-1]-1)
      obs,*_=env.step(action.tolist());score=outcome(env)
      actions.append(action.tolist());scores.append(score)
      stable=stable+1 if score['complete'] else 0
      if step%50==0:print(json.dumps({'model':a.model,'seed':seed,'variant':variant,'step':step,'stable':stable}),flush=True)
      if stable>=20:success=True;break
     writer.append_data(video_frame())
    Image.fromarray(rgb(obs)).save(out/'final.png')
    np.save(out/'actions.npy',np.array(actions));(out/'scores.json').write_text(json.dumps(scores))
    result={'model':a.model,'seed':seed,'variant':variant,'instruction':prompt,'success':success,'steps':len(actions),'wall_seconds':time.perf_counter()-start,'initial_state_sha256':state_hash,'initial_image_sha256':initial_image_hash,'final':scores[-1],'video':'video.mp4','timebase':'20 fps simulation time, not inference wall time','protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
 finally:env.close()

if __name__=='__main__':main()
