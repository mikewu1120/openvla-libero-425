"""Run collection, training, and a fixed paired pilot without touching presentation files."""
import json, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
protocol=json.loads((ROOT/'protocol.json').read_text())
env=os.environ.copy();env.update({'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','TF_NUM_INTRAOP_THREADS':'1','TF_NUM_INTEROP_THREADS':'1','PYTHONUNBUFFERED':'1'})
logs=ROOT/'logs';logs.mkdir(exist_ok=True)
def run(args,name):
 print('START',name,flush=True)
 with (logs/(name+'.log')).open('w') as f:subprocess.run([sys.executable,*map(str,args)],cwd=ROOT.parent,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('COMPLETE',name,flush=True)

for split,seeds in protocol['collection_seeds'].items():
 for seed in seeds:
  record=ROOT/'data'/f'{split}_{seed}.json'
  if not record.exists():run([ROOT/'collect.py','--split',split,'--seed',seed],f'collect_{split}_{seed}')
records=[json.loads(p.read_text()) for p in sorted((ROOT/'data').glob('*.json'))]
accepted=[r for r in records if r['accepted']]
counts={s:sum(r['split']==s for r in accepted) for s in ['training','validation']}
if counts['training']<8 or counts['validation']<2:raise RuntimeError(f'Insufficient verified demonstrations: {counts}')
manifest={'task':'collect the bowl and plate in the basket','validation_scope':'held out demonstrator layouts; one custom task, no generalization claim','episodes':[],'collection':{'accepted':counts,'all_attempts':len(records),'failed_attempts_retained':True},'demonstrator':'privileged scripted controller'}
for r in accepted:
 for i,prompt in enumerate(protocol['training_prompts']):
  manifest['episodes'].append({'file':r['file'],'split':'train' if r['split']=='training' else 'validation','instruction':prompt,'task_id':i,'seed':r['seed'],'steps':r['training_frames']})
(ROOT/'data/manifest.json').write_text(json.dumps(manifest,indent=2))
run([ROOT.parent/'train_qlora_4080.py','--data',ROOT/'data','--output',ROOT/'training','--steps',protocol['training_updates']], 'training')
for model in ['base','trained']:run([ROOT/'evaluate.py','--model',model],f'evaluation_{model}')
print('PIPELINE COMPLETE',flush=True)
