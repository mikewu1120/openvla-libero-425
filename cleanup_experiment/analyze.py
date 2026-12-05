import json, html, hashlib
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
protocol=json.loads((ROOT/'protocol.json').read_text())
rows=[]
for file in sorted((ROOT/'evaluation').glob('*/result.json')):
 r=json.loads(file.read_text());r['folder']=file.parent.name;rows.append(r)
expected=2*len(protocol['evaluation_seeds'])*len(protocol['evaluation_prompts'])
if len(rows)!=expected:raise RuntimeError(f'Incomplete evaluation: {len(rows)}/{expected}')
for seed in protocol['evaluation_seeds']:
 paired=[r for r in rows if r['seed']==seed]
 assert len(paired)==8
 assert len({r['initial_state_sha256'] for r in paired})==1, f'Unpaired states for seed {seed}'
 assert len({r['initial_image_sha256'] for r in paired})==1, f'Unpaired images for seed {seed}'
summary={}
for model in ['base','trained']:
 summary[model]={}
 for variant in protocol['evaluation_prompts']:
  group=[r for r in rows if r['model']==model and r['variant']==variant]
  summary[model][variant]={'successes':sum(r['success'] for r in group),'n':len(group),'bowl_contained_final':sum(r['final']['akita_black_bowl_1']['contained'] for r in group),'plate_contained_final':sum(r['final']['plate_1']['contained'] for r in group)}
diagnostics=[]
for r in rows:
 scores=json.loads((ROOT/'evaluation'/r['folder']/'scores.json').read_text())
 diagnostics.append({'trial':r['folder'],'plate_grasp_detected_steps':sum(s['plate_1']['held'] for s in scores),'bowl_grasp_detected_steps':sum(s['akita_black_bowl_1']['held'] for s in scores)})
(ROOT/'grasp_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
training=json.loads((ROOT/'training/summary.json').read_text())
report={'complete':True,'rollouts':len(rows),'paired_initial_states_verified':True,'summary':summary,'training':training,'scope':'Descriptive pilot: three layouts, one scene and one training seed. Do not infer general cleaning ability.','results':rows}
(ROOT/'results.json').write_text(json.dumps(report,indent=2))
parts=['<!doctype html><html lang="en"><meta charset="utf-8"><title>OpenVLA dish collection pilot</title><style>body{font:18px/1.55 Arial;background:#f5f7fa;color:#15263b;margin:40px auto;max-width:1200px;padding:0 24px}table{border-collapse:collapse;width:100%;background:white}td,th{padding:12px;border-bottom:1px solid #ccd6df;text-align:left}video{width:100%}section{margin:32px 0;background:white;padding:24px}h1{font-size:40px}.muted{color:#536579}</style><h1>OpenVLA dish collection pilot</h1><p>One bowl and one plate into a basket. The basket is 1.6 times the original asset size. All model trials use the same scene.</p><p>Left video: policy camera. Right video: diagnostic overhead camera. The model receives only the policy camera and the instruction. Playback uses simulation time, not inference wall time.</p><h2>Measured results</h2><table><tr><th>Instruction</th><th>Base complete</th><th>Trained complete</th><th>Trained bowl / plate contained at end</th></tr>']
for v,p in protocol['evaluation_prompts'].items():
 b=summary['base'][v];t=summary['trained'][v]
 parts.append(f'<tr><td>{html.escape(p or "[empty instruction]")}<br><small>{v}</small></td><td>{b["successes"]}/{b["n"]}</td><td>{t["successes"]}/{t["n"]}</td><td>{t["bowl_contained_final"]}/{t["n"]} · {t["plate_contained_final"]}/{t["n"]}</td></tr>')
parts.append('</table><p>Complete success requires both objects inside the official containment region, ungripped and moving below 0.03 m/s, for 20 consecutive policy steps. Partial counts are final-frame containment only.</p>')
if not any(r['success'] for r in rows):
 parts.append('<h2>Conclusion</h2><p><strong>This training run did not produce a successful dish-collection policy.</strong> Both models completed 0 of 12 trials; every instruction condition scored 0 of 3. Neither object was inside the basket at the end of any model trial. The bilateral finger-contact detector recorded no grasps during model evaluation. This is a motor-task performance floor: the experiment cannot establish a difference in task success between explicit and broad language, or prove that the model understood the cleaning goal.</p>')
parts.append(f'<h2>Completed training</h2><p>{training["completed_updates"]} optimizer updates; {training["trainable_parameters"]:,} trainable adapter parameters; {training["peak_allocated_gib"]:.2f} GiB peak allocated GPU memory. Original checkpoint weights stayed frozen.</p><p>Imitation loss on {training["after"]["validation"]["frames"]} sampled validation frames: {training["before"]["validation"]["loss"]:.3f} before, {training["after"]["validation"]["loss"]:.3f} after. This is an offline action-prediction metric, not task success.</p>')
parts.append('<h2>Interpretation boundaries</h2><p>The explicit instruction and “clean the table” were both used in training. “Clear the dishes from the table” was held out as a string. The empty instruction checks whether the fixed scene alone elicits the learned behavior. Only three new layouts were tested: these counts are a pilot, not a broad robustness benchmark. The official containment test uses object reference positions, not complete mesh inclusion. This custom task differs from the original Spatial tasks; changes after training combine motor-task adaptation and instruction learning.</p><h2>All model trials</h2>')
for r in rows:
 parts.append(f'<section><h3>{html.escape(r["model"])} · layout {r["seed"]} · {html.escape(r["variant"])}</h3><p>{html.escape(r["instruction"] or "[empty instruction]")} — Complete success: {r["success"]}; {r["steps"]} actions.</p><video controls preload="none" poster="evaluation/{r["folder"]}/initial.png" src="evaluation/{r["folder"]}/video.mp4"></video></section>')
parts.append('<h2>Demonstration provenance</h2><p>Training demonstrations came from a scripted controller with privileged simulator state. Demonstrator success is not an OpenVLA result. Failed collection attempts were retained and excluded from training. No teacher, state input or scripted recovery was used during model evaluation.</p></html>')
(ROOT/'results.html').write_text(''.join(parts),encoding='utf-8')
print(json.dumps(summary,indent=2))
