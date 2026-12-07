"""Read and verify the two bowls at the first policy step of each of the original 30 cases."""
import argparse
import codecs
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


TASKS = [
    ("between_plate_ramekin", "main_table_next_to_ramekin_region", "glazed_rim_porcelain_ramekin_1", "next to the ramekin"),
    ("next_to_ramekin", "main_table_next_to_box_region", "cookies_1", "next to the cookie box"),
    ("table_center", "main_table_next_to_plate_region", "plate_1", "next to the plate"),
]


def measure_task(repo, task):
    import numpy as np
    import torch
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    torch.set_num_threads(1)
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    key, expected_region, anchor, phrase = TASKS[task]
    bddl = Path(suite.get_task_bddl_file_path(task))
    exact_other = f"pick up the black bowl {phrase} and place it on the plate"
    if exact_other not in [suite.get_task(i).language for i in range(suite.get_num_tasks())]:
        raise RuntimeError(f"No matching benchmark instruction for {phrase}")
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                                           type(np.dtype(np.float64)), codecs.encode]):
        states = suite.get_task_init_states(task)
    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_renderer=False,
                     has_offscreen_renderer=False, camera_heights=256, camera_widths=256)
    rows = []
    try:
        for i in range(10):
            ref = json.loads((repo/f"intent_study/results/task{task}_state{i:02d}_direct/result.json").read_bytes())
            env.seed(0)
            env.reset()
            env.set_init_state(states[i])
            for _ in range(10):
                env.step([0, 0, 0, 0, 0, 0, -1])
            fingerprint = hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
            if fingerprint != ref["initial_sim_state_sha256"]:
                raise RuntimeError(f"Previously measured starting state disagrees at {(task, i)}")
            dom = env.env
            goal, = dom.parsed_problem["goal_state"]
            op, target, plate = [t.lower() for t in goal]
            names = {s for s in dom.objects_dict if s.startswith("akita_black_bowl_")}
            other, = names - {target}
            if (op, target, plate, other) != ("on","akita_black_bowl_1","plate_1","akita_black_bowl_2"):
                raise RuntimeError(f"Unexpected BDDL roles at {(task, i)}")
            declared = {name:reg for op,name,reg in dom.parsed_problem["initial_state"] if op=="on"}
            if declared[other] != expected_region:
                raise RuntimeError(f"Other bowl declared region differs: {declared[other]}")

            def pos(name):
                return env.sim.data.body_xpos[dom.obj_body_id[name]].copy()

            row = dict(task_id=task, task_key=key, init_state_idx=i, target=target, other=other, anchor=anchor,
                       target_region=declared[target], other_region=declared[other], anchor_region=declared[anchor],
                       b3_location=phrase, initial_sim_state_sha256=fingerprint)
            for role, name in (("target", target), ("other", other), ("anchor", anchor)):
                xyz = pos(name)
                region, = dom.parsed_problem["regions"][declared[name]]["ranges"]
                ox, oy = dom.workspace_offset[:2]
                left, low, right, high = np.array(region) + [ox, oy, ox, oy]
                for axis, v in zip("xyz", xyz):
                    row[f"{role}_{axis}_m"] = float(v)
                for lab, v in zip(("min_x","min_y","max_x","max_y"), (left, low, right, high)):
                    row[f"{role}_region_{lab}_m"] = float(v)
                outside = max(left-xyz[0], xyz[0]-right, low-xyz[1], xyz[1]-high, 0)
                row[f"{role}_outside_region_cm"] = round(100 * outside, 5)
                candidates = {}
                for region_name,region_def in dom.parsed_problem["regions"].items():
                    regions=region_def["ranges"]
                    if region_def["target"]!="main_table" or len(regions)!=1:
                        continue
                    x0,y0,x1,y1 = np.array(regions[0])+[ox,oy,ox,oy]
                    candidates[region_name]=float(np.hypot(xyz[0]-(x0+x1)/2,xyz[1]-(y0+y1)/2))
                nearest=min(candidates,key=candidates.get)
                row[f"{role}_closest_region"] = nearest
                if nearest!=declared[name]:
                    raise RuntimeError(f"{name} closer to {nearest} than {declared[name]} at {(task, i)}")
            for role, name in (("target", target), ("other", other)):
                row[f"{role}_to_anchor_xy_cm"] = round(float(np.linalg.norm((pos(name)-pos(anchor))[:2]))*100, 5)
            row["other_is_nearer_than_target"] = row["other_to_anchor_xy_cm"] < row["target_to_anchor_xy_cm"]
            rows.append(row)
    finally:
        env.close()
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--task", type=int, choices=range(3))
    p.add_argument("--worker-out", type=Path)
    a=p.parse_args()
    repo,out=a.repo.resolve(),a.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", LIBERO_CONFIG_PATH=str(repo/".libero"),
                      NUMBA_CACHE_DIR=str(out/".numba-cache"), MPLCONFIGDIR=str(out/".mpl-cache"))
    sys.path.insert(0,str(repo/"LIBERO"))
    if a.task is not None:
        a.worker_out.write_text(json.dumps(measure_task(repo,a.task)),encoding="utf-8")
        return
    rows=[]
    with tempfile.TemporaryDirectory(dir=out) as work:
        for task in range(3):
            dest=Path(work)/f"{task}.json"
            subprocess.run([sys.executable,"-B",__file__,str(repo),str(out),"--task",str(task),"--worker-out",str(dest)],check=True)
            rows.extend(json.loads(dest.read_bytes()))
    table = out/"first_frame_bowls.csv"
    with table.open("w",encoding="utf-8",newline="") as dest:
        writer=csv.DictWriter(dest,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for task in range(3):
        matched=[r for r in rows if r["task_id"]==task]
        if len(matched)!=10: raise RuntimeError("Missing starting states")
        summary[TASKS[task][0]]={"b3_location":TASKS[task][3],"anchor":TASKS[task][2],"states_verified":len(matched),
                                "other_nearer_than_target_count":sum(r["other_is_nearer_than_target"] for r in matched),
                                "other_not_nearer_start_ids":[r["init_state_idx"] for r in matched if not r["other_is_nearer_than_target"]]}
        for field in ("other_to_anchor_xy_cm","target_to_anchor_xy_cm","other_outside_region_cm"):
            vs=[r[field] for r in matched]
            summary[TASKS[task][0]][field]=[min(vs),max(vs)]
    (out/"b3_locations.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    (out/"phrases.json").write_text(json.dumps({str(t): sl[3] for t, sl in enumerate(TASKS)},indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
