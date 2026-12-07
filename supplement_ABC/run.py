"""Reproduce the archived LIBERO episodes on matched starts. The default group is A."""
import argparse
import codecs
import importlib.metadata
import json
import random
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from conditions import load_conditions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from intent_study.run import CHECKPOINT, REVISION, digest, exclusive_worker, write_json
from template_study.design import load_baseline

EXPECTED_CASES = {"A": 80, "B": 90, "C": 90}
IDENTITY_FIELDS = ("initial_image_sha256", "initial_sim_state_sha256", "model_seed", "environment_seed",
                   "policy_code_sha256", "versions", "gpu", "base_revision", "suite", "model")


def read_json(path):
    return json.loads(path.read_bytes())


def provenance():
    manifest = read_json(HERE / "provenance.json")
    commit = manifest["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("provenance.json must contain the frozen full source commit.")
    files = ("run.py", "conditions.py", "supplement_ABC_conditions.csv")
    hashes = {name:digest((HERE/name).read_bytes()) for name in files}
    if hashes != manifest["source_hashes"]:
        raise ValueError("Runner or conditions differ from the frozen source manifest.")
    return dict(commit=commit, evaluator_sha256=hashes["run.py"],
                conditions_code_sha256=hashes["conditions.py"],
                conditions_sha256=hashes["supplement_ABC_conditions.csv"])


def build_plan(part, rows, baseline, frozen):
    plan = {}
    for task in range(3):
        conditions = [r for r in rows if r["part"] == part and r["task_id"] == task]
        for state in range(10):
            cases = []
            direct = baseline[task, state, "direct"]
            for row in conditions:
                code = row["cond_id"]
                if int(row["n_starts"]) != 10:
                    raise ValueError(f"Unexpected number of starts for {code}")
                if row["part"] == "A":
                    anchor = baseline[task, state, "indirect" if code == "A2" else "direct"]
                    if code == "A4":
                        anchor = read_json(ROOT / "template_study/results" / f"task{task}_state{state:02}_direct" / "result.json")
                    if (row["instruction"], row["full_prompt"]) != (anchor["instruction"], anchor["prompt"]):
                        raise ValueError(f"Historical raw instruction or prompt mismatch for {task}/{state}/{code}")
                    if any(anchor[k] != direct[k] for k in IDENTITY_FIELDS):
                        raise ValueError(f"Historical scene or model mismatch for {task}/{state}/{code}")
                name = f"task{task}_state{state:02}_{code}"
                cases.append(dict(**frozen, run_id=name, part=part, cond_id=code, task_id=task,
                                  task_key=row["task_key"], task_label=direct["task_label"],
                                  init_state_idx=state, initial_state_index=state, template=row["template"],
                                  instruction=row["instruction"], full_prompt=row["full_prompt"],
                                  **{k: direct[k] for k in IDENTITY_FIELDS}))
            plan[task, state] = cases
    names = [case["run_id"] for cases in plan.values() for case in cases]
    if len(names) != EXPECTED_CASES[part] or len(set(names)) != len(names):
        raise ValueError(f"Wrong or duplicate case IDs for part {part}")
    if part == "A":
        for (task, _), cases in plan.items():
            codes = [row["cond_id"] for row in cases]
            if codes != (["A1","A2","A3","A4"] if task == 1 else ["A1","A2"]):
                raise ValueError(f"Unexpected A case order for task {task}: {codes}")
    return plan


def validate(folder, expected):
    row = read_json(folder / "result.json")
    if any(row.get(k) != v for k,v in expected.items()) or row["status"] != "complete":
        raise ValueError(f"Stale or invalid case in {folder}")
    if (type(row["success"]) is not bool or type(row["steps"]) is not int or
            not 1 <= row["steps"] <= 220 or (not row["success"] and row["steps"] != 220)):
        raise ValueError(f"Invalid episode status/steps in {folder}")
    for f in ("executed_actions.npy", "video.mp4"):
        if not (folder / f).is_file() or (folder / f).stat().st_size == 0:
            raise ValueError(f"Missing artifact: {folder/f}")
    return row


def scene_paths(cases):
    case = cases[0]
    final = HERE / "results" / case["part"]
    staging = HERE / ".scratch" / case["part"] / f"task{case['task_id']}_state{case['init_state_idx']:02}"
    return final, staging


def published(cases):
    final, staging = scene_paths(cases)
    completed = [c for c in cases if (final / c["run_id"] / "result.json").is_file()]
    if len(completed) != len(cases):
        if completed and not (staging / "scene.ready.json").is_file():
            raise ValueError(f"Interrupted publication without ready marker: {staging}")
        return False
    workers = {validate(final / c["run_id"], c)["worker_id"] for c in cases}
    if len(workers) != 1:
        raise ValueError("Repeated conditions for the same start must use one worker.")
    return True


def publish(cases):
    final, staging = scene_paths(cases)
    worker_id = read_json(staging / "scene.ready.json")["worker_id"]
    final.mkdir(parents=True, exist_ok=True)
    for c in cases:
        dest = final / c["run_id"]
        src = staging / c["run_id"]
        folder = dest if dest.exists() else src
        if validate(folder, c)["worker_id"] != worker_id:
            raise ValueError(f"Partial start from a different worker: {folder}")
        if folder == src:
            src.rename(dest)


def episode(env, state, model, processor, preprocess, folder, case, worker_id):
    import imageio.v2 as imageio
    import numpy as np
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    env.seed(case["environment_seed"])
    env.reset()
    obs = env.set_init_state(state)
    for _ in range(10):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    start_image = digest(obs["agentview_image"].tobytes())
    start_sim = digest(env.sim.get_state().flatten().tobytes())
    if (start_image, start_sim) != (case["initial_image_sha256"], case["initial_sim_state_sha256"]):
        raise RuntimeError(f"Archived starting image or state differs for {case['run_id']}")
    domain = env.env
    goal, = domain.parsed_problem["goal_state"]
    if [s.lower() for s in goal] != ["on","akita_black_bowl_1","plate_1"]:
        raise ValueError(f"Unexpected task goal {goal}")
    other_goal = [goal[0], "akita_black_bowl_2", goal[2]]
    ids = [domain.obj_body_id[name] for name in (goal[1], other_goal[1])]
    z0 = env.sim.data.body_xpos[ids, 2].copy()
    peak_cm = np.zeros(2)
    other_on_plate = False
    first_other = None
    actions = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    tmp_video = folder / "partial.mp4"
    with imageio.get_writer(str(tmp_video), fps=20, codec="libx264", quality=7) as video:
        for step in range(1, 221):
            video.append_data(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
            inputs = processor(case["full_prompt"], preprocess(obs)).to("cuda:0", dtype=torch.bfloat16)
            with torch.inference_mode():
                raw = model.predict_action(**inputs, unnorm_key="libero_spatial", do_sample=False)
            if raw.shape != (7,) or not np.isfinite(raw).all():
                raise ValueError(f"Invalid action in {case['run_id']} at {step}: {raw}")
            action = raw.copy()
            action[-1] = -np.sign(2 * action[-1] - 1)
            actions.append(action)
            obs, _, done, _ = env.step(action.tolist())
            peak_cm = np.maximum(peak_cm, 100 * (env.sim.data.body_xpos[ids, 2] - z0))
            other_on_plate = bool(domain._eval_predicate(other_goal))
            if other_on_plate and first_other is None:
                first_other = step
            if done:
                break
            if step % 50 == 0:
                print(f"  {case['run_id']} step {step}", flush=True)
        video.append_data(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
    tmp_video.replace(folder / "video.mp4")
    np.save(folder / "partial.npy", np.asarray(actions), allow_pickle=False)
    (folder / "partial.npy").replace(folder / "executed_actions.npy")
    write_json(folder / "result.json", dict(case, worker_id=worker_id, status="complete", success=bool(done),
               bowl_on_plate=bool(done), steps=step, target_max_lift_cm=float(peak_cm[0]),
               other_max_lift_cm=float(peak_cm[1]), other_on_plate=first_other is not None,
               other_on_plate_final=other_on_plate, other_first_on_plate_step=first_other,
               target_bowl=goal[1], other_bowl=other_goal[1], endpoint="designated_bowl_on_plate",
               video="video.mp4", video_fps=20, video_resolution=[256,256], timebase="simulation time",
               peak_torch_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
               wall_seconds=round(time.perf_counter()-started, 2)))
    print(f"DONE {case['run_id']} success={bool(done)} steps={step}", flush=True)


def worker(task, starts, plan, baseline):
    import numpy as np
    import torch
    from run_libero_4080 import load_model, preprocess
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    ref = baseline[task, starts[0], "direct"]
    manifest = read_json(CHECKPOINT/"download_manifest.json")
    if manifest["revision"] != REVISION or REVISION != ref["base_revision"] or not torch.cuda.is_available():
        raise RuntimeError("The original checkpoint and CUDA environment are required")
    versions = {name:importlib.metadata.version(name) for name in ref["versions"]}
    if (versions, torch.cuda.get_device_name(0)) != (ref["versions"], ref["gpu"]):
        raise RuntimeError("PyTorch/model/simulator versions or the GPU differ from the archived run")
    seed = ref["model_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    if suite.get_task(task).language != ref["instruction"]:
        raise RuntimeError("LIBERO task language disagrees with the archived direct command")
    worker_id = uuid.uuid4().hex
    print(f"Loading one frozen policy for task {task}, starts {starts}, worker {worker_id}", flush=True)
    model, processor = load_model()
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                                           type(np.dtype(np.float64)), codecs.encode]):
        states = suite.get_task_init_states(task)
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task), camera_heights=256, camera_widths=256)
    try:
        for state in starts:
            cases = plan[task,state]
            _, staging = scene_paths(cases)
            marker = staging / "scene.ready.json"
            if not marker.is_file():
                for case in cases:
                    print(f"START {case['run_id']} {case['full_prompt']!r}", flush=True)
                    episode(env, states[state], model, processor, preprocess, staging/case["run_id"], case, worker_id)
                write_json(marker, {"worker_id":worker_id})
            publish(cases)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=tuple(EXPECTED_CASES), default="A")
    parser.add_argument("--dry-run", action="store_true", help="Validate anchors and print progress without inference")
    parser.add_argument("--worker-task", type=int, choices=range(3), help=argparse.SUPPRESS)
    parser.add_argument("--starts", nargs="+", type=int, choices=range(10), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.worker_task is None) != (args.starts is None):
        parser.error("Worker requires both --worker-task and --starts")
    base = load_baseline()
    plan = build_plan(args.part, load_conditions(), base, provenance())
    if digest((ROOT/"run_libero_4080.py").read_bytes()) != base[0,0,"direct"]["policy_code_sha256"]:
        raise RuntimeError("Policy preprocessing/inference source differs from the baseline")
    completed = sum(len(cases) for cases in plan.values() if published(cases))
    print(f"{args.part}: {completed}/{EXPECTED_CASES[args.part]} complete; {len(plan)} paired starts", flush=True)
    if args.dry_run or completed == EXPECTED_CASES[args.part]:
        return
    if args.worker_task is not None:
        with exclusive_worker(HERE / ".scratch"):
            starts = [s for s in args.starts if not published(plan[args.worker_task,s])]
            if starts:
                worker(args.worker_task, starts, plan, base)
        return
    # Never split the repeated conditions for one start across workers.
    for task in range(3):
        pending = [s for s in range(10) if not published(plan[task,s])]
        for i in range(0, len(pending), 2):
            subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--part", args.part,
                            "--worker-task", str(task), "--starts", *map(str,pending[i:i+2])], check=True)
    if not all(published(cases) for cases in plan.values()):
        raise RuntimeError("Incomplete group after all workers finished")
    print(f"Finished {args.part}: {EXPECTED_CASES[args.part]}/{EXPECTED_CASES[args.part]}", flush=True)


if __name__ == "__main__":
    main()
