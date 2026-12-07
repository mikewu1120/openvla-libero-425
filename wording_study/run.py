"""Run the frozen 10-task wording study. Each worker loads the policy once and runs every wording of a start
in a freshly reset scene. Completed cases are skipped, so the command can be repeated to resume.

    python wording_study/run.py --dry-run
    python wording_study/run.py --only task0_state00_orig task3_state00_orig   # pilot
    python wording_study/run.py --workers 1                                     # full run (resumable)
"""
import argparse
import codecs
import importlib.metadata
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from intent_study.run import CHECKPOINT, REVISION, digest, write_json  # noqa: E402

RESULTS = HERE / "results"
LOGS = HERE / "logs"
CLAIMS = RESULTS / ".claims"


def raise_file_limit():
    """MuJoCo 3.1.6 leaves about 50 mesh files open each time robosuite builds or resets a scene. The Windows C
    runtime allows 512 open files per process by default, so scene construction fails after ~10 resets. Raising
    the limit to 8,192 (and running at most 10 starts, i.e. 80 scene builds, per process) avoids the failure
    without changing episodes."""
    if os.name == "nt":
        import ctypes
        return ctypes.cdll.ucrtbase._setmaxstdio(8192)
    return None


def build_env(env_class, suite, task, state):
    """Build a new LIBERO scene. MuJoCo occasionally fails to open an existing mesh file on this Windows machine;
    building the scene again works. This only affects scene construction, never an episode in progress."""
    for attempt in range(5):
        try:
            return env_class(bddl_file_name=suite.get_task_bddl_file_path(task), camera_heights=256, camera_widths=256)
        except ValueError:
            print(f"RETRY scene task {task} start {state} (attempt {attempt + 1})\n{traceback.format_exc()}",
                  flush=True)
            time.sleep(15)
    return None


def protocol():
    raw = (HERE / "protocol.json").read_bytes()
    return json.loads(raw), digest(raw)


def groups(proto):
    """Start-major order: every task at start 0, then start 1, ..."""
    out = []
    for state in proto["initial_state_indices"]:
        for task in proto["tasks"]:
            cases = []
            for cond in task["run_conditions"]:
                instruction = task["instructions"][cond]
                cases.append(dict(run_id=f"task{task['id']}_state{state:02}_{cond}", task_id=task["id"],
                                  task_language=task["language"], initial_state_index=state, condition=cond,
                                  instruction=instruction, prompt=proto["template"].format(instruction=instruction)))
            out.append((task["id"], state, cases))
    return out


def done(case):
    path = RESULTS / case["run_id"] / "result.json"
    if not path.is_file():
        return False
    row = json.loads(path.read_bytes())
    return row.get("status") == "complete" and row.get("prompt") == case["prompt"]


def anchor(task, state):
    """Initial-scene fingerprints recorded by the earlier 5070 Ti studies (tasks 0-2 only)."""
    path = ROOT / "intent_study/results" / f"task{task}_state{state:02}_direct" / "result.json"
    if task > 2 or not path.is_file():
        return None
    row = json.loads(path.read_bytes())
    return row["initial_image_sha256"], row["initial_sim_state_sha256"]


def episode(env, init_state, model, processor, preprocess, case, meta):
    import imageio.v2 as imageio
    import numpy as np
    import torch

    folder = RESULTS / case["run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "error.txt").unlink(missing_ok=True)  # an earlier attempt failed before the episode started
    env.seed(0)
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    start_image = digest(obs["agentview_image"].tobytes())
    start_sim = digest(env.sim.get_state().flatten().tobytes())
    expected = anchor(case["task_id"], case["initial_state_index"])
    if expected is not None and expected != (start_image, start_sim):
        raise RuntimeError(f"Start differs from the earlier 5070 Ti studies: {case['run_id']}")
    domain = env.env
    goal, = domain.parsed_problem["goal_state"]
    target = goal[1]
    others = [n for n in domain.obj_body_id if "black_bowl" in n and n != target]
    ids = [domain.obj_body_id[target]] + [domain.obj_body_id[n] for n in others]
    z0 = env.sim.data.body_xpos[ids, 2].copy()
    peak_cm = np.zeros(len(ids))
    other_on_plate = False
    actions = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with imageio.get_writer(str(folder / "partial.mp4"), fps=20, codec="libx264", quality=6) as video:
        for step in range(1, 221):
            video.append_data(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
            inputs = processor(case["prompt"], preprocess(obs)).to("cuda:0", dtype=torch.bfloat16)
            with torch.inference_mode():
                raw = model.predict_action(**inputs, unnorm_key="libero_spatial", do_sample=False)
            if raw.shape != (7,) or not np.isfinite(raw).all():
                raise ValueError(f"Invalid action in {case['run_id']} at {step}: {raw}")
            action = raw.copy()
            action[-1] = -np.sign(2 * action[-1] - 1)
            actions.append(action)
            obs, _, finished, _ = env.step(action.tolist())
            peak_cm = np.maximum(peak_cm, 100 * (env.sim.data.body_xpos[ids, 2] - z0))
            for name in others:
                other_on_plate |= bool(domain._eval_predicate([goal[0], name, goal[2]]))
            if finished:
                break
        video.append_data(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
    (folder / "partial.mp4").replace(folder / "video.mp4")
    np.save(folder / "partial.npy", np.asarray(actions), allow_pickle=False)
    (folder / "partial.npy").replace(folder / "executed_actions.npy")
    write_json(folder / "result.json", dict(
        case, **meta, status="complete", success=bool(finished), steps=step,
        initial_image_sha256=start_image, initial_sim_state_sha256=start_sim,
        start_matches_earlier_studies=None if expected is None else True,
        goal=list(goal), target_max_lift_cm=float(peak_cm[0]),
        other_bowl_max_lift_cm=float(peak_cm[1:].max()) if len(others) else None,
        other_bowl_on_plate=other_on_plate, first_action=[float(x) for x in actions[0]],
        peak_torch_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        wall_seconds=round(time.perf_counter() - started, 2)))
    print(f"DONE {case['run_id']} success={bool(finished)} steps={step} "
          f"{time.perf_counter() - started:.0f}s", flush=True)


def worker(index, count, only, max_starts):
    limit = raise_file_limit()
    import numpy as np
    import torch
    from run_libero_4080 import load_model, preprocess
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    proto, proto_sha = protocol()
    manifest = json.loads((CHECKPOINT / "download_manifest.json").read_bytes())
    if manifest["revision"] != REVISION or not torch.cuda.is_available():
        raise RuntimeError("The pinned checkpoint and CUDA are required")
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    meta = dict(protocol_sha256=proto_sha, evaluator_sha256=digest(Path(__file__).read_bytes()),
                policy_code_sha256=digest((ROOT / "run_libero_4080.py").read_bytes()),
                base_revision=REVISION, model="base", suite="libero_spatial", model_seed=7, environment_seed=0,
                gpu=torch.cuda.get_device_name(0), worker_id=uuid.uuid4().hex,
                versions={n: importlib.metadata.version(n) for n in
                          ("torch", "transformers", "bitsandbytes", "robosuite", "mujoco")})
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    pending = [(t, s, [c for c in cases if not done(c) and (not only or c["run_id"] in only)])
               for t, s, cases in groups(proto)]
    pending = [g for g in pending if g[2]]
    print(f"worker {index}: {sum(len(g[2]) for g in pending)} pending cases; C runtime file limit {limit}", flush=True)
    if not pending:
        return
    model, processor = load_model()
    CLAIMS.mkdir(parents=True, exist_ok=True)
    claimed = 0
    for task, state, cases in pending:
        if claimed >= max_starts:
            break
        # Workers claim whole starts, so all wordings of one start run in one process.
        try:
            fd = os.open(CLAIMS / f"task{task}_state{state:02}", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, meta["worker_id"].encode())
            os.close(fd)
        except FileExistsError:
            continue
        claimed += 1
        cases = [c for c in cases if not done(c)]
        if suite.get_task(task).language != proto["tasks"][task]["language"]:
            raise RuntimeError(f"LIBERO language differs for task {task}")
        with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                                               type(np.dtype(np.float64)), codecs.encode]):
            init = suite.get_task_init_states(task)[state]
        for case in cases:
            # Every rollout gets a freshly built scene. In task 4, LIBERO moves the wooden cabinet and the stove
            # (bodies without joints, so not part of the saved initial state) by up to 1.3 cm on each further
            # reset of the same environment object; a new environment always gives the same scene.
            env = build_env(OffScreenRenderEnv, suite, task, state)
            if env is None:
                print(f"SKIP {case['run_id']}: scene could not be built", flush=True)
                continue
            print(f"START {case['run_id']} {case['prompt']!r}", flush=True)
            try:
                episode(env, init, model, processor, preprocess, case, meta)
            except Exception:
                (RESULTS / case["run_id"]).mkdir(parents=True, exist_ok=True)
                (RESULTS / case["run_id"] / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"ERROR {case['run_id']}\n{traceback.format_exc()}", flush=True)
            finally:
                env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-starts", type=int, default=10, help="Starts per worker process before it restarts")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="+", help="Run only these case IDs (pilot)")
    parser.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    proto, _ = protocol()
    allcases = [c for _, _, cases in groups(proto) for c in cases]
    assert len(allcases) == proto["new_rollouts"] == len({c["run_id"] for c in allcases})
    finished = sum(done(c) for c in allcases)
    print(f"{finished}/{len(allcases)} complete", flush=True)
    if args.dry_run:
        return
    if args.worker_index is not None:
        worker(args.worker_index, args.workers, set(args.only or ()), args.max_starts)
        return
    if args.only:
        worker(0, 1, set(args.only), 10**6)
        return
    LOGS.mkdir(exist_ok=True)
    stalled = 0
    while finished < len(allcases) and stalled < 3:
        # Each round starts fresh worker processes; every worker runs at most --max-starts starts.
        shutil.rmtree(CLAIMS, ignore_errors=True)
        procs = []
        for k in range(args.workers):
            log = open(LOGS / f"worker{k}.log", "a", encoding="utf-8")
            procs.append((subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                                            "--workers", str(args.workers), "--worker-index", str(k),
                                            "--max-starts", str(args.max_starts)],
                                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
            if k + 1 < args.workers:
                time.sleep(90)  # stagger model loading
        codes = [p.wait() for p, _ in procs]
        for _, log in procs:
            log.close()
        before, finished = finished, sum(done(c) for c in allcases)
        stalled = stalled + 1 if finished == before else 0
        print(f"{time.strftime('%H:%M:%S')} workers exited {codes}; {finished}/{len(allcases)} complete", flush=True)


if __name__ == "__main__":
    main()
