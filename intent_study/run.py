"""Run the four paired LIBERO-Spatial instruction conditions with the official base policy."""
import argparse
import contextlib
import hashlib
import importlib.metadata
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
REVISION = "962318cec55ac10993ff0f5f43eda9a270b4c873"
CHECKPOINT = ROOT / "models" / "openvla-7b-finetuned-libero-spatial"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextlib.contextmanager
def exclusive_worker(output):
    """Let the OS release the lock automatically if a GPU worker crashes."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".worker.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def plan(protocol):
    cases = {}
    for task in protocol["tasks"]:
        for state, condition in itertools.product(protocol["initial_state_indices"], protocol["conditions"]):
            name = f"task{task['id']}_state{state:02}_{condition}"
            cases[name] = (task, state, condition)
    if len(cases) != 120:
        raise ValueError(f"Expected 3 tasks × 10 states × 4 wordings. Found {len(cases)} cases.")
    return cases


def existing_cases(output, cases, provenance):
    complete = {}
    initial = {}
    for path in sorted(output.glob("*/result.json")):
        name = path.parent.name
        row = json.loads(path.read_text(encoding="utf-8"))
        if name not in cases or row["status"] != "complete" or not isinstance(row["bowl_on_plate"], bool):
            raise ValueError(f"Unexpected completed record: {path}")
        task, state, condition = cases[name]
        if (row["task_id"], row["initial_state_index"], row["condition"], row["instruction"]) != (
                task["id"], state, condition, task["instructions"][condition]):
            raise ValueError(f"Case definition changed: {path}")
        if any(row[k] != v for k, v in provenance.items()):
            raise ValueError(f"The protocol or policy changed since {name}. Choose a new output directory.")
        if not (path.parent / row["video"]).is_file():
            raise ValueError(f"Missing recorded video: {path.parent}")
        key = (task["id"], state)
        fingerprint = (row["initial_image_sha256"], row["initial_sim_state_sha256"])
        if initial.setdefault(key, fingerprint) != fingerprint:
            raise ValueError(f"Initial conditions differ for {name}.")
        complete[name] = row
    return complete, initial


def worker(args, experiment, cases, pending, initial, provenance):
    import codecs
    import random
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from run_libero_4080 import configure_libero, load_model, preprocess

    configure_libero()
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation.")
    manifest = CHECKPOINT / "download_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))["revision"] != REVISION:
        raise RuntimeError("Checkpoint manifest does not match the study's LIBERO-Spatial revision.")
    seed = experiment["model_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    print("Loading 4-bit official LIBERO-Spatial policy", flush=True)
    model, processor = load_model()
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "transformers", "bitsandbytes", "robosuite", "mujoco")}
    for task_id, names in itertools.groupby(pending, key=lambda name: cases[name][0]["id"]):
        if suite.get_task(task_id).language != experiment["tasks"][task_id]["instructions"]["direct"]:
            raise ValueError(f"Task ID {task_id} does not match its official LIBERO instruction.")
        # PyTorch 2.6+ uses a restricted loader by default. The official .init assets contain
        # NumPy float64 arrays and use Python's legacy bytes codec.
        with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray,
                                               np.dtype, type(np.dtype(np.float64)), codecs.encode]):
            states = suite.get_task_init_states(task_id)
        env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_id),
                                 camera_heights=256, camera_widths=256)
        try:
            for name in names:
                task, state, condition = cases[name]
                instruction = task["instructions"][condition]
                case_dir = args.output / name
                case_dir.mkdir(parents=True, exist_ok=True)
                result_path = case_dir / "result.json"
                print(f"START {name}: {instruction}", flush=True)
                started = time.perf_counter()
                actions = []
                try:
                    env.seed(experiment["environment_seed"])
                    env.reset()
                    obs = env.set_init_state(states[state])
                    for _ in range(experiment["settle_steps"]):
                        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                    fingerprint = (digest(obs["agentview_image"].tobytes()),
                                   digest(env.sim.get_state().flatten().tobytes()))
                    if initial.setdefault((task_id, state), fingerprint) != fingerprint:
                        raise RuntimeError(f"Initial state does not match paired cases for {name}.")
                    wording = instruction.rstrip().rstrip(".?!").lower()
                    prompt = f"In: What action should the robot take to {wording}?\nOut:"
                    torch.cuda.reset_peak_memory_stats()
                    reached = False
                    video_path = case_dir / "video.mp4"
                    video_tmp = case_dir / "partial.mp4"
                    with imageio.get_writer(str(video_tmp), fps=20, codec="libx264", quality=7) as video:
                        for step in range(1, experiment["max_action_steps"] + 1):
                            video.append_data(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                            inputs = processor(prompt, preprocess(obs)).to("cuda:0", dtype=torch.bfloat16)
                            with torch.inference_mode():
                                raw = model.predict_action(**inputs, unnorm_key="libero_spatial", do_sample=False)
                            if raw.shape != (7,) or not np.isfinite(raw).all():
                                raise ValueError(f"Invalid action at step {step}: {raw}")
                            action = raw.copy()
                            action[-1] = -np.sign(2 * action[-1] - 1)
                            actions.append(action)
                            obs, _, done, _ = env.step(action.tolist())
                            if done:
                                reached = True
                                break
                            if step % 50 == 0:
                                print(f"PROGRESS {name} step {step}", flush=True)
                        video.append_data(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                    video_tmp.replace(video_path)
                    np.save(case_dir / "executed_actions.npy", np.asarray(actions), allow_pickle=False)
                    write_json(result_path, dict(
                        provenance, model="base", suite="libero_spatial", task_id=task_id, task_label=task["label"],
                        initial_state_index=state, condition=condition, instruction=instruction, prompt=prompt, status="complete",
                        success=reached, bowl_on_plate=reached, steps=len(actions),
                        endpoint="designated_bowl_on_plate", initial_image_sha256=fingerprint[0],
                        initial_sim_state_sha256=fingerprint[1], model_seed=seed,
                        environment_seed=experiment["environment_seed"], video=video_path.name,
                        video_fps=20, video_resolution=[256, 256], timebase="simulation time",
                        gpu=torch.cuda.get_device_name(0), peak_torch_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                        versions=versions, wall_seconds=round(time.perf_counter()-started, 2)))
                    print(f"DONE {name} bowl_on_plate={reached} steps={len(actions)}", flush=True)
                except Exception as err:
                    write_json(case_dir / "error.json", dict(status="runtime_error", error=repr(err),
                                                              actions_before_error=len(actions), scored=False))
                    raise
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--limit", type=int, help="Maximum number of new rollouts in this invocation")
    parser.add_argument("--chunk-size", type=int, default=5, help="Restart the GPU/simulator process after this many cases")
    parser.add_argument("--dry-run", action="store_true", help="Inspect protocol and existing output without loading the GPU")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.chunk_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--limit and --chunk-size must be positive")
    args.output = args.output.resolve()
    raw_protocol = (HERE / "protocol.json").read_bytes()
    experiment = json.loads(raw_protocol)
    cases = plan(experiment)
    provenance = dict(protocol_sha256=digest(raw_protocol), evaluator_sha256=digest(Path(__file__).read_bytes()),
                      policy_code_sha256=digest((ROOT / "run_libero_4080.py").read_bytes()), base_revision=REVISION)
    complete, initial = existing_cases(args.output, cases, provenance)
    pending = [name for name in cases if name not in complete]
    print(f"{len(complete)}/{len(cases)} complete; next {pending[:1]}", flush=True)
    if args.dry_run or not pending:
        return
    if args.limit:
        pending = pending[:args.limit]
    if args.worker:
        with exclusive_worker(args.output):
            completed_now, initial_now = existing_cases(args.output, cases, provenance)
            pending = [name for name in pending if name not in completed_now]
            if pending:
                worker(args, experiment, cases, pending, initial_now, provenance)
        return
    remaining = len(pending)
    while remaining:
        n = min(args.chunk_size, remaining)
        subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", "--limit", str(n),
                        "--output", str(args.output)], check=True)
        updated, _ = existing_cases(args.output, cases, provenance)
        if len(updated) - len(complete) != n:
            raise RuntimeError("Unexpected number of new cases. Check for concurrent evaluators.")
        remaining -= n
        complete = updated
    print(f"Finished invocation: {len(complete)}/{len(cases)} complete.", flush=True)


if __name__ == "__main__":
    main()
