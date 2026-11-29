"""Run the two new standalone-instruction conditions on the 30 original LIBERO scenes."""
import argparse
import codecs
import importlib.metadata
import itertools
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from design import load_baseline, neutral_prompt, template_id

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "results"
sys.path.insert(0, str(ROOT))
from intent_study.run import CHECKPOINT, REVISION, digest, exclusive_worker, write_json


def schedule(baseline):
    cases = {}
    for task in range(3):
        for state in range(10):
            conditions = ("direct", "indirect") if (task + state) % 2 == 0 else ("indirect", "direct")
            for condition in conditions:
                cases[f"task{task}_state{state:02d}_{condition}"] = baseline[task, state, condition]
    return cases


def fixed_fields(reference, provenance):
    fields = ("task_id", "initial_state_index", "condition", "instruction", "task_label",
              "initial_image_sha256", "initial_sim_state_sha256", "base_revision", "model",
              "suite", "endpoint", "model_seed", "environment_seed", "gpu", "versions")
    return {**{key: reference[key] for key in fields}, **provenance, "template_id": template_id,
            "baseline_protocol_sha256": reference["protocol_sha256"],
            "baseline_evaluator_sha256": reference["evaluator_sha256"],
            "prompt": neutral_prompt(reference["instruction"])}


def pending_cases(cases, provenance):
    pending = dict(cases)
    for path in OUTPUT.glob("*/result.json"):
        name = path.parent.name
        if name not in cases:
            raise ValueError(f"Unexpected record in the follow-up results: {path}")
        row = json.loads(path.read_bytes())
        expected = fixed_fields(cases[name], provenance)
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Study inputs have changed since {name}. See {path}")
        steps = row.get("steps")
        reached = row.get("bowl_on_plate")
        if (row.get("status") != "complete" or type(reached) is not bool or type(steps) is not int
                or not 1 <= steps <= 220 or (not reached and steps != 220)
                or row.get("success") is not reached):
            raise ValueError(f"Invalid completed episode: {path}")
        for filename in ("video.mp4", "executed_actions.npy"):
            artifact = path.parent / filename
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise ValueError(f"Missing episode artifact: {artifact}")
        del pending[name]
    return pending


def episode(env, state, model, processor, preprocess, case_dir, expected):
    import imageio.v2 as imageio
    import numpy as np
    import torch

    env.seed(expected["environment_seed"])
    env.reset()
    obs = env.set_init_state(state)
    for _ in range(10):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    image_hash = digest(obs["agentview_image"].tobytes())
    state_hash = digest(env.sim.get_state().flatten().tobytes())
    if (image_hash, state_hash) != (expected["initial_image_sha256"], expected["initial_sim_state_sha256"]):
        raise RuntimeError(f"Starting scene differs from the archived control for {case_dir.name}")

    started = time.perf_counter()
    actions = []
    reached = False
    torch.cuda.reset_peak_memory_stats()
    temporary = case_dir / "partial.mp4"
    with imageio.get_writer(str(temporary), fps=20, codec="libx264", quality=7) as video:
        for step in range(1, 221):
            video.append_data(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
            inputs = processor(expected["prompt"], preprocess(obs)).to("cuda:0", dtype=torch.bfloat16)
            with torch.inference_mode():
                raw = model.predict_action(**inputs, unnorm_key="libero_spatial", do_sample=False)
            if raw.shape != (7,) or not np.isfinite(raw).all():
                raise ValueError(f"Invalid model action at step {step}: {raw}")
            action = raw.copy()
            action[-1] = -np.sign(2 * action[-1] - 1)
            actions.append(action)
            obs, _, done, _ = env.step(action.tolist())
            if done:
                reached = True
                break
            if step % 50 == 0:
                print(f"  {case_dir.name} step {step}", flush=True)
        video.append_data(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
    temporary.replace(case_dir / "video.mp4")
    temporary_actions = case_dir / "partial.npy"
    np.save(temporary_actions, np.asarray(actions), allow_pickle=False)
    temporary_actions.replace(case_dir / "executed_actions.npy")
    # result.json is the completion marker. Interrupted cases get a fresh reset on retry.
    write_json(case_dir / "result.json", dict(expected, status="complete", bowl_on_plate=reached,
               success=reached, steps=len(actions), video="video.mp4", video_fps=20,
               video_resolution=[256, 256], timebase="simulation time",
               peak_torch_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
               wall_seconds=round(time.perf_counter() - started, 2)))
    print(f"DONE {case_dir.name}: bowl_on_plate={reached}, steps={len(actions)}", flush=True)


def run_batch(names, cases, baseline, provenance):
    import numpy as np
    import torch
    from run_libero_4080 import configure_libero, load_model, preprocess

    configure_libero()
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    manifest = json.loads((CHECKPOINT / "download_manifest.json").read_bytes())
    if manifest["revision"] != REVISION or not torch.cuda.is_available():
        raise RuntimeError("Use the pinned LIBERO-Spatial checkpoint and the CUDA evaluation environment.")
    gpu = torch.cuda.get_device_name(0)
    versions = {key: importlib.metadata.version(key) for key in cases[names[0]]["versions"]}
    for name in names:
        ref = cases[name]
        if ref["gpu"] != gpu or ref["versions"] != versions or ref["base_revision"] != REVISION:
            raise RuntimeError(f"The GPU, libraries or model differ from the archived controls for {name}.")
    seed = cases[names[0]]["model_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    print(f"Loading NF4 LIBERO-Spatial policy on {gpu}", flush=True)
    model, processor = load_model()
    for task, group in itertools.groupby(names, key=lambda n: cases[n]["task_id"]):
        if suite.get_task(task).language != baseline[task, 0, "direct"]["instruction"]:
            raise RuntimeError(f"LIBERO task order differs for task {task}.")
        with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray,
                                               np.dtype, type(np.dtype(np.float64)), codecs.encode]):
            states = suite.get_task_init_states(task)
        env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task),
                                 camera_heights=256, camera_widths=256)
        try:
            for name in group:
                ref = cases[name]
                folder = OUTPUT / name
                folder.mkdir(exist_ok=True)
                print(f"START {name}: {ref['instruction']}", flush=True)
                episode(env, states[ref["initial_state_index"]], model, processor, preprocess,
                        folder, fixed_fields(ref, provenance))
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check the archived controls and queue on CPU.")
    parser.add_argument("--limit", type=int, help="Maximum number of new cases this invocation.")
    parser.add_argument("--batch", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    baseline = load_baseline()
    cases = schedule(baseline)
    provenance = {"evaluator_sha256": digest(Path(__file__).read_bytes()),
                  "design_sha256": digest((HERE / "design.py").read_bytes()),
                  "policy_code_sha256": digest((ROOT / "run_libero_4080.py").read_bytes())}
    if any(row["policy_code_sha256"] != provenance["policy_code_sha256"] for row in baseline.values()):
        raise RuntimeError("Policy preprocessing or inference source differs from the archived run.")
    if args.batch:
        if not set(args.batch) <= cases.keys() or len(args.batch) != len(set(args.batch)):
            parser.error("Unknown or repeated case in worker batch")
        with exclusive_worker(OUTPUT):
            pending = pending_cases(cases, provenance)
            names = [name for name in args.batch if name in pending]
            if names:
                run_batch(names, cases, baseline, provenance)
        return
    pending = list(pending_cases(cases, provenance))
    queue = pending[:args.limit]
    print(f"Validated {len(baseline)} archived controls. {len(cases) - len(pending)}/60 new cases complete. "
          f"{len(queue)} queued; first pair: {queue[:2]}", flush=True)
    if args.dry_run:
        return
    for index in range(0, len(queue), 6):
        subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--batch",
                        *queue[index:index + 6]], check=True)
    remaining = pending_cases(cases, provenance)
    if any(name in remaining for name in queue):
        raise RuntimeError("A worker finished without writing all scheduled cases.")
    print(f"Finished. {60 - len(remaining)}/60 new cases complete.", flush=True)


if __name__ == "__main__":
    main()
