"""Measure how far each wording moves OpenVLA's internal state away from the training command.

For every task and start, reset the scene exactly as in the rollouts, take the first policy image, and run one
forward pass per wording. We save the language model's state at the position that predicts the first action
token (the "decision state"), from a middle and the last layer, plus the mean state over the prompt's text
positions. No actions are executed. Run after the rollouts (GPU, about 10 minutes):

    python wording_study/probe.py

Each task runs in its own process, and each start's file also stores the hashes of its first frame and simulator
state. A start whose file is complete is skipped, so a crashed run can simply be started again. index.json, which
the analysis reads, is written only when all starts are present.
"""
import argparse
import codecs
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from intent_study.run import digest  # noqa: E402
from wording_study.run import build_env, raise_file_limit  # noqa: E402

OUT = HERE / "analysis" / "probe"
PROTO = json.loads((HERE / "protocol.json").read_bytes())
HASH_KEYS = ("image_sha256", "sim_state_sha256", "middle_layer", "layers")


def path(t, s):
    return OUT / f"task{t}_state{s:02}.npz"


def done(t, s):
    import numpy as np
    if not path(t, s).is_file():
        return False
    with np.load(path(t, s)) as z:
        return all(k in z.files for k in HASH_KEYS)


def probe_task(t):
    """Probe all starts of task t in this process (one fresh scene per start, as in run.py)."""
    raise_file_limit()
    import numpy as np
    import torch
    from run_libero_4080 import load_model, preprocess
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    todo = [s for s in PROTO["initial_state_indices"] if not done(t, s)]
    if not todo:
        return
    task = next(x for x in PROTO["tasks"] if x["id"] == t)
    conds = list(PROTO["conditions"])
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    torch.set_num_threads(1)
    model, processor = load_model()
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    n_layers = model.config.text_config.num_hidden_layers
    mid = n_layers // 2
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                                           type(np.dtype(np.float64)), codecs.encode]):
        inits = suite.get_task_init_states(t)
    for s in todo:
        # A fresh scene per start, as in run.py (task 4 moves fixed bodies on repeated resets of one scene).
        env = build_env(OffScreenRenderEnv, suite, t, s)
        if env is None:
            raise RuntimeError(f"task {t} start {s}: scene could not be built")
        try:
            env.seed(0)
            env.reset()
            obs = env.set_init_state(inits[s])
            for _ in range(10):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            image_sha = digest(obs["agentview_image"].tobytes())
            sim_sha = digest(env.sim.get_state().flatten().tobytes())
            image = preprocess(obs)
            last, middle, textmean, first_tok = [], [], [], []
            for c in conds:
                prompt = PROTO["template"].format(instruction=task["instructions"][c])
                inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
                ids = inputs["input_ids"]
                if ids[0, -1] != 29871:
                    ids = torch.cat([ids, torch.tensor([[29871]], device=ids.device)], dim=1)
                mask = torch.ones_like(ids)
                with torch.inference_mode():
                    out = model(input_ids=ids, attention_mask=mask, pixel_values=inputs["pixel_values"],
                                output_hidden_states=True)
                hs = out.hidden_states
                n_patch = hs[-1].shape[1] - ids.shape[1]
                text_pos = [0] + list(range(1 + n_patch, hs[-1].shape[1]))
                last.append(hs[-1][0, -1].float().cpu().numpy())
                middle.append(hs[mid][0, -1].float().cpu().numpy())
                textmean.append(hs[-1][0, text_pos].float().mean(0).cpu().numpy())
                first_tok.append(int(out.logits[0, -1].argmax()))
            tmp = path(t, s).with_suffix(".tmp.npz")
            np.savez_compressed(tmp, conditions=np.array(conds), last=np.stack(last), middle=np.stack(middle),
                                textmean=np.stack(textmean), first_token=np.array(first_tok),
                                image_sha256=np.array(image_sha), sim_state_sha256=np.array(sim_sha),
                                middle_layer=np.array(mid), layers=np.array(n_layers))
            tmp.replace(path(t, s))
            print(f"probe task {t} start {s}", flush=True)
        finally:
            env.close()


def write_index():
    import numpy as np
    rows = []
    for task in PROTO["tasks"]:
        for s in PROTO["initial_state_indices"]:
            with np.load(path(task["id"], s)) as z:
                rows.append(dict(task_id=task["id"], initial_state_index=s,
                                 initial_image_sha256=str(z["image_sha256"]),
                                 initial_sim_state_sha256=str(z["sim_state_sha256"]),
                                 middle_layer=int(z["middle_layer"]), layers=int(z["layers"])))
    (OUT / "index.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"index.json: {len(rows)} starts", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, help="probe only this task, in this process")
    args = ap.parse_args()
    if args.task is not None:
        probe_task(args.task)
        return
    starts = PROTO["initial_state_indices"]
    for task in PROTO["tasks"]:
        t = task["id"]
        for attempt in range(3):
            if all(done(t, s) for s in starts):
                break
            # One process per task keeps scene builds per process low (see raise_file_limit in run.py).
            subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--task", str(t)])
        if not all(done(t, s) for s in starts):
            sys.exit(f"probe failed for task {t} after 3 attempts")
    write_index()


if __name__ == "__main__":
    main()
