"""Record the exact runtime before a run and verify previous experiment data afterwards."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENV = HERE / "environment"


def command(*args):
    return subprocess.check_output(args,cwd=ROOT).decode("utf-8",errors="replace").replace("\r\n","\n")


def git(*args):
    return command("git","-C",str(ROOT),*args)


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


def historical_files():
    output = {}
    for name in ("intent_study","template_study"):
        for area in ("results","analysis"):
            for path in sorted((ROOT/name/area).rglob("*")):
                if path.is_file() and not path.name.startswith("."):
                    output[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return output


def before():
    ENV.mkdir(exist_ok=True)
    baseline=git("rev-parse","HEAD").strip()
    (ENV/"pip-freeze.txt").write_text(command(sys.executable,"-m","pip","freeze"),encoding="utf-8")
    (ENV/"git-before-commit.txt").write_text("Prior HEAD: "+baseline+"\n"+git("status","--short","--branch")+
        git("submodule","status")+command("git","-C",str(ROOT/"LIBERO"),"diff","--","libero/libero/envs/env_wrapper.py"),encoding="utf-8")
    save_json(ENV/"historical-data-sha256.json",historical_files())
    saves = {"previous_HEAD":baseline,"python":sys.version,"platform":platform.platform(),
             "gpu":command("nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader").strip(),
             "packages":{x:importlib.metadata.version(x) for x in
                         ("torch","torchvision","transformers","bitsandbytes","robosuite","mujoco","numpy","tensorflow","imageio-ffmpeg")},
             "checkpoint_revision":json.loads((ROOT/"models/openvla-7b-finetuned-libero-spatial/download_manifest.json").read_bytes())["revision"]}
    save_json(ENV/"runtime.json",saves)


def pin():
    ref=git("rev-parse","HEAD").strip()
    prior=json.loads((ENV/"runtime.json").read_bytes())
    files=("run.py","conditions.py","supplement_ABC_conditions.csv")
    pins={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in files}
    save_json(HERE/"provenance.json",dict(prior,commit=ref,source_hashes=pins,
              pip_freeze_sha256=hashlib.sha256((ENV/"pip-freeze.txt").read_bytes()).hexdigest()))
    (ENV/"git-diff-from-68c56dc.txt").write_text(git("diff","--name-status","68c56dc",ref)+"\nPolicy and simulator source diff in parent repository:\n"+
        git("diff","--stat","68c56dc",ref,"--","run_libero_4080.py","openvla","LIBERO","intent_study","template_study"),encoding="utf-8")


def confirm_historical():
    old=json.loads((ENV/"historical-data-sha256.json").read_bytes())
    new=historical_files()
    if old != new:
        raise RuntimeError(f"Historical changes: {[p for p in sorted(old.keys() | new.keys()) if old.get(p)!=new.get(p)]}")
    print(f"Confirmed identical historical files: {len(old)}")
    return len(old)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("before","pin","verify"))
    stage=parser.parse_args().stage
    {"before":before,"pin":pin,"verify":confirm_historical}[stage]()
