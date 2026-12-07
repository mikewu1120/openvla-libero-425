# OpenVLA indirect-instruction experiment on Windows

Run these commands in PowerShell from the desktop checkout. The experiment code, protocol and paired summaries live under `intent_study/`. This machine's dedicated Python 3.11 environment lives on D:.

```powershell
Set-Location "$env:USERPROFILE\Desktop\openvla-libero-425"
$python = 'D:\openvla425-runtime\venv\Scripts\python.exe'
& $python intent_study/run.py --dry-run
```

To resume a stopped evaluation, run the command below once. It validates completed records and their initial scene fingerprints before picking up pending cases. Use one evaluation process per results directory.

```powershell
& $python intent_study/run.py
& $python intent_study/summarize.py --results intent_study/results --out intent_study/analysis
```

To regenerate results independently of the published records, run into a fresh directory. The one-case smoke run is included in the subsequent full run.

```powershell
& $python intent_study/run.py --output tmp/indirect-reproduction --limit 1
& $python intent_study/run.py --output tmp/indirect-reproduction
& $python intent_study/summarize.py --results tmp/indirect-reproduction --out tmp/indirect-analysis
```

## Setting up a second Windows machine

Use a Python 3.11 environment with a current NVIDIA driver and the PyTorch CUDA 12.8 build. From a clean checkout with this branch present, initialize both pinned submodules. The checkpoint downloader restores and verifies the official model. The Windows fix script updates the installed robosuite library for MuJoCo DLL discovery and GLFW, and patches the local LIBERO reset wrapper.

```powershell
git submodule update --init --recursive
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip setuptools wheel
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r intent_study/requirements-5070ti.txt
& $python apply_windows_fixes.py
& $python download_model.py
```

The confirmed first original-command rollout used a GeForce RTX 5070 Ti, torch 2.7.1+cu128, bitsandbytes 0.48.2, transformers 4.40.1, robosuite 1.4.1 and MuJoCo 3.1.6. Other hardware or library versions may produce different trajectories. To compare numerical results without rerunning inference, run the summarizer with any compatible Python 3 installation against the published result files.
