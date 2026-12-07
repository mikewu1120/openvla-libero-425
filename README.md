# Language Robustness and Task Execution in OpenVLA

**Hanzhang Yuan and Mike Wu · STATS 425 final project · RTX 5070 Ti (wording study) and RTX 4080 Laptop GPU (fine-tuning, 12,282 MiB VRAM)**

The final report is a paired wording study: eight instructions that name the same bowl and plate, run from the same 100 LIBERO-Spatial starts (800 rollouts; see [`wording_study/`](wording_study/README.md)). Sentences that name the pick-up and place steps work about as well as the training command; sentences that state only the goal lose 24–27 points. The fine-tuning and cleanup studies below are Section 5 of the report.

The fine-tuning studies contain **270 paired LIBERO-Spatial rollouts and 24 custom cleanup trials**, comparing familiar-task paraphrases and explicit dish collection with “clean the table.” All results are local simulation results.

## Final deliverables

- [Final report: five pages including references](report/main.pdf) ([LaTeX source](report/main.tex))
- [Earlier report draft on the fine-tuning and cleanup studies](final_project/OpenVLA_Final_Report.pdf)
- [Editable PowerPoint: 16 slides, two embedded videos](final_project/OpenVLA_Final.pptx)
- [Static slide PDF: 16 pages](final_project/OpenVLA_Slides.pdf)
- [Browser presentation](https://mikewu1120.github.io/openvla-libero-425/final_project/presentation.html)
- [English speaker notes](https://mikewu1120.github.io/openvla-libero-425/final_project/speaker_notes.html)
- [Familiar-task results and all 270 videos](https://mikewu1120.github.io/openvla-libero-425/final_project/index.html)
- [Cleanup results and all 24 videos](https://mikewu1120.github.io/openvla-libero-425/cleanup_experiment/results.html)
- [Cleanup comparison video](final_project/demos/cleanup_comparison.mp4)

Main slides are 1–13; appendix slides are 14–16. Video demonstrations are on slides 8 and 12. The notes target approximately ten minutes (planned, not measured). The slide PDF is a static image export. Native PowerPoint playback has not been verified; the MP4 files were decoded successfully.

## Measured results

| Model | Original | P1 | P2 | Total | Robustness gap |
|---|---:|---:|---:|---:|---:|
| Official Spatial checkpoint | 22/30 | 15/30 | 18/30 | 55/90 | 18.3 pp |
| Original-only adapter | 24/30 | 19/30 | 18/30 | 61/90 | 18.3 pp |
| Exploratory augmented adapter | 26/30 | 19/30 | 24/30 | 69/90 | 15.0 pp |

Gap = original success minus mean paraphrase success. Original-only adaptation raises aggregate success without reducing the observed gap. Augmentation's gap change is −3.3 points relative to original-only training, with a 95% paired bootstrap interval of [−13.3, 6.7]. This does not establish a gap reduction; augmentation reused evaluation cases.

In cleanup, **both models score 0/3 for every condition**: explicit collection, trained “clean the table,” unseen “clear the dishes from the table,” and empty task text. Sampled validation action-token accuracy increases from **25.6% to 79.2%**, but complete success remains **0/12 to 0/12**. The explicit condition also fails, so the experiment cannot isolate language comprehension or establish an advantage of explicit wording. The explicit request specifies a goal, not a step-by-step planner.

## Environment

Native Windows; Python 3.10; PyTorch 2.5.1+cu121; Transformers 4.40.1; bitsandbytes 0.46.1; PEFT 0.11.1; MuJoCo 3.1.6; robosuite 1.4.1. See [the pinned dependencies](requirements-windows.lock.txt).

Each adapter starts independently from `openvla/openvla-7b-finetuned-libero-spatial`. Frozen NF4 weights, bfloat16 compute, SDPA, rank-8 query/value adapters, alpha 16, 4,194,304 trainable parameters, batch 1, accumulation 4, learning rate 1e-4, gradient checkpointing, seed 7, and 300 updates. Peak PyTorch allocated memory is approximately 5.50–5.51 GiB, not total GPU occupancy. Each recorded training run takes approximately 19 minutes.

## Repository map

- `report/`: the final report (PDF and LaTeX); every number in it is read from `wording_study/analysis/numbers.tex`.
- `wording_study/`: the main 800-rollout paired wording study, internal-state probe, statistics and figures.
- `intent_study/`, `template_study/`, `supplement_ABC/`: earlier paired follow-up runs (indirect requests, prompt template, wording controls); the wording study reuses 180 rollouts from `supplement_ABC/`.
- `final_project/`: earlier report draft, slides, notes, figures, comparison videos, 270 rollout videos, and original-study evidence.
- `cleanup_experiment/`: task/collection/evaluation source, accepted demonstration arrays, all collection-attempt records including failures, adapter/logs, and 24 evaluation records/videos.
- `language_experiment/`: original paired-study source and recorded summaries restored from the existing source archive.
- `improvement/`: relevant paraphrase-augmentation source and summaries; this is part of the final language study.
- `datasets/language_experiment/`: 30 training and six validation trajectories, 3,467/803 frames.
- `datasets/training_subset/raw/`: upstream shard metadata still used by final data preparation.
- `training_runs/qlora_language_3tasks/` and `training_runs/qlora_language_augmented/`: final language adapters and training records.
- `tools/report/`: final PDF report generator (ReportLab and pypdf).
- `openvla/` and `LIBERO/`: upstream submodules pinned to recorded commits.

Cleanup has 11 accepted training and three validation trajectories, containing 7,296/1,977 unique frames. Each trajectory is labeled with both primary prompts; this does not double the independent behavioral evidence. The basket is scaled uniformly by 1.6, and its generated asset is rebuilt for the current machine by `scene.py`.

## Setup and reproduction

```powershell
git clone --recurse-submodules https://github.com/mikewu1120/openvla-libero-425.git
cd openvla-libero-425
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock.txt --extra-index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe apply_windows_fixes.py
.\.venv\Scripts\python.exe download_model.py
```

Base weights, virtual environments, caches, and large upstream raw TFRecord shards are excluded. Preprocessed demonstration arrays and all three final adapters are included. Historical JSON paths preserve the original machine provenance.

Train an additional original-only adapter in a new directory:

```powershell
.\.venv\Scripts\python.exe train_qlora_4080.py --steps 300 --data datasets/language_experiment --output training_runs/reproduced_original
```

Recompute cleanup summaries from the included records (CPU analysis; writes derived summaries):

```powershell
.\.venv\Scripts\python.exe cleanup_experiment/analyze.py
```

`cleanup_experiment/pipeline.py` records the completed collection → training → evaluation procedure. Do not run it over published evidence: training refuses to overwrite its output, and evaluation skips completed records. Use a separate output copy for a new run. The original-study and augmentation scripts are available directly, without extracting a source ZIP.

Original per-step familiar-task state/action archives are absent from the current local project. The 270 videos, combined per-trial results, protocols, recorded pairing checks, and training records are preserved. Re-running the evaluators creates new trajectory archives. This synchronization did not perform new training or simulation.

## Publication cleanup

Superseded memory probes, single-task smoke-test outputs/adapters, duplicate single-task arrays, obsolete launchers/setup notes, the old report, and the outdated source ZIP were removed from the current GitHub tree. Local originals were preserved, and earlier versions remain in Git history. See [the change record](PUBLICATION_CHANGES.md) and [file checksums](publication_manifest.json).

## Sources

- [OpenVLA paper](https://proceedings.mlr.press/v270/kim25c.html) and [official code](https://github.com/openvla/openvla)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [QLoRA](https://arxiv.org/abs/2305.14314)
- [Official checkpoint](https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial)
- [Modified LIBERO dataset](https://huggingface.co/datasets/openvla/modified_libero_rlds)
