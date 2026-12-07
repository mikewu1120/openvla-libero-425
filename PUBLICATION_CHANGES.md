# Final-project synchronization — December 5, 2026

Scope: only mikewu1120/openvla-libero-425. No history rewrite and no deletion of local research originals.

## Updated and added

- Current 16-slide PowerPoint, two comparison videos, English notes, and final report by Mike.
- Matching static slide PDF and browser presentation, with videos on slides 8 and 12.
- Complete cleanup experiment, including demonstrations, failed collection records, final adapter, logs, and all 24 test videos/records.
- Relevant original-study and augmentation source restored from the old source archive into readable repository directories.
- Final report generator, updated documentation/navigation, and checksums.
- Jekyll publication exclusions keep large training arrays/adapters in Git while leaving them out of the presentation website; the prior `.nojekyll` bypass is removed.

## Removed from the current tree

- `results/`: superseded simulation and single-task smoke tests.
- `training_runs/memory_probe/`, `training_runs/qlora_task0/`, and corresponding console logs.
- Duplicate single-task arrays and manifest under `datasets/training_subset/`; raw-shard provenance remains.
- Obsolete single-task launchers, initial setup/training notes, and `prepare_training_data.py`.
- `final_project/OpenVLA_Report.pdf`, superseded by `OpenVLA_Final_Report.pdf`.
- `final_project/source.zip`, superseded by directly accessible relevant source.

## Preserved

All 270 familiar-task videos and summaries, three final adapters, all 24 cleanup outcomes, and successful and failed demonstration-collection records. `improvement/` implements the final language augmentation and is relevant. Upstream revisions, dependency lockfile, paper, and syllabus remain.

Original familiar-task per-step state/action archives are absent from the current local project and were not reconstructed. No new model training or simulation was performed during synchronization.
