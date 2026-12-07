# At what stage did the original wish trajectories fail?

The original 30 matched scenes contained 12 scenes where the direct command reached the specified bowl-on-plate goal and the wish failed. Three of these scenes were in task 0, eight in task 1 and one in task 2. This descriptive follow-up compares their 24 saved action traces under the original prompt format.

| Endpoint measured in replay | Direct command | Wish |
|---|---:|---:|
| Target black bowl rose at least 3 cm for three consecutive sampled control ticks | 12/12 | 0/12 |
| Other black bowl rose by the same criterion | 0/12 | 0/12 |
| Target passed the rise criterion with both fingerpads touching it on all three ticks | 11/12 | 0/12 |
| Simulator registered target on plate | 12/12 | 0/12 |

Even the largest single-tick target rise among the 12 wishes was 0.679 cm. In these selected scenes the placement failures occurred before a sustained target lift. These observations do not identify the reason for a missed lift. Selection by the endpoint restricts the counts to these 12 discordant scenes.

## Measurement and validation

The scorer received randomly assigned trajectory IDs, task and state indices, and archived seven-dimensional actions. It used LIBERO's CPU simulation with rendering and all camera observations disabled and no new action predictions. Each trajectory starts from its original official state, uses ten settling actions, and replays its entire recorded action sequence. Object identities come from the task's BDDL goal and MuJoCo body IDs. Root-body vertical displacement is measured relative to the post-settle state. Robosuite's two-fingerpad grasp test is read separately. Both signals are sampled after each control action at 20 Hz. Conditions and archived outcomes are joined only after scoring. All 24 start-state hashes and all 24 first goal times or right-censored no-goal episodes agreed with the original records.

From the desktop repository root, using its prepared Python environment:

```powershell
& 'D:\openvla425-runtime\venv\Scripts\python.exe' intent_study/failure_analysis/replay_discordant.py . --out tmp/discordant-replay
```

[Episode-level replay measurements](analysis/paired_replay.csv) include the initial-state hash, first recorded goal time, first sustained rise tick, first sustained contact tick and peak vertical displacement. Empty tick fields mean that the criterion was never reached in that episode. The [replay summary](analysis/replay_summary.json) also reports 2 cm and 5 cm sensitivity checks for each bowl.

## Evidence in the saved videos

A single AI reviewer independently rated the 24 videos with instructions and outcomes hidden. A target lift was visible in all 12 direct-command clips. Among the 12 wishes, nine showed no clear lift and three were obscured by the arm. The physics replay provides the height measurements for those obscured cases as well. The two reviews used independent anonymous IDs. Match them using task, start index and condition. [Visual review method](visual_review.md) · [Video ratings with case IDs](ratings_joined.csv)
