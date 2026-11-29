# Visual review of the 12 discordant scenes from the original study

The original experiment had 12 starting scenes in which exactly one of the direct-command and desired-end-state runs reached the simulator’s target. All 24 videos from these scenes were included. The direct command reached the target in all 12 of the discordant pairs. This subset describes the cases that produced the original 40-percentage-point gap. It excludes scenes in which both conditions succeeded or both failed.

The clips were randomly shuffled and given IDs R01–R24. One AI reviewer saw the task’s spatial cue and images. The review sheets omitted the instruction, condition label, simulator outcome, file name, state index and clip duration. Each sheet showed 16 equally spaced frames including the first and last. Nine clips were additionally reviewed in 42 equally spaced crops of the tabletop. The behavior and final position remained visible, allowing the reviewer to infer the likely outcome in some clips.

The reviewer assigned one label per clip. A **clear lift** required visible evidence that the specified bowl moved up with the gripper and was carried. **No clear lift** indicated that the target remained visible near its starting location during departure or that apparent contact, tilting or nudging was followed by an empty gripper. **Uncertain due to occlusion** indicated that the arm blocked the target through the critical interval. A single fixed camera and sampled frames can miss small or brief lifts. Contact, physical lift height, and gripper force were not measured by this visual review.

| Original condition | Clear target lift | No clear target lift | Uncertain due to occlusion |
|---|---:|---:|---:|
| Direct command | 12 | 0 | 0 |
| Desired-end-state request | 0 | 9 | 3 |

In nine of the twelve unsuccessful desired-end-state videos, the gripper left the original target behind or moved toward the plate without a clearly carried target. In the other three, the view was insufficient to classify the lift. This supports examining target acquisition as an early stage of failure within the selected pairs. It cannot identify whether object selection, reaching, or gripper closure caused an individual failure.

The masked annotations were saved before joining the key. The SHA-256 of the original UTF-8, LF-ending `ratings_masked.csv` is `d802d7e165a4b4add6bd86fc325fb7de68cc6aa691b651feb757299fa6345146`. The `ratings_joined.csv` table maps each review ID back to the original case; the source video is at `intent_study/results/task{task}_state{state:02}_{form}/video.mp4`. There was one reviewer, and inter-rater reliability was not estimated.
